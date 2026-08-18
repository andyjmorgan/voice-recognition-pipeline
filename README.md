# voice-recognition-pipeline

Who is speaking to the robot.

Utterances arrive from the realtime voice gateway, each is turned into a
speaker embedding, matched against a gallery of named voices, and anything the
gallery cannot place is clustered and queued for a human to name. Naming a
group rebuilds that voice's centre, which is what makes the next pass need less
of you.

One container: HTTP API and web UI on 8080, gRPC on 50051.

## The gateway's hook

```proto
rpc Stream(stream AudioChunk) returns (stream SpeakerEvent);
```

Push the microphone feed, receive a speaker event twice a second. The service
is stateless per window — it reports whoever it recognises in the last 1.5
seconds and nothing more — so the caller decides what those events mean for a
turn:

> a name sets the speaker, a null keeps the last one, and the turn resets when
> the audio does

Keeping that state on the caller means a dropped stream costs nothing. Measured
against 42 hand-labelled turns, those rules gave the right person 86% of the
time and the wrong person **never**; the remaining 14% ended with no name, which
is the failure you want.

## Why 1.5 seconds

The model pools over a chunk rather than running frame by frame, so a window
has a floor. Against a clip's own full-length embedding:

| window | agreement | |
|---|---:|---|
| 0.8 s | 0.60 | unusable — below where different people sit |
| 1.0 s | 0.68 | |
| 1.5 s | 0.79 | the floor |
| 3.0 s | 0.98 | nothing left to learn |

Cost is 28 ms per second of audio, linear, about 35× real time on two threads.

## The gates are calibrated, not guessed

`POST /api/admin/evaluate` scores the gallery against its own labels by
leave-one-out — every clip against centres built without it. On the household
this was built for: right person p25 0.62, wrong person never above 0.43. The
gates sit at similarity 0.50 with a 0.10 margin over the runner-up, which filed
61% of clips with zero wrong attributions across ~400 trials.

The margin matters more than the score. It is what stops one sibling being
filed as the other, and two brothers in that household sit at 0.62 similarity.

Run that endpoint after any change: if the system gets worse at telling voices
apart, `wrong_wins` moves.

## An average never defines a person

The gateway's VAD cuts on silence, not on who is talking, so a segment
routinely holds several people — 47% of clips over 2.5 s in the first backfill,
which was 74% of the speech by time. An embedding of two people points where
neither of them is, so folding one into a centroid drags that voice towards
someone else, quietly, with nothing reporting an error.

Every clip is therefore windowed at ingest and scored for purity. Mixed clips
are split into single-voice stretches, and the mixed original is kept, shown,
and never allowed to define anyone. Deleting awkward evidence is how the
predecessor to this service lost the ability to explain itself.

## API

Open, no key — safe for anything on the LAN to poll:

```
GET  /api/health      GET /api/digest      GET /api/pipeline
```

`/api/digest` returns a `needs_you` count that is zero exactly when there is
nothing to do, and a `summary` sentence ready to send. It is built for a
morning check from outside.

Keyed with `X-API-Key` — anything that changes state or costs real work:

```
POST /api/admin/import   /api/admin/reindex   /api/admin/pull   /api/admin/evaluate
POST /api/voices/assign  /unassign  /flag  /speakers  /gallery
```

With `VOICE_API_KEY` unset those routes return 503 rather than serving. A
service whose authentication is accidentally disabled is worse than one that
refuses, and this one can rewrite who the household believes is speaking.

## Configuration

Everything is environment. `VOICE_SEED_SPEAKERS` is empty by default — this
repository is public, and a list of the people in someone's house does not
belong in it. Add people through the UI.

| | |
|---|---|
| `VOICE_S3_ENDPOINT` / `_BUCKET` / `_ACCESS_KEY` / `_SECRET_KEY` | where everything durable lives |
| `VOICE_API_KEY` | required for the write surface |
| `VOICE_ASSIGN_HI` / `_MARGIN` | 0.50 / 0.10, calibrated |
| `VOICE_JUNK_NN` | 0.60 — junk is matched by nearest neighbour, since a television is not one voice |
| `VOICE_WINDOW_S` / `_HOP_S` | 1.5 / 0.5 |
| `VOICE_LOG_DIR` | gateway session logs, for the import |

## Local

```bash
./scripts/fetch_speaker_model.sh
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest tests/ -q
VOICE_API_KEY=dev .venv/bin/voice-pipeline
```

## Known limits

**Junk matching gets more eager as the junk pile grows.** Junk is matched by
nearest neighbour rather than by a centroid, because a television is not one
voice. That threshold was calibrated at 0.60 against roughly 200 binned clips,
where it caught 79% of junk and never binned a person. At 800+ binned clips the
same rule fires more often, simply because there are more neighbours to be near.

Rebuilding the database from the record showed it: ~70 clips the live service
had auto-filed to a person were auto-binned instead. No human decision was
affected — those are replayed first and never overridden — but two machine
passes disagreed, which means the threshold is due a recalibration against the
larger pile. `POST /api/admin/evaluate` measures people; the junk rule needs the
equivalent and does not yet have one.

**Multiple speakers in one clip are detected, not separated.** A mixed clip is
split into single-voice stretches where it can be, and otherwise kept and shown
for a human to bin. The gateway stream reports one speaker per window.
