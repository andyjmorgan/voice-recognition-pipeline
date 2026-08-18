// Voices: who is talking to the robot.
//
// Two halves. The top is the flywheel — one card per voice showing how well
// enrolled it is and how much of its filing now happens without you. The
// bottom is the only work: clusters of unknown speech, each named once.

import { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  Play,
  Plus,
  Flag,
  RefreshCw,
  ShieldCheck,
  Trash2,
  Upload,
  Users,
} from 'lucide-react'
import {
  api,
  voiceClipUrl,
  voiceReelUrl,
  type Speaker,
  type VoiceCluster,
  type VoiceSession,
  type VoiceQueueItem,
  type VoiceOverview,
} from '@/lib/api'
import { cn } from '@/lib/utils'
import { VoiceFocus } from '@/components/VoiceFocus'
import { Badge, Button, Card, CardBody, CardHeader, CardTitle, Spinner, Stat } from '@/components/ui'

function pct(v: number | null | undefined) {
  return v === null || v === undefined ? '—' : `${Math.round(v * 100)}%`
}

function mins(seconds: number) {
  return seconds < 90 ? `${Math.round(seconds)}s` : `${(seconds / 60).toFixed(1)} min`
}

/** One voice, and how far along its enrolment is. */
function SpeakerCard({
  s,
  onClear,
}: {
  s: Speaker
  onClear: (s: Speaker) => void
}) {
  const confusable =
    s.nearest_similarity !== null && s.nearest_similarity > 0.5 && s.kind === 'person'
  return (
    <Card className="p-4">
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <span className="font-semibold">{s.name}</span>
            {s.kind === 'background' ? (
              <Badge tone="muted">not a person</Badge>
            ) : s.enrolled ? (
              <Badge tone="success">
                <CheckCircle2 className="size-3" /> enrolled
              </Badge>
            ) : s.n_utterances > 0 ? (
              <Badge tone="warning">learning</Badge>
            ) : (
              <Badge tone="muted">no clips yet</Badge>
            )}
          </div>
          <div className="mt-1 text-xs text-muted-foreground tabular-nums">
            {s.n_utterances} clips · {mins(s.seconds)} · {s.sessions} conversations
            {s.f0_hz ? ` · ${Math.round(s.f0_hz)} Hz` : ''}
          </div>
          {s.n_utterances > s.n_enrolling && (
            <div
              className="mt-0.5 text-xs text-muted-foreground"
              title="Clips holding more than one voice stay filed here, but an averaged voice cannot define anyone, so they do not shape this person's sound."
            >
              {s.n_enrolling} of them define the voice
            </div>
          )}
        </div>
        {s.n_utterances > 0 && (
          <Button
            size="sm"
            variant="ghost"
            title="Unfile every clip from this voice"
            onClick={() => onClear(s)}
          >
            <Trash2 className="size-3.5" />
          </Button>
        )}
      </div>

      {s.kind === 'person' && (
        <>
          <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-muted">
            <div
              className={cn(
                'h-full rounded-full transition-all duration-500',
                s.enrolled ? 'bg-success' : 'bg-accent',
              )}
              style={{ width: `${Math.max(2, s.progress * 100)}%` }}
            />
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
            <span>
              filed without you: <span className="tabular-nums">{pct(s.auto_share)}</span>
            </span>
            {s.cohesion !== null && (
              <span>
                tightness: <span className="tabular-nums">{s.cohesion.toFixed(2)}</span>
              </span>
            )}
          </div>
          {s.needs.length > 0 && (
            <div className="mt-1 text-xs text-muted-foreground">needs {s.needs.join(', ')}</div>
          )}
          {confusable && (
            <div className="mt-2 flex items-center gap-1.5 text-xs text-warning">
              <AlertTriangle className="size-3.5 shrink-0" />
              close to {s.nearest_speaker} ({s.nearest_similarity?.toFixed(2)}) — more clips will
              separate them
            </div>
          )}
        </>
      )}
    </Card>
  )
}

/** One unknown voice group, waiting for a name. */
function ClusterCard({
  c,
  speakers,
  onAssign,
  busy,
}: {
  c: VoiceCluster
  speakers: Speaker[]
  onAssign: (clusterId: number, speakerId: string) => void
  busy: boolean
}) {
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const [playing, setPlaying] = useState<string | null>(null)

  const play = (url: string, key: string) => {
    if (audioRef.current) {
      audioRef.current.pause()
    }
    const a = new Audio(url)
    audioRef.current = a
    setPlaying(key)
    a.onended = () => setPlaying(null)
    void a.play().catch(() => setPlaying(null))
  }

  useEffect(() => () => audioRef.current?.pause(), [])

  const suggested = speakers.find((s) => s.speaker_id === c.suggestion)

  return (
    <Card className="p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Button
            size="sm"
            variant="primary"
            onClick={() => play(voiceReelUrl(c.cluster_id), 'reel')}
          >
            {playing === 'reel' ? <Spinner className="size-3.5" /> : <Play className="size-3.5" />}
            Play {Math.min(c.n, 6)} clips
          </Button>
          <div className="text-sm">
            <span className="font-medium tabular-nums">{c.n} clips</span>
            <span className="text-muted-foreground">
              {' '}
              · {mins(c.seconds)} · {c.sessions} conversations · {c.days} days
            </span>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {c.f0_hz && (
            <Badge tone={c.f0_hz > 250 ? 'accent' : 'default'}>{Math.round(c.f0_hz)} Hz</Badge>
          )}
          <Badge tone="muted">tightness {c.cohesion.toFixed(2)}</Badge>
          {c.n_slices > 0 && (
            <Badge tone="muted" title="pieces recovered from clips that held several people">
              {c.n_slices} salvaged
            </Badge>
          )}
          {c.n_mixed > 0 && (
            <Badge
              tone="warning"
              title="These clips hold more than one person at once. They can never define a voice — bin them if that is all they are."
            >
              {c.n_mixed} more than one voice
            </Badge>
          )}
          {c.background_session && (
            <Badge tone="warning" title="This session ran continuously, like a television">
              continuous audio
            </Badge>
          )}
          {suggested && c.suggestion_score !== null && (
            <Badge tone={c.recognised ? 'success' : 'accent'}>
              looks like {suggested.name} ({c.suggestion_score.toFixed(2)})
            </Badge>
          )}
        </div>
      </div>

      <div className="mt-3 space-y-1">
        {c.samples.slice(0, 5).map((u) => (
          <button
            key={u.utterance_id}
            onClick={() => play(voiceClipUrl(u.utterance_id), u.utterance_id)}
            className={cn(
              'flex w-full items-baseline gap-2 rounded-lg px-2 py-1 text-left text-xs',
              'transition-colors hover:bg-muted',
              playing === u.utterance_id && 'bg-muted',
            )}
          >
            <Play className="size-3 shrink-0 text-muted-foreground" />
            <span className="shrink-0 tabular-nums text-muted-foreground">
              {u.dur_s.toFixed(1)}s
            </span>
            {u.mixed && (
              <span
                className="shrink-0 rounded bg-warning/15 px-1 text-[10px] text-warning"
                title="more than one person in this clip"
              >
                room
              </span>
            )}
            {u.parent_id && (
              <span
                className="shrink-0 rounded bg-muted px-1 text-[10px] text-muted-foreground"
                title={`cut from a longer clip that held several voices, at ${u.start_in_parent_s?.toFixed(1)}s`}
              >
                slice
              </span>
            )}
            <span className="truncate">
              {u.transcript || <em className="opacity-60">one voice from a longer clip</em>}
            </span>
          </button>
        ))}
      </div>

      <div className="mt-3 flex flex-wrap gap-2 border-t border-border pt-3">
        <span className="self-center text-xs text-muted-foreground">this voice is</span>
        {speakers
          .filter((s) => s.kind === 'person')
          .map((s) => (
            <Button
              key={s.speaker_id}
              size="sm"
              variant={s.speaker_id === c.suggestion ? 'primary' : 'secondary'}
              disabled={busy}
              onClick={() => onAssign(c.cluster_id, s.speaker_id)}
            >
              {s.name}
            </Button>
          ))}
        <span className="self-center text-xs text-muted-foreground">or junk:</span>
        {speakers
          .filter((s) => s.kind === 'background')
          .map((s) => (
            <Button
              key={s.speaker_id}
              size="sm"
              variant="ghost"
              disabled={busy}
              title={
                s.speaker_id === 'overlap'
                  ? 'Two or more people talking at once — kept, but never used to learn a voice'
                  : 'A television, a radio, or anything that is not a household voice'
              }
              onClick={() => onAssign(c.cluster_id, s.speaker_id)}
            >
              {s.name}
            </Button>
          ))}
      </div>
    </Card>
  )
}

export function VoicesPane({
  reviewer,
  autoStart = false,
  onStarted,
}: {
  reviewer: string
  autoStart?: boolean
  onStarted?: () => void
}) {
  const [ov, setOv] = useState<VoiceOverview | null>(null)
  const [clusters, setClusters] = useState<VoiceCluster[]>([])
  const [busy, setBusy] = useState(false)
  const [only, setOnly] = useState<'new' | 'all'>('new')
  const [sessions, setSessions] = useState<VoiceSession[]>([])
  const [session, setSession] = useState<string | null>(null)
  const [focus, setFocus] = useState<
    { items: VoiceQueueItem[]; total: number; mode: 'name' | 'audit' | 'flagged' } | null
  >(null)
  const [msg, setMsg] = useState<string | null>(null)
  const [newName, setNewName] = useState('')

  const load = useCallback(async () => {
    const [o, c, sess] = await Promise.all([
      api.voices.overview(),
      api.voices.clusters(2, only, session ?? undefined),
      api.voices.sessions(),
    ])
    setOv(o)
    setClusters(c.items)
    setSessions(sess.items)
  }, [only, session])

  useEffect(() => {
    void load()
  }, [load])

  // Arriving from "needs you" means the reviewer already pressed start once;
  // making them press it again is a step that exists only because the wizard
  // lives on this page.
  useEffect(() => {
    if (!autoStart || !ov) return
    onStarted?.()
    void startFocus()
    // startFocus is stable enough for a one-shot entry.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoStart, ov])

  // While a sync runs, poll until it finishes and then reload everything.
  useEffect(() => {
    if (ov?.job.state !== 'running') return
    const t = setInterval(async () => {
      const j = await api.voices.status()
      if (j.state === 'idle') {
        clearInterval(t)
        setMsg(j.error ? `sync failed: ${j.error}` : 'sync finished')
        void load()
      }
    }, 2000)
    return () => clearInterval(t)
  }, [ov?.job.state, load])

  const sync = async () => {
    setBusy(true)
    setMsg('looking for new voices…')
    try {
      await api.voices.sync()
      await load()
    } catch (e) {
      setMsg(String(e))
    } finally {
      setBusy(false)
    }
  }

  const assign = async (clusterId: number, speakerId: string) => {
    setBusy(true)
    try {
      const r = await api.voices.assign({ cluster_id: clusterId, speaker_id: speakerId, reviewer })
      setMsg(
        r.follow_on?.assigned
          ? `filed ${r.assigned} clips, and that named ${r.follow_on.assigned} more on its own`
          : `filed ${r.assigned} clips`,
      )
      await load()
    } catch (e) {
      setMsg(String(e))
    } finally {
      setBusy(false)
    }
  }

  const addSpeaker = async () => {
    const name = newName.trim()
    if (!name) return
    setBusy(true)
    try {
      await api.voices.addSpeaker(name)
      setNewName('')
      await load()
    } catch (e) {
      setMsg(String(e))
    } finally {
      setBusy(false)
    }
  }

  const clearSpeaker = async (s: Speaker) => {
    if (!confirm(`Unfile all ${s.n_utterances} clips from ${s.name}?`)) return
    setBusy(true)
    try {
      await api.voices.unassign({ speaker_id: s.speaker_id, reviewer })
      await load()
    } catch (e) {
      setMsg(String(e))
    } finally {
      setBusy(false)
    }
  }

  const binSession = async (sess: VoiceSession, speakerId: string) => {
    if (
      !confirm(
        `Bin all ${sess.unknown} remaining clips from this conversation as junk? ` +
          `Only do this if it is a television or radio — a real conversation holds ` +
          `voices you have few clips of.`,
      )
    )
      return
    setBusy(true)
    try {
      const r = await api.voices.assign({
        session: sess.session,
        speaker_id: speakerId,
        reviewer,
      })
      setMsg(`binned ${r.assigned} clips from that conversation`)
      if (session === sess.session) setSession(null)
      await load()
    } catch (e) {
      setMsg(String(e))
    } finally {
      setBusy(false)
    }
  }

  const startFocus = async (mode: 'name' | 'audit' | 'flagged' = 'name') => {
    setBusy(true)
    try {
      const source = mode === 'audit' ? 'auto' : mode === 'flagged' ? 'flagged' : 'unrated'
      const r = await api.voices.queue(200, session ?? undefined, 0, source)
      if (!r.items.length) {
        setMsg(
          mode === 'audit'
            ? 'the machine has filed nothing yet'
            : mode === 'flagged'
              ? 'nothing set aside'
              : 'nothing left to name here',
        )
        return
      }
      setFocus({ items: r.items, total: r.total, mode })
    } catch (e) {
      setMsg(String(e))
    } finally {
      setBusy(false)
    }
  }

  const publish = async () => {
    setBusy(true)
    try {
      const r = await api.voices.publishGallery()
      setMsg(`published gallery rev ${r.rev} with ${r.speakers} voices`)
      await load()
    } catch (e) {
      setMsg(String(e))
    } finally {
      setBusy(false)
    }
  }

  if (!ov) {
    return (
      <div className="flex items-center gap-2 p-8 text-sm text-muted-foreground">
        <Spinner /> loading voices…
      </div>
    )
  }

  const t = ov.totals
  const running = ov.job.state === 'running'

  if (focus) {
    return (
      <VoiceFocus
        items={focus.items}
        total={focus.total}
        mode={focus.mode}
        speakers={ov.speakers}
        reviewer={reviewer}
        sessionFilter={focus.mode === 'audit' ? undefined : (session ?? undefined)}
        onFiled={() => void api.voices.overview().then(setOv)}
        onSpeakerAdded={() => void api.voices.overview().then(setOv)}
        onExit={() => {
          setFocus(null)
          void load()
        }}
      />
    )
  }

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <Stat label="Utterances" value={t.utterances} hint={`${t.sessions} conversations`} />
        <Stat
          label="Filed without you"
          value={pct(t.auto_share)}
          tone="success"
          hint={`${t.auto_assigned} auto · ${t.human_assigned} by hand`}
        />
        <Stat label="Unknown" value={t.unknown} tone="warning" hint={`${t.clusters_pending} groups`} />
        <Stat
          label="More than one voice"
          value={t.mixed}
          hint={`${t.slices} single-voice pieces cut out of them`}
        />
        <Stat label="Gallery" value={`rev ${ov.gallery_rev}`} hint="what the robot loads" />
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <Button variant="primary" onClick={() => void startFocus()} disabled={busy || running}>
          <Play className="size-4" />
          Name clips one at a time
          {session ? ' (this conversation)' : ''}
          {t.to_review > 0 ? ` · ${t.to_review} left` : ''}
        </Button>
        {t.flagged > 0 && (
          <Button
            variant="secondary"
            onClick={() => void startFocus('flagged')}
            disabled={busy || running}
            title="Clips you set aside to come back to"
          >
            <Flag className="size-4" />
            Flagged · {t.flagged}
          </Button>
        )}
        <Button
          variant="secondary"
          onClick={() => void startFocus('audit')}
          disabled={busy || running || !t.auto_assigned}
          title="Play back what the machine filed on its own, shakiest first, and correct anything it got wrong"
        >
          <ShieldCheck className="size-4" />
          Check the machine · {t.auto_assigned}
        </Button>
        <Button variant="secondary" onClick={() => void sync()} disabled={busy || running}>
          {running ? <Spinner className="size-3.5" /> : <RefreshCw className="size-4" />}
          {running ? `working: ${ov.job.step}` : 'Find new voices'}
        </Button>
        <Button variant="secondary" onClick={() => void publish()} disabled={busy || running}>
          <Upload className="size-4" />
          Publish gallery
        </Button>
        {msg && <span className="text-xs text-muted-foreground">{msg}</span>}
      </div>

      <Card>
        <CardHeader className="flex flex-row items-center justify-between">
          <CardTitle className="flex items-center gap-2">
            <Users className="size-4" /> Voices
          </CardTitle>
          <div className="flex items-center gap-2">
            <input
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && void addSpeaker()}
              placeholder="add a person"
              className={cn(
                'h-8 w-36 rounded-xl border border-border bg-background px-3 text-xs',
                'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
              )}
            />
            <Button size="sm" onClick={() => void addSpeaker()} disabled={busy || !newName.trim()}>
              <Plus className="size-3.5" />
            </Button>
          </div>
        </CardHeader>
        <CardBody>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {ov.speakers.map((s) => (
              <SpeakerCard key={s.speaker_id} s={s} onClear={(x) => void clearSpeaker(x)} />
            ))}
          </div>
        </CardBody>
      </Card>

      {sessions.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Where the work is</CardTitle>
            <p className="mt-1 text-xs text-muted-foreground">
              Leftovers are not spread evenly — one long conversation usually holds most of them.
              Work a conversation at a time: it is one room of people, so your ear stays calibrated
              to it. A conversation that is really a television can be binned whole.
            </p>
          </CardHeader>
          <CardBody className="space-y-1">
            {sessions.slice(0, 6).map((sess) => (
              <div
                key={sess.session}
                className={cn(
                  'flex flex-wrap items-center gap-2 rounded-xl px-3 py-2 text-xs transition-colors',
                  session === sess.session ? 'bg-muted' : 'hover:bg-muted/60',
                )}
              >
                <button
                  className="flex-1 text-left"
                  onClick={() => setSession(session === sess.session ? null : sess.session)}
                >
                  <span className="font-mono text-muted-foreground">
                    {sess.session.slice(0, 15)}
                  </span>
                  <span className="ml-2 tabular-nums">{sess.unknown} left</span>
                  <span className="ml-2 text-muted-foreground">
                    {sess.groups} groups · {mins(sess.seconds)}
                  </span>
                </button>
                {sess.background && (
                  <Badge
                    tone="warning"
                    title={`${Math.round((sess.duty ?? 0) * 100)}% of this conversation is speech, in ${sess.mean_utt_s?.toFixed(0)}s turns — the shape of a television, not someone talking to a robot`}
                  >
                    continuous audio
                  </Badge>
                )}
                {session === sess.session && <Badge tone="accent">showing</Badge>}
                {ov.speakers
                  .filter((sp) => sp.kind === 'background')
                  .map((sp) => (
                    <Button
                      key={sp.speaker_id}
                      size="sm"
                      variant="ghost"
                      disabled={busy}
                      onClick={() => void binSession(sess, sp.speaker_id)}
                    >
                      all → {sp.name.split(' ')[0].toLowerCase()}
                    </Button>
                  ))}
              </div>
            ))}
          </CardBody>
        </Card>
      )}

      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <CardTitle>
              Needs a name
              {session && (
                <button
                  onClick={() => setSession(null)}
                  className="ml-2 text-xs font-normal text-accent hover:underline"
                >
                  (one conversation — show all)
                </button>
              )}
            </CardTitle>
            <div className="flex items-center gap-1 rounded-xl border border-border p-0.5">
              {(
                [
                  ['new', 'Nobody named yet'],
                  ['all', 'Everything'],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  onClick={() => setOnly(id)}
                  className={cn(
                    'rounded-lg px-2.5 py-1 text-xs transition-colors',
                    only === id
                      ? 'bg-muted text-accent'
                      : 'text-muted-foreground hover:text-foreground',
                  )}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
          <p className="mt-1 text-xs text-muted-foreground">
            Each group is one voice. Naming it files every clip in it, and the same voice may
            appear as more than one group — name them all, it only makes that person sharper.
            Groups the gallery already recognises sink to the bottom, so the top of this list is
            always a voice nobody has named. Clips holding more than one person are marked rather
            than hidden — bin them yourself.
          </p>
        </CardHeader>
        <CardBody>
          {clusters.length === 0 ? (
            <p className="py-6 text-center text-sm text-muted-foreground">
              {only === 'new'
                ? 'No unnamed voices left. Switch to “everything” to confirm the groups the gallery already recognises.'
                : 'Nothing waiting. Run “find new voices” after the robot has been talked to.'}
            </p>
          ) : (
            <div className="space-y-3">
              {clusters.map((c) => (
                <ClusterCard
                  key={c.cluster_id}
                  c={c}
                  speakers={ov.speakers}
                  busy={busy}
                  onAssign={(cid, sid) => void assign(cid, sid)}
                />
              ))}
            </div>
          )}
        </CardBody>
      </Card>
    </div>
  )
}
