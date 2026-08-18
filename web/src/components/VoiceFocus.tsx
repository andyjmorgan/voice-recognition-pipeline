// Continuous review for voices: one clip at a time, plays itself, name it, next.
//
// The same conveyor belt as the wake-word focus review, and for the same
// reason: you are answering one short question a few hundred times, so the tool
// should play, take the answer, advance, and play again.
//
// It reaches every clip, including the 70% that sit alone in a group of one and
// so never appear in a list of groups, and it rates them individually — a group
// that is mostly one person no longer has to be filed as if it were entirely
// that person.
//
// Navigation is a cursor over a deck, not a queue that consumes itself. You can
// walk back to anything already answered and change it, which is what an undo
// button was a poor imitation of: going back shows what it was filed as, and
// pressing a different name re-files it.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Flag,
  KeyRound,
  Plus,
  Scissors,
  Trash2,
  X,
} from 'lucide-react'
import { api, getApiKey, setApiKey, voiceClipUrl, type Speaker, type VoiceQueueItem } from '@/lib/api'
import { cn } from '@/lib/utils'
import { AudioPlayer, type AudioHandle } from '@/components/AudioPlayer'
import { Badge, Button, Card, CardBody, Spinner } from '@/components/ui'

// Fixed keys for the junk buckets, so the fingers learn one mapping and adding
// a bucket later does not renumber the others.
const JUNK_KEYS: Record<string, string> = { j: 'background', o: 'overlap', t: 'tv' }
const KEY_FOR: Record<string, string> = { background: 'j', overlap: 'o', tv: 't' }

type Decision = { speakerId: string; label: string } | { flagged: true } | null

export function VoiceFocus({
  items: initialItems,
  speakers,
  reviewer,
  sessionFilter,
  total: initialTotal,
  mode = 'name',
  onFiled,
  onSpeakerAdded,
  onExit,
}: {
  items: VoiceQueueItem[]
  speakers: Speaker[]
  reviewer: string
  sessionFilter?: string
  total: number
  mode?: 'name' | 'audit' | 'flagged'
  onFiled: () => void
  onSpeakerAdded: () => void
  onExit: () => void
}) {
  const [deck, setDeck] = useState<VoiceQueueItem[]>(initialItems)
  const [i, setI] = useState(0)
  const [decisions, setDecisions] = useState<Record<string, Decision>>({})
  const [busy, setBusy] = useState(false)
  const [armed, setArmed] = useState(false) // browsers block autoplay until a gesture
  const [remaining, setRemaining] = useState(initialTotal)
  const [last, setLast] = useState<string | null>(null)
  const [adding, setAdding] = useState(false)
  const [newName, setNewName] = useState('')
  // Every decision here is a write, so without a key nothing works. Ask once,
  // loudly, instead of letting each click fail into a line of grey text.
  const [needKey, setNeedKey] = useState(!getApiKey())
  const [keyInput, setKeyInput] = useState('')
  const [splitting, setSplitting] = useState(false)

  const player = useRef<AudioHandle | null>(null)
  const preloadRef = useRef<HTMLAudioElement | null>(null)

  const c = deck[i]
  const next = deck[i + 1]
  const decided = c ? decisions[c.utterance_id] : null
  const done = useMemo(() => Object.values(decisions).filter(Boolean).length, [decisions])

  const people = speakers.filter((s) => s.kind === 'person')
  const junk = speakers.filter((s) => s.kind === 'background')
  const suggested =
    c?.suggestion_kind === 'person' ? people.find((p) => p.speaker_id === c.suggestion) : undefined

  // Top the deck up before the cursor reaches the end, so a run never stops at
  // one page with hundreds still waiting.
  useEffect(() => {
    if (deck.length - i > 8 || done >= remaining + done) return
    let cancelled = false
    void api.voices
      .queue(200, sessionFilter, 0, mode === 'audit' ? 'auto' : mode === 'flagged' ? 'flagged' : 'unrated')
      .then((r) => {
        if (cancelled) return
        setRemaining(r.total)
        setDeck((list) => {
          const have = new Set(list.map((x) => x.utterance_id))
          return [...list, ...r.items.filter((x) => !have.has(x.utterance_id))]
        })
      })
      .catch(() => {
        /* what is already in hand is still reviewable */
      })
    return () => {
      cancelled = true
    }
  }, [deck.length, i, done, remaining, sessionFilter, mode])

  // Warm the next clip while the human decides on this one.
  useEffect(() => {
    if (!armed || !next) return
    const el = new Audio(voiceClipUrl(next.utterance_id))
    el.preload = 'auto'
    preloadRef.current = el
  }, [armed, next])

  const file = useCallback(
    async (speakerId: string, label: string) => {
      if (!c || busy) return
      setBusy(true)
      const id = c.utterance_id
      try {
        const r = await api.voices.assign({
          utterance_ids: [id],
          speaker_id: speakerId,
          reviewer,
        })
        setDecisions((d) => ({ ...d, [id]: { speakerId, label } }))
        setRemaining((t) => Math.max(0, t - (decisions[id] ? 0 : 1)))
        setI((x) => x + 1)

        const spillover = r.follow_on?.assigned ?? 0
        if (spillover > 0) {
          // That decision taught the gallery, which filed others by itself.
          // Drop those from what is still ahead — but never from what is
          // behind, or walking back would land on a hole.
          try {
            const fresh = await api.voices.queue(500, sessionFilter)
            const open = new Set(fresh.items.map((x) => x.utterance_id))
            setDeck((list) =>
              list.filter((x, idx) => idx <= i || open.has(x.utterance_id) || decisions[x.utterance_id]),
            )
            setRemaining(fresh.total)
          } catch {
            /* the decision itself still stands */
          }
          setLast(`${label} — and ${spillover} more filed themselves`)
        } else {
          setLast(label)
        }
        onFiled()
      } catch (e) {
        if (e instanceof Error && e.message === 'NO_API_KEY') setNeedKey(true)
        else setLast('that one would not file')
      } finally {
        setBusy(false)
      }
    },
    [c, busy, reviewer, sessionFilter, onFiled, decisions, i],
  )

  const flagIt = useCallback(async () => {
    if (!c || busy) return
    setBusy(true)
    const id = c.utterance_id
    try {
      await api.voices.flag({ utterance_id: id, flagged: true, reviewer })
      setDecisions((d) => ({ ...d, [id]: { flagged: true } }))
      setRemaining((t) => Math.max(0, t - 1))
      setI((x) => x + 1)
      setLast('set aside')
    } catch (e) {
      if (e instanceof Error && e.message === 'NO_API_KEY') setNeedKey(true)
      else setLast('could not set that aside')
    } finally {
      setBusy(false)
    }
  }, [c, busy, reviewer])

  const clearDecision = useCallback(async () => {
    if (!c || busy || !decided) return
    setBusy(true)
    const id = c.utterance_id
    try {
      if ('flagged' in decided) {
        await api.voices.flag({ utterance_id: id, flagged: false, reviewer })
      } else {
        await api.voices.unassign({ utterance_ids: [id], reviewer })
      }
      setDecisions((d) => ({ ...d, [id]: null }))
      setRemaining((t) => t + 1)
      setLast('put back')
      onFiled()
    } catch {
      setLast('could not undo that')
    } finally {
      setBusy(false)
    }
  }, [c, busy, decided, reviewer, onFiled])

  const splitClip = useCallback(async () => {
    if (!c || busy) return
    setSplitting(true)
    try {
      const r = await api.voices.split({ utterance_id: c.utterance_id, reviewer })
      if (r.split === 0) {
        setLast(r.reason || 'no speaker change found in this clip')
      } else {
        // The pieces enter the queue on their own; this clip is set aside.
        setDeck((list) => list.filter((x) => x.utterance_id !== c.utterance_id))
        setLast(`split into ${r.split} — the pieces are back in the queue`)
        onFiled()
      }
    } catch (e) {
      if (e instanceof Error && e.message === 'NO_API_KEY') setNeedKey(true)
      else setLast('could not split that one')
    } finally {
      setSplitting(false)
    }
  }, [c, busy, reviewer, onFiled])

  const addPerson = useCallback(async () => {
    const name = newName.trim()
    if (!name) return
    setBusy(true)
    try {
      await api.voices.addSpeaker(name)
      setNewName('')
      setAdding(false)
      onSpeakerAdded()
      setLast(`added ${name}`)
    } catch {
      setLast('could not add that name')
    } finally {
      setBusy(false)
    }
  }, [newName, onSpeakerAdded])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement) return
      const k = e.key.toLowerCase()
      if (!armed) {
        if (e.key === ' ' || e.key === 'Enter' || /^[1-9]$/.test(k)) {
          setArmed(true)
          e.preventDefault()
        }
        return
      }
      if (/^[1-9]$/.test(k)) {
        const p = people[Number(k) - 1]
        if (p) void file(p.speaker_id, p.name)
        e.preventDefault()
      } else if (e.key === 'Enter') {
        if (suggested) void file(suggested.speaker_id, suggested.name)
        e.preventDefault()
      } else if (JUNK_KEYS[k]) {
        const bucket = junk.find((x) => x.speaker_id === JUNK_KEYS[k])
        if (bucket) void file(bucket.speaker_id, bucket.name)
        e.preventDefault()
      } else if (k === 'f') {
        void flagIt()
        e.preventDefault()
      } else if (k === 'x') {
        void splitClip()
        e.preventDefault()
      } else if (k === 'a') {
        setAdding(true)
        e.preventDefault()
      } else if (k === 'c' && decided) {
        void clearDecision()
        e.preventDefault()
      } else if (e.key === ' ') {
        player.current?.toggle()
        e.preventDefault()
      } else if (k === 'r') {
        player.current?.restart()
        e.preventDefault()
      } else if (k === 'l') {
        player.current?.toggleLoop()
        e.preventDefault()
      } else if (e.key === 'ArrowRight') {
        player.current?.seekBy(2)
        e.preventDefault()
      } else if (e.key === 'ArrowLeft') {
        player.current?.seekBy(-2)
        e.preventDefault()
      } else if (k === 'n' || k === 's') {
        setI((x) => Math.min(deck.length, x + 1))
        e.preventDefault()
      } else if (k === 'p' || e.key === 'Backspace') {
        setI((x) => Math.max(0, x - 1))
        e.preventDefault()
      } else if (e.key === 'Escape') {
        onExit()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [armed, people, junk, suggested, decided, file, flagIt, splitClip, clearDecision,
      deck.length, onExit])

  if (needKey) {
    return (
      <Card className="mx-auto max-w-lg p-8 text-center">
        <KeyRound className="mx-auto size-8 text-warning" />
        <p className="mt-3 text-lg font-semibold">This needs the API key</p>
        <p className="mt-1 text-sm text-muted-foreground">
          Naming a voice changes who the robot thinks it is talking to, so every
          decision here is authenticated. Paste the key once and it is remembered
          in this browser.
        </p>
        <div className="mt-4 flex gap-2">
          <input
            autoFocus
            type="password"
            value={keyInput}
            onChange={(e) => setKeyInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && keyInput.trim()) {
                setApiKey(keyInput)
                setNeedKey(false)
              }
              e.stopPropagation()
            }}
            placeholder="API key"
            className={cn(
              'h-11 flex-1 rounded-2xl border border-border bg-background px-4 text-sm',
              'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
            )}
          />
          <Button
            variant="primary"
            disabled={!keyInput.trim()}
            onClick={() => {
              setApiKey(keyInput)
              setNeedKey(false)
            }}
          >
            Save
          </Button>
        </div>
        <Button className="mt-3" variant="ghost" onClick={onExit}>
          Back
        </Button>
      </Card>
    )
  }

  if (!c) {
    return (
      <Card className="p-10 text-center">
        <Check className="mx-auto size-8 text-success" />
        <p className="mt-3 text-lg font-semibold">
          {mode === 'audit' ? 'Every automatic decision checked' : 'All caught up'}
        </p>
        <p className="mt-1 text-sm text-muted-foreground">
          {done > 0
            ? `You answered ${done} clip${done === 1 ? '' : 's'}. Each one sharpens the voice it went to.`
            : 'Nothing waiting here.'}
        </p>
        <div className="mt-4 flex justify-center gap-2">
          {i > 0 && (
            <Button variant="secondary" onClick={() => setI((x) => Math.max(0, x - 1))}>
              <ChevronLeft className="size-4" /> Back to the last one
            </Button>
          )}
          <Button variant="secondary" onClick={onExit}>
            Done
          </Button>
        </div>
      </Card>
    )
  }

  const junkLabel = (id: string) => speakers.find((s) => s.speaker_id === id)?.name ?? id

  return (
    <div className="mx-auto max-w-2xl space-y-4">
      <div className="flex items-center gap-3">
        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
          <div
            className="h-full rounded-full bg-accent transition-all duration-300"
            style={{ width: `${(done / Math.max(done + remaining, 1)) * 100}%` }}
          />
        </div>
        <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
          {done} of {done + remaining}
        </span>
        <Button size="sm" variant="ghost" onClick={onExit}>
          <X className="size-4" />
        </Button>
      </div>

      <Card>
        <CardBody className="space-y-5 p-6 sm:p-8">
          <div className="flex flex-wrap items-center gap-2">
            {c.mixed && (
              <Badge tone="warning" title="more than one person in this clip">
                more than one voice
              </Badge>
            )}
            {c.parent_id && (
              <Badge tone="muted" title="cut out of a longer clip that held several people">
                salvaged piece
              </Badge>
            )}
            {c.filed_by_machine && <Badge tone="accent">filed by the machine</Badge>}
            {c.background_session ? <Badge tone="muted">continuous audio</Badge> : null}
            {c.f0_hz ? <Badge tone="default">{Math.round(c.f0_hz)} Hz</Badge> : null}
            <span className="ml-auto font-mono text-[11px] text-muted-foreground">
              {c.dur_s.toFixed(1)}s · {c.session.slice(0, 13)}
            </span>
          </div>

          {!armed ? (
            <button
              onClick={() => setArmed(true)}
              className="btn-primary-gradient flex w-full flex-col items-center gap-1 rounded-2xl px-6 py-10 transition-all duration-200 hover:opacity-90"
            >
              <span className="text-lg font-semibold">Start naming</span>
              <span className="text-xs opacity-80">
                clips play automatically · number keys name · enter accepts the guess
                <br />
                space plays · ← → scrub · p back · n forward · f flags · a adds a name
              </span>
            </button>
          ) : (
            <>
              <AudioPlayer src={voiceClipUrl(c.utterance_id)} autoPlay={armed} handle={player} />

              {decided ? (
                <div className="flex flex-wrap items-center justify-center gap-2 rounded-xl bg-muted px-3 py-2 text-sm">
                  <Check className="size-4 text-success" />
                  <span>
                    filed as{' '}
                    <span className="font-semibold text-accent">
                      {'flagged' in decided ? 'set aside' : decided.label}
                    </span>
                  </span>
                  <span className="text-xs text-muted-foreground">
                    — press another name to change it
                  </span>
                  <Button size="sm" variant="ghost" disabled={busy} onClick={() => void clearDecision()}>
                    put it back
                    <kbd className="ml-1 text-[10px] opacity-60">c</kbd>
                  </Button>
                </div>
              ) : (
                <p className="text-center text-lg font-medium">
                  {mode === 'audit' && suggested
                    ? `The machine filed this as ${suggested.name}. Right?`
                    : 'Who is this?'}
                </p>
              )}

              {c.transcript ? (
                <p className="text-center text-sm italic text-muted-foreground">“{c.transcript}”</p>
              ) : c.parent_transcript ? (
                <p className="text-center text-xs text-muted-foreground">
                  <span className="opacity-70">
                    one voice from {c.start_in_parent_s?.toFixed(1) ?? '?'}s into:
                  </span>{' '}
                  <span className="italic">“{c.parent_transcript}”</span>
                </p>
              ) : (
                <p className="text-center text-xs text-muted-foreground opacity-70">
                  one voice cut from a longer clip
                </p>
              )}

              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                {people.map((p, n) => {
                  const chosen = decided && !('flagged' in decided) && decided.speakerId === p.speaker_id
                  return (
                    <button
                      key={p.speaker_id}
                      disabled={busy}
                      onClick={() => file(p.speaker_id, p.name)}
                      className={cn(
                        'flex items-center justify-center gap-2 rounded-2xl border px-3 py-5',
                        'transition-all duration-200 disabled:opacity-50',
                        chosen
                          ? 'border-success/40 bg-success/10 text-success'
                          : suggested?.speaker_id === p.speaker_id
                            ? 'border-accent/40 bg-accent/10 text-accent'
                            : 'border-border bg-muted text-foreground hover:bg-secondary',
                      )}
                    >
                      {busy && suggested?.speaker_id === p.speaker_id ? (
                        <Spinner />
                      ) : (
                        <kbd className="rounded bg-background/60 px-1.5 font-mono text-[11px] opacity-70">
                          {n + 1}
                        </kbd>
                      )}
                      <span className="text-base font-semibold">{p.name}</span>
                    </button>
                  )
                })}
              </div>

              {suggested && c.suggestion_score !== null && !decided && (
                <p className="text-center text-xs text-muted-foreground">
                  {mode === 'audit' ? 'filed at ' : 'best guess '}
                  <span className="text-accent">
                    {suggested.name} ({c.suggestion_score.toFixed(2)})
                  </span>{' '}
                  — <kbd className="font-mono">enter</kbd>{' '}
                  {mode === 'audit' ? 'confirms it' : 'accepts it'}
                </p>
              )}

              {adding ? (
                <div className="flex items-center gap-2 border-t border-border pt-4">
                  <input
                    autoFocus
                    value={newName}
                    onChange={(e) => setNewName(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') void addPerson()
                      if (e.key === 'Escape') setAdding(false)
                      e.stopPropagation()
                    }}
                    placeholder="who is this? e.g. Granny Mary"
                    className={cn(
                      'h-11 flex-1 rounded-2xl border border-border bg-background px-4 text-sm',
                      'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
                    )}
                  />
                  <Button variant="primary" onClick={() => void addPerson()} disabled={busy}>
                    Add
                  </Button>
                  <Button variant="ghost" onClick={() => setAdding(false)}>
                    Cancel
                  </Button>
                </div>
              ) : (
                <button
                  onClick={() => setAdding(true)}
                  className="w-full rounded-xl border border-dashed border-border py-2 text-xs text-muted-foreground transition-colors hover:border-accent/40 hover:text-accent"
                >
                  <Plus className="mr-1 inline size-3.5" />
                  somebody else — add a name
                  <kbd className="ml-1 font-mono text-[10px] opacity-60">a</kbd>
                </button>
              )}

              <div className="grid grid-cols-2 gap-2 border-t border-border pt-4 sm:grid-cols-4">
                {junk.map((b) => {
                  const chosen = decided && !('flagged' in decided) && decided.speakerId === b.speaker_id
                  return (
                    <button
                      key={b.speaker_id}
                      disabled={busy}
                      onClick={() => file(b.speaker_id, b.name)}
                      className={cn(
                        'flex items-center justify-center gap-2 rounded-2xl border px-3 py-4',
                        'text-sm font-medium transition-all duration-200 disabled:opacity-50',
                        chosen
                          ? 'border-success/40 bg-success/10 text-success'
                          : 'border-border bg-muted text-muted-foreground hover:bg-secondary hover:text-foreground',
                      )}
                    >
                      <Trash2 className="size-4 shrink-0" />
                      {b.name}
                      <kbd className="rounded bg-background/60 px-1 font-mono text-[10px] opacity-70">
                        {KEY_FOR[b.speaker_id] ?? ''}
                      </kbd>
                    </button>
                  )
                })}
                <button
                  disabled={busy || splitting}
                  onClick={() => void splitClip()}
                  className={cn(
                    'flex items-center justify-center gap-2 rounded-2xl border border-border',
                    'bg-muted px-3 py-4 text-sm font-medium text-muted-foreground',
                    'transition-all duration-200 hover:bg-secondary hover:text-foreground',
                    'disabled:opacity-50',
                  )}
                  title="Two people speaking back to back? Cut this clip where the voice changes; the pieces come back as their own clips."
                >
                  {splitting ? <Spinner /> : <Scissors className="size-4 shrink-0" />}
                  Split
                  <kbd className="rounded bg-background/60 px-1 font-mono text-[10px] opacity-70">
                    x
                  </kbd>
                </button>
                <button
                  disabled={busy}
                  onClick={() => void flagIt()}
                  className={cn(
                    'flex items-center justify-center gap-2 rounded-2xl border border-warning/30',
                    'bg-warning/10 px-3 py-4 text-sm font-medium text-warning',
                    'transition-all duration-200 hover:bg-warning/20 disabled:opacity-50',
                  )}
                  title="Set aside — still unrated, but it stops arriving until you come back to it"
                >
                  <Flag className="size-4 shrink-0" />
                  Flag this
                  <kbd className="rounded bg-background/60 px-1 font-mono text-[10px] opacity-70">f</kbd>
                </button>
              </div>

              <div className="flex items-center justify-between gap-2 border-t border-border pt-4">
                <Button
                  variant="secondary"
                  disabled={i === 0}
                  onClick={() => setI((x) => Math.max(0, x - 1))}
                >
                  <ChevronLeft className="size-4" />
                  Previous
                  <kbd className="ml-1 text-[10px] opacity-60">p</kbd>
                </Button>
                <span className="text-xs text-muted-foreground">
                  {i + 1} of {deck.length} loaded
                  {decisions[deck[Math.max(0, i - 1)]?.utterance_id ?? ''] && i > 0
                    ? ` · previous filed as ${
                        (() => {
                          const d = decisions[deck[i - 1].utterance_id]
                          return d ? ('flagged' in d ? 'set aside' : d.label) : ''
                        })()
                      }`
                    : ''}
                </span>
                <Button variant="secondary" onClick={() => setI((x) => x + 1)}>
                  Next
                  <ChevronRight className="size-4" />
                  <kbd className="ml-1 text-[10px] opacity-60">n</kbd>
                </Button>
              </div>
            </>
          )}
        </CardBody>
      </Card>

      {last && (
        <p className="text-center text-xs text-muted-foreground">
          {last} · {done} answered this run
        </p>
      )}
    </div>
  )
}
