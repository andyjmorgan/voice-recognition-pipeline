// A real transport for a clip: play/pause, a seekable bar, speed and loop.
//
// Naming a voice is not the same job as answering yes/no about a wake word.
// The clips run to sixteen seconds, several people talk in them, and the part
// that decides it is often two seconds in the middle. So the reviewer needs to
// scrub, to sit on a loop while making up their mind, and to slow down a
// mumble — none of which a bare replay button can do.
import { useCallback, useEffect, useImperativeHandle, useRef, useState } from 'react'
import { Pause, Play, Repeat, RotateCcw } from 'lucide-react'
import { cn } from '@/lib/utils'

const RATES = [1, 1.5, 0.75] as const

export interface AudioHandle {
  toggle: () => void
  restart: () => void
  seekBy: (seconds: number) => void
  toggleLoop: () => void
}

function clock(t: number) {
  if (!isFinite(t)) return '0.0'
  return t.toFixed(1)
}

export function AudioPlayer({
  src,
  autoPlay,
  handle,
}: {
  src: string
  autoPlay: boolean
  handle?: React.RefObject<AudioHandle | null>
}) {
  const ref = useRef<HTMLAudioElement | null>(null)
  const [playing, setPlaying] = useState(false)
  const [at, setAt] = useState(0)
  const [dur, setDur] = useState(0)
  const [rate, setRate] = useState<number>(1)
  const [loop, setLoop] = useState(false)

  // A new clip: rewind, and start it if the reviewer has already gestured once
  // (browsers refuse audio before that).
  useEffect(() => {
    const el = ref.current
    if (!el) return
    setAt(0)
    el.playbackRate = rate
    if (autoPlay) {
      void el.play().catch(() => setPlaying(false))
    }
    // rate is applied on every load; excluding it keeps a mid-clip speed change
    // from restarting playback.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [src, autoPlay])

  useEffect(() => {
    if (ref.current) ref.current.playbackRate = rate
  }, [rate])

  useEffect(() => {
    if (ref.current) ref.current.loop = loop
  }, [loop])

  const toggle = useCallback(() => {
    const el = ref.current
    if (!el) return
    if (el.paused) void el.play().catch(() => setPlaying(false))
    else el.pause()
  }, [])

  const restart = useCallback(() => {
    const el = ref.current
    if (!el) return
    el.currentTime = 0
    void el.play().catch(() => setPlaying(false))
  }, [])

  const seekBy = useCallback((seconds: number) => {
    const el = ref.current
    if (!el) return
    el.currentTime = Math.max(0, Math.min(el.duration || 0, el.currentTime + seconds))
  }, [])

  useImperativeHandle(handle, () => ({
    toggle,
    restart,
    seekBy,
    toggleLoop: () => setLoop((l) => !l),
  }))

  const seekTo = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = ref.current
    if (!el || !el.duration) return
    const box = e.currentTarget.getBoundingClientRect()
    el.currentTime = ((e.clientX - box.left) / box.width) * el.duration
  }

  const pct = dur > 0 ? (at / dur) * 100 : 0

  return (
    <div className="space-y-2">
      <audio
        ref={ref}
        src={src}
        preload="auto"
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
        onTimeUpdate={(e) => setAt(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => setDur(e.currentTarget.duration)}
      />

      <div className="flex items-center gap-3">
        <button
          onClick={toggle}
          className={cn(
            'grid size-11 shrink-0 place-items-center rounded-full',
            'btn-primary-gradient transition-all duration-200 hover:opacity-90',
          )}
          title={playing ? 'Pause (space)' : 'Play (space)'}
        >
          {playing ? <Pause className="size-5" /> : <Play className="size-5 translate-x-px" />}
        </button>

        <div
          onClick={seekTo}
          className="group relative h-2.5 flex-1 cursor-pointer rounded-full bg-muted"
          title="Click to scrub"
        >
          <div
            className="absolute inset-y-0 left-0 rounded-full bg-accent transition-[width] duration-100"
            style={{ width: `${pct}%` }}
          />
          <div
            className="absolute top-1/2 size-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-accent opacity-0 shadow transition-opacity group-hover:opacity-100"
            style={{ left: `${pct}%` }}
          />
        </div>

        <span className="shrink-0 font-mono text-xs tabular-nums text-muted-foreground">
          {clock(at)} / {clock(dur)}s
        </span>
      </div>

      <div className="flex items-center justify-center gap-1">
        <button
          onClick={restart}
          className="flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
          title="Play from the start (r)"
        >
          <RotateCcw className="size-3.5" /> restart
        </button>
        <button
          onClick={() => setLoop((l) => !l)}
          className={cn(
            'flex items-center gap-1 rounded-lg px-2 py-1 text-xs transition-colors',
            loop ? 'bg-accent/15 text-accent' : 'text-muted-foreground hover:bg-muted',
          )}
          title="Keep repeating while you decide (l)"
        >
          <Repeat className="size-3.5" /> loop
        </button>
        <button
          onClick={() => setRate((r) => RATES[(RATES.indexOf(r as never) + 1) % RATES.length])}
          className={cn(
            'rounded-lg px-2 py-1 font-mono text-xs transition-colors',
            rate === 1 ? 'text-muted-foreground hover:bg-muted' : 'bg-accent/15 text-accent',
          )}
          title="Playback speed"
        >
          {rate}×
        </button>
        <span className="ml-1 text-[11px] text-muted-foreground opacity-70">
          ← → scrub 2s
        </span>
      </div>
    </div>
  )
}
