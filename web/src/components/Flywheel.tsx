// Is the loop turning? A question that should have an answer on the screen.
//
// This service's predecessor depended on somebody remembering to ask for new
// material, and nobody did — 32 recordings sat unprocessed for three days while
// the app reported itself healthy. Health checks that only describe the process
// are how that hides, so this panel shows what has actually come in and when.
import { useState } from 'react'
import { AlertTriangle, CheckCircle2, Download, KeyRound, RefreshCw } from 'lucide-react'
import { api, getApiKey, setApiKey, type PipelineStatus } from '@/lib/api'
import { cn } from '@/lib/utils'
import { Badge, Button, Card } from '@/components/ui'

function ago(iso: string | null | undefined) {
  if (!iso) return 'never'
  const mins = (Date.now() - new Date(iso).getTime()) / 60000
  if (mins < 1) return 'just now'
  if (mins < 60) return `${Math.round(mins)} min ago`
  const hrs = mins / 60
  if (hrs < 48) return `${Math.round(hrs)} h ago`
  return `${Math.round(hrs / 24)} days ago`
}

export function Flywheel({ p, onRan }: { p: PipelineStatus; onRan?: () => void }) {
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<string | null>(null)
  const [key, setKey] = useState(getApiKey())
  const [editingKey, setEditingKey] = useState(!getApiKey())

  // A day-old newest conversation means the importer has stopped: a household
  // talks to the robot more often than that.
  const stale = (p.hours_since_newest ?? 0) > 24
  const stalled = !p.auto.running || !!p.auto.last_error || stale

  const run = async (what: 'pull' | 'import') => {
    setBusy(true)
    setNote(what === 'pull' ? 'pulling…' : 'importing…')
    try {
      if (what === 'pull') await api.pipelineRun()
      else await api.voices.importLogs()
      setNote('started')
      setTimeout(() => onRan?.(), 3000)
    } catch (e) {
      setNote(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Card className="p-4">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div className="flex items-center gap-2">
          {stalled ? (
            <AlertTriangle className="size-4 text-warning" />
          ) : (
            <CheckCircle2 className="size-4 text-success" />
          )}
          <span className="text-sm font-medium">
            {p.auto.running ? 'Taking in new audio automatically' : 'Automatic intake is off'}
          </span>
          <Badge tone="muted">every {p.interval_min} min</Badge>
        </div>

        <div className="ml-auto flex items-center gap-2">
          <Button size="sm" variant="secondary" onClick={() => void run('pull')} disabled={busy}>
            <RefreshCw className={cn('size-3.5', busy && 'animate-spin')} />
            Pull now
          </Button>
          <Button
            size="sm"
            variant="ghost"
            onClick={() => void run('import')}
            disabled={busy}
            title="Rebuild utterances from the gateway's session logs. Runs where those logs are mounted."
          >
            <Download className="size-3.5" />
            Import logs
          </Button>
          <Button size="sm" variant="ghost" onClick={() => setEditingKey((v) => !v)} title="API key">
            <KeyRound className={cn('size-3.5', !key && 'text-warning')} />
          </Button>
        </div>
      </div>

      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span>
          <RefreshCw className="mr-1 inline size-3" />
          {ago(p.auto.last_tick_at)}
        </span>
        <span>
          {p.utterances} clips from {p.sessions} conversations
        </span>
        <span className={cn(stale && 'text-warning')}>
          newest {p.hours_since_newest === null ? 'unknown' : `${p.hours_since_newest} h old`}
        </span>
        {p.to_review > 0 && <span>{p.to_review} waiting for you</span>}
      </div>

      {p.auto.ticks > 0 && (
        <p className="mt-2 text-xs text-muted-foreground">
          last pass took in {p.auto.added} clip{p.auto.added === 1 ? '' : 's'}, named{' '}
          {p.auto.assigned} and binned {p.auto.binned} without you
        </p>
      )}

      {editingKey && (
        <div className="mt-3 flex items-center gap-2">
          <input
            type="password"
            value={key}
            onChange={(e) => setKey(e.target.value)}
            placeholder="API key — needed to change anything"
            className={cn(
              'h-9 flex-1 rounded-xl border border-border bg-background px-3 text-xs',
              'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
            )}
          />
          <Button
            size="sm"
            variant="primary"
            onClick={() => {
              setApiKey(key)
              setEditingKey(false)
              setNote('key saved')
            }}
          >
            Save
          </Button>
        </div>
      )}

      {note && <p className="mt-2 text-xs text-accent">{note}</p>}
      {p.auto.last_error && <p className="mt-2 text-xs text-destructive">{p.auto.last_error}</p>}
    </Card>
  )
}
