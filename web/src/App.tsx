// One job, one screen: who is speaking to the robot.
//
// The flywheel's state sits at the top, because the first question on opening
// this is "is it still working" and the second is "what is waiting for me".
// Everything else is the review surface.
import { useCallback, useEffect, useState } from 'react'
import { AudioLines, Moon, RefreshCw, Sun } from 'lucide-react'
import { api, type PipelineStatus } from '@/lib/api'
import { Button, Spinner } from '@/components/ui'
import { VoicesPane } from '@/components/VoicesPane'
import { Flywheel } from '@/components/Flywheel'

export default function App() {
  const [dark, setDark] = useState(() => localStorage.getItem('theme') !== 'light')
  const [pipeline, setPipeline] = useState<PipelineStatus | null>(null)
  const [health, setHealth] = useState<{ status: string; store: { reachable: boolean } } | null>(null)
  const reviewer = localStorage.getItem('reviewer') || 'andy'

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    localStorage.setItem('theme', dark ? 'dark' : 'light')
  }, [dark])

  const refresh = useCallback(async () => {
    try {
      const [p, h] = await Promise.all([api.pipeline(), api.health()])
      setPipeline(p)
      setHealth(h)
    } catch {
      setPipeline(null)
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  return (
    <div className="min-h-screen bg-background">
      <header className="sticky top-0 z-20 border-b border-border bg-background/85 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center gap-4 px-4 py-3 sm:px-8">
          <div className="btn-primary-gradient grid size-8 place-items-center rounded-xl">
            <AudioLines className="size-4" />
          </div>
          <div>
            <h1 className="text-sm font-semibold leading-tight">Voice Recognition</h1>
            <p className="text-[11px] leading-tight text-muted-foreground">
              {health
                ? health.store.reachable
                  ? 'store ok'
                  : 'store unreachable'
                : 'connecting…'}
            </p>
          </div>
          <div className="ml-auto flex items-center gap-2">
            <Button size="sm" variant="ghost" onClick={() => void refresh()}>
              <RefreshCw className="size-4" />
            </Button>
            <Button size="sm" variant="ghost" onClick={() => setDark((d) => !d)}>
              {dark ? <Sun className="size-4" /> : <Moon className="size-4" />}
            </Button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 p-4 sm:p-8">
        {pipeline ? <Flywheel p={pipeline} onRan={() => void refresh()} /> : <Spinner />}
        <VoicesPane reviewer={reviewer} />
      </main>
    </div>
  )
}
