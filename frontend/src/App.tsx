import { useEffect, useState } from 'react'

type Health = {
  status: string
  app: string
  environment: string
  assistant_enabled: boolean
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    fetch('http://localhost:8000/api/health')
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => setError('Backend not reachable'))
  }, [])

  return (
    <main className="min-h-screen flex items-center justify-center">
      <div className="rounded-2xl bg-sidebar p-8 border border-white/10 w-96">
        <h1 className="text-2xl font-semibold text-primary">GridWise AI</h1>
        <p className="mt-1 text-sm text-ink/60">Smart Energy Intelligence Platform</p>
        <div className="mt-6 text-sm">
          {error && <span className="text-warning">{error}</span>}
          {health && (
            <span className="text-success">
              API {health.status} ({health.environment})
            </span>
          )}
          {!health && !error && <span className="text-energy">Connecting…</span>}
        </div>
      </div>
    </main>
  )
}