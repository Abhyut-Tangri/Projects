import { useState, useEffect } from 'react'
import UploadVideo from './components/UploadVideo'
import ResultsDashboard from './components/ResultsDashboard'
import { AnalysisResult, BenchmarksResponse } from './types'

export default function App() {
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null)
  const [result, setResult] = useState<AnalysisResult | null>(null)

  useEffect(() => {
    fetch('/api/benchmarks')
      .then(r => r.json())
      .then(setBenchmarks)
      .catch(() => {/* backend offline, use static fallback in UploadVideo */})
  }, [])

  return (
    <div className="min-h-screen bg-gray-950 text-white">
      <header className="border-b border-gray-800 bg-gray-900/80 backdrop-blur sticky top-0 z-10">
        <div className="max-w-3xl mx-auto px-4 py-4 flex items-center gap-3">
          <span className="text-2xl select-none">🏀</span>
          <h1 className="text-lg font-bold tracking-tight">Basketball Shot Analyzer</h1>
          <span className="ml-auto text-xs text-gray-500">AI · Biomechanics · NBA benchmarks</span>
        </div>
      </header>

      <main className="max-w-3xl mx-auto px-4 py-10">
        {result ? (
          <ResultsDashboard result={result} onReset={() => setResult(null)} />
        ) : (
          <UploadVideo benchmarks={benchmarks} onAnalysisComplete={setResult} />
        )}
      </main>
    </div>
  )
}
