import { useState, useRef, useCallback } from 'react'
import { AnalysisResult, BenchmarksResponse } from '../types'

const PLAYERS = [
  { name: 'Klay Thompson',  pct: 41.4, pos: 'SG', style: 'Pure, high release, minimal leg drive' },
  { name: 'Steph Curry',    pct: 40.3, pos: 'PG', style: 'Quick release, deep range, high leg drive' },
  { name: 'Ray Allen',      pct: 40.0, pos: 'SG', style: 'Textbook form, high release, smooth rhythm' },
  { name: 'Damian Lillard', pct: 37.3, pos: 'PG', style: 'High release, quick tempo, good balance' },
  { name: 'Kawhi Leonard',  pct: 37.2, pos: 'SF', style: 'Efficient, compact form, high release' },
]

interface Props {
  benchmarks: BenchmarksResponse | null
  onAnalysisComplete: (r: AnalysisResult) => void
}

export default function UploadVideo({ onAnalysisComplete }: Props) {
  const [player, setPlayer]       = useState('Klay Thompson')
  const [file, setFile]           = useState<File | null>(null)
  const [dragging, setDragging]   = useState(false)
  const [analyzing, setAnalyzing] = useState(false)
  const [error, setError]         = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  const onDragOver  = useCallback((e: React.DragEvent) => { e.preventDefault(); setDragging(true) }, [])
  const onDragLeave = useCallback(() => setDragging(false), [])

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setDragging(false)
    const f = e.dataTransfer.files[0]
    if (f?.type.startsWith('video/')) { setFile(f); setError(null) }
    else setError('Please drop a video file (mp4, mov, avi).')
  }, [])

  const onFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0]
    if (f) { setFile(f); setError(null) }
  }

  const runDemo = async () => {
    setAnalyzing(true)
    setError(null)
    try {
      const res = await fetch(`/api/analyze/demo?player=${encodeURIComponent(player)}`, { method: 'POST' })
      if (!res.ok) { const e = await res.json(); throw new Error(e.detail || 'Demo failed') }
      onAnalysisComplete(await res.json())
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Demo failed.')
    } finally {
      setAnalyzing(false)
    }
  }

  const analyze = async () => {
    if (!file) return
    setAnalyzing(true)
    setError(null)
    const fd = new FormData()
    fd.append('video', file)
    fd.append('player', player)
    try {
      const res = await fetch('/api/analyze', { method: 'POST', body: fd })
      if (!res.ok) { const e = await res.json(); throw new Error(e.detail || 'Analysis failed') }
      onAnalysisComplete(await res.json())
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Analysis failed. Is the backend running?')
    } finally {
      setAnalyzing(false)
    }
  }

  const selectedInfo = PLAYERS.find(p => p.name === player)!

  return (
    <div className="space-y-8">
      {/* Hero */}
      <div className="text-center space-y-2">
        <h2 className="text-4xl font-black tracking-tight">Analyze Your Shot</h2>
        <p className="text-gray-400 text-lg">
          Upload a video → get an AI form grade + shooting&nbsp;% prediction
        </p>
      </div>

      {/* Player selector */}
      <section>
        <p className="text-xs font-bold text-gray-500 uppercase tracking-widest mb-3">Compare Against</p>
        <div className="grid grid-cols-5 gap-2">
          {PLAYERS.map(p => (
            <button
              key={p.name}
              onClick={() => setPlayer(p.name)}
              className={`p-3 rounded-xl border text-left transition-all ${
                player === p.name
                  ? 'border-orange-500 bg-orange-500/10'
                  : 'border-gray-700 bg-gray-900 hover:border-gray-600'
              }`}
            >
              <div className={`font-bold text-sm ${player === p.name ? 'text-orange-400' : 'text-white'}`}>
                {p.name.split(' ').pop()}
              </div>
              <div className="text-xs text-gray-500 mt-0.5">{p.pct}% 3P</div>
            </button>
          ))}
        </div>
        <div className="mt-2 px-4 py-3 bg-gray-800/60 rounded-xl text-sm">
          <span className="font-semibold text-orange-400">{selectedInfo.name}</span>
          <span className="text-gray-400 ml-2">· {selectedInfo.pos} · {selectedInfo.style}</span>
        </div>
      </section>

      {/* Drop zone */}
      <section>
        <p className="text-xs font-bold text-gray-500 uppercase tracking-widest mb-3">Upload Your Shot Video</p>
        <div
          onDragOver={onDragOver}
          onDragLeave={onDragLeave}
          onDrop={onDrop}
          onClick={() => inputRef.current?.click()}
          className={`relative border-2 border-dashed rounded-2xl p-14 text-center cursor-pointer transition-all select-none ${
            dragging      ? 'border-orange-500 bg-orange-500/5' :
            file          ? 'border-green-500 bg-green-500/5'   :
                            'border-gray-700 bg-gray-900 hover:border-gray-600'
          }`}
        >
          <input ref={inputRef} type="file" accept="video/*" className="hidden" onChange={onFileChange} />
          {file ? (
            <>
              <div className="text-5xl mb-3">✅</div>
              <div className="font-bold text-green-400 text-lg">{file.name}</div>
              <div className="text-gray-500 text-sm mt-1">
                {(file.size / 1024 / 1024).toFixed(1)}&nbsp;MB · Click to change
              </div>
            </>
          ) : (
            <>
              <div className="text-5xl mb-3">🎬</div>
              <div className="text-xl font-semibold">Drop your shot video here</div>
              <div className="text-gray-500 text-sm mt-1">or click to browse</div>
              <div className="text-gray-600 text-xs mt-3">
                MP4 · MOV · AVI · up to 200 MB · Stay fully in frame
              </div>
            </>
          )}
        </div>
      </section>

      {/* Error */}
      {error && (
        <div className="px-4 py-3 bg-red-950/60 border border-red-700 rounded-xl text-red-400 text-sm">
          ⚠️ {error}
        </div>
      )}

      {/* Actions */}
      <div className="flex flex-col gap-3">
        <button
          onClick={analyze}
          disabled={!file || analyzing}
          className={`w-full py-4 rounded-xl font-black text-lg tracking-tight transition-all ${
            !file || analyzing
              ? 'bg-gray-800 text-gray-500 cursor-not-allowed'
              : 'bg-orange-500 hover:bg-orange-400 text-white shadow-lg shadow-orange-500/20'
          }`}
        >
          {analyzing && !file ? '…' : analyzing ? (
            <span className="flex items-center justify-center gap-2">
              <svg className="animate-spin h-5 w-5" viewBox="0 0 24 24" fill="none">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"/>
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z"/>
              </svg>
              Analyzing your form…
            </span>
          ) : '🏀 Analyze My Shot'}
        </button>

        <button
          onClick={runDemo}
          disabled={analyzing}
          className="w-full py-3 rounded-xl font-semibold text-sm border border-gray-700 text-gray-400 hover:border-gray-500 hover:text-gray-200 transition-all"
        >
          {analyzing ? 'Running demo…' : '▷ Try Demo (no video needed)'}
        </button>
      </div>

      {/* Feature pills */}
      <div className="grid grid-cols-3 gap-3 text-center">
        {[
          { icon: '⚡', label: 'Fast',       desc: 'Results in ~10 s' },
          { icon: '🎯', label: 'Precise',    desc: 'AI biomechanics model' },
          { icon: '📈', label: 'Actionable', desc: 'Drills + expected % gain' },
        ].map(f => (
          <div key={f.label} className="py-4 px-3 bg-gray-900 rounded-xl border border-gray-800">
            <div className="text-2xl mb-1">{f.icon}</div>
            <div className="font-semibold text-sm">{f.label}</div>
            <div className="text-gray-500 text-xs mt-0.5">{f.desc}</div>
          </div>
        ))}
      </div>
    </div>
  )
}
