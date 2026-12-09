import { useState } from 'react'
import { AnalysisResult, FormGrade, ImprovementArea } from '../types'

// ── Colour system ──────────────────────────────────────────────────────────
const GRADE_STYLE: Record<FormGrade, { text: string; bg: string; border: string; bar: string }> = {
  A: { text: 'text-green-400',  bg: 'bg-green-400/10',  border: 'border-green-500',  bar: 'bg-green-500'  },
  B: { text: 'text-blue-400',   bg: 'bg-blue-400/10',   border: 'border-blue-500',   bar: 'bg-blue-500'   },
  C: { text: 'text-yellow-400', bg: 'bg-yellow-400/10', border: 'border-yellow-500', bar: 'bg-yellow-500' },
  D: { text: 'text-orange-400', bg: 'bg-orange-400/10', border: 'border-orange-500', bar: 'bg-orange-500' },
  F: { text: 'text-red-400',    bg: 'bg-red-400/10',    border: 'border-red-500',    bar: 'bg-red-500'    },
}

const GRADE_LABEL: Record<FormGrade, string> = {
  A: 'Excellent Form',
  B: 'Good Form',
  C: 'Decent Form',
  D: 'Needs Work',
  F: 'Major Corrections Needed',
}

const PRIORITY_BADGE: Record<number, string> = {
  1: 'bg-red-900/60 text-red-400',
  2: 'bg-orange-900/60 text-orange-400',
  3: 'bg-yellow-900/60 text-yellow-400',
}

// ── Tiny labelled section ──────────────────────────────────────────────────
function DetailRow({ label, labelCls, body }: { label: string; labelCls: string; body: string }) {
  return (
    <div>
      <p className={`text-xs font-bold uppercase tracking-wide mb-1 ${labelCls}`}>{label}</p>
      <p className="text-sm text-gray-300">{body}</p>
    </div>
  )
}

// ── Improvement Card ───────────────────────────────────────────────────────
type PracticeStatus = 'none' | 'started' | 'completed'

function ImprovementCard({
  area,
  isDragging,
  onDragStart,
  onDragOver,
  onDragEnd,
}: {
  area: ImprovementArea
  isDragging: boolean
  onDragStart: () => void
  onDragOver: (e: React.DragEvent) => void
  onDragEnd: () => void
}) {
  const [open, setOpen]     = useState(false)
  const [status, setStatus] = useState<PracticeStatus>('none')

  const badgeCls = PRIORITY_BADGE[area.priority] ?? 'bg-gray-700 text-gray-400'

  return (
    <div
      draggable
      onDragStart={onDragStart}
      onDragOver={e => { e.preventDefault(); onDragOver(e) }}
      onDragEnd={onDragEnd}
      className={`rounded-xl border transition-all cursor-grab active:cursor-grabbing ${
        isDragging             ? 'opacity-50 scale-[0.98]'         :
        status === 'completed' ? 'border-green-700/50 opacity-60'  :
                                 'border-gray-700 hover:border-gray-600'
      }`}
    >
      {/* Header row */}
      <div
        className="px-4 py-4 flex items-center gap-3 cursor-pointer select-none"
        onClick={() => setOpen(o => !o)}
      >
        <span className="text-gray-600 text-xs leading-none">⠿</span>

        <span className={`text-xs font-bold px-2 py-0.5 rounded-full shrink-0 ${badgeCls}`}>
          #{area.priority}
        </span>

        <div className="flex-1 min-w-0">
          <div className="font-semibold text-sm">{area.metric}</div>
          <div className="text-xs text-gray-500 mt-0.5 truncate">
            Now&nbsp;
            <span className="text-white">{area.current_value}</span>
            &nbsp;→ ideal&nbsp;
            <span className="text-green-400">{area.optimal_value}</span>
            &nbsp;
            <span className="text-red-400">({area.deviation})</span>
          </div>
        </div>

        <div className="text-right shrink-0">
          <div className="text-green-400 font-bold text-sm">+{area.expected_shooting_increase_percent}%</div>
          <div className="text-gray-600 text-xs">shooting gain</div>
        </div>

        <span className="text-gray-600 text-xs ml-1">{open ? '▲' : '▼'}</span>
      </div>

      {/* Expanded body */}
      {open && (
        <div className="px-4 pb-4 border-t border-gray-700/50 pt-4 space-y-3">
          <DetailRow label="Problem"   labelCls="text-red-400"    body={area.problem}   />
          <DetailRow label="Technique" labelCls="text-blue-400"   body={area.technique} />

          <div className="bg-gray-900 rounded-lg p-3">
            <p className="text-xs font-bold text-orange-400 uppercase tracking-wide mb-1">Drill</p>
            <p className="text-sm text-gray-300">{area.drill}</p>
          </div>

          {area.cue && (
            <div className="border-l-2 border-orange-500 pl-3">
              <p className="text-sm text-orange-300 italic">{area.cue}</p>
            </div>
          )}

          <div className="flex gap-2 pt-1">
            <button
              onClick={e => { e.stopPropagation(); setStatus('started') }}
              className={`flex-1 py-2 rounded-lg text-sm font-semibold transition-all ${
                status === 'started'
                  ? 'bg-blue-600 text-white'
                  : 'bg-gray-800 text-gray-400 hover:bg-gray-700'
              }`}
            >
              {status === 'started' ? '✓ In Progress' : '▷ Start Practising'}
            </button>
            <button
              onClick={e => { e.stopPropagation(); setStatus('completed') }}
              className={`flex-1 py-2 rounded-lg text-sm font-semibold transition-all ${
                status === 'completed'
                  ? 'bg-green-600 text-white'
                  : 'bg-gray-800 text-gray-400 hover:bg-gray-700'
              }`}
            >
              {status === 'completed' ? '✓ Completed' : '✓ Mark Complete'}
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

// ── Main Dashboard ─────────────────────────────────────────────────────────
interface Props {
  result: AnalysisResult
  onReset: () => void
}

export default function ResultsDashboard({ result, onReset }: Props) {
  const grade = result.form_grade
  const c = GRADE_STYLE[grade]

  const [areas, setAreas]     = useState<ImprovementArea[]>(result.improvement_areas)
  const [dragIdx, setDragIdx] = useState<number | null>(null)

  const handleDragOver = (targetIdx: number) => {
    if (dragIdx === null || dragIdx === targetIdx) return
    setAreas(prev => {
      const next = [...prev]
      const [item] = next.splice(dragIdx, 1)
      next.splice(targetIdx, 0, item)
      return next.map((a, i) => ({ ...a, priority: i + 1 }))
    })
    setDragIdx(targetIdx)
  }

  const currentPct   = (result.predicted_3p_percentage * 100).toFixed(1)
  const potentialPct = (result.predicted_with_improvements * 100).toFixed(1)
  const playerPct    = (result.nba_career_percentage * 100).toFixed(1)

  const scoreColor = (s: number) =>
    s >= 90 ? 'text-green-400' : s >= 80 ? 'text-blue-400' : s >= 70 ? 'text-yellow-400' : 'text-red-400'
  const scoreBar = (s: number) =>
    s >= 90 ? 'bg-green-500' : s >= 80 ? 'bg-blue-500' : s >= 70 ? 'bg-yellow-500' : 'bg-red-500'

  return (
    <div className="space-y-6">
      {/* Back link */}
      <button
        onClick={onReset}
        className="text-gray-500 hover:text-white text-sm transition-colors flex items-center gap-1"
      >
        ← Analyse another shot
      </button>

      {result.is_demo && (
        <div className="px-4 py-2 bg-yellow-900/30 border border-yellow-700 rounded-xl text-yellow-400 text-xs text-center">
          Demo mode — synthetic metrics, not a real video
        </div>
      )}

      {/* ── Grade hero ── */}
      <div className={`rounded-2xl border ${c.border} ${c.bg} p-8`}>
        <div className="flex flex-col sm:flex-row items-center gap-8">
          <div className="text-center shrink-0">
            <div className={`text-[7rem] font-black leading-none ${c.text}`}>{grade}</div>
            <div className={`font-semibold mt-1 ${c.text}`}>{GRADE_LABEL[grade]}</div>
          </div>

          <div className="flex-1 w-full space-y-5">
            {/* Score bar */}
            <div>
              <div className="flex justify-between text-sm mb-2">
                <span className="text-gray-400">Form Score</span>
                <span className={`font-bold ${c.text}`}>{result.form_score}/100</span>
              </div>
              <div className="w-full bg-gray-800 rounded-full h-3">
                <div
                  className={`h-3 rounded-full ${c.bar} transition-all duration-700`}
                  style={{ width: `${result.form_score}%` }}
                />
              </div>
            </div>

            {/* Shooting % prediction */}
            <div>
              <div className="text-gray-400 text-sm mb-2">Shooting % Prediction</div>
              <div className="flex items-center gap-4">
                <div className="text-center">
                  <div className="text-3xl font-black text-white">{currentPct}%</div>
                  <div className="text-xs text-gray-500 mt-0.5">Current</div>
                </div>
                <div className="text-green-400 text-2xl font-bold">→</div>
                <div className="text-center">
                  <div className="text-3xl font-black text-green-400">{potentialPct}%</div>
                  <div className="text-xs text-gray-500 mt-0.5">With fixes</div>
                </div>
              </div>
            </div>
          </div>
        </div>

        {areas.length > 0 && (
          <div className="mt-6 text-center text-base font-semibold text-white">
            With {areas.length} adjustment{areas.length > 1 ? 's' : ''}, you could be shooting{' '}
            <span className="text-green-400">{potentialPct}%</span>!
          </div>
        )}
      </div>

      {/* ── NBA comparison ── */}
      <div className="flex items-center gap-4 bg-gray-800/60 rounded-xl p-5 border border-gray-700">
        <div className="text-4xl select-none">🏆</div>
        <div className="flex-1">
          <div className="font-bold">{result.nba_player_compared}</div>
          <div className="text-sm text-gray-400 mt-0.5">{result.player_info.shooting_style}</div>
        </div>
        <div className="text-right">
          <div className="text-orange-400 font-black text-xl">{playerPct}%</div>
          <div className="text-xs text-gray-500">career 3P%</div>
        </div>
      </div>

      {/* ── Analysis text ── */}
      <div className="bg-gray-800/60 rounded-xl p-5 border border-gray-700 space-y-2">
        <p className="text-xs font-bold text-gray-500 uppercase tracking-widest">Analysis</p>
        <p className="text-gray-200 text-sm leading-relaxed">{result.overall_feedback}</p>
        <p className="text-gray-500 text-xs">{result.summary}</p>
      </div>

      {/* ── Metric score grid ── */}
      {Object.keys(result.metric_scores).length > 0 && (
        <div>
          <p className="text-xs font-bold text-gray-500 uppercase tracking-widest mb-3">Metric Breakdown</p>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
            {Object.entries(result.metric_scores).map(([key, val]) => {
              const s = val as number
              const label = key
                .replace(/_/g, ' ')
                .replace(/\b(degrees|percent|duration|inches)\b/g, '')
                .trim()
              return (
                <div key={key} className="bg-gray-900 rounded-lg p-3 border border-gray-800">
                  <div className="text-xs text-gray-500 capitalize mb-1">{label}</div>
                  <div className={`text-lg font-black ${scoreColor(s)}`}>{s}</div>
                  <div className="w-full bg-gray-800 rounded-full h-1 mt-1.5">
                    <div className={`h-1 rounded-full ${scoreBar(s)}`} style={{ width: `${s}%` }} />
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* ── Improvement techniques ── */}
      {areas.length > 0 && (
        <div>
          <div className="flex items-center justify-between mb-3">
            <p className="text-xs font-bold text-gray-500 uppercase tracking-widest">
              Improvement Techniques ({areas.length})
            </p>
            <p className="text-xs text-gray-600">Drag to reorder</p>
          </div>
          <div className="space-y-3">
            {areas.map((area, i) => (
              <ImprovementCard
                key={`${area.metric}-${i}`}
                area={area}
                isDragging={dragIdx === i}
                onDragStart={() => setDragIdx(i)}
                onDragOver={() => handleDragOver(i)}
                onDragEnd={() => setDragIdx(null)}
              />
            ))}
          </div>
        </div>
      )}

      {/* Low confidence warning */}
      {result.confidence < 0.7 && (
        <div className="px-4 py-3 bg-yellow-950/60 border border-yellow-700 rounded-xl text-yellow-400 text-sm">
          ⚠️ Low confidence ({Math.round(result.confidence * 100)}%) — make sure you're fully in frame for more accurate analysis.
        </div>
      )}

      <button
        onClick={onReset}
        className="w-full py-3 rounded-xl border border-gray-700 text-gray-400 hover:border-orange-500 hover:text-orange-400 font-semibold text-sm transition-all"
      >
        🏀 Analyse Another Shot
      </button>
    </div>
  )
}
