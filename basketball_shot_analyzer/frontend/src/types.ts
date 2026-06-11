export interface ImprovementArea {
  metric: string
  current_value: string
  optimal_value: string
  deviation: string
  score: number
  priority: number
  problem: string
  technique: string
  drill: string
  cue: string
  expected_shooting_increase_percent: number
  explanation: string
}

export interface PlayerInfo {
  name: string
  position: string
  height_cm: number
  shooting_style: string
}

export type FormGrade = 'A' | 'B' | 'C' | 'D' | 'F'

export interface AnalysisResult {
  form_grade: FormGrade
  form_score: number
  predicted_3p_percentage: number
  predicted_with_improvements: number
  nba_player_compared: string
  nba_career_percentage: number
  improvement_areas: ImprovementArea[]
  overall_feedback: string
  summary: string
  confidence: number
  player_info: PlayerInfo
  metric_scores: Record<string, number>
  video_confidence: number
  extracted_metrics: Record<string, number>
  is_demo?: boolean
}

export interface BenchmarkProfile {
  position: string
  height_cm: number
  career_3p_percentage: number
  shooting_style: string
}

export interface BenchmarksResponse {
  players: string[]
  profiles: Record<string, BenchmarkProfile>
}
