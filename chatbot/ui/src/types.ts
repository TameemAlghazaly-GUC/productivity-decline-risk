export type CsvTeamEvaluationResult = {
  team_id: string
  last_record_date: string | null
  records_received: number
  actual_productivity: number | null
  baseline: number | null
  will_decline: boolean | null
  decline_probability: number | null
  focus_areas: string[]
  recommended_actions: string[]
  status: 'success' | 'error' | string
  error?: string | null
}

export type CsvBatchEvaluationResponse = {
  job_id: string
  total_rows: number
  teams_evaluated: number
  teams_failed: number
  teams: CsvTeamEvaluationResult[]
  download_url: string
}
