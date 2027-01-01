export type LibraryInfo = { id: string; name: string; can_write: boolean; access: string[] }

export type Job = {
  id: string
  kind: string
  document_id: string | null
  version_id: string | null
  status: 'queued' | 'processing' | 'ready' | 'failed'
  phase: string | null
  done: number
  total: number
  reason: { code: string; message: string } | null
  next_attempt_at: string | null
  created_at: string
  finished_at: string | null
}

export type DocumentInfo = {
  id: string
  version_id: string
  source_id: string | null
  source_url: string | null
  filename: string
  media_type: string
  metadata: Record<string, string>
  /** The reader's own access groups that open this document. */
  access: string[]
  status: 'importing' | 'ready' | 'failed'
  pages: number | null
  passages: number
  latest_job: Job
  created_at: string
}

export type Citation = {
  source_id: number
  document: string
  page: number
  chunk_id: number
  score: number | null
  snippet: string
  document_id: string | null
  version_id: string
  source_url: string | null
}

/** The file shown in the preview. Without a version, the current one. */
export type OpenedDocument = { id: string; filename: string; versionId: string | null }

export type DocumentPage = { items: DocumentInfo[]; next_cursor: string | null }

/** What Margin says about an answer. Parts arrive before and after the text. */
export type AnswerStatus = {
  reranked: boolean | null
  keyword_only: boolean
  cached: 'exact' | 'similar' | null
  answered: boolean
  invalid_citations: number[]
  grounded: boolean | null
}

/** An error as shown to the reader. */
export type Problem = { message: string; requestId: string | null }

export type Message = {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations: Citation[]
  /** On a question: which documents were searched. */
  searched?: string
  streaming?: boolean
  status?: Partial<AnswerStatus>
  problem?: Problem
}
