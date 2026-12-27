export type UploadResult = {
  document_id: string
  filename: string
  chunks: number
  pages_processed: number
  status: string
}

export type Citation = {
  source_id: number
  document: string
  page: number
  chunk_id: number
  score: number | null
  snippet: string
  document_id: string | null
}

export type RetrievalStatus = {
  reranked: boolean | null
}

export type Message = {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations: Citation[]
  streaming?: boolean
}
