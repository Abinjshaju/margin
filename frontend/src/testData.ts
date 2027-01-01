import type { Citation, DocumentInfo, Job } from './types'

export const aJob = (changes: Partial<Job> = {}): Job => ({
  id: 'job-1', kind: 'import', document_id: 'doc-1', version_id: 'version-1', status: 'processing',
  phase: 'reading', done: 0, total: 0, reason: null, next_attempt_at: null,
  created_at: '2026-01-01T00:00:00Z', finished_at: null, ...changes,
})

export const aDocument = (id: string, changes: Partial<DocumentInfo> = {}): DocumentInfo => ({
  id, version_id: `${id}-version`, source_id: null, source_url: null, filename: `${id}.pdf`,
  media_type: 'application/pdf', metadata: {}, access: ['library'], status: 'ready', pages: 3, passages: 9,
  latest_job: aJob({ document_id: id, status: 'ready' }), created_at: '2026-01-01T00:00:00Z', ...changes,
})

export const aCitation = (changes: Partial<Citation> = {}): Citation => ({
  source_id: 1, document: 'handbook.pdf', document_id: 'doc-1', version_id: 'version-1', source_url: null,
  page: 2, chunk_id: 0, score: null, snippet: 'text', ...changes,
})
