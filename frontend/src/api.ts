import { ApiError, apiFetch } from './http'
import type { AnswerStatus, Citation, DocumentInfo, DocumentPage, Job, LibraryInfo } from './types'

const DEFAULT_PASSAGES = 8

export async function checkKey(key: string): Promise<void> {
  await apiFetch(key, '/v1/documents?limit=1')
}

export async function getLibrary(key: string, signal?: AbortSignal): Promise<LibraryInfo> {
  const response = await apiFetch(key, '/v1/library', { signal })
  return (await response.json()) as LibraryInfo
}

type ListOptions = { limit: number; status?: DocumentInfo['status']; cursor?: string }

/** One page of documents, newest first. */
export async function listDocuments(
  key: string,
  { limit, status, cursor }: ListOptions,
  signal?: AbortSignal,
): Promise<DocumentPage> {
  const query = new URLSearchParams({ limit: String(limit) })
  if (status) query.set('status', status)
  if (cursor) query.set('cursor', cursor)
  const response = await apiFetch(key, `/v1/documents?${query}`, { signal })
  return (await response.json()) as DocumentPage
}

export async function deleteDocument(key: string, documentId: string, signal?: AbortSignal): Promise<void> {
  await apiFetch(key, `/v1/documents/${encodeURIComponent(documentId)}`, { method: 'DELETE', signal })
}

export async function uploadDocument(
  key: string,
  file: File,
  idempotencyKey: string,
  signal?: AbortSignal,
): Promise<{ document: DocumentInfo; job: Job }> {
  const form = new FormData()
  form.append('file', file)
  const response = await apiFetch(key, '/v1/documents', {
    method: 'POST',
    headers: { 'Idempotency-Key': idempotencyKey },
    body: form,
    signal,
  })
  return (await response.json()) as { document: DocumentInfo; job: Job }
}

export async function getDocument(key: string, documentId: string, signal?: AbortSignal): Promise<DocumentInfo> {
  const response = await apiFetch(key, `/v1/documents/${encodeURIComponent(documentId)}`, { signal })
  return (await response.json()) as DocumentInfo
}

export async function fetchOriginal(
  key: string,
  documentId: string,
  versionId: string | null,
  signal?: AbortSignal,
): Promise<Blob> {
  const query = versionId ? `?version_id=${encodeURIComponent(versionId)}` : ''
  const response = await apiFetch(key, `/v1/documents/${encodeURIComponent(documentId)}/file${query}`, { signal })
  return response.blob()
}

type StreamCallbacks = {
  onCitations: (citations: Citation[]) => void
  onDelta: (text: string) => void
  onStatus: (status: Partial<AnswerStatus>) => void
}

type StreamError = { code?: string; message?: string; request_id?: string }

/** Asks about the given documents, or about the whole library without any. */
export async function streamAnswer(
  key: string,
  question: string,
  documentIds: string[],
  callbacks: StreamCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  const response = await apiFetch(key, '/v1/answers', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    // The API refuses an empty list, so that a lost filter can't widen a search.
    body: JSON.stringify({
      question,
      ...(documentIds.length > 0 && { document_ids: documentIds }),
      limit: DEFAULT_PASSAGES,
      stream: true,
    }),
    signal,
  })
  if (!response.body) throw new Error('This browser does not support streaming responses.')

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let completed = false
  const parseEvent = (raw: string) => {
    let event = 'message'
    const data: string[] = []
    for (const line of raw.split(/\r?\n/)) {
      if (line.startsWith('event:')) event = line.slice(6).trim()
      if (line.startsWith('data:')) data.push(line.slice(5).trimStart())
    }
    if (!data.length) return
    const payload: unknown = JSON.parse(data.join('\n'))
    if (event === 'retrieval' || event === 'done') callbacks.onStatus(payload as Partial<AnswerStatus>)
    if (event === 'citations') callbacks.onCitations(payload as Citation[])
    if (event === 'delta') callbacks.onDelta((payload as { text?: string }).text ?? '')
    if (event === 'error') {
      const { code, message, request_id: requestId } = payload as StreamError
      // The response itself was a 200; the failure happened while answering.
      throw new ApiError(message ?? 'The answer could not be generated.', response.status, code, requestId)
    }
    if (event === 'done') completed = true
  }

  while (true) {
    const { done, value } = await reader.read()
    buffer += decoder.decode(value, { stream: !done })
    const events = buffer.split(/\r?\n\r?\n/)
    buffer = events.pop() ?? ''
    events.filter(Boolean).forEach(parseEvent)
    if (done) break
  }
  if (buffer.trim()) parseEvent(buffer)
  if (!completed) throw new Error('The answer stream ended unexpectedly before completing.')
}
