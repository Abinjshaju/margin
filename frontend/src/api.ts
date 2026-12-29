import type { Citation, RetrievalStatus, UploadResult } from './types'

const API_BASE = import.meta.env.VITE_API_URL ?? '/api'
const DEFAULT_PASSAGES = 8

async function errorMessage(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: string }
    return body.detail ?? `Request failed (${response.status})`
  } catch {
    return `Request failed (${response.status})`
  }
}

export async function uploadDocument(file: File): Promise<UploadResult> {
  const form = new FormData()
  form.append('file', file)
  const response = await fetch(`${API_BASE}/documents`, { method: 'POST', body: form })
  if (!response.ok) throw new Error(await errorMessage(response))
  return response.json() as Promise<UploadResult>
}

type StreamCallbacks = {
  onCitations: (citations: Citation[]) => void
  onDelta: (text: string) => void
}

export async function streamAnswer(question: string, documentId: string, callbacks: StreamCallbacks, signal?: AbortSignal) {
  const response = await fetch(`${API_BASE}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, document_id: documentId, k: DEFAULT_PASSAGES }),
    signal,
  })
  if (!response.ok) throw new Error(await errorMessage(response))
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
    const payload = JSON.parse(data.join('\n')) as
      | Citation[]
      | RetrievalStatus
      | { text?: string; detail?: string }
    if (event === 'citations') callbacks.onCitations(payload as Citation[])
    if (event === 'delta') callbacks.onDelta((payload as { text?: string }).text ?? '')
    if (event === 'error') {
      throw new Error((payload as { detail?: string }).detail ?? 'The answer could not be generated.')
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
