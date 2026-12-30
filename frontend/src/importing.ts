import { getDocument, getJob, uploadDocument } from './api'
import { ApiError, describeError, isTransient } from './http'
import type { DocumentInfo, Job, Problem } from './types'

const MAX_FILE_BYTES = 25 * 1024 * 1024
const ACCEPTED_NAME = /\.(pdf|txt|md)$/i
const FIRST_DELAY_MS = 1000
const MAX_DELAY_MS = 5000
const STEADY_POLLS = 10
const PHASES: Record<string, string> = {
  reading: 'Reading the file',
  embedding: 'Understanding the text',
  indexing: 'Adding it to search',
}

export class ImportFailed extends Error {}

export function checkFile(file: { name: string; size: number }): string | null {
  if (!ACCEPTED_NAME.test(file.name)) return 'Please choose a PDF, .txt or .md file.'
  if (file.size > MAX_FILE_BYTES) return 'That file is larger than the 25 MB limit.'
  return null
}

export function pollDelay(poll: number): number {
  if (poll <= STEADY_POLLS) return FIRST_DELAY_MS
  return Math.min(MAX_DELAY_MS, FIRST_DELAY_MS * (poll - STEADY_POLLS + 1))
}

function wait(milliseconds: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted()
    const onAbort = () => {
      clearTimeout(timer)
      reject(signal.reason)
    }
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolve()
    }, milliseconds)
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

/** Reads until the value is final, waiting between reads. Passing failures are retried, not reported. */
async function poll<T>(read: () => Promise<T>, isFinal: (value: T) => boolean, signal: AbortSignal): Promise<T> {
  for (let attempt = 1; ; attempt += 1) {
    if (attempt > 1) await wait(pollDelay(attempt), signal)
    try {
      const value = await read()
      signal.throwIfAborted()
      if (isFinal(value)) return value
    } catch (reason) {
      if (signal.aborted || !isTransient(reason)) throw reason
    }
  }
}

const isFinished = (job: Job) => job.status === 'ready' || job.status === 'failed'

type ImportRequest = {
  key: string
  file: File
  idempotencyKey: string
  signal: AbortSignal
  onJob: (job: Job) => void
}

/** Uploads a file and waits until its document can be asked about. */
export async function importDocument({ key, file, idempotencyKey, signal, onJob }: ImportRequest): Promise<DocumentInfo> {
  const { document, job } = await uploadDocument(key, file, idempotencyKey, signal)
  if (document.status === 'ready') return document
  onJob(job)
  const readJob = async () => {
    const latest = await getJob(key, job.id, signal)
    onJob(latest)
    return latest
  }
  let finished = job
  if (!isFinished(job)) {
    // The upload has just answered with the job, so the first read of it waits.
    await wait(pollDelay(1), signal)
    finished = await poll(readJob, isFinished, signal)
  }
  if (finished.status === 'failed') {
    throw new ImportFailed(finished.reason?.message ?? 'The document could not be imported.')
  }
  return poll(() => getDocument(key, document.id, signal), () => true, signal)
}

export function describeJob(job: Job): string {
  if (job.next_attempt_at && job.reason) return `${job.reason.message} Margin will try again.`
  if (job.status === 'queued') return 'Waiting to start…'
  const phase = PHASES[job.phase ?? ''] ?? 'Importing'
  return job.total > 0 ? `${phase}: ${job.done} of ${job.total}` : `${phase}…`
}

export type UploadProblem = Problem & { canRetry: boolean }

export function uploadProblem(reason: unknown): UploadProblem {
  const problem = describeError(reason, 'The document could not be uploaded.')
  if (reason instanceof ApiError && reason.status === 403) {
    return { ...problem, message: 'This key can only read, so it cannot upload documents.', canRetry: false }
  }
  // Retrying a failed import with the same key would return the same failed job.
  return { ...problem, canRetry: !(reason instanceof ImportFailed) && isTransient(reason) }
}
