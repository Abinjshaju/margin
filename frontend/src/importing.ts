import { ApiError, describeError, isTransient } from './http'
import type { Job, Problem } from './types'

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

export function checkFile(file: { name: string; size: number }): string | null {
  if (!ACCEPTED_NAME.test(file.name)) return 'Please choose a PDF, .txt or .md file.'
  if (file.size > MAX_FILE_BYTES) return 'That file is larger than the 25 MB limit.'
  return null
}

export function pollDelay(poll: number): number {
  if (poll <= STEADY_POLLS) return FIRST_DELAY_MS
  return Math.min(MAX_DELAY_MS, FIRST_DELAY_MS * (poll - STEADY_POLLS + 1))
}

export function wait(milliseconds: number, signal: AbortSignal): Promise<void> {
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
  return { ...problem, canRetry: isTransient(reason) }
}
