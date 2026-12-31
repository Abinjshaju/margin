import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiError } from './http'
import { checkFile, describeJob, importDocument, ImportFailed, uploadProblem } from './importing'
import type { DocumentInfo, Job } from './types'

const job = (changes: Partial<Job> = {}): Job => ({
  id: 'job-1', kind: 'import', document_id: 'doc-1', version_id: 'version-1', status: 'processing',
  phase: 'reading', done: 0, total: 0, reason: null, next_attempt_at: null,
  created_at: '2026-01-01T00:00:00Z', finished_at: null, ...changes,
})

const documentInfo = (status: DocumentInfo['status']): DocumentInfo => ({
  id: 'doc-1', version_id: 'version-1', source_id: null, source_url: null, filename: 'notes.txt',
  media_type: 'text/plain', metadata: {}, status, pages: 1, passages: 2, latest_job: job(),
  created_at: '2026-01-01T00:00:00Z',
})

/** A server whose job answers follow `jobAnswers`; the last one repeats. */
function fakeServer(
  jobAnswers: Array<() => Response>,
  uploaded: DocumentInfo['status'] = 'importing',
  documentAnswers: Array<() => Response> = [() => Response.json(documentInfo('ready'))],
) {
  const polls: number[] = []
  const reads: number[] = []
  const fetch = vi.fn(async (url: string, init: RequestInit) => {
    if (init.method === 'POST') return Response.json({ document: documentInfo(uploaded), job: job() }, { status: 202 })
    if (url.includes('/v1/jobs/')) {
      polls.push(Date.now())
      return jobAnswers[Math.min(polls.length, jobAnswers.length) - 1]()
    }
    reads.push(Date.now())
    return documentAnswers[Math.min(reads.length, documentAnswers.length) - 1]()
  })
  vi.stubGlobal('fetch', fetch)
  return { polls, reads, fetch }
}

const answer = (changes: Partial<Job>) => () => Response.json(job(changes))

function start(signal = new AbortController().signal) {
  const onJob = vi.fn()
  const result = importDocument({
    key: 'k', file: new File(['text'], 'notes.txt'), idempotencyKey: 'upload-1', signal, onJob,
  })
  const outcome = result.then((value) => ({ value }), (reason: unknown) => ({ reason }))
  return { outcome, onJob }
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.setSystemTime(0)
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('importDocument', () => {
  it('polls every second ten times, then slows to five seconds, until ready', async () => {
    const running = answer({})
    const { polls } = fakeServer([...Array<() => Response>(15).fill(running), answer({ status: 'ready' })])
    const { outcome } = start()

    await vi.advanceTimersByTimeAsync(60_000)

    const gaps = polls.map((time, index) => time - (polls[index - 1] ?? 0))
    expect(gaps).toEqual([...Array<number>(10).fill(1000), 2000, 3000, 4000, 5000, 5000, 5000])
    expect(await outcome).toEqual({ value: documentInfo('ready') })
  })

  it('reads the document as soon as the job is ready', async () => {
    const { reads } = fakeServer([answer({ status: 'ready' })])
    const { outcome } = start()

    await vi.advanceTimersByTimeAsync(1000)

    expect(reads).toEqual([1000])
    expect(vi.getTimerCount()).toBe(0)
    expect(await outcome).toEqual({ value: documentInfo('ready') })
  })

  it('waits between two reads of the document when the first one fails', async () => {
    const { reads } = fakeServer([answer({ status: 'ready' })], 'importing', [
      () => new Response('', { status: 503 }),
      () => Response.json(documentInfo('ready')),
    ])
    const { outcome } = start()

    await vi.advanceTimersByTimeAsync(10_000)

    expect(reads).toEqual([1000, 2000])
    expect(await outcome).toEqual({ value: documentInfo('ready') })
  })

  it('goes straight in when the document is ready already', async () => {
    const { fetch } = fakeServer([answer({})], 'ready')
    const { outcome } = start()

    expect(await outcome).toEqual({ value: documentInfo('ready') })
    expect(fetch).toHaveBeenCalledOnce()
  })

  it('stops on a failed job and gives its reason', async () => {
    const { polls } = fakeServer([answer({ status: 'failed', reason: { code: 'no_text', message: 'No text found.' } })])
    const { outcome } = start()

    await vi.advanceTimersByTimeAsync(30_000)

    expect(await outcome).toEqual({ reason: new ImportFailed('No text found.') })
    expect(polls).toHaveLength(1)
  })

  it('keeps polling through a network failure, a 5xx and a rate limit', async () => {
    const { polls } = fakeServer([
      () => { throw new TypeError('offline') },
      () => new Response('', { status: 503 }),
      () => new Response('', { status: 429 }),
      answer({ status: 'ready' }),
    ])
    const { outcome } = start()

    await vi.advanceTimersByTimeAsync(10_000)

    expect(await outcome).toEqual({ value: documentInfo('ready') })
    expect(polls).toHaveLength(4)
  })

  it('stops polling on a 401', async () => {
    const { polls } = fakeServer([() => new Response('', { status: 401 })])
    const { outcome } = start()

    await vi.advanceTimersByTimeAsync(10_000)

    expect(await outcome).toMatchObject({ reason: { status: 401 } })
    expect(polls).toHaveLength(1)
  })

  it('stops polling when the screen is left', async () => {
    const { polls } = fakeServer([answer({})])
    const controller = new AbortController()
    const { outcome } = start(controller.signal)

    await vi.advanceTimersByTimeAsync(2500)
    controller.abort()
    await vi.advanceTimersByTimeAsync(10_000)

    expect(await outcome).toHaveProperty('reason')
    expect(polls).toHaveLength(2)
  })

  it('reports each job answer', async () => {
    fakeServer([answer({ done: 3, total: 9 }), answer({ status: 'ready' })])
    const { outcome, onJob } = start()

    await vi.advanceTimersByTimeAsync(10_000)
    await outcome

    expect(onJob.mock.calls.map(([seen]) => (seen as Job).done)).toEqual([0, 3, 0])
  })
})

describe('import texts', () => {
  it('says why a waiting import waits and that it will try again', () => {
    const waiting = job({
      status: 'queued', next_attempt_at: '2026-01-01T00:01:00Z',
      reason: { code: 'model_unavailable', message: 'The model is unavailable.' },
    })

    expect(describeJob(waiting)).toBe('The model is unavailable. Margin will try again.')
  })

  it('shows the phase, with counts only when there is a total', () => {
    expect(describeJob(job({ phase: 'embedding', done: 32, total: 96 }))).toBe('Understanding the text: 32 of 96')
    expect(describeJob(job({ phase: 'reading' }))).toBe('Reading the file…')
  })

  it('accepts PDF, text and Markdown files up to 25 MB', () => {
    expect(['a.pdf', 'a.TXT', 'a.md'].map((name) => checkFile({ name, size: 25 * 1024 * 1024 }))).toEqual([null, null, null])
    expect(checkFile({ name: 'a.docx', size: 1 })).toContain('PDF')
    expect(checkFile({ name: 'a.pdf', size: 25 * 1024 * 1024 + 1 })).toContain('25 MB')
  })

  it('says a read-only key cannot upload, keeping the request id', () => {
    expect(uploadProblem(new ApiError('Forbidden', 403, 'forbidden', 'req-1'))).toEqual({
      message: 'This key can only read, so it cannot upload documents.', requestId: 'req-1', canRetry: false,
    })
  })

  it('offers a retry for passing failures only', () => {
    expect(uploadProblem(new TypeError('offline')).canRetry).toBe(true)
    expect(uploadProblem(new ImportFailed('bad file')).canRetry).toBe(false)
    expect(uploadProblem(new ApiError('wrong type', 415)).canRetry).toBe(false)
  })
})
