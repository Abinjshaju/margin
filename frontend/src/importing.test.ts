import { describe, expect, it } from 'vitest'
import { ApiError } from './http'
import { checkFile, describeJob, pollDelay, uploadProblem, wait } from './importing'
import { aJob } from './testData'

describe('polling', () => {
  it('polls every second ten times, then slows to five seconds', () => {
    const delays = Array.from({ length: 16 }, (_, index) => pollDelay(index + 1))

    expect(delays).toEqual([...Array<number>(10).fill(1000), 2000, 3000, 4000, 5000, 5000, 5000])
  })

  it('stops waiting when the screen is left', async () => {
    const controller = new AbortController()
    const waiting = wait(60_000, controller.signal)
    controller.abort()

    await expect(waiting).rejects.toMatchObject({ name: 'AbortError' })
  })
})

describe('import texts', () => {
  it('says why a waiting import waits and that it will try again', () => {
    const waiting = aJob({
      status: 'queued', next_attempt_at: '2026-01-01T00:01:00Z',
      reason: { code: 'model_unavailable', message: 'The model is unavailable.' },
    })

    expect(describeJob(waiting)).toBe('The model is unavailable. Margin will try again.')
  })

  it('shows the phase, with counts only when there is a total', () => {
    expect(describeJob(aJob({ phase: 'embedding', done: 32, total: 96 }))).toBe('Understanding the text: 32 of 96')
    expect(describeJob(aJob({ phase: 'reading' }))).toBe('Reading the file…')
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
    expect(uploadProblem(new ApiError('wrong type', 415)).canRetry).toBe(false)
  })
})
