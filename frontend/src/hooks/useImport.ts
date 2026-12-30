import { useEffect, useRef, useState } from 'react'
import { checkFile, importDocument, uploadProblem, type UploadProblem } from '../importing'
import { endSessionOnRejectedKey } from '../session'
import type { DocumentInfo, Job } from '../types'
import { uuid } from '../uuid'

type Attempt = { file: File; idempotencyKey: string }

export function useImport(apiKey: string, onRejectedKey: () => void) {
  const [document, setDocument] = useState<DocumentInfo | null>(null)
  const [job, setJob] = useState<Job | null>(null)
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState<UploadProblem | null>(null)
  const attemptRef = useRef<Attempt | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  // Leaving the screen stops the polling.
  useEffect(() => () => abortRef.current?.abort(), [])

  const run = async (attempt: Attempt) => {
    abortRef.current?.abort()
    const { signal } = (abortRef.current = new AbortController())
    attemptRef.current = attempt
    setBusy(true)
    setJob(null)
    setProblem(null)
    try {
      const imported = await importDocument({ key: apiKey, ...attempt, signal, onJob: setJob })
      if (!signal.aborted) setDocument(imported)
    } catch (reason) {
      if (signal.aborted || endSessionOnRejectedKey(reason, onRejectedKey)) return
      setProblem(uploadProblem(reason))
    } finally {
      if (!signal.aborted) setBusy(false)
    }
  }

  const upload = (file: File) => {
    if (busy) return
    const invalid = checkFile(file)
    if (invalid) {
      setProblem({ message: invalid, requestId: null, canRetry: false })
      return
    }
    void run({ file, idempotencyKey: uuid() })
  }

  const retry = () => {
    if (attemptRef.current) void run(attemptRef.current)
  }

  const reset = () => {
    abortRef.current?.abort()
    setDocument(null)
    setJob(null)
    setBusy(false)
    setProblem(null)
  }

  return { document, job, busy, problem, upload, retry, reset }
}
