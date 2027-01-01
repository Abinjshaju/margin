import { useEffect, useRef, useState } from 'react'
import { uploadDocument } from '../api'
import { checkFile, uploadProblem, type UploadProblem } from '../importing'
import { endSessionOnRejectedKey } from '../session'
import type { DocumentInfo } from '../types'
import { uuid } from '../uuid'

/** A file that is not a document yet. Its id is also the Idempotency-Key, so a retry can't add it twice. */
export type Upload = { id: string; file: File; problem: UploadProblem | null }

/** Sends files one after another. An accepted file leaves this list and becomes a document. */
export function useUploads(apiKey: string, onAccepted: (document: DocumentInfo) => void, onRejectedKey: () => void) {
  const [uploads, setUploads] = useState<Upload[]>([])
  const sessionRef = useRef(new AbortController())
  const queueRef = useRef(Promise.resolve())

  useEffect(() => {
    const controller = (sessionRef.current = new AbortController())
    return () => controller.abort()
  }, [])

  const dismiss = (id: string) => setUploads((current) => current.filter((upload) => upload.id !== id))

  const setProblem = (id: string, problem: UploadProblem | null) => {
    setUploads((current) => current.map((upload) => (upload.id === id ? { ...upload, problem } : upload)))
  }

  const send = async ({ id, file }: Upload, signal: AbortSignal) => {
    if (signal.aborted) return
    try {
      const { document } = await uploadDocument(apiKey, file, id, signal)
      if (signal.aborted) return
      onAccepted(document)
      dismiss(id)
    } catch (reason) {
      if (signal.aborted || endSessionOnRejectedKey(reason, onRejectedKey)) return
      setProblem(id, uploadProblem(reason))
    }
  }

  const enqueue = (upload: Upload) => {
    const { signal } = sessionRef.current
    queueRef.current = queueRef.current.then(() => send(upload, signal))
  }

  const add = (files: File[]) => {
    const added = files.map((file): Upload => {
      const invalid = checkFile(file)
      return { id: uuid(), file, problem: invalid ? { message: invalid, requestId: null, canRetry: false } : null }
    })
    setUploads((current) => [...current, ...added])
    added.filter((upload) => !upload.problem).forEach(enqueue)
  }

  const retry = (upload: Upload) => {
    setProblem(upload.id, null)
    enqueue(upload)
  }

  return { uploads, add, retry, dismiss }
}
