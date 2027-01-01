import { useCallback, useEffect, useRef, useState } from 'react'
import { deleteDocument, getLibrary, listDocuments } from '../api'
import { ApiError, describeError } from '../http'
import { pollDelay, wait } from '../importing'
import { appendPage, isImporting, putFirst, refreshImporting, updateKnown } from '../library'
import { endSessionOnRejectedKey } from '../session'
import type { DocumentInfo, LibraryInfo, Problem } from '../types'

const PAGE_SIZE = 50

/** The library's documents, kept up to date while any of them is importing. */
export function useLibrary(apiKey: string, onRejectedKey: () => void) {
  const [info, setInfo] = useState<LibraryInfo | null>(null)
  const [documents, setDocuments] = useState<DocumentInfo[]>([])
  const [nextCursor, setNextCursor] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [problem, setProblem] = useState<Problem | null>(null)
  const sessionRef = useRef(new AbortController())
  const documentsRef = useRef(documents)
  documentsRef.current = documents

  const report = useCallback((reason: unknown, fallback: string) => {
    if (sessionRef.current.signal.aborted || endSessionOnRejectedKey(reason, onRejectedKey)) return
    setProblem(describeError(reason, fallback))
  }, [onRejectedKey])

  const load = useCallback(async () => {
    const { signal } = sessionRef.current
    setLoading(true)
    setProblem(null)
    try {
      const [library, page] = await Promise.all([
        getLibrary(apiKey, signal),
        listDocuments(apiKey, { limit: PAGE_SIZE }, signal),
      ])
      if (signal.aborted) return
      setInfo(library)
      setDocuments(page.items)
      setNextCursor(page.next_cursor)
    } catch (reason) {
      if (!signal.aborted) report(reason, 'The library could not be loaded.')
    } finally {
      if (!signal.aborted) setLoading(false)
    }
  }, [apiKey, report])

  useEffect(() => {
    const controller = (sessionRef.current = new AbortController())
    void load()
    return () => controller.abort()
  }, [load])

  const loadMore = async () => {
    if (!nextCursor || loading) return
    const { signal } = sessionRef.current
    setLoading(true)
    setProblem(null)
    try {
      const page = await listDocuments(apiKey, { cursor: nextCursor, limit: PAGE_SIZE }, signal)
      if (signal.aborted) return
      setDocuments((current) => appendPage(current, page.items))
      setNextCursor(page.next_cursor)
    } catch (reason) {
      if (!signal.aborted) report(reason, 'More documents could not be loaded.')
    } finally {
      if (!signal.aborted) setLoading(false)
    }
  }

  // A new or finished import restarts the polling at its quick pace.
  const importing = documents.filter(isImporting).map((document) => document.id).join()
  useEffect(() => {
    if (!importing) return
    const controller = new AbortController()
    const { signal } = controller
    const poll = async () => {
      for (let attempt = 1; ; attempt += 1) {
        await wait(pollDelay(attempt), signal)
        try {
          const running = documentsRef.current.filter(isImporting)
          const { updated, gone } = await refreshImporting(apiKey, running, signal)
          if (signal.aborted) return
          setDocuments((current) => updateKnown(current, updated).filter(({ id }) => !gone.includes(id)))
        } catch (reason) {
          // Anything but a refused key may pass; the next poll shows the current state.
          if (signal.aborted || endSessionOnRejectedKey(reason, onRejectedKey)) return
        }
      }
    }
    poll().catch(() => undefined) // Only the wait rejects, when the polling is stopped.
    return () => controller.abort()
  }, [apiKey, importing, onRejectedKey])

  const add = useCallback((document: DocumentInfo) => {
    setDocuments((current) => putFirst(current, document))
  }, [])

  /** Resolves to whether the document is gone. */
  const remove = async (documentId: string): Promise<boolean> => {
    const { signal } = sessionRef.current
    setProblem(null)
    try {
      await deleteDocument(apiKey, documentId, signal)
    } catch (reason) {
      const alreadyGone = reason instanceof ApiError && reason.status === 404
      if (!alreadyGone) {
        report(reason, 'The document could not be deleted.')
        return false
      }
    }
    setDocuments((current) => current.filter(({ id }) => id !== documentId))
    return true
  }

  return { info, documents, hasMore: nextCursor !== null, loading, problem, load, loadMore, add, remove }
}
