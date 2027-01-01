import { getDocument, listDocuments } from './api'
import { ApiError } from './http'
import { describeJob } from './importing'
import type { DocumentInfo } from './types'

const LIST_LIMIT = 100
/** Finished imports are read one by one, so a large batch is spread over several polls. */
const MAX_SINGLE_READS = 10

export const isImporting = (document: DocumentInfo) => document.status === 'importing'

/** Replaces documents already in the list, in place. Others are ignored. */
export function updateKnown(current: DocumentInfo[], incoming: DocumentInfo[]): DocumentInfo[] {
  const newer = new Map(incoming.map((document) => [document.id, document]))
  return current.map((document) => newer.get(document.id) ?? document)
}

/** Adds an older page below the list. A document already shown keeps its place. */
export function appendPage(current: DocumentInfo[], page: DocumentInfo[]): DocumentInfo[] {
  const known = new Set(current.map((document) => document.id))
  return [...updateKnown(current, page), ...page.filter((document) => !known.has(document.id))]
}

/** Puts a new upload on top. A repeated upload answers with the document it made before. */
export function putFirst(current: DocumentInfo[], document: DocumentInfo): DocumentInfo[] {
  return [document, ...current.filter((other) => other.id !== document.id)]
}

export type Refreshed = { updated: DocumentInfo[]; gone: string[] }

/** Reads the state of the given importing documents, mostly with one request. */
export async function refreshImporting(key: string, importing: DocumentInfo[], signal: AbortSignal): Promise<Refreshed> {
  const page = await listDocuments(key, { status: 'importing', limit: LIST_LIMIT }, signal)
  const running = new Set(page.items.map((document) => document.id))
  // Oldest first: imports finish in the order they were uploaded.
  const missing = importing.filter((document) => !running.has(document.id)).slice(-MAX_SINGLE_READS)
  const gone: string[] = []
  const finished = await Promise.all(missing.map(async (document) => {
    try {
      return await getDocument(key, document.id, signal)
    } catch (reason) {
      if (!(reason instanceof ApiError) || reason.status !== 404) throw reason
      gone.push(document.id)
      return null
    }
  }))
  return { updated: [...page.items, ...finished.filter((document) => document !== null)], gone }
}

export function describePages(document: DocumentInfo): string {
  if (document.status !== 'ready' || document.pages === null) return '—'
  return document.pages === 1 ? '1 page' : `${document.pages} pages`
}

export function describeStatus(document: DocumentInfo): string {
  if (document.status === 'ready') return 'Ready'
  if (document.status === 'importing') return describeJob(document.latest_job)
  return `Failed: ${document.latest_job.reason?.message ?? 'the document could not be imported.'}`
}
