import { afterEach, describe, expect, it, vi } from 'vitest'
import { appendPage, describePages, describeStatus, putFirst, refreshImporting, updateKnown } from './library'
import { aDocument, aJob } from './testData'
import type { DocumentInfo } from './types'

afterEach(() => vi.unstubAllGlobals())

const ids = (documents: DocumentInfo[]) => documents.map(({ id }) => id)
const importing = (id: string) => aDocument(id, { status: 'importing', pages: null, latest_job: aJob({ document_id: id }) })

describe('the document list', () => {
  it('updates documents in place and adds nothing unknown', () => {
    const updated = updateKnown([importing('b'), aDocument('a')], [aDocument('b'), aDocument('other')])

    expect(ids(updated)).toEqual(['b', 'a'])
    expect(updated[0].status).toBe('ready')
  })

  it('adds an older page below, without repeating a document', () => {
    expect(ids(appendPage([aDocument('c'), aDocument('b')], [aDocument('b'), aDocument('a')]))).toEqual(['c', 'b', 'a'])
  })

  it('puts an upload on top, and only once when it was repeated', () => {
    expect(ids(putFirst([aDocument('b'), aDocument('a')], aDocument('a')))).toEqual(['a', 'b'])
  })
})

/** Answers the list with `running`, and single reads with `finished` or a 404. */
function fakeServer(running: DocumentInfo[], finished: DocumentInfo[]) {
  const fetch = vi.fn(async (url: string) => {
    if (url.includes('?')) return Response.json({ items: running, next_cursor: null })
    const found = finished.find(({ id }) => url.endsWith(`/${id}`))
    return found ? Response.json(found) : Response.json({ code: 'not_found', message: 'Gone' }, { status: 404 })
  })
  vi.stubGlobal('fetch', fetch)
  return fetch
}

const { signal } = new AbortController()

describe('refreshImporting', () => {
  it('needs one request while everything is still importing', async () => {
    const fetch = fakeServer([importing('b'), importing('a')], [])

    const { updated, gone } = await refreshImporting('k', [importing('b'), importing('a')], signal)

    expect(ids(updated)).toEqual(['b', 'a'])
    expect(gone).toEqual([])
    expect(fetch.mock.calls.map(([url]) => url)).toEqual(['/api/v1/documents?limit=100&status=importing'])
  })

  it('reads a document that is no longer importing, and notices a deleted one', async () => {
    fakeServer([], [aDocument('b')])

    const { updated, gone } = await refreshImporting('k', [importing('b'), importing('a')], signal)

    expect(updated).toEqual([aDocument('b')])
    expect(gone).toEqual(['a'])
  })

  it('reads at most ten finished documents at a time, oldest first', async () => {
    const all = Array.from({ length: 25 }, (_, index) => `doc-${index}`)
    const fetch = fakeServer([], all.map((id) => aDocument(id)))

    const { updated } = await refreshImporting('k', all.map(importing), signal)

    expect(ids(updated)).toEqual(all.slice(-10))
    expect(fetch).toHaveBeenCalledTimes(11)
  })

  it('reports nothing as deleted when the server fails', async () => {
    vi.stubGlobal('fetch', async () => new Response('', { status: 503 }))

    await expect(refreshImporting('k', [importing('a')], signal)).rejects.toMatchObject({ status: 503 })
  })
})

describe('document texts', () => {
  it('gives pages only once they are known', () => {
    expect(describePages(aDocument('a'))).toBe('3 pages')
    expect(describePages(aDocument('a', { pages: 1 }))).toBe('1 page')
    expect(describePages(importing('a'))).toBe('—')
  })

  it('says why an import failed', () => {
    const reason = { code: 'no_text', message: 'No text found.' }
    const failed = aDocument('a', { status: 'failed', latest_job: aJob({ status: 'failed', reason }) })

    expect(describeStatus(failed)).toBe('Failed: No text found.')
    expect(describeStatus(aDocument('a'))).toBe('Ready')
    expect(describeStatus(importing('a'))).toBe('Reading the file…')
  })
})
