import { afterEach, describe, expect, it, vi } from 'vitest'
import { checkKey, deleteDocument, fetchOriginal, getDocument, getLibrary, listDocuments, streamAnswer, uploadDocument } from './api'
import { ApiError, describeError } from './http'

afterEach(() => vi.unstubAllGlobals())

function chunkedResponse(events: string, chunkSize = 7): Response {
  const bytes = new TextEncoder().encode(events)
  return new Response(new ReadableStream({
    start(controller) {
      for (let offset = 0; offset < bytes.length; offset += chunkSize) {
        controller.enqueue(bytes.slice(offset, offset + chunkSize))
      }
      controller.close()
    },
  }))
}

const callbacks = () => ({ onCitations: vi.fn(), onDelta: vi.fn(), onStatus: vi.fn() })

function stubFetch(response: () => Response) {
  const fetch = vi.fn<(url: string, init: RequestInit) => Promise<Response>>(async () => response())
  vi.stubGlobal('fetch', fetch)
  return fetch
}

describe('requests', () => {
  it('send the key in the Authorization header and nowhere else', async () => {
    const fetch = stubFetch(() => new Response('{}'))
    const file = new File(['text'], 'notes.txt')

    await checkKey('secret-key')
    await uploadDocument('secret-key', file, 'upload-1')
    await getLibrary('secret-key')
    await deleteDocument('secret-key', 'doc-1')
    await getDocument('secret-key', 'doc-1')
    await fetchOriginal('secret-key', 'doc-1', 'version-1')
    await streamAnswer('secret-key', 'question', ['doc-1'], callbacks()).catch(() => undefined)

    expect(fetch).toHaveBeenCalledTimes(7)
    for (const [url, init] of fetch.mock.calls) {
      expect(new Headers(init.headers).get('Authorization')).toBe('Bearer secret-key')
      expect(url).not.toContain('secret-key')
      expect(String(init.body)).not.toContain('secret-key')
    }
  })

  it('use the version 1 paths', async () => {
    const fetch = stubFetch(() => new Response('{}'))

    await checkKey('k')
    await fetchOriginal('k', 'doc-1', 'version-1')
    await fetchOriginal('k', 'doc-1', null)
    await listDocuments('k', { limit: 50, status: 'importing', cursor: 'a+b=' })

    expect(fetch.mock.calls.map(([url]) => url)).toEqual([
      '/api/v1/documents?limit=1',
      '/api/v1/documents/doc-1/file?version_id=version-1',
      '/api/v1/documents/doc-1/file',
      '/api/v1/documents?limit=50&status=importing&cursor=a%2Bb%3D',
    ])
  })

  it('send the Idempotency-Key with an upload', async () => {
    const fetch = stubFetch(() => new Response('{}'))

    await uploadDocument('k', new File(['text'], 'notes.txt'), 'upload-1')

    expect(new Headers(fetch.mock.calls[0][1].headers).get('Idempotency-Key')).toBe('upload-1')
  })

  it('report the message and request id of an error', async () => {
    stubFetch(() => Response.json(
      { code: 'unsupported_type', message: 'This file type is not supported.', request_id: 'req-9' },
      { status: 415 },
    ))

    const reason: unknown = await checkKey('k').catch((error: unknown) => error)

    expect(reason).toBeInstanceOf(ApiError)
    expect(reason).toMatchObject({ status: 415, code: 'unsupported_type' })
    expect(describeError(reason, 'fallback')).toEqual({
      message: 'This file type is not supported.', requestId: 'req-9',
    })
  })
})

describe('streamAnswer', () => {
  const citations = [{
    source_id: 1, document: 'report.pdf', document_id: 'doc-1', version_id: 'version-2', source_url: null,
    page: 2, chunk_id: 0, score: 0.8, snippet: 'Evidence',
  }]

  it('asks about one document and delivers citations with their version, then text', async () => {
    const events = [
      'event: retrieval\ndata: {"reranked":true}\n\n',
      `event: citations\ndata: ${JSON.stringify(citations)}\n\n`,
      'event: delta\ndata: {"text":"Answer [1]"}\n\n',
      'event: done\ndata: {"grounded":false}\n\n',
    ].join('')
    const fetch = stubFetch(() => chunkedResponse(events))
    const received = callbacks()

    await streamAnswer('k', 'question', ['doc-1'], received)

    expect(received.onCitations).toHaveBeenCalledExactlyOnceWith(citations)
    expect(received.onDelta).toHaveBeenCalledExactlyOnceWith('Answer [1]')
    expect(received.onStatus.mock.calls).toEqual([[{ reranked: true }], [{ grounded: false }]])
    expect(JSON.parse(String(fetch.mock.calls[0][1].body))).toEqual({
      question: 'question', document_ids: ['doc-1'], limit: 8, stream: true,
    })
  })

  it('leaves the document filter out when the whole library is asked', async () => {
    const fetch = stubFetch(() => chunkedResponse('event: done\ndata: {}\n\n'))

    await streamAnswer('k', 'question', [], callbacks())

    expect(JSON.parse(String(fetch.mock.calls[0][1].body))).toEqual({ question: 'question', limit: 8, stream: true })
  })

  it('rejects with the message and request id of an error event after partial text', async () => {
    const events = [
      'event: delta\ndata: {"text":"Partial "}\n\n',
      'event: error\ndata: {"code":"model_unavailable","message":"The model stopped.","request_id":"req-3"}\n\n',
    ].join('')
    stubFetch(() => chunkedResponse(events))
    const received = callbacks()

    await expect(streamAnswer('k', 'question', ['doc-1'], received)).rejects.toMatchObject({
      message: 'The model stopped.', requestId: 'req-3',
    })
    expect(received.onDelta).toHaveBeenCalledWith('Partial ')
  })

  it('rejects when the stream ends without event: done', async () => {
    stubFetch(() => chunkedResponse('event: delta\ndata: {"text":"Truncated"}\n\n'))

    await expect(streamAnswer('k', 'question', ['doc-1'], callbacks())).rejects.toThrow('ended unexpectedly')
  })
})
