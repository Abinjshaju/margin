import { afterEach, describe, expect, it, vi } from 'vitest'
import { streamAnswer } from './api'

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

describe('streamAnswer', () => {
  it.each([true, false, null])('ignores retrieval status %s and delivers citations and text', async (reranked) => {
    const citations = [{
      source_id: 1, document: 'report.pdf', document_id: 'doc-1', page: 2,
      chunk_id: 0, score: 0.8, snippet: 'Evidence',
    }]
    const events = [
      `event: retrieval\ndata: ${JSON.stringify({ reranked })}\n\n`,
      `event: citations\ndata: ${JSON.stringify(citations)}\n\n`,
      'event: delta\ndata: {"text":"Answer [1]"}\n\n',
      'event: done\ndata: {}\n\n',
    ].join('')
    const fetch = vi.fn().mockResolvedValue(chunkedResponse(events))
    vi.stubGlobal('fetch', fetch)
    const callbacks = { onCitations: vi.fn(), onDelta: vi.fn() }
    await streamAnswer('question', 'doc-1', callbacks)
    expect(callbacks.onCitations).toHaveBeenCalledExactlyOnceWith(citations)
    expect(callbacks.onDelta).toHaveBeenCalledExactlyOnceWith('Answer [1]')
    expect(JSON.parse(fetch.mock.calls[0][1].body)).toEqual({
      question: 'question', document_id: 'doc-1', k: 5,
    })
  })

  it('rejects when event: error arrives before any text', async () => {
    const events = [
      'event: retrieval\ndata: {"reranked":true}\n\n',
      'event: citations\ndata: []\n\n',
      'event: error\ndata: {"detail":"Answer generation failed due to an unexpected internal error."}\n\n',
    ].join('')
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(chunkedResponse(events)))
    const callbacks = { onCitations: vi.fn(), onDelta: vi.fn() }

    await expect(streamAnswer('question', 'doc-1', callbacks)).rejects.toThrow(
      'Answer generation failed due to an unexpected internal error.',
    )
    expect(callbacks.onDelta).not.toHaveBeenCalled()
  })

  it('rejects when event: error arrives after partial text', async () => {
    const events = [
      'event: retrieval\ndata: {"reranked":true}\n\n',
      'event: citations\ndata: []\n\n',
      'event: delta\ndata: {"text":"Partial "}\n\n',
      'event: error\ndata: {"detail":"Answer generation failed due to an unexpected internal error."}\n\n',
    ].join('')
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(chunkedResponse(events)))
    const callbacks = { onCitations: vi.fn(), onDelta: vi.fn() }

    await expect(streamAnswer('question', 'doc-1', callbacks)).rejects.toThrow(
      'Answer generation failed due to an unexpected internal error.',
    )
    expect(callbacks.onDelta).toHaveBeenCalledWith('Partial ')
  })

  it('rejects when the stream ends without event: done', async () => {
    const events = [
      'event: retrieval\ndata: {"reranked":true}\n\n',
      'event: delta\ndata: {"text":"Truncated"}\n\n',
    ].join('')
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(chunkedResponse(events)))
    const callbacks = { onCitations: vi.fn(), onDelta: vi.fn() }

    await expect(streamAnswer('question', 'doc-1', callbacks)).rejects.toThrow(
      'ended unexpectedly',
    )
  })
})
