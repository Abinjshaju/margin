import { afterEach, describe, expect, it, vi } from 'vitest'
import { streamAnswer } from './api'

afterEach(() => vi.unstubAllGlobals())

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
    const bytes = new TextEncoder().encode(events)
    const fetch = vi.fn().mockResolvedValue(new Response(new ReadableStream({
      start(controller) {
        // Fragment events across reads to exercise the public parser's buffer.
        for (let offset = 0; offset < bytes.length; offset += 7) {
          controller.enqueue(bytes.slice(offset, offset + 7))
        }
        controller.close()
      },
    })))
    vi.stubGlobal('fetch', fetch)
    const callbacks = { onCitations: vi.fn(), onDelta: vi.fn() }
    await streamAnswer('question', 'doc-1', callbacks)
    expect(callbacks.onCitations).toHaveBeenCalledExactlyOnceWith(citations)
    expect(callbacks.onDelta).toHaveBeenCalledExactlyOnceWith('Answer [1]')
    expect(JSON.parse(fetch.mock.calls[0][1].body)).toEqual({
      question: 'question', document_id: 'doc-1', k: 5,
    })
  })
})
