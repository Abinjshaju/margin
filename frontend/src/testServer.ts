import { act } from '@testing-library/react'
import { vi } from 'vitest'
import { aDocument } from './testData'
import type { DocumentInfo } from './types'

export function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((done) => { resolve = done })
  return { promise, resolve }
}

export const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), {
  status, headers: { 'Content-Type': 'application/json' },
})

export const page = (items: DocumentInfo[], next_cursor: string | null = null) => json({ items, next_cursor })

export async function settle() {
  // Drain the fetch, JSON and React continuations without advancing the polling clock.
  await act(async () => { for (let i = 0; i < 30; i += 1) await Promise.resolve() })
}

export async function tick(milliseconds = 1000) {
  await act(async () => { await vi.advanceTimersByTimeAsync(milliseconds) })
  await settle()
}

export function answerStream() {
  let controller!: ReadableStreamDefaultController<Uint8Array>
  const body = new ReadableStream<Uint8Array>({ start(value) { controller = value } })
  const send = (event: string, data: unknown) => controller.enqueue(
    new TextEncoder().encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`),
  )
  return {
    response: (signal?: AbortSignal | null) => {
      signal?.addEventListener('abort', () => controller.error(signal.reason), { once: true })
      return new Response(body, { headers: { 'Content-Type': 'text/event-stream' } })
    },
    send,
    finish: () => { send('done', {}); controller.close() },
  }
}

type Handler = (url: URL, init: RequestInit) => Response | Promise<Response>

export function testServer(documents = [aDocument('guide')]) {
  const routes: { method: string; path: string; handle: Handler }[] = []
  const fetch = vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input), 'http://localhost')
    const path = url.pathname.replace(/^\/api/, '')
    const method = init.method ?? 'GET'
    const route = routes.find((route) => route.method === method && route.path === path)
    if (route) return route.handle(url, init)
    if (method === 'GET' && path === '/v1/library') return json({ id: 'library', name: 'Test library', can_write: true, access: ['library'] })
    if (method === 'GET' && path === '/v1/documents') return page(documents)
    if (method === 'GET' && path.endsWith('/file')) return new Response('pdf', { headers: { 'Content-Type': 'application/pdf' } })
    throw new Error(`Unexpected request: ${method} ${url}`)
  })
  vi.stubGlobal('fetch', fetch)
  return {
    on: (method: string, path: string, handle: Handler) => { routes.unshift({ method, path, handle }) },
    calls: (method: string, path: string) => fetch.mock.calls.filter(([input, init]) => (
      (init?.method ?? 'GET') === method && new URL(String(input), 'http://localhost').pathname === `/api${path}`
    )),
  }
}
