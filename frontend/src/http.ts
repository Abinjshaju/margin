import type { Problem } from './types'

export const API_BASE = import.meta.env.VITE_API_URL ?? '/api'

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code: string | null = null,
    readonly requestId: string | null = null,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

type ErrorBody = { code?: string; message?: string; request_id?: string }

async function errorFrom(response: Response): Promise<ApiError> {
  let body: ErrorBody = {}
  try {
    body = (await response.json()) as ErrorBody
  } catch {
    // A proxy's error page is not JSON; the status is all there is to report.
  }
  return new ApiError(
    body.message ?? `Request failed (${response.status})`,
    response.status,
    body.code ?? null,
    body.request_id ?? response.headers.get('X-Request-ID'),
  )
}

/** The only place the key is put on a request: the Authorization header. */
export async function apiFetch(key: string, path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers)
  headers.set('Authorization', `Bearer ${key}`)
  const response = await fetch(`${API_BASE}${path}`, { ...init, headers })
  if (!response.ok) throw await errorFrom(response)
  return response
}

/** Whether the same request may succeed later: the network, the server or a rate limit. */
export function isTransient(reason: unknown): boolean {
  return !(reason instanceof ApiError) || reason.status >= 500 || reason.status === 429
}

export function describeError(reason: unknown, fallback: string): Problem {
  if (reason instanceof ApiError) return { message: reason.message, requestId: reason.requestId }
  // fetch rejects with a TypeError when no response arrives.
  if (reason instanceof TypeError) return { message: 'The server could not be reached.', requestId: null }
  return { message: reason instanceof Error ? reason.message : fallback, requestId: null }
}
