import { afterEach, describe, expect, it, vi } from 'vitest'
import { uuid } from './uuid'

const VERSION_4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/

afterEach(() => vi.unstubAllGlobals())

describe('uuid', () => {
  it.each([0x00, 0xff])('sets the version and variant when every random byte is %i', (fill) => {
    vi.stubGlobal('crypto', { getRandomValues: (bytes: Uint8Array) => bytes.fill(fill) })

    expect(uuid()).toMatch(VERSION_4)
  })

  it('works over plain http, where randomUUID is undefined', () => {
    const secure = globalThis.crypto
    vi.stubGlobal('crypto', {
      randomUUID: undefined,
      getRandomValues: (bytes: Uint8Array) => secure.getRandomValues(bytes),
    })

    const first = uuid()

    expect(first).toMatch(VERSION_4)
    expect(uuid()).not.toBe(first)
  })
})
