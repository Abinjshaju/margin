import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiError } from './http'
import { endSessionOnRejectedKey, openSession, readKey, saveKey } from './session'

const stored = new Map<string, string>()
const localWrite = vi.fn()

beforeEach(() => {
  stored.clear()
  localWrite.mockClear()
  vi.stubGlobal('sessionStorage', {
    getItem: (name: string) => stored.get(name) ?? null,
    setItem: (name: string, value: string) => { stored.set(name, value) },
    removeItem: (name: string) => { stored.delete(name) },
  })
  vi.stubGlobal('localStorage', { setItem: localWrite })
})

afterEach(() => vi.unstubAllGlobals())

describe('session', () => {
  it('keeps an accepted key in sessionStorage only', async () => {
    await openSession('secret-key', async () => undefined)

    expect(readKey()).toBe('secret-key')
    expect([...stored.values()]).toEqual(['secret-key'])
    expect(localWrite).not.toHaveBeenCalled()
  })

  it('does not keep a key the server refuses', async () => {
    const refuse = async () => { throw new ApiError('no', 401) }

    await expect(openSession('wrong', refuse)).rejects.toThrow('no')
    expect(readKey()).toBeNull()
  })

  it('clears the key and leaves on a 401', () => {
    saveKey('secret-key')
    const leave = vi.fn()

    expect(endSessionOnRejectedKey(new ApiError('no', 401), leave)).toBe(true)
    expect(readKey()).toBeNull()
    expect(leave).toHaveBeenCalledOnce()
  })

  it('keeps the key on any other error', () => {
    saveKey('secret-key')
    const leave = vi.fn()

    expect(endSessionOnRejectedKey(new ApiError('read only', 403), leave)).toBe(false)
    expect(readKey()).toBe('secret-key')
    expect(leave).not.toHaveBeenCalled()
  })
})
