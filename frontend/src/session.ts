import { ApiError } from './http'

const STORAGE_KEY = 'margin.apiKey'

// sessionStorage only: the key must not outlive the tab.
export const readKey = (): string | null => sessionStorage.getItem(STORAGE_KEY)
export const saveKey = (key: string): void => sessionStorage.setItem(STORAGE_KEY, key)
export const clearKey = (): void => sessionStorage.removeItem(STORAGE_KEY)

export async function openSession(key: string, check: (key: string) => Promise<void>): Promise<void> {
  await check(key)
  saveKey(key)
}

/** Ends the session if the server no longer accepts the key. */
export function endSessionOnRejectedKey(reason: unknown, onRejected: () => void): boolean {
  if (!(reason instanceof ApiError) || reason.status !== 401) return false
  clearKey()
  onRejected()
  return true
}
