import { describe, expect, it, vi } from 'vitest'
import { openOriginal } from './original'

const fakeUrls = () => ({
  createObjectURL: vi.fn(() => 'blob:one'),
  revokeObjectURL: vi.fn(),
})

const settle = () => new Promise<void>((resolve) => setTimeout(resolve, 0))

describe('openOriginal', () => {
  it('releases the object URL when the preview closes', async () => {
    const urls = fakeUrls()
    const onReady = vi.fn()
    const blob = new Blob(['text'])
    const close = openOriginal('version-1', async () => blob, { onReady, onError: vi.fn() }, urls)
    await settle()

    expect(onReady).toHaveBeenCalledWith({ versionId: 'version-1', url: 'blob:one', blob })
    expect(urls.revokeObjectURL).not.toHaveBeenCalled()
    close()
    expect(urls.revokeObjectURL).toHaveBeenCalledExactlyOnceWith('blob:one')
  })

  it('drops a response that arrives after another choice', async () => {
    const urls = fakeUrls()
    const onReady = vi.fn()
    let deliver: (blob: Blob) => void = () => undefined
    const late = new Promise<Blob>((resolve) => { deliver = resolve })
    const close = openOriginal('version-1', () => late, { onReady, onError: vi.fn() }, urls)

    close()
    deliver(new Blob(['old']))
    await settle()

    expect(onReady).not.toHaveBeenCalled()
    expect(urls.createObjectURL).not.toHaveBeenCalled()
  })

  it('reports a failed fetch unless it was cancelled', async () => {
    const onError = vi.fn()
    const fail = async (): Promise<Blob> => { throw new Error('gone') }
    openOriginal('version-1', fail, { onReady: vi.fn(), onError }, fakeUrls())
    const close = openOriginal('version-2', fail, { onReady: vi.fn(), onError }, fakeUrls())
    close()
    await settle()

    expect(onError).toHaveBeenCalledOnce()
  })
})
