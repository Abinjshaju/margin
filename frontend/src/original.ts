export type Original = { url: string; blob: Blob }

type ObjectUrls = Pick<typeof URL, 'createObjectURL' | 'revokeObjectURL'>

type Handlers = {
  onReady: (original: Original) => void
  onError: (reason: unknown) => void
}

/**
 * Fetches a file and gives it an object URL.
 * The returned function cancels the fetch, drops a late response and releases the URL.
 */
export function openOriginal(
  load: (signal: AbortSignal) => Promise<Blob>,
  { onReady, onError }: Handlers,
  urls: ObjectUrls = URL,
): () => void {
  const controller = new AbortController()
  let url: string | null = null
  load(controller.signal).then(
    (blob) => {
      if (controller.signal.aborted) return
      url = urls.createObjectURL(blob)
      onReady({ url, blob })
    },
    (reason: unknown) => {
      if (!controller.signal.aborted) onError(reason)
    },
  )
  return () => {
    controller.abort()
    if (url) urls.revokeObjectURL(url)
    url = null
  }
}
