import { useEffect, useState } from 'react'

/** The text of a file, or null until it has been read. */
export function useDecodedText(blob: Blob | null): string | null {
  const [decoded, setDecoded] = useState<{ blob: Blob; text: string } | null>(null)
  useEffect(() => {
    if (!blob) return
    let current = true
    // Blob.text() always decodes UTF-8.
    void blob.text().then((text) => { if (current) setDecoded({ blob, text }) })
    return () => { current = false }
  }, [blob])
  return decoded && decoded.blob === blob ? decoded.text : null
}
