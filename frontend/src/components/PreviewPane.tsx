import { useEffect, useState } from 'react'
import { useOriginal } from '../hooks/useOriginal'
import type { Citation, DocumentInfo } from '../types'
import { PdfWorkspace } from './PdfWorkspace'
import { ProblemDetail } from './ProblemDetail'
import { TextWorkspace } from './TextWorkspace'

type Props = {
  apiKey: string
  document: DocumentInfo
  versionId: string
  activeCitation: Citation | null
  onClearHighlight: () => void
  onShowCurrent: () => void
  onRejectedKey: () => void
}

function useDecodedText(blob: Blob | null): string | null {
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

export function PreviewPane({ apiKey, document, versionId, activeCitation, onClearHighlight, onShowCurrent, onRejectedKey }: Props) {
  const state = useOriginal(apiKey, document.id, versionId, onRejectedKey)
  const isPdf = document.media_type === 'application/pdf'
  const original = state?.original ?? null
  const text = useDecodedText(!isPdf && original ? original.blob : null)

  if (original && isPdf) {
    return <PdfWorkspace key={versionId} file={original.url} filename={document.filename} activeCitation={activeCitation} onClearHighlight={onClearHighlight} />
  }
  if (text !== null) {
    return <TextWorkspace key={versionId} filename={document.filename} text={text} activeCitation={activeCitation} onClearHighlight={onClearHighlight} />
  }
  return (
    <section className="document-panel" aria-label="Document preview">
      {state?.problem ? (
        <>
          <ProblemDetail className="pdf-error" problem={state.problem} />
          {versionId !== document.version_id && <button className="quiet-button preview-back" onClick={onShowCurrent}>Show the current version</button>}
        </>
      ) : <div className="pdf-loading" role="status"><span /> Preparing document preview…</div>}
    </section>
  )
}
