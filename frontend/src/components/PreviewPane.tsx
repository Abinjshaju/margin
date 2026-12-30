import { useDecodedText } from '../hooks/useDecodedText'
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

export function PreviewPane({ apiKey, document, versionId, activeCitation, onClearHighlight, onShowCurrent, onRejectedKey }: Props) {
  const state = useOriginal(apiKey, document.id, versionId, onRejectedKey)
  const original = state?.original ?? null
  // A cited older version may be of another type than the current one.
  const isPdf = original?.blob.type === 'application/pdf'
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
