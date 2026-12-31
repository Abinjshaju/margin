import { useDecodedText } from '../hooks/useDecodedText'
import { useOriginal } from '../hooks/useOriginal'
import type { Citation, OpenedDocument } from '../types'
import { PdfWorkspace } from './PdfWorkspace'
import { ProblemDetail } from './ProblemDetail'
import { TextWorkspace } from './TextWorkspace'

type Props = {
  apiKey: string
  opened: OpenedDocument | null
  activeCitation: Citation | null
  onClearHighlight: () => void
  onShowCurrent: () => void
  onRejectedKey: () => void
}

export function PreviewPane({ opened, ...props }: Props) {
  if (!opened) {
    return (
      <section className="document-panel" aria-label="Document preview">
        <p className="pdf-loading">Choose a source in an answer to see it here.</p>
      </section>
    )
  }
  // One preview per file: another one starts on its own page and drops the old file.
  return <OpenedPreview key={`${opened.id}/${opened.versionId}`} opened={opened} {...props} />
}

function OpenedPreview({ apiKey, opened, activeCitation, onClearHighlight, onShowCurrent, onRejectedKey }: Props & { opened: OpenedDocument }) {
  const { original, problem } = useOriginal(apiKey, opened.id, opened.versionId, onRejectedKey)
  // A cited older version may be of another type than the current one.
  const isPdf = original?.blob.type === 'application/pdf'
  const text = useDecodedText(!isPdf && original ? original.blob : null)

  if (original && isPdf) {
    return <PdfWorkspace file={original.url} filename={opened.filename} activeCitation={activeCitation} onClearHighlight={onClearHighlight} />
  }
  if (text !== null) {
    return <TextWorkspace filename={opened.filename} text={text} activeCitation={activeCitation} onClearHighlight={onClearHighlight} />
  }
  return (
    <section className="document-panel" aria-label="Document preview">
      {problem ? (
        <>
          <ProblemDetail className="pdf-error" problem={problem} />
          {opened.versionId && <button className="quiet-button preview-back" onClick={onShowCurrent}>Show the current version</button>}
        </>
      ) : <div className="pdf-loading" role="status"><span /> Preparing document preview…</div>}
    </section>
  )
}
