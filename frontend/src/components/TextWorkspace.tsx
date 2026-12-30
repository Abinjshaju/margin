import { useEffect, useRef } from 'react'
import { FileText } from 'lucide-react'
import { citedText, isCitedLine } from '../pdfText'
import type { Citation } from '../types'

type Props = {
  filename: string
  text: string
  activeCitation: Citation | null
  onClearHighlight: () => void
}

/** A .txt or .md file as plain text on one page. It is never read as HTML. */
export function TextWorkspace({ filename, text, activeCitation, onClearHighlight }: Props) {
  const snippet = activeCitation ? citedText(activeCitation.snippet) : ''
  const lines = text.split(/\r\n|\r|\n/).map((line) => ({ line, cited: isCitedLine(line, snippet) }))
  const firstCited = lines.findIndex((entry) => entry.cited)
  const firstRef = useRef<HTMLElement>(null)

  useEffect(() => {
    firstRef.current?.scrollIntoView({ block: 'center', behavior: 'smooth' })
  }, [activeCitation])

  return (
    <section className="document-panel" aria-label="Document preview">
      <header className="document-toolbar">
        <div className="document-name">
          <span className="file-icon"><FileText size={16} /></span>
          <div><strong>{filename}</strong><span>Page 1</span></div>
        </div>
      </header>
      {activeCitation && (
        <div className="highlight-banner" role="status">
          <span className="source-number">{activeCitation.source_id}</span>
          Showing cited evidence on page {activeCitation.page}
          <button onClick={onClearHighlight}>Clear</button>
        </div>
      )}
      <div className="pdf-viewport">
        <div className="text-page">
          {lines.map(({ line, cited }, index) => (
            <div key={index}>
              {cited
                ? <mark className="text-highlight" ref={index === firstCited ? firstRef : undefined}>{line}</mark>
                : line || '\u00a0'}
            </div>
          ))}
        </div>
      </div>
    </section>
  )
}
