import { useCallback, useMemo, useReducer, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, FileText, Minus, Plus } from 'lucide-react'
import { Document, Page, pdfjs } from 'react-pdf'
import { pdfNavigationReducer, resolveVisiblePage } from '../pdfNavigation'
import { citedText, renderPdfText } from '../pdfText'
import type { Citation } from '../types'

pdfjs.GlobalWorkerOptions.workerSrc = new URL('pdfjs-dist/build/pdf.worker.min.mjs', import.meta.url).toString()

type Props = {
  /** An object URL of the original. */
  file: string
  filename: string
  activeCitation: Citation | null
  onClearHighlight: () => void
}

export function PdfWorkspace({ file, filename, activeCitation, onClearHighlight }: Props) {
  const [pages, setPages] = useState(0)
  const [page, dispatchPage] = useReducer(pdfNavigationReducer, 1)
  const [scale, setScale] = useState(1)
  const viewportRef = useRef<HTMLDivElement>(null)
  const highlightedSnippet = useMemo(() => citedText(activeCitation?.snippet ?? ''), [activeCitation])
  const visiblePage = resolveVisiblePage(page, activeCitation)

  const clearHighlight = useCallback(() => {
    dispatchPage({ type: 'clearCitation', activeCitation })
    onClearHighlight()
  }, [activeCitation, onClearHighlight])

  const jumpToPage = useCallback((nextPage: number) => {
    dispatchPage({ type: 'jump', page: nextPage })
    onClearHighlight()
    viewportRef.current?.scrollTo({ top: 0, behavior: 'smooth' })
  }, [onClearHighlight])

  const renderText = useCallback(({ str }: { str: string }) => {
    const citationSnippet = visiblePage === activeCitation?.page ? highlightedSnippet : ''
    return renderPdfText(str, citationSnippet)
  }, [activeCitation?.page, highlightedSnippet, visiblePage])

  return (
    <section className="document-panel" aria-label="Document preview">
      <header className="document-toolbar">
        <div className="document-name">
          <span className="file-icon"><FileText size={16} /></span>
          <div><strong>{filename}</strong><span>{pages ? `${pages} pages` : 'Loading PDF…'}</span></div>
        </div>
        <div className="page-controls" aria-label="PDF controls">
          <button disabled={visiblePage <= 1} onClick={() => jumpToPage(visiblePage - 1)} aria-label="Previous page"><ChevronLeft size={16} /></button>
          <span><b>{visiblePage}</b> / {pages || '—'}</span>
          <button disabled={!pages || visiblePage >= pages} onClick={() => jumpToPage(visiblePage + 1)} aria-label="Next page"><ChevronRight size={16} /></button>
          <i />
          <button disabled={scale <= 0.7} onClick={() => setScale((value) => Math.max(0.7, value - 0.1))} aria-label="Zoom out"><Minus size={15} /></button>
          <span>{Math.round(scale * 100)}%</span>
          <button disabled={scale >= 1.6} onClick={() => setScale((value) => Math.min(1.6, value + 0.1))} aria-label="Zoom in"><Plus size={15} /></button>
        </div>
      </header>
      {activeCitation && (
        <div className="highlight-banner" role="status">
          <span className="source-number">{activeCitation.source_id}</span>
          Showing cited evidence on page {activeCitation.page}
          <button onClick={clearHighlight}>Clear</button>
        </div>
      )}
      <div className="pdf-viewport" ref={viewportRef}>
        <Document
          file={file}
          loading={<div className="pdf-loading"><span /> Preparing document preview…</div>}
          error={<div className="pdf-error">The PDF preview could not be rendered.</div>}
          onLoadSuccess={({ numPages }) => setPages(numPages)}
        >
          <Page
            key={`${visiblePage}-${activeCitation?.source_id ?? 0}`}
            pageNumber={visiblePage}
            scale={scale}
            renderTextLayer
            renderAnnotationLayer
            customTextRenderer={renderText}
          />
        </Document>
      </div>
    </section>
  )
}
