import { useCallback, useMemo, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, FileText, Minus, Plus } from 'lucide-react'
import { Document, Page, pdfjs } from 'react-pdf'
import type { Citation } from '../types'

pdfjs.GlobalWorkerOptions.workerSrc = new URL('pdfjs-dist/build/pdf.worker.min.mjs', import.meta.url).toString()

type Props = {
  fileUrl: string
  filename: string
  activeCitation: Citation | null
  onClearHighlight: () => void
}

const normalize = (value: string) => value.replace(/[#*_`|>]/g, ' ').replace(/\s+/g, ' ').trim().toLocaleLowerCase()
const escapeHtml = (value: string) => value.replace(/[&<>"']/g, (character) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;',
}[character] ?? character))

export function PdfWorkspace({ fileUrl, filename, activeCitation, onClearHighlight }: Props) {
  const [pages, setPages] = useState(0)
  const [page, setPage] = useState(1)
  const [scale, setScale] = useState(1)
  const viewportRef = useRef<HTMLDivElement>(null)
  const highlightedSnippet = useMemo(() => normalize(activeCitation?.snippet.replace(/\.\.\.$/, '') ?? ''), [activeCitation])
  const visiblePage = activeCitation?.page ?? page

  const jumpToPage = useCallback((nextPage: number) => {
    setPage(nextPage)
    onClearHighlight()
    viewportRef.current?.scrollTo({ top: 0, behavior: 'smooth' })
  }, [onClearHighlight])

  const renderText = useCallback(({ str }: { str: string }) => {
    if (!highlightedSnippet || visiblePage !== activeCitation?.page) return str
    const item = normalize(str)
    if (item.length < 6) return str
    const distinctive = item.split(' ').filter((word) => word.length >= 5)
    const coverage = distinctive.length
      ? distinctive.filter((word) => highlightedSnippet.includes(word)).length / distinctive.length
      : 0
    return highlightedSnippet.includes(item) || coverage >= 0.65
      ? `<mark class="pdf-highlight">${escapeHtml(str)}</mark>`
      : str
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
          <button onClick={onClearHighlight}>Clear</button>
        </div>
      )}
      <div className="pdf-viewport" ref={viewportRef}>
        <Document
          file={fileUrl}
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
