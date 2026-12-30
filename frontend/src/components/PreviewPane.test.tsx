import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import type { DocumentInfo } from '../types'
import { PreviewPane } from './PreviewPane'

// A static render runs no effects, so the loaded file and its decoded text are given directly.
const loaded = vi.hoisted(() => ({ blob: new Blob() }))
vi.mock('../hooks/useOriginal', () => ({
  useOriginal: (_key: string, _documentId: string, versionId: string) => ({
    versionId, original: { versionId, url: 'blob:original', blob: loaded.blob },
  }),
}))
vi.mock('../hooks/useDecodedText', () => ({
  useDecodedText: (blob: Blob | null) => (blob ? 'decoded text' : null),
}))
vi.mock('./PdfWorkspace', () => ({ PdfWorkspace: () => <div>PDF viewer</div> }))
vi.mock('./TextWorkspace', () => ({ TextWorkspace: () => <div>text viewer</div> }))

const current = (mediaType: string): DocumentInfo => ({
  id: 'doc-1', version_id: 'version-2', source_id: null, source_url: null, filename: 'notes',
  media_type: mediaType, metadata: {}, status: 'ready', pages: 1, passages: 2,
  latest_job: {
    id: 'job-1', kind: 'import', document_id: 'doc-1', version_id: 'version-2', status: 'ready',
    phase: null, done: 2, total: 2, reason: null, next_attempt_at: null,
    created_at: '2026-01-01T00:00:00Z', finished_at: '2026-01-01T00:00:01Z',
  },
  created_at: '2026-01-01T00:00:00Z',
})

function renderCited(currentType: string, originalType: string) {
  loaded.blob = new Blob(['file'], { type: originalType })
  return renderToStaticMarkup(
    <PreviewPane apiKey="k" document={current(currentType)} versionId="version-1" activeCitation={null}
      onClearHighlight={() => undefined} onShowCurrent={() => undefined} onRejectedKey={() => undefined} />,
  )
}

describe('PreviewPane', () => {
  it('shows a cited PDF in the PDF viewer when the current version is text', () => {
    expect(renderCited('text/plain', 'application/pdf')).toContain('PDF viewer')
  })

  it('shows cited text in the text viewer when the current version is a PDF', () => {
    expect(renderCited('application/pdf', 'text/plain;charset=utf-8')).toContain('text viewer')
  })
})
