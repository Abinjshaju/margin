import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import type { OpenedDocument } from '../types'
import { PreviewPane } from './PreviewPane'

// A static render runs no effects, so the loaded file and its decoded text are given directly.
const loaded = vi.hoisted(() => ({ blob: new Blob() }))
vi.mock('../hooks/useOriginal', () => ({
  useOriginal: () => ({ original: { url: 'blob:original', blob: loaded.blob } }),
}))
vi.mock('../hooks/useDecodedText', () => ({
  useDecodedText: (blob: Blob | null) => (blob ? 'decoded text' : null),
}))
vi.mock('./PdfWorkspace', () => ({ PdfWorkspace: () => <div>PDF viewer</div> }))
vi.mock('./TextWorkspace', () => ({ TextWorkspace: () => <div>text viewer</div> }))

function render(opened: OpenedDocument | null, type = '') {
  loaded.blob = new Blob(['file'], { type })
  return renderToStaticMarkup(
    <PreviewPane apiKey="k" opened={opened} activeCitation={null}
      onClearHighlight={() => undefined} onShowCurrent={() => undefined} onRejectedKey={() => undefined} />,
  )
}

// The viewer follows the file itself: a cited older version may be of another type than its name says.
describe('PreviewPane', () => {
  it('shows a PDF in the PDF viewer', () => {
    expect(render({ id: 'doc-1', filename: 'notes.txt', versionId: 'version-1' }, 'application/pdf')).toContain('PDF viewer')
  })

  it('shows text in the text viewer', () => {
    expect(render({ id: 'doc-1', filename: 'notes.pdf', versionId: 'version-1' }, 'text/plain;charset=utf-8')).toContain('text viewer')
  })

  it('says how to open something when nothing is open', () => {
    expect(render(null)).toContain('Choose a source in an answer')
  })
})
