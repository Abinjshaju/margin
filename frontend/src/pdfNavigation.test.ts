import { describe, expect, it } from 'vitest'
import { pageAfterClearHighlight, resolveVisiblePage } from './pdfNavigation'
import type { Citation } from './types'

const citationOnPage4: Citation = {
  source_id: 1,
  document: 'report.pdf',
  page: 4,
  chunk_id: 2,
  score: 0.9,
  snippet: 'Revenue grew 30%.',
  document_id: 'doc-1',
}

describe('pdfNavigation', () => {
  it('stays on the cited page when clearing an active citation', () => {
    const initialPage = 1
    expect(resolveVisiblePage(initialPage, citationOnPage4)).toBe(4)

    const nextNavigationPage = pageAfterClearHighlight(initialPage, citationOnPage4)
    expect(nextNavigationPage).toBe(4)
    expect(resolveVisiblePage(nextNavigationPage, null)).toBe(4)
  })

  it('keeps the current navigation page when no citation is active', () => {
    expect(pageAfterClearHighlight(3, null)).toBe(3)
    expect(resolveVisiblePage(3, null)).toBe(3)
  })
})
