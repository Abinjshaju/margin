import { describe, expect, it } from 'vitest'
import { pdfNavigationReducer, resolveVisiblePage } from './pdfNavigation'
import type { Citation } from './types'

const citationOnPage4: Citation = {
  source_id: 1,
  document: 'report.pdf',
  page: 4,
  chunk_id: 2,
  score: 0.9,
  snippet: 'Revenue grew 30%.',
  document_id: 'doc-1',
  version_id: 'version-1',
  source_url: null,
}

describe('pdfNavigationReducer', () => {
  it('stays on the cited page when clearing an active citation', () => {
    let navigationPage = 1
    expect(resolveVisiblePage(navigationPage, citationOnPage4)).toBe(4)

    navigationPage = pdfNavigationReducer(navigationPage, {
      type: 'clearCitation',
      activeCitation: citationOnPage4,
    })
    expect(navigationPage).toBe(4)
    expect(resolveVisiblePage(navigationPage, null)).toBe(4)
  })

  it('updates navigation page on jump and keeps page when clearing without citation', () => {
    let navigationPage = pdfNavigationReducer(1, { type: 'jump', page: 3 })
    expect(navigationPage).toBe(3)

    navigationPage = pdfNavigationReducer(navigationPage, {
      type: 'clearCitation',
      activeCitation: null,
    })
    expect(navigationPage).toBe(3)
  })
})
