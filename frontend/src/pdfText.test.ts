import { describe, expect, it } from 'vitest'
import { renderPdfText } from './pdfText'

describe('renderPdfText', () => {
  it('escapes PDF-controlled markup without an active highlight', () => {
    expect(renderPdfText('<img src=x onerror="alert(1)">', '')).toBe(
      '&lt;img src=x onerror=&quot;alert(1)&quot;&gt;',
    )
  })

  it('wraps only escaped text in trusted highlight markup', () => {
    expect(renderPdfText('<b>quarterly revenue</b>', '<b>quarterly revenue</b> increased')).toBe(
      '<mark class="pdf-highlight">&lt;b&gt;quarterly revenue&lt;/b&gt;</mark>',
    )
  })

  it('escapes unmatched text while a citation is active', () => {
    expect(renderPdfText('<style>body{display:none}</style>', 'unrelated evidence')).toBe(
      '&lt;style&gt;body{display:none}&lt;/style&gt;',
    )
  })

  it('highlights a line-ending word fragment when the citation joins the word', () => {
    expect(
      renderPdfText('This is an experi-', 'This is an experimental measurement of daily output.'),
    ).toBe('<mark class="pdf-highlight">This is an experi-</mark>')
  })

  it('highlights a short table cell contained in a table citation', () => {
    expect(renderPdfText('North', 'North | 4,820')).toBe(
      '<mark class="pdf-highlight">North</mark>',
    )
  })

  it.each([
    ['port', 'The report was filed.'],
    ['2024', 'Invoice 120245 was paid.'],
    ['North', 'The northern team reported.'],
    ['4,820', 'Total | 14,820'],
  ])('leaves the short item "%s" unmarked when it is only part of a cited word', (item, snippet) => {
    expect(renderPdfText(item, snippet)).toBe(item)
  })

  it('highlights a short item that stands as a whole word next to punctuation', () => {
    expect(renderPdfText('2024', 'Revenue grew (2024).')).toBe(
      '<mark class="pdf-highlight">2024</mark>',
    )
  })
})
