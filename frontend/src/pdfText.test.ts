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
})
