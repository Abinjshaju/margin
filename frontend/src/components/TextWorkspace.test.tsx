import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import type { Citation } from '../types'
import { TextWorkspace } from './TextWorkspace'

const citation = (snippet: string): Citation => ({
  source_id: 1, document: 'notes.md', document_id: 'doc-1', version_id: 'version-1', source_url: null,
  page: 1, chunk_id: 0, score: null, snippet,
})

const render = (text: string, snippet: string | null) => renderToStaticMarkup(
  <TextWorkspace filename="notes.md" text={text} activeCitation={snippet ? citation(snippet) : null} onClearHighlight={() => undefined} />,
)

describe('TextWorkspace', () => {
  it('shows HTML and Markdown in a file as text', () => {
    const markup = render('<img src=x onerror=alert(1)>\n**bold**', null)

    expect(markup).toContain('&lt;img src=x onerror=alert(1)&gt;')
    expect(markup).not.toContain('<img')
    expect(markup).toContain('**bold**')
  })

  it('highlights the cited line and no other', () => {
    const markup = render('Revenue grew by thirty percent.\nCosts stayed flat.', '...Revenue grew by thirty percent....')

    expect(markup.match(/<mark/g)).toHaveLength(1)
    expect(markup).toContain('<mark class="text-highlight">Revenue grew by thirty percent.</mark>')
  })

  it('highlights a long paragraph line that holds the cited sentence', () => {
    const paragraph = 'The year began slowly for every region we serve. Revenue grew by thirty percent. '
      + 'Hiring paused until autumn while the new warehouse was fitted out.'
    const markup = render(paragraph, 'Revenue grew by thirty percent.')

    expect(markup).toContain('<mark')
  })
})
