import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { aCitation } from '../testData'
import type { Citation } from '../types'
import { ChatWorkspace } from './ChatWorkspace'

const nothing = () => undefined

const render = (content: string, citations: Citation[], streaming = false) => renderToStaticMarkup(
  <ChatWorkspace
    messages={[
      { id: 'q', role: 'user', content: 'When?', citations: [], searched: '2 documents' },
      { id: 'a', role: 'assistant', content, citations, streaming },
    ]}
    onAsk={nothing} onCitationClick={nothing} onClear={nothing} busy={false}
    search={{ scope: [], documents: [], hasMore: false, onLoadMore: nothing, onChange: nothing }}
  />,
)

describe('ChatWorkspace', () => {
  it('names the document of every source, and what was searched', () => {
    const markup = render('May [1], not June [2].', [
      aCitation(), aCitation({ source_id: 2, document: 'report.pdf', document_id: 'doc-2', page: 7 }),
    ])

    expect(markup).toContain('You · 2 documents')
    expect(markup).toContain('title="Open handbook.pdf, page 2"')
    expect(markup).toContain('title="Open report.pdf, page 7"')
    expect(markup).toContain('<span class="source-name">report.pdf</span><span>Page 7</span>')
  })

  it('says what it is doing until the first words arrive', () => {
    const waiting = (citations: Citation[]) => render('', citations, true)

    expect(waiting([])).toContain('Searching…')
    expect(waiting([aCitation()])).toContain('Writing the answer…')
    expect(render('May', [aCitation()], true)).not.toContain('Writing the answer…')
  })

  it('does not offer to open a source without a document', () => {
    expect(render('May [1].', [aCitation({ document_id: null })])).toMatch(/class="inline-citation" disabled=""/)
  })
})
