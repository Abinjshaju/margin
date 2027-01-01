import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { aDocument, aJob } from '../testData'
import type { DocumentInfo } from '../types'
import { LibraryScreen } from './LibraryScreen'

const nothing = () => undefined

function render(documents: DocumentInfo[], canWrite = true) {
  return renderToStaticMarkup(
    <LibraryScreen
      library={{ id: 'library-1', name: 'my-project', can_write: canWrite, access: ['library'] }}
      loading={false} problem={null} asking={false} hasConversation={false} uploads={[]}
      search={{ scope: [], documents, hasMore: false, onLoadMore: nothing, onChange: nothing }}
      onAsk={nothing} onUpload={nothing} onRetryUpload={nothing} onDismissUpload={nothing} onOpen={nothing}
      onDelete={async () => true} onReload={nothing} onShowConversation={nothing} onSignOut={nothing}
    />,
  )
}

describe('LibraryScreen', () => {
  it('names the library and lists each document with its state', () => {
    const failed = aJob({ status: 'failed', reason: { code: 'no_text', message: 'No text found.' } })
    const markup = render([aDocument('handbook'), aDocument('scan', { status: 'failed', pages: null, latest_job: failed })])

    expect(markup).toContain('<h1>my-project</h1>')
    expect(markup).toContain('3 pages')
    expect(markup).toContain('Failed: No text found.')
    expect(markup).toContain('Searching: <b>all documents</b>')
  })

  it('opens only a document that is ready', () => {
    const markup = render([aDocument('ready'), aDocument('busy', { status: 'importing' })])

    expect(markup).toContain('<button class="document-link">ready.pdf</button>')
    expect(markup).toContain('<button class="document-link" disabled="">busy.pdf</button>')
  })

  it('offers no upload or delete to a read-only key', () => {
    expect(render([aDocument('a')])).toMatch(/Upload<\/button>[\s\S]*aria-label="Delete a.pdf…"/)
    const markup = render([aDocument('a')], false)

    expect(markup).not.toContain('Upload')
    expect(markup).not.toContain('Delete')
  })

  it('takes no question while the library is empty', () => {
    const markup = render([])

    expect(markup).toContain('This library is empty. Drop')
    expect(markup).toMatch(/<textarea[^>]*disabled/)
  })
})
