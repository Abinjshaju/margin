// @vitest-environment jsdom
import { act, cleanup, configure, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../App'
import { aCitation, aDocument, aJob } from '../testData'
import { answerStream, deferred, json, page, settle, testServer, tick } from '../testServer'
import { LibrarySession } from './LibrarySession'

vi.mock('./PdfWorkspace', () => ({
  PdfWorkspace: ({ filename, activeCitation }: { filename: string; activeCitation: { page: number } | null }) => (
    <section aria-label="Document preview">{filename} · Page {activeCitation?.page ?? 1}</section>
  ),
}))

const nothing = () => undefined
// RTL's default async wrapper waits on a real timeout unless Jest is present.
configure({ asyncWrapper: async (callback) => {
  let result
  await act(async () => { result = await callback() })
  return result
} })
const importing = (id: string) => aDocument(id, { status: 'importing', latest_job: aJob({ document_id: id }) })
const button = (name: string | RegExp) => screen.getByRole('button', { name })
const row = (name: string) => within(button(name).closest('li')!)
let user: ReturnType<typeof userEvent.setup>

beforeEach(() => {
  vi.useFakeTimers()
  user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
  Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
  vi.stubGlobal('URL', class extends URL {
    static createObjectURL = vi.fn(() => 'blob:test')
    static revokeObjectURL = vi.fn()
  })
  sessionStorage.clear()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  Reflect.deleteProperty(HTMLElement.prototype, 'scrollIntoView')
})

async function start() {
  const view = render(<LibrarySession apiKey="test-key" onRejectedKey={nothing} onSignOut={nothing} />)
  await settle()
  return view
}

async function ask(question = 'What changed?') {
  await user.type(screen.getByRole('textbox', { name: 'Question' }), question)
  await user.click(button('Send question'))
  await settle()
}

async function back() {
  await user.click(screen.getAllByRole('button', { name: 'Back to the library' })[0])
}

async function chooseFiles(files: File[]) {
  // The picker filters extensions; dropping files must still validate all inputs.
  await act(async () => {
    screen.getByRole('main').dispatchEvent(Object.assign(new Event('drop', { bubbles: true }), {
      dataTransfer: { files },
    }))
  })
  await settle()
}

describe('library loading and polling', () => {
  it('shows the first load and then the library name, documents and ready state', async () => {
    const server = testServer()
    const pending = deferred<Response>()
    server.on('GET', '/v1/documents', () => pending.promise)
    render(<LibrarySession apiKey="test-key" onRejectedKey={nothing} onSignOut={nothing} />)
    expect(screen.getByRole('status').textContent).toBe('Loading…')
    pending.resolve(page([aDocument('guide')]))
    await settle()
    expect(screen.getByRole('heading', { name: 'Test library' })).toBeTruthy()
    expect(row('guide.pdf').getByText('Ready')).toBeTruthy()
    expect(row('guide.pdf').getByText('3 pages')).toBeTruthy()
    expect(screen.queryByText('Loading…')).toBeNull()
  })

  it.each(['ready', 'failed'] as const)('shows an import becoming %s and stops polling', async (status) => {
    const server = testServer([importing('guide')])
    server.on('GET', '/v1/documents', (url) => page(url.searchParams.has('status') ? [] : [importing('guide')]))
    server.on('GET', '/v1/documents/guide', () => json(aDocument('guide', {
      status, latest_job: aJob({ status, reason: { code: 'bad_file', message: 'Unreadable file' } }),
    })))
    await start()
    expect(row('guide.pdf').getByText('Reading the file…')).toBeTruthy()
    await tick()
    expect(row('guide.pdf').getByText(status === 'ready' ? 'Ready' : 'Failed: Unreadable file')).toBeTruthy()
    const count = server.calls('GET', '/v1/documents').length
    await tick(60000)
    expect(server.calls('GET', '/v1/documents')).toHaveLength(count)
  })

  it('aborts a poll on unmount and schedules no more requests', async () => {
    const server = testServer([importing('guide')])
    const pending = deferred<Response>()
    server.on('GET', '/v1/documents', (url) => url.searchParams.has('status') ? pending.promise : page([importing('guide')]))
    const view = await start()
    await tick()
    const signal = server.calls('GET', '/v1/documents')[1][1]!.signal!
    view.unmount()
    expect(signal.aborted).toBe(true)
    pending.resolve(page([importing('guide')]))
    await settle()
    await tick(60000)
    expect(server.calls('GET', '/v1/documents')).toHaveLength(2)
  })

  it('cancels the scheduled poll when leaving before its timer fires', async () => {
    const server = testServer([importing('guide')])
    const view = await start()
    view.unmount()
    await tick(60000)
    expect(server.calls('GET', '/v1/documents')).toHaveLength(1)
  })

  it('does not restore a deleted document when an in-flight poll finishes', async () => {
    const server = testServer([importing('guide'), importing('other')])
    const pending = deferred<Response>()
    let polls = 0
    server.on('GET', '/v1/documents', (url) => {
      if (url.searchParams.has('status') && polls++ === 0) return pending.promise
      return page([importing('guide'), importing('other')])
    })
    server.on('DELETE', '/v1/documents/guide', () => new Response(null, { status: 204 }))
    const view = await start()
    await tick()
    await user.click(button('Delete guide.pdf…'))
    await user.click(button('Delete'))
    await settle()
    expect(screen.queryByRole('button', { name: 'guide.pdf' })).toBeNull()
    pending.resolve(page([importing('guide'), importing('other')]))
    await settle()
    await tick()
    expect(screen.queryByRole('button', { name: 'guide.pdf' })).toBeNull()
    expect(button('other.pdf')).toBeTruthy()
    view.unmount()
  })

  it('appends the next page once without duplicating overlapping documents', async () => {
    const server = testServer()
    server.on('GET', '/v1/documents', (url) => url.searchParams.has('cursor')
      ? page([aDocument('guide'), aDocument('other')])
      : page([aDocument('guide')], 'older-page'))
    await start()
    await user.click(button('Show more documents'))
    await settle()
    expect(screen.getAllByRole('button', { name: 'guide.pdf' })).toHaveLength(1)
    expect(button('other.pdf')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Show more documents' })).toBeNull()
    expect(String(server.calls('GET', '/v1/documents')[1][0])).toContain('cursor=older-page')
  })

  it.each(['load', 'poll'])('ends the session on a 401 during %s', async (phase) => {
    const server = testServer([importing('guide')])
    server.on('GET', '/v1/documents', (url) => phase === 'load' || url.searchParams.has('status')
      ? json({ message: 'Rejected' }, 401) : page([importing('guide')]))
    sessionStorage.setItem('margin.apiKey', 'test-key')
    render(<App />)
    await settle()
    if (phase === 'poll') await tick()
    expect(screen.getByText('Your key is no longer accepted. Enter it again or use another one.')).toBeTruthy()
    expect(sessionStorage.getItem('margin.apiKey')).toBeNull()
    expect(screen.queryByRole('heading', { name: 'Test library' })).toBeNull()
    const count = server.calls('GET', '/v1/documents').length
    await tick(60000)
    expect(server.calls('GET', '/v1/documents')).toHaveLength(count)
  })

  it('keeps a transient polling failure quiet and tries again', async () => {
    const server = testServer()
    let polls = 0
    server.on('GET', '/v1/documents', (url) => {
      if (!url.searchParams.has('status')) return page([importing('guide')])
      polls += 1
      return polls === 1 ? json({ message: 'Temporary outage' }, 503) : page([])
    })
    server.on('GET', '/v1/documents/guide', () => json(aDocument('guide')))
    await start()
    await tick()
    expect(screen.queryByText('Temporary outage')).toBeNull()
    expect(row('guide.pdf').getByText('Reading the file…')).toBeTruthy()
    await tick()
    expect(row('guide.pdf').getByText('Ready')).toBeTruthy()
    expect(polls).toBe(2)
  })
})

describe('upload queue', () => {
  it('sends multiple files one after another and adds accepted documents', async () => {
    const server = testServer([])
    const pending = deferred<Response>()
    server.on('POST', '/v1/documents', (_url, init) => {
      const name = ((init.body as FormData).get('file') as File).name
      return name === 'first.pdf' ? pending.promise : json({ document: aDocument('second'), job: aJob() })
    })
    await start()
    await user.upload(screen.getByLabelText('Files to upload'), [new File(['a'], 'first.pdf'), new File(['b'], 'second.pdf')])
    await settle()
    expect(server.calls('POST', '/v1/documents')).toHaveLength(1)
    expect(within(screen.getByRole('list', { name: 'Uploads' })).getAllByRole('status')).toHaveLength(2)
    pending.resolve(json({ document: aDocument('first'), job: aJob() }))
    await settle()
    expect(server.calls('POST', '/v1/documents').map(([, init]) => ((init!.body as FormData).get('file') as File).name)).toEqual(['first.pdf', 'second.pdf'])
    expect(button('first.pdf')).toBeTruthy()
    expect(button('second.pdf')).toBeTruthy()
    expect(screen.queryByRole('list', { name: 'Uploads' })).toBeNull()
  })

  it('names rejected types and sizes and never sends them', async () => {
    const server = testServer([])
    await start()
    const large = new File(['x'], 'large.pdf')
    Object.defineProperty(large, 'size', { value: 25 * 1024 * 1024 + 1 })
    await chooseFiles([new File(['x'], 'photo.png'), large])
    const uploads = within(screen.getByRole('list', { name: 'Uploads' }))
    expect(uploads.getByText('photo.png').closest('li')!.textContent).toContain('Please choose a PDF, .txt or .md file.')
    expect(uploads.getByText('large.pdf').closest('li')!.textContent).toContain('That file is larger than the 25 MB limit.')
    expect(server.calls('POST', '/v1/documents')).toHaveLength(0)
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull()
  })

  it('continues after a failure and retries with the same Idempotency-Key', async () => {
    const server = testServer([])
    let attempts = 0
    server.on('POST', '/v1/documents', (_url, init) => {
      const name = ((init.body as FormData).get('file') as File).name
      if (name === 'first.pdf' && attempts++ === 0) return json({ message: 'Server busy' }, 503)
      return json({ document: aDocument(name.replace('.pdf', '')), job: aJob() })
    })
    await start()
    await chooseFiles([new File(['a'], 'first.pdf'), new File(['b'], 'second.pdf')])
    expect(screen.getByText('Server busy')).toBeTruthy()
    expect(button('second.pdf')).toBeTruthy()
    expect(server.calls('POST', '/v1/documents')).toHaveLength(2)
    await user.click(button('Try again'))
    await settle()
    const requests = server.calls('POST', '/v1/documents')
    const keys = requests.map(([, init]) => new Headers(init!.headers).get('Idempotency-Key'))
    expect(keys[0]).toBeTruthy()
    expect(keys[2]).toBe(keys[0])
    expect(keys[1]).not.toBe(keys[0])
    expect(button('first.pdf')).toBeTruthy()
    expect(screen.queryByRole('list', { name: 'Uploads' })).toBeNull()
  })

  it('leaving the session aborts the active upload and stops queued files', async () => {
    const server = testServer([])
    const pending = deferred<Response>()
    server.on('POST', '/v1/documents', () => pending.promise)
    sessionStorage.setItem('margin.apiKey', 'test-key')
    render(<App />)
    await settle()
    await chooseFiles([new File(['a'], 'first.pdf'), new File(['b'], 'second.pdf')])
    const signal = server.calls('POST', '/v1/documents')[0][1]!.signal!
    await user.click(button('Use another key'))
    expect(signal.aborted).toBe(true)
    pending.resolve(json({ document: aDocument('first'), job: aJob() }))
    await settle()
    expect(server.calls('POST', '/v1/documents')).toHaveLength(1)
    expect(screen.queryByRole('button', { name: 'first.pdf' })).toBeNull()
  })
})

describe('answers and scope', () => {
  it('keeps receiving text and sources while the reader visits the library', async () => {
    const server = testServer()
    const stream = answerStream()
    server.on('POST', '/v1/answers', (_url, init) => stream.response(init.signal))
    await start()
    await ask()
    expect(screen.getByText('Searching…')).toBeTruthy()
    await act(async () => { stream.send('citations', [aCitation()]); stream.send('delta', { text: 'First' }) })
    expect(screen.getByText('First')).toBeTruthy()
    await back()
    await act(async () => { stream.send('delta', { text: ' and last [1].' }); stream.finish() })
    await settle()
    expect(server.calls('POST', '/v1/answers')[0][1]!.signal!.aborted).toBe(false)
    await user.click(button('Conversation'))
    expect(screen.getByText('First and last', { exact: false })).toBeTruthy()
    expect(button(/handbook.pdf.*Page 2/)).toBeTruthy()
    expect(screen.queryByText('Searching…')).toBeNull()
  })

  it('clears the conversation, aborts its stream and allows a new question', async () => {
    const server = testServer()
    const stream = answerStream()
    server.on('POST', '/v1/answers', (_url, init) => stream.response(init.signal))
    await start()
    await ask()
    await user.click(button('Clear conversation'))
    await settle()
    expect(server.calls('POST', '/v1/answers')[0][1]!.signal!.aborted).toBe(true)
    expect(screen.queryByText('What changed?')).toBeNull()
    expect(screen.getByRole('heading', { name: 'Read less. Understand more.' })).toBeTruthy()
    const next = answerStream()
    server.on('POST', '/v1/answers', (_url, init) => next.response(init.signal))
    await ask('Another question')
    expect(server.calls('POST', '/v1/answers')).toHaveLength(2)
    await act(async () => { next.finish() })
  })

  it('explains a 404 for a chosen document', async () => {
    const server = testServer()
    server.on('POST', '/v1/answers', () => json({ message: 'Missing' }, 404))
    await start()
    await user.click(button('guide.pdf'))
    await ask()
    expect(screen.getByText('A chosen document is no longer in the library. Choose again what to search.')).toBeTruthy()
  })

})

describe('search scope', () => {
  it('keeps the visible scope and request in agreement when opening, choosing and deleting', async () => {
    const server = testServer([aDocument('guide'), aDocument('other')])
    server.on('POST', '/v1/answers', () => {
      const stream = answerStream()
      stream.finish()
      return stream.response()
    })
    server.on('DELETE', '/v1/documents/guide', () => new Response(null, { status: 204 }))
    await start()
    expect(button('Searching: all documents')).toBeTruthy()
    await ask('Whole library')
    expect(JSON.parse(server.calls('POST', '/v1/answers')[0][1]!.body as string)).not.toHaveProperty('document_ids')
    await back()
    await user.click(button('guide.pdf'))
    expect(button('Searching: guide.pdf')).toBeTruthy()
    await ask('Only guide')
    expect(JSON.parse(server.calls('POST', '/v1/answers')[1][1]!.body as string).document_ids).toEqual(['guide'])
    expect(screen.getByText('You · guide.pdf')).toBeTruthy()
    await user.click(button('Searching: guide.pdf'))
    await user.click(screen.getByRole('checkbox', { name: 'other.pdf' }))
    expect(button('Searching: 2 documents')).toBeTruthy()
    await user.keyboard('{Escape}')
    await ask('Both documents')
    expect(JSON.parse(server.calls('POST', '/v1/answers')[2][1]!.body as string).document_ids).toEqual(['guide', 'other'])
    await user.click(button('Searching: 2 documents'))
    await user.click(screen.getByRole('checkbox', { name: 'other.pdf' }))
    await user.keyboard('{Escape}')
    await back()
    await user.click(button('Delete guide.pdf…'))
    await user.click(button('Delete'))
    await settle()
    expect(button('Searching: all documents')).toBeTruthy()
    await ask('Remaining library')
    const bodies = server.calls('POST', '/v1/answers').map(([, init]) => JSON.parse(init!.body as string))
    expect(bodies[3]).not.toHaveProperty('document_ids')
    expect(bodies.every((body) => body.document_ids === undefined || body.document_ids.length > 0)).toBe(true)
  })
})

describe('citation navigation', () => {
  it('opens the cited version, swaps documents and keeps keyboard focus while streaming', async () => {
    const server = testServer()
    const stream = answerStream()
    server.on('POST', '/v1/answers', (_url, init) => stream.response(init.signal))
    await start()
    await ask()
    await act(async () => {
      stream.send('citations', [aCitation({ version_id: 'old-version' }), aCitation({ source_id: 2, document: 'report.pdf', document_id: 'report', version_id: 'report-old', page: 7 })])
      stream.send('delta', { text: 'Evidence [1] and [2].' })
    })
    const first = button('1')
    first.focus()
    await user.keyboard('{Enter}')
    await settle()
    expect(document.activeElement).toBe(first)
    expect(screen.getByRole('region', { name: 'Document preview' }).textContent).toBe('handbook.pdf · Page 2')
    expect(String(server.calls('GET', '/v1/documents/doc-1/file')[0][0])).toContain('version_id=old-version')
    await act(async () => { stream.send('delta', { text: ' More evidence.' }) })
    expect(document.activeElement).toBe(first)
    await user.tab()
    expect(document.activeElement).toBe(button('2'))
    const second = button('2')
    await user.keyboard('{Enter}')
    await settle()
    expect(document.activeElement).toBe(second)
    expect(screen.getByRole('region', { name: 'Document preview' }).textContent).toBe('report.pdf · Page 7')
    expect(String(server.calls('GET', '/v1/documents/report/file')[0][0])).toContain('version_id=report-old')
    await act(async () => { stream.finish() })
    expect(document.activeElement).toBe(second)
  })
})

describe('library controls', () => {
  it('closes the scope picker on Escape and outside pointer clicks', async () => {
    testServer()
    await start()
    await user.click(button('Searching: all documents'))
    expect(screen.getByRole('group', { name: 'Documents to search' })).toBeTruthy()
    await user.keyboard('{Escape}')
    expect(screen.queryByRole('group', { name: 'Documents to search' })).toBeNull()
    expect(button('Searching: all documents').getAttribute('aria-expanded')).toBe('false')
    await user.click(button('Searching: all documents'))
    await user.click(screen.getByRole('heading', { name: 'Test library' }))
    expect(screen.queryByRole('group', { name: 'Documents to search' })).toBeNull()
    expect(button('Searching: all documents').getAttribute('aria-expanded')).toBe('false')
  })

  it('asks before deleting and Cancel sends no delete request', async () => {
    const server = testServer()
    server.on('DELETE', '/v1/documents/guide', () => new Response(null, { status: 204 }))
    await start()
    await user.click(button('Delete guide.pdf…'))
    expect(screen.getByRole('group', { name: 'Delete guide.pdf?' })).toBeTruthy()
    expect(server.calls('DELETE', '/v1/documents/guide')).toHaveLength(0)
    await user.click(button('Cancel'))
    expect(screen.queryByRole('group', { name: 'Delete guide.pdf?' })).toBeNull()
    expect(button('guide.pdf')).toBeTruthy()
    expect(server.calls('DELETE', '/v1/documents/guide')).toHaveLength(0)
    await user.click(button('Delete guide.pdf…'))
    await user.click(button('Delete'))
    await settle()
    expect(server.calls('DELETE', '/v1/documents/guide')).toHaveLength(1)
    expect(screen.queryByRole('button', { name: 'guide.pdf' })).toBeNull()
  })
})
