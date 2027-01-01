import { useCallback, useState } from 'react'
import { useAsk } from '../hooks/useAsk'
import { useLibrary } from '../hooks/useLibrary'
import { useUploads } from '../hooks/useUploads'
import { withoutDocument, type Scope } from '../scope'
import type { Citation, DocumentInfo, OpenedDocument } from '../types'
import { ChatWorkspace } from './ChatWorkspace'
import { LibraryScreen } from './LibraryScreen'
import { PreviewPane } from './PreviewPane'

type Props = { apiKey: string; onRejectedKey: () => void; onSignOut: () => void }

/** Everything loaded with one key. Unmounting it forgets all of it. */
export function LibrarySession({ apiKey, onRejectedKey, onSignOut }: Props) {
  const library = useLibrary(apiKey, onRejectedKey)
  const uploads = useUploads(apiKey, library.add, onRejectedKey)
  const chat = useAsk(apiKey, onRejectedKey)
  const [scope, setScope] = useState<Scope>([])
  const [view, setView] = useState<'library' | 'workspace'>('library')
  const [opened, setOpened] = useState<OpenedDocument | null>(null)
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null)

  const search = {
    scope,
    documents: library.documents,
    hasMore: library.hasMore,
    onLoadMore: library.loadMore,
    onChange: setScope,
  }

  const ask = (question: string) => {
    setView('workspace')
    void chat.ask(question, scope)
  }

  /** Opening a document also limits questions to it, until something else is chosen. */
  const openDocument = ({ id, filename, version_id }: DocumentInfo) => {
    setOpened({ id, filename, versionId: version_id })
    setActiveCitation(null)
    setScope([{ id, filename }])
    setView('workspace')
  }

  const showCitation = useCallback((citation: Citation) => {
    if (!citation.document_id) return
    // The cited version, which may be older than the current one.
    setOpened({ id: citation.document_id, filename: citation.document, versionId: citation.version_id })
    setActiveCitation(citation)
  }, [])

  const showCurrentVersion = () => {
    setOpened((current) => current && { ...current, versionId: null })
    setActiveCitation(null)
  }

  const deleteDocument = async ({ id }: DocumentInfo) => {
    const deleted = await library.remove(id)
    if (deleted) {
      setScope((current) => withoutDocument(current, id))
      setOpened((current) => (current?.id === id ? null : current))
      setActiveCitation((current) => (current?.document_id === id ? null : current))
    }
    return deleted
  }

  if (view === 'library') {
    return (
      <LibraryScreen
        library={library.info}
        loading={library.loading}
        problem={library.problem}
        search={search}
        asking={chat.asking}
        hasConversation={chat.messages.length > 0}
        uploads={uploads.uploads}
        onAsk={ask}
        onUpload={uploads.add}
        onRetryUpload={uploads.retry}
        onDismissUpload={uploads.dismiss}
        onOpen={openDocument}
        onDelete={deleteDocument}
        onReload={library.load}
        onShowConversation={() => setView('workspace')}
        onSignOut={onSignOut}
      />
    )
  }

  return (
    <main className="workspace-shell">
      <header className="workspace-topbar">
        <button className="brand brand-button" onClick={() => setView('library')} aria-label="Back to the library"><span>M</span> Margin</button>
        <div className="workspace-title"><span /> {library.info?.name ?? 'Library'}</div>
        <div className="connection-state"><button className="quiet-button" onClick={() => setView('library')}>Back to the library</button></div>
      </header>
      <div className="workspace-grid">
        <PreviewPane
          apiKey={apiKey}
          opened={opened}
          activeCitation={activeCitation}
          onClearHighlight={() => setActiveCitation(null)}
          onShowCurrent={showCurrentVersion}
          onRejectedKey={onRejectedKey}
        />
        <ChatWorkspace messages={chat.messages} onAsk={ask} onCitationClick={showCitation} onClear={chat.reset} busy={chat.asking} search={search} />
      </div>
    </main>
  )
}
