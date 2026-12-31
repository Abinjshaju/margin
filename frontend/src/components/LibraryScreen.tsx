import { ChangeEvent, DragEvent, useRef, useState } from 'react'
import { MessageSquareText, RefreshCw, UploadCloud } from 'lucide-react'
import type { Upload } from '../hooks/useUploads'
import type { DocumentInfo, LibraryInfo, Problem } from '../types'
import { DocumentRow } from './DocumentRow'
import { ProblemDetail } from './ProblemDetail'
import { QuestionForm } from './QuestionForm'
import type { ScopeControls } from './ScopePicker'
import { UploadList } from './UploadList'

type Props = {
  library: LibraryInfo | null
  loading: boolean
  problem: Problem | null
  search: ScopeControls
  asking: boolean
  hasConversation: boolean
  uploads: Upload[]
  onAsk: (question: string) => void
  onUpload: (files: File[]) => void
  onRetryUpload: (upload: Upload) => void
  onDismissUpload: (id: string) => void
  onOpen: (document: DocumentInfo) => void
  onDelete: (document: DocumentInfo) => Promise<boolean>
  onReload: () => void
  onShowConversation: () => void
  onSignOut: () => void
}

export function LibraryScreen(props: Props) {
  const { library, loading, problem, search, uploads } = props
  const { documents, hasMore } = search
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)
  const canWrite = library?.can_write ?? false

  const onChoose = (event: ChangeEvent<HTMLInputElement>) => {
    props.onUpload(Array.from(event.target.files ?? []))
    event.target.value = '' // The same file can be chosen again.
  }
  const onDragLeave = (event: DragEvent) => {
    if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false)
  }
  const onDrop = (event: DragEvent) => {
    event.preventDefault() // Otherwise the browser leaves the page to show the file.
    setDragging(false)
    if (canWrite) props.onUpload(Array.from(event.dataTransfer.files))
  }

  return (
    <main
      className={`library-screen ${dragging && canWrite ? 'dragging' : ''}`}
      onDragOver={(event) => { event.preventDefault(); setDragging(true) }}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      <header className="library-bar">
        <span className="brand"><span>M</span> Margin</span>
        <div>
          {props.hasConversation && (
            <button className="quiet-button" onClick={props.onShowConversation}><MessageSquareText size={14} /> Conversation</button>
          )}
          <button className="quiet-button" onClick={props.onSignOut}>Use another key</button>
        </div>
      </header>
      <div className="library-content">
        <h1>{library?.name ?? 'Library'}</h1>
        <QuestionForm onAsk={props.onAsk} busy={props.asking} enabled={documents.length > 0} search={search} />
        <section aria-labelledby="documents-heading">
          <div className="library-heading">
            <h2 id="documents-heading">Documents</h2>
            <button className="quiet-button" disabled={loading} onClick={props.onReload}><RefreshCw size={13} /> Refresh</button>
            {canWrite && (
              <>
                <input ref={inputRef} type="file" multiple hidden accept=".pdf,.txt,.md,application/pdf,text/plain,text/markdown" aria-label="Files to upload" onChange={onChoose} />
                <button className="primary-button" onClick={() => inputRef.current?.click()}><UploadCloud size={15} /> Upload</button>
              </>
            )}
          </div>
          {problem && <ProblemDetail className="library-problem" problem={problem} />}
          <UploadList uploads={uploads} onRetry={props.onRetryUpload} onDismiss={props.onDismissUpload} />
          {documents.length > 0 && (
            <ul className="document-list">
              {documents.map((document) => (
                <DocumentRow
                  key={document.id}
                  document={document}
                  canDelete={canWrite}
                  onOpen={() => props.onOpen(document)}
                  onDelete={() => props.onDelete(document)}
                />
              ))}
            </ul>
          )}
          {library && !loading && documents.length === 0 && (
            <p className="library-empty">
              {canWrite
                ? 'This library is empty. Drop PDF, .txt or .md files here, up to 25 MB each.'
                : 'This library is empty, and this key can only read.'}
            </p>
          )}
          {loading && <p className="library-empty" role="status">Loading…</p>}
          {hasMore && !loading && <button className="quiet-button load-more" onClick={search.onLoadMore}>Show more documents</button>}
        </section>
      </div>
    </main>
  )
}
