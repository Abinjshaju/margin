import { useState } from 'react'
import { Trash2 } from 'lucide-react'
import { describePages, describeStatus } from '../library'
import type { DocumentInfo } from '../types'

type Props = {
  document: DocumentInfo
  canDelete: boolean
  onOpen: () => void
  onDelete: () => Promise<boolean>
}

export function DocumentRow({ document, canDelete, onOpen, onDelete }: Props) {
  const [confirming, setConfirming] = useState(false)
  const [deleting, setDeleting] = useState(false)

  const confirm = async () => {
    setDeleting(true)
    // A deleted document takes this row with it.
    if (!(await onDelete())) {
      setDeleting(false)
      setConfirming(false)
    }
  }

  return (
    <li className="document-row">
      <button className="document-link" disabled={document.status !== 'ready'} onClick={onOpen}>{document.filename}</button>
      <span className="document-pages">{describePages(document)}</span>
      <span className={`document-status ${document.status}`}>{describeStatus(document)}</span>
      {canDelete && !confirming && (
        <button className="row-menu" aria-label={`Delete ${document.filename}…`} title="Delete" onClick={() => setConfirming(true)}>
          <Trash2 size={15} />
        </button>
      )}
      {confirming && (
        <div className="delete-confirm" role="group" aria-label={`Delete ${document.filename}?`}>
          <span>Delete this document for good?</span>
          <button className="quiet-button danger" disabled={deleting} onClick={confirm}>{deleting ? 'Deleting…' : 'Delete'}</button>
          <button className="quiet-button" disabled={deleting} autoFocus onClick={() => setConfirming(false)}>Cancel</button>
        </div>
      )}
    </li>
  )
}
