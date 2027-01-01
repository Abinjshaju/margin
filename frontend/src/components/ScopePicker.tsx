import { useEffect, useRef, useState } from 'react'
import { ChevronDown } from 'lucide-react'
import { describeScope, MAX_SCOPE, toggleDocument, type Scope } from '../scope'
import type { DocumentInfo } from '../types'

export type ScopeControls = {
  scope: Scope
  /** The documents loaded so far; only finished ones can be chosen. */
  documents: DocumentInfo[]
  hasMore: boolean
  onLoadMore: () => void
  onChange: (scope: Scope) => void
}

/** Chooses which documents a question searches. */
export function ScopePicker({ scope, documents, hasMore, onLoadMore, onChange }: ScopeControls) {
  const [open, setOpen] = useState(false)
  const rootRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    const onPointerDown = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false)
    }
    const onKeyDown = (event: KeyboardEvent) => { if (event.key === 'Escape') setOpen(false) }
    window.addEventListener('pointerdown', onPointerDown)
    window.addEventListener('keydown', onKeyDown)
    return () => {
      window.removeEventListener('pointerdown', onPointerDown)
      window.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  const chosen = new Set(scope.map(({ id }) => id))
  return (
    <div className="scope-picker" ref={rootRef}>
      <button type="button" className="scope-button" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span>Searching: <b>{describeScope(scope)}</b></span><ChevronDown size={14} />
      </button>
      {open && (
        <div className="scope-options" role="group" aria-label="Documents to search">
          <label><input type="checkbox" checked={scope.length === 0} onChange={() => onChange([])} /><span>All documents</span></label>
          {documents.filter(({ status }) => status === 'ready').map((document) => (
            <label key={document.id}>
              <input
                type="checkbox"
                checked={chosen.has(document.id)}
                disabled={!chosen.has(document.id) && scope.length >= MAX_SCOPE}
                onChange={() => onChange(toggleDocument(scope, document))}
              />
              <span>{document.filename}</span>
            </label>
          ))}
          {hasMore && <button type="button" className="quiet-button" onClick={onLoadMore}>Show more documents</button>}
        </div>
      )}
    </div>
  )
}
