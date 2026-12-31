import { useState } from 'react'
import { useAsk } from '../hooks/useAsk'
import { useImport } from '../hooks/useImport'
import { describeJob } from '../importing'
import type { Citation } from '../types'
import { ChatWorkspace } from './ChatWorkspace'
import { PreviewPane } from './PreviewPane'
import { UploadScreen } from './UploadScreen'

type Props = { apiKey: string; onRejectedKey: () => void; onSignOut: () => void }

/** Everything loaded with one key. Unmounting it forgets all of it. */
export function DocumentSession({ apiKey, onRejectedKey, onSignOut }: Props) {
  const imported = useImport(apiKey, onRejectedKey)
  const { document } = imported
  const chat = useAsk(apiKey, document?.id ?? null, onRejectedKey)
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null)
  // Set by a citation from another version than the current one.
  const [citedVersion, setCitedVersion] = useState<string | null>(null)

  const showCitation = (citation: Citation) => {
    setCitedVersion(citation.version_id)
    setActiveCitation(citation)
  }

  const showCurrent = () => {
    setCitedVersion(null)
    setActiveCitation(null)
  }

  const reset = () => {
    chat.reset()
    imported.reset()
    showCurrent()
  }

  if (!document) {
    return (
      <UploadScreen
        onUpload={imported.upload}
        onRetry={imported.retry}
        onSignOut={onSignOut}
        busy={imported.busy}
        status={imported.job ? describeJob(imported.job) : null}
        problem={imported.problem}
      />
    )
  }

  return (
    <main className="workspace-shell">
      <header className="workspace-topbar">
        <button className="brand brand-button" onClick={reset}><span>M</span> Margin</button>
        <div className="workspace-title"><span /> Document workspace</div>
        <div className="connection-state"><button className="quiet-button" onClick={onSignOut}>Use another key</button></div>
      </header>
      <div className="workspace-grid">
        <PreviewPane
          apiKey={apiKey}
          document={document}
          versionId={citedVersion ?? document.version_id}
          activeCitation={activeCitation}
          onClearHighlight={() => setActiveCitation(null)}
          onShowCurrent={showCurrent}
          onRejectedKey={onRejectedKey}
        />
        <ChatWorkspace document={document} messages={chat.messages} onAsk={chat.ask} onCitationClick={showCitation} onNewDocument={reset} busy={chat.asking} />
      </div>
    </main>
  )
}
