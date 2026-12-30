import { ChangeEvent, DragEvent, useRef, useState } from 'react'
import { FileText, LoaderCircle, LockKeyhole, Search, ShieldCheck, UploadCloud } from 'lucide-react'
import type { UploadProblem } from '../importing'
import { ProblemDetail } from './ProblemDetail'

type Props = {
  onUpload: (file: File) => void
  onRetry: () => void
  onSignOut: () => void
  busy: boolean
  status: string | null
  problem: UploadProblem | null
}

export function UploadScreen({ onUpload, onRetry, onSignOut, busy, status, problem }: Props) {
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)
  const accept = (file?: File) => { if (file) onUpload(file) }
  const onDrop = (event: DragEvent) => { event.preventDefault(); setDragging(false); accept(event.dataTransfer.files[0]) }
  const onChange = (event: ChangeEvent<HTMLInputElement>) => {
    accept(event.target.files?.[0])
    event.target.value = ''
  }

  return (
    <main className="upload-screen">
      <nav className="brand-bar">
        <a className="brand" href="/" aria-label="Margin home"><span>M</span> Margin</a>
        <div className="privacy-note">
          <LockKeyhole size={13} /> Private workspace
          <button className="quiet-button" onClick={onSignOut}>Use another key</button>
        </div>
      </nav>
      <div className="upload-layout">
        <section className="upload-intro">
          <span className="eyebrow"><span /> Document intelligence</span>
          <h1>Your document,<br /><i>with receipts.</i></h1>
          <p>Ask complex questions, follow every citation, and see the exact evidence highlighted in the original.</p>
          <div className="feature-row">
            <div><Search size={17} /><span><strong>Grounded search</strong>Hybrid retrieval finds exact terms and meaning.</span></div>
            <div><ShieldCheck size={17} /><span><strong>Visible evidence</strong>Every claim leads back to its source page.</span></div>
          </div>
        </section>
        <section
          className={`drop-zone ${dragging ? 'dragging' : ''}`}
          onDragOver={(event) => { event.preventDefault(); setDragging(true) }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
        >
          <input ref={inputRef} type="file" accept=".pdf,.txt,.md,application/pdf,text/plain,text/markdown" aria-label="Document file" onChange={onChange} hidden />
          <div className="paper-stack" aria-hidden="true"><span /><span /><FileText size={28} /></div>
          <h2>{busy ? 'Reading your document…' : 'Drop a document here'}</h2>
          <p role="status">{busy ? status ?? 'Uploading…' : 'or choose a file from your computer'}</p>
          <button onClick={() => inputRef.current?.click()} disabled={busy}>
            {busy ? <LoaderCircle className="spin" size={17} /> : <UploadCloud size={17} />}{busy ? 'Importing' : 'Choose file'}
          </button>
          <small>PDF, .txt or .md · Maximum 25 MB</small>
          {problem && <ProblemDetail className="upload-error" problem={problem} />}
          {problem?.canRetry && <button className="retry-button" onClick={onRetry}>Try again</button>}
        </section>
      </div>
      <footer className="upload-footer"><span>Built for answers you can verify.</span><span>React workspace · FastAPI engine</span></footer>
    </main>
  )
}
