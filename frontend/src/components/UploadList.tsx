import type { Upload } from '../hooks/useUploads'
import { ProblemDetail } from './ProblemDetail'

type Props = { uploads: Upload[]; onRetry: (upload: Upload) => void; onDismiss: (id: string) => void }

/** Files that are on their way, or were refused. */
export function UploadList({ uploads, onRetry, onDismiss }: Props) {
  if (uploads.length === 0) return null
  return (
    <ul className="upload-list" aria-label="Uploads">
      {uploads.map((upload) => (
        <li key={upload.id}>
          <strong>{upload.file.name}</strong>
          {upload.problem ? (
            <>
              <ProblemDetail className="upload-problem" problem={upload.problem} />
              {upload.problem.canRetry && <button className="quiet-button" onClick={() => onRetry(upload)}>Try again</button>}
              <button className="quiet-button" onClick={() => onDismiss(upload.id)}>Dismiss</button>
            </>
          ) : <span role="status">Uploading…</span>}
        </li>
      ))}
    </ul>
  )
}
