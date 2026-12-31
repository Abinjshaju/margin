import { FormEvent, useState } from 'react'
import { KeyRound, LoaderCircle, LockKeyhole } from 'lucide-react'
import { checkKey } from '../api'
import { ApiError, describeError } from '../http'
import { openSession } from '../session'
import type { Problem } from '../types'
import { ProblemDetail } from './ProblemDetail'

type Props = { notice: string | null; onAccepted: (key: string) => void }

export function KeyScreen({ notice, onAccepted }: Props) {
  const [key, setKey] = useState('')
  const [checking, setChecking] = useState(false)
  const [problem, setProblem] = useState<Problem | null>(notice ? { message: notice, requestId: null } : null)

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    const value = key.trim()
    if (!value || checking) return
    setChecking(true)
    setProblem(null)
    try {
      await openSession(value, checkKey)
      onAccepted(value)
    } catch (reason) {
      const described = describeError(reason, 'The key could not be checked.')
      const rejected = reason instanceof ApiError && reason.status === 401
      setProblem(rejected ? { ...described, message: 'That key was not accepted.' } : described)
      setChecking(false)
    }
  }

  return (
    <main className="upload-screen">
      <nav className="brand-bar">
        <a className="brand" href="/" aria-label="Margin home"><span>M</span> Margin</a>
        <div className="privacy-note"><LockKeyhole size={13} /> Private workspace</div>
      </nav>
      <div className="key-layout">
        <form className="drop-zone" onSubmit={submit}>
          <h2>Open your library</h2>
          <p>Enter the API key for the library you want to use. It is kept only until this tab closes.</p>
          <label htmlFor="api-key">API key</label>
          <input id="api-key" type="password" autoComplete="off" value={key} onChange={(event) => setKey(event.target.value)} />
          <button type="submit" disabled={checking || !key.trim()}>
            {checking ? <LoaderCircle className="spin" size={17} /> : <KeyRound size={17} />}{checking ? 'Checking…' : 'Use this key'}
          </button>
          {problem && <ProblemDetail className="upload-error" problem={problem} />}
        </form>
      </div>
    </main>
  )
}
