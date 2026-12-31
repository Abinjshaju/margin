import { FormEvent, useState } from 'react'
import { ArrowUp, LoaderCircle } from 'lucide-react'
import { ScopePicker, type ScopeControls } from './ScopePicker'

type Props = {
  onAsk: (question: string) => void
  busy: boolean
  /** Whether there is anything to ask about. */
  enabled?: boolean
  suggestions?: string[]
  search: ScopeControls
}

export function QuestionForm({ onAsk, busy, enabled = true, suggestions = [], search }: Props) {
  const [question, setQuestion] = useState('')
  const blocked = busy || !enabled

  const submit = (event: FormEvent) => {
    event.preventDefault()
    const value = question.trim()
    if (!value || blocked) return
    setQuestion('')
    onAsk(value)
  }

  return (
    <>
      {suggestions.length > 0 && (
        <div className="suggestions">
          {suggestions.map((suggestion) => <button key={suggestion} onClick={() => setQuestion(suggestion)}>{suggestion}</button>)}
        </div>
      )}
      <form className="question-form" onSubmit={submit}>
        <textarea
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); event.currentTarget.form?.requestSubmit() }
          }}
          placeholder={enabled ? 'Ask your library…' : 'Add a document to ask your first question'}
          maxLength={4000}
          rows={2}
          disabled={blocked}
          aria-label="Question"
        />
        <div className="composer-footer">
          <ScopePicker {...search} />
          <button className="send-button" disabled={!question.trim() || blocked} aria-label="Send question">
            {busy ? <LoaderCircle className="spin" size={17} /> : <ArrowUp size={17} />}
          </button>
        </div>
      </form>
    </>
  )
}
