import { FormEvent, useEffect, useRef, useState } from 'react'
import { ArrowUp, BookOpen, Check, LoaderCircle, RotateCcw, Sparkles } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Citation, DocumentInfo, Message } from '../types'
import { ProblemDetail } from './ProblemDetail'

type Props = {
  document: DocumentInfo
  messages: Message[]
  onAsk: (question: string) => Promise<void>
  onCitationClick: (citation: Citation) => void
  onNewDocument: () => void
  busy: boolean
}

const suggestions = [
  'What are the most important takeaways?',
  'Summarize the key numbers and metrics.',
  'What risks or limitations are mentioned?',
]

function AnswerContent({ content, citations, onCitationClick }: { content: string; citations: Citation[]; onCitationClick: (citation: Citation) => void }) {
  const markdown = content.replace(/\[(\d+(?:,\s*\d+)*)\]/g, (_, sourceIds: string) =>
    sourceIds
      .split(',')
      .map((sourceId) => sourceId.trim())
      .map((sourceId) => `[${sourceId}](#citation-${sourceId})`)
      .join(' '),
  )

  return (
    <div className="answer-copy">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => {
            const match = href?.match(/^#citation-(\d+)$/)
            if (!match) return <a href={href}>{children}</a>
            const sourceId = Number(match[1])
            const citation = citations.find((item) => item.source_id === sourceId)
            return (
              <button
                className="inline-citation"
                disabled={!citation}
                title={citation ? `Open source ${sourceId} on page ${citation.page}` : `Source ${sourceId}`}
                onClick={() => citation && onCitationClick(citation)}
              >
                {sourceId}
              </button>
            )
          },
        }}
      >
        {markdown}
      </ReactMarkdown>
    </div>
  )
}

export function ChatWorkspace({ document, messages, onAsk, onCitationClick, onNewDocument, busy }: Props) {
  const [question, setQuestion] = useState('')
  const endRef = useRef<HTMLDivElement>(null)
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [messages])

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    const value = question.trim()
    if (!value || busy) return
    setQuestion('')
    await onAsk(value)
  }

  return (
    <section className="chat-panel" aria-label="Ask your document">
      <header className="chat-header">
        <div><span className="eyebrow"><Sparkles size={12} /> Grounded answers</span><h1>Ask this document</h1></div>
        <button className="quiet-button" onClick={onNewDocument}><RotateCcw size={14} /> New document</button>
      </header>
      <div className="index-status">
        <span><Check size={13} /></span>
        <p><strong>Ready to search</strong>{document.passages} evidence passages across {document.pages ?? 1} pages</p>
      </div>
      <div className="conversation" aria-live="polite">
        {messages.length === 0 && (
          <div className="empty-conversation">
            <div className="empty-mark"><BookOpen size={22} /></div>
            <h2>Read less. Understand more.</h2>
            <p>Ask about facts, tables, themes, or conclusions. Every answer stays tied to visible evidence.</p>
            <div className="suggestions">{suggestions.map((suggestion) => <button key={suggestion} onClick={() => setQuestion(suggestion)}>{suggestion}</button>)}</div>
          </div>
        )}
        {messages.map((message) => (
          <article className={`message ${message.role}`} key={message.id}>
            <div className="message-label">{message.role === 'user' ? 'You' : 'Margin'}</div>
            {message.role === 'assistant' ? (
              <>
                <AnswerContent content={message.content} citations={message.citations} onCitationClick={onCitationClick} />
                {message.streaming && <span className="stream-caret" />}
                {message.problem && <ProblemDetail className="upload-error" problem={message.problem} />}
                {!!message.citations.length && !message.streaming && (
                  <div className="source-list"><span>Sources</span>{message.citations.map((citation) => (
                    <button key={citation.source_id} onClick={() => onCitationClick(citation)}>
                      <b>{citation.source_id}</b><span>Page {citation.page}</span>{citation.score != null && <em>{Math.round(citation.score * 100)}%</em>}
                    </button>
                  ))}</div>
                )}
              </>
            ) : <p>{message.content}</p>}
          </article>
        ))}
        <div ref={endRef} />
      </div>
      <form className="question-form" onSubmit={submit}>
        <textarea
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); event.currentTarget.form?.requestSubmit() }
          }}
          placeholder="Ask a question about this document…"
          rows={2}
          disabled={busy}
          aria-label="Question"
        />
        <div className="composer-footer"><span>Answers cite the uploaded document only</span><button disabled={!question.trim() || busy} aria-label="Send question">{busy ? <LoaderCircle className="spin" size={17} /> : <ArrowUp size={17} />}</button></div>
      </form>
    </section>
  )
}
