import { useEffect, useMemo, useRef } from 'react'
import { BookOpen, RotateCcw, Sparkles } from 'lucide-react'
import ReactMarkdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { answerNotes } from '../answerNotes'
import type { Citation, Message } from '../types'
import { ProblemDetail } from './ProblemDetail'
import { QuestionForm } from './QuestionForm'
import type { ScopeControls } from './ScopePicker'

type Props = {
  messages: Message[]
  onAsk: (question: string) => void
  onCitationClick: (citation: Citation) => void
  onClear: () => void
  busy: boolean
  search: ScopeControls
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

  // Kept between renders: new components would replace the buttons and lose the keyboard focus.
  const components = useMemo<Components>(() => ({
    a: ({ href, children }) => {
      const match = href?.match(/^#citation-(\d+)$/)
      if (!match) return <a href={href}>{children}</a>
      const sourceId = Number(match[1])
      const citation = citations.find((item) => item.source_id === sourceId)
      return (
        <button
          className="inline-citation"
          disabled={!citation?.document_id}
          title={citation ? `Open ${citation.document}, page ${citation.page}` : `Source ${sourceId}`}
          onClick={() => citation && onCitationClick(citation)}
        >
          {sourceId}
        </button>
      )
    },
  }), [citations, onCitationClick])

  return (
    <div className="answer-copy">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={components}
      >
        {markdown}
      </ReactMarkdown>
    </div>
  )
}

export function ChatWorkspace({ messages, onAsk, onCitationClick, onClear, busy, search }: Props) {
  const endRef = useRef<HTMLDivElement>(null)
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [messages])

  return (
    <section className="chat-panel" aria-label="Ask your library">
      <header className="chat-header">
        <div><span className="eyebrow"><Sparkles size={12} /> Grounded answers</span><h1>Ask your library</h1></div>
        {messages.length > 0 && <button className="quiet-button" onClick={onClear}><RotateCcw size={14} /> Clear conversation</button>}
      </header>
      <div className="conversation" aria-live="polite">
        {messages.length === 0 && (
          <div className="empty-conversation">
            <div className="empty-mark"><BookOpen size={22} /></div>
            <h2>Read less. Understand more.</h2>
            <p>Ask about facts, tables, themes, or conclusions. Every answer stays tied to visible evidence.</p>
          </div>
        )}
        {messages.map((message) => (
          <article className={`message ${message.role}`} key={message.id}>
            <div className="message-label">{message.role === 'user' ? `You · ${message.searched ?? 'all documents'}` : 'Margin'}</div>
            {message.role === 'assistant' ? (
              <>
                <AnswerContent content={message.content} citations={message.citations} onCitationClick={onCitationClick} />
                {message.streaming && !message.content && (
                  <span className="answer-wait">{message.citations.length ? 'Writing the answer…' : 'Searching…'}</span>
                )}
                {message.streaming && <span className="stream-caret" />}
                {message.problem && <ProblemDetail className="upload-error" problem={message.problem} />}
                {!message.streaming && answerNotes(message.status).map((note) => (
                  <p className="answer-note" key={note}>{note}</p>
                ))}
                {!!message.citations.length && !message.streaming && (
                  <div className="source-list"><span>Sources</span>{message.citations.map((citation) => (
                    <button key={citation.source_id} disabled={!citation.document_id} onClick={() => onCitationClick(citation)}>
                      <b>{citation.source_id}</b><span className="source-name">{citation.document}</span><span>Page {citation.page}</span>
                    </button>
                  ))}</div>
                )}
              </>
            ) : <p>{message.content}</p>}
          </article>
        ))}
        <div ref={endRef} />
      </div>
      <QuestionForm onAsk={onAsk} busy={busy} suggestions={messages.length === 0 ? suggestions : []} search={search} />
    </section>
  )
}
