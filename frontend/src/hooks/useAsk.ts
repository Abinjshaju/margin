import { useEffect, useRef, useState } from 'react'
import { streamAnswer } from '../api'
import { ApiError, describeError } from '../http'
import { describeScope, type Scope } from '../scope'
import { endSessionOnRejectedKey } from '../session'
import type { Message, Problem } from '../types'
import { uuid } from '../uuid'

function askProblem(reason: unknown, scope: Scope): Problem {
  const problem = describeError(reason, 'The answer could not be generated.')
  if (scope.length > 0 && reason instanceof ApiError && reason.status === 404) {
    return { ...problem, message: 'A chosen document is no longer in the library. Choose again what to search.' }
  }
  return problem
}

export function useAsk(apiKey: string, onRejectedKey: () => void) {
  const [messages, setMessages] = useState<Message[]>([])
  const [asking, setAsking] = useState(false)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => () => abortRef.current?.abort(), [])

  const update = (id: string, change: (message: Message) => Partial<Message>) => {
    setMessages((current) => current.map((message) => (
      message.id === id ? { ...message, ...change(message) } : message
    )))
  }

  const ask = async (question: string, scope: Scope) => {
    if (asking) return
    const answerId = uuid()
    setMessages((current) => [
      ...current,
      { id: uuid(), role: 'user', content: question, citations: [], searched: describeScope(scope) },
      { id: answerId, role: 'assistant', content: '', citations: [], streaming: true },
    ])
    setAsking(true)
    const { signal } = (abortRef.current = new AbortController())
    try {
      await streamAnswer(apiKey, question, scope.map(({ id }) => id), {
        onCitations: (citations) => update(answerId, () => ({ citations })),
        onStatus: (status) => update(answerId, (message) => ({ status: { ...message.status, ...status } })),
        onDelta: (delta) => update(answerId, (message) => ({ content: message.content + delta })),
      }, signal)
      update(answerId, () => ({ streaming: false }))
    } catch (reason) {
      if (signal.aborted || endSessionOnRejectedKey(reason, onRejectedKey)) return
      update(answerId, () => ({ problem: askProblem(reason, scope), streaming: false }))
    } finally {
      if (!signal.aborted) setAsking(false)
    }
  }

  const reset = () => {
    abortRef.current?.abort()
    setMessages([])
    setAsking(false)
  }

  return { messages, asking, ask, reset }
}
