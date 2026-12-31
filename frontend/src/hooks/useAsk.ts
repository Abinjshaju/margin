import { useEffect, useRef, useState } from 'react'
import { streamAnswer } from '../api'
import { describeError } from '../http'
import { endSessionOnRejectedKey } from '../session'
import type { Message } from '../types'
import { uuid } from '../uuid'

export function useAsk(apiKey: string, documentId: string | null, onRejectedKey: () => void) {
  const [messages, setMessages] = useState<Message[]>([])
  const [asking, setAsking] = useState(false)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => () => abortRef.current?.abort(), [])

  const update = (id: string, change: (message: Message) => Partial<Message>) => {
    setMessages((current) => current.map((message) => (
      message.id === id ? { ...message, ...change(message) } : message
    )))
  }

  const ask = async (question: string) => {
    if (!documentId) return
    const answerId = uuid()
    setMessages((current) => [
      ...current,
      { id: uuid(), role: 'user', content: question, citations: [] },
      { id: answerId, role: 'assistant', content: '', citations: [], streaming: true },
    ])
    setAsking(true)
    const { signal } = (abortRef.current = new AbortController())
    try {
      await streamAnswer(apiKey, question, documentId, {
        onCitations: (citations) => update(answerId, () => ({ citations })),
        onDelta: (delta) => update(answerId, (message) => ({ content: message.content + delta })),
      }, signal)
      update(answerId, () => ({ streaming: false }))
    } catch (reason) {
      if (signal.aborted || endSessionOnRejectedKey(reason, onRejectedKey)) return
      const problem = describeError(reason, 'The answer could not be generated.')
      update(answerId, () => ({ problem, streaming: false }))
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
