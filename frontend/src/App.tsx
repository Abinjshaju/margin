import { useEffect, useRef, useState } from 'react'
import { ChatWorkspace } from './components/ChatWorkspace'
import { PdfWorkspace } from './components/PdfWorkspace'
import { UploadScreen } from './components/UploadScreen'
import { streamAnswer, uploadDocument } from './api'
import type { Citation, Message, UploadResult } from './types'

export default function App() {
  const [document, setDocument] = useState<UploadResult | null>(null)
  const [fileUrl, setFileUrl] = useState('')
  const [messages, setMessages] = useState<Message[]>([])
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null)
  const [uploading, setUploading] = useState(false)
  const [asking, setAsking] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => () => { if (fileUrl) URL.revokeObjectURL(fileUrl); abortRef.current?.abort() }, [fileUrl])

  const handleUpload = async (file: File) => {
    if (file.type !== 'application/pdf' && !file.name.toLowerCase().endsWith('.pdf')) { setError('Please choose a PDF document.'); return }
    if (file.size > 25 * 1024 * 1024) { setError('That PDF is larger than the 25 MB limit.'); return }
    setUploading(true)
    setError(null)
    try {
      const result = await uploadDocument(file)
      setDocument(result)
      setFileUrl(URL.createObjectURL(file))
      setMessages([])
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The document could not be uploaded.')
    } finally { setUploading(false) }
  }

  const handleAsk = async (question: string) => {
    if (!document) return
    const userMessage: Message = { id: crypto.randomUUID(), role: 'user', content: question, citations: [] }
    const answerId = crypto.randomUUID()
    const answer: Message = { id: answerId, role: 'assistant', content: '', citations: [], streaming: true }
    setMessages((current) => [...current, userMessage, answer])
    setAsking(true)
    const controller = new AbortController()
    abortRef.current = controller
    try {
      await streamAnswer(question, document.document_id, {
        onCitations: (citations) => setMessages((current) => current.map((message) => message.id === answerId ? { ...message, citations } : message)),
        onDelta: (delta) => setMessages((current) => current.map((message) => message.id === answerId ? { ...message, content: message.content + delta } : message)),
      }, controller.signal)
      setMessages((current) => current.map((message) => message.id === answerId ? { ...message, streaming: false } : message))
    } catch (reason) {
      if (!controller.signal.aborted) {
        const message = reason instanceof Error ? reason.message : 'The answer could not be generated.'
        setMessages((current) => current.map((item) => item.id === answerId ? { ...item, content: `I ran into a problem: ${message}`, streaming: false } : item))
      }
    } finally { setAsking(false); abortRef.current = null }
  }

  const reset = () => {
    abortRef.current?.abort()
    if (fileUrl) URL.revokeObjectURL(fileUrl)
    setDocument(null); setFileUrl(''); setMessages([]); setActiveCitation(null); setError(null)
  }

  if (!document || !fileUrl) return <UploadScreen onUpload={handleUpload} busy={uploading} error={error} />

  return (
    <main className="workspace-shell">
      <header className="workspace-topbar">
        <button className="brand brand-button" onClick={reset}><span>M</span> Margin</button>
        <div className="workspace-title"><span /> Document workspace</div>
        <div className="connection-state"><i /> API workspace</div>
      </header>
      <div className="workspace-grid">
        <PdfWorkspace fileUrl={fileUrl} filename={document.filename} activeCitation={activeCitation} onClearHighlight={() => setActiveCitation(null)} />
        <ChatWorkspace document={document} messages={messages} onAsk={handleAsk} onCitationClick={setActiveCitation} onNewDocument={reset} busy={asking} />
      </div>
    </main>
  )
}
