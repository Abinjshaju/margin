import { useCallback, useState } from 'react'
import { LibrarySession } from './components/LibrarySession'
import { KeyScreen } from './components/KeyScreen'
import { clearKey, readKey } from './session'

const REJECTED_NOTICE = 'Your key is no longer accepted. Enter it again or use another one.'

export default function App() {
  const [apiKey, setApiKey] = useState(readKey)
  const [notice, setNotice] = useState<string | null>(null)

  const onRejectedKey = useCallback(() => {
    setNotice(REJECTED_NOTICE)
    setApiKey(null)
  }, [])

  const signOut = () => {
    clearKey()
    setNotice(null)
    setApiKey(null)
  }

  if (!apiKey) return <KeyScreen notice={notice} onAccepted={setApiKey} />
  return <LibrarySession apiKey={apiKey} onRejectedKey={onRejectedKey} onSignOut={signOut} />
}
