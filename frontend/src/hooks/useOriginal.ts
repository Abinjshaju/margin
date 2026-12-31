import { useEffect, useState } from 'react'
import { fetchOriginal } from '../api'
import { describeError } from '../http'
import { openOriginal, type Original } from '../original'
import { endSessionOnRejectedKey } from '../session'
import type { Problem } from '../types'

type State = { versionId: string; original?: Original; problem?: Problem }

export function useOriginal(apiKey: string, documentId: string, versionId: string, onRejectedKey: () => void) {
  const [state, setState] = useState<State | null>(null)

  useEffect(() => {
    setState(null)
    return openOriginal(versionId, (signal) => fetchOriginal(apiKey, documentId, versionId, signal), {
      onReady: (original) => setState({ versionId, original }),
      onError: (reason) => {
        if (endSessionOnRejectedKey(reason, onRejectedKey)) return
        setState({ versionId, problem: describeError(reason, 'The document could not be opened.') })
      },
    })
  }, [apiKey, documentId, versionId, onRejectedKey])

  // Until the effect runs for a new version, the state still belongs to the old one.
  return state?.versionId === versionId ? state : null
}
