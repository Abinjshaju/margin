import { useEffect, useState } from 'react'
import { fetchOriginal } from '../api'
import { describeError } from '../http'
import { openOriginal, type Original } from '../original'
import { endSessionOnRejectedKey } from '../session'
import type { Problem } from '../types'

type State = { original?: Original; problem?: Problem }

/** One version's file; without a version, the current one. */
export function useOriginal(apiKey: string, documentId: string, versionId: string | null, onRejectedKey: () => void): State {
  const [state, setState] = useState<State>({})

  useEffect(() => {
    setState({})
    return openOriginal((signal) => fetchOriginal(apiKey, documentId, versionId, signal), {
      onReady: (original) => setState({ original }),
      onError: (reason) => {
        if (endSessionOnRejectedKey(reason, onRejectedKey)) return
        setState({ problem: describeError(reason, 'The document could not be opened.') })
      },
    })
  }, [apiKey, documentId, versionId, onRejectedKey])

  return state
}
