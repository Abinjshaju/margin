import type { Citation } from './types'

export function resolveVisiblePage(navigationPage: number, activeCitation: Citation | null): number {
  return activeCitation?.page ?? navigationPage
}

export function pageAfterClearHighlight(
  navigationPage: number,
  activeCitation: Citation | null,
): number {
  return activeCitation ? activeCitation.page : navigationPage
}
