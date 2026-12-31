import type { Citation } from './types'

export type PdfNavigationAction =
  | { type: 'jump'; page: number }
  | { type: 'clearCitation'; activeCitation: Citation | null }

export function resolveVisiblePage(navigationPage: number, activeCitation: Citation | null): number {
  return activeCitation?.page ?? navigationPage
}

export function pdfNavigationReducer(
  navigationPage: number,
  action: PdfNavigationAction,
): number {
  if (action.type === 'jump') return action.page
  return action.activeCitation ? action.activeCitation.page : navigationPage
}
