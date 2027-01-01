import type { AnswerStatus } from './types'

/** What the reader should know before relying on an answer, most important first. */
export function answerNotes(status: Partial<AnswerStatus> = {}): string[] {
  const notes: string[] = []
  if (status.grounded === false) notes.push('A second check could not find every statement in the sources.')
  if (status.invalid_citations?.length) {
    const numbers = status.invalid_citations.map((number) => `[${number}]`).join(', ')
    notes.push(`The answer cites ${numbers}, which is not among its sources.`)
  }
  if (status.keyword_only) notes.push('Search by meaning was unavailable, so only matching words were found.')
  if (status.cached === 'exact') notes.push('This question was answered before, and the library has not changed since.')
  if (status.cached === 'similar') notes.push('This is the stored answer to a very similar question.')
  return notes
}
