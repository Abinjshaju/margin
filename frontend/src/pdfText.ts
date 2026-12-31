const MIN_ITEM_LENGTH = 4
// Shorter items turn up inside unrelated words, so they must match whole words.
const PARTIAL_MATCH_LENGTH = 6

const normalize = (value: string) => value
  .normalize('NFKC')
  .replace(/[#*_`|>]/g, ' ')
  .replace(/\s+/g, ' ')
  .trim()
  .toLocaleLowerCase()

export const escapeHtml = (value: string) => value.replace(/[&<>"']/g, (character) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;',
}[character] ?? character))

const containsWholeWords = (text: string, phrase: string) => {
  const literal = phrase.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  return new RegExp(`(?<![\\p{L}\\p{N}])${literal}(?![\\p{L}\\p{N}])`, 'u').test(text)
}

/** A citation's snippet without the dots that mark it as cut. */
export const citedText = (snippet: string): string => snippet.replace(/^\.\.\.|\.\.\.$/g, '')

/** The highlight rule: whether a piece of the document belongs to the cited snippet. */
export function isCitedText(str: string, citationSnippet: string): boolean {
  const highlightedSnippet = normalize(citationSnippet)
  if (!highlightedSnippet) return false

  const item = normalize(str)
  if (item.length < MIN_ITEM_LENGTH) return false

  // PDF.js keeps the hyphen on a line-ending fragment, while citations use the
  // word joined by the reader. Match the fragment without its trailing hyphen.
  const joinedFragment = item.endsWith('-') ? item.slice(0, -1) : ''
  const matchesJoinedFragment = joinedFragment.length >= MIN_ITEM_LENGTH
    && highlightedSnippet.includes(joinedFragment)

  const distinctive = item.split(' ').filter((word) => word.length >= 5)
  const coverage = distinctive.length
    ? distinctive.filter((word) => highlightedSnippet.includes(word)).length / distinctive.length
    : 0

  const isCited = item.length < PARTIAL_MATCH_LENGTH
    ? containsWholeWords(highlightedSnippet, item)
    : highlightedSnippet.includes(item) || coverage >= 0.65

  return isCited || matchesJoinedFragment
}

/** A text file's line can be a whole paragraph, longer than the snippet cited from it. */
export function isCitedLine(line: string, citationSnippet: string): boolean {
  const snippet = normalize(citationSnippet)
  return snippet !== '' && (isCitedText(line, snippet) || normalize(line).includes(snippet))
}

export function renderPdfText(str: string, citationSnippet: string): string {
  const escapedText = escapeHtml(str)
  return isCitedText(str, citationSnippet)
    ? `<mark class="pdf-highlight">${escapedText}</mark>`
    : escapedText
}
