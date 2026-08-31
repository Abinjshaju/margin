const normalize = (value: string) => value
  .replace(/[#*_`|>]/g, ' ')
  .replace(/\s+/g, ' ')
  .trim()
  .toLocaleLowerCase()

export const escapeHtml = (value: string) => value.replace(/[&<>"']/g, (character) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;',
}[character] ?? character))

export function renderPdfText(str: string, citationSnippet: string): string {
  const escapedText = escapeHtml(str)
  const highlightedSnippet = normalize(citationSnippet)
  if (!highlightedSnippet) return escapedText

  const item = normalize(str)
  if (item.length < 6) return escapedText

  const distinctive = item.split(' ').filter((word) => word.length >= 5)
  const coverage = distinctive.length
    ? distinctive.filter((word) => highlightedSnippet.includes(word)).length / distinctive.length
    : 0

  return highlightedSnippet.includes(item) || coverage >= 0.65
    ? `<mark class="pdf-highlight">${escapedText}</mark>`
    : escapedText
}
