import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { renderPdfText } from './pdfText'

// Written and checked by tests/reading/test_pdf.py from the reader's own output.
type Citation = { file: string; page: number; kind: string; fact: string; snippet: string }

type PdfTextItem = { str: string }
type PdfPage = {
  getTextContent: () => Promise<{ items: Array<PdfTextItem | { type?: string }> }>
}
type PdfDocument = {
  getPage: (pageNumber: number) => Promise<PdfPage>
  destroy: () => Promise<void>
}
type PdfjsModule = {
  getDocument: (options: { data: Uint8Array; verbosity: number }) => {
    promise: Promise<PdfDocument>
  }
}

// The shortest text the viewer can highlight.
const MIN_MARKABLE_LENGTH = 4

const sourceDirectory = dirname(fileURLToPath(import.meta.url))
const fixturesDirectory = resolve(sourceDirectory, '../../tests/reading/fixtures')
const citations = JSON.parse(
  readFileSync(resolve(sourceDirectory, 'pdfSnippets.json'), 'utf8'),
) as Citation[]

async function loadPdfjs(): Promise<PdfjsModule> {
  const legacyBuild = 'pdfjs-dist/legacy/build/pdf.mjs'
  return (await import(legacyBuild)) as PdfjsModule
}

const plain = (value: string) => value
  .normalize('NFKC')
  .replace(/\s+/g, ' ')
  .trim()
  .toLocaleLowerCase()

/** The page's text items that make up one part of a fact, whole or a line of it. */
function itemsHolding(part: string, items: string[]): string[] {
  const wanted = plain(part)
  return items.filter((item) => {
    const text = plain(item).replace(/-$/, '')
    return text.length >= MIN_MARKABLE_LENGTH && (wanted.includes(text) || text.includes(wanted))
  })
}

const loadedDocuments = new Map<string, PdfDocument>()

beforeAll(async () => {
  const pdfjs = await loadPdfjs()
  for (const file of new Set(citations.map((citation) => citation.file))) {
    const data = new Uint8Array(readFileSync(resolve(fixturesDirectory, file)))
    loadedDocuments.set(file, await pdfjs.getDocument({ data, verbosity: 0 }).promise)
  }
})

afterAll(async () => {
  await Promise.all([...loadedDocuments.values()].map((document) => document.destroy()))
})

describe('PDF citation highlighting over the reader fixtures', () => {
  for (const { file, page: pageNumber, kind, fact, snippet } of citations) {
    it(`${file} page ${pageNumber} highlights "${fact}"`, async () => {
      const pdf = loadedDocuments.get(file)
      if (!pdf) throw new Error(`PDF was not loaded: ${file}`)
      const page = await pdf.getPage(pageNumber)
      const content = await page.getTextContent()
      const items = content.items
        .filter((item): item is PdfTextItem => 'str' in item)
        .map((item) => item.str)
      const parts = (kind === 'table' ? fact.split(' | ') : [fact])
        .filter((part) => part.length >= MIN_MARKABLE_LENGTH)

      for (const part of parts) {
        const holding = itemsHolding(part, items)
        expect(holding, `no text item on page ${pageNumber} holds "${part}"`).not.toHaveLength(0)
        for (const item of holding) {
          expect(renderPdfText(item, snippet), `not highlighted: "${item}"`).toContain(
            '<mark class="pdf-highlight">',
          )
        }
      }
    })
  }
})
