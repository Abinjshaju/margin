import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { renderPdfText } from './pdfText'

type Fact = { page: number; text: string; kind: string }
type ManifestDocument = { file: string; facts: Fact[] }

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

const fixturesDirectory = resolve(
  dirname(fileURLToPath(import.meta.url)),
  '../../tests/reading/fixtures',
)
const manifest = JSON.parse(
  readFileSync(resolve(fixturesDirectory, 'manifest.json'), 'utf8'),
) as { documents: ManifestDocument[] }

async function loadPdfjs(): Promise<PdfjsModule> {
  const legacyBuild = 'pdfjs-dist/legacy/build/pdf.mjs'
  return (await import(legacyBuild)) as PdfjsModule
}

const loadedDocuments = new Map<string, PdfDocument>()

beforeAll(async () => {
  const pdfjs = await loadPdfjs()
  for (const document of manifest.documents) {
    const data = new Uint8Array(readFileSync(resolve(fixturesDirectory, document.file)))
    loadedDocuments.set(document.file, await pdfjs.getDocument({ data, verbosity: 0 }).promise)
  }
})

afterAll(async () => {
  await Promise.all([...loadedDocuments.values()].map((document) => document.destroy()))
})

describe('PDF citation highlighting over the reader fixtures', () => {
  for (const document of manifest.documents) {
    for (const fact of document.facts) {
      it(`${document.file} page ${fact.page} highlights "${fact.text}"`, async () => {
        const pdf = loadedDocuments.get(document.file)
        if (!pdf) throw new Error(`PDF was not loaded: ${document.file}`)
        const page = await pdf.getPage(fact.page)
        const content = await page.getTextContent()
        const renderedItems = content.items
          .filter((item): item is PdfTextItem => 'str' in item)
          .map((item) => renderPdfText(item.str, fact.text))

        expect(
          renderedItems.some((html) => html.includes('<mark class="pdf-highlight">')),
          `no PDF.js text item on page ${fact.page} matched the citation snippet`,
        ).toBe(true)
      })
    }
  }
})
