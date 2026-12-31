import { describe, expect, it } from 'vitest'
import { describeScope, MAX_SCOPE, toggleDocument, withoutDocument } from './scope'

const document = (id: string) => ({ id, filename: `${id}.pdf` })

describe('scope', () => {
  it('names one document and counts several', () => {
    expect(describeScope([])).toBe('all documents')
    expect(describeScope([document('a')])).toBe('a.pdf')
    expect(describeScope([document('a'), document('b')])).toBe('2 documents')
  })

  it('adds and removes a document', () => {
    const both = toggleDocument([document('a')], document('b'))

    expect(both).toEqual([document('a'), document('b')])
    expect(toggleDocument(both, document('a'))).toEqual([document('b')])
    expect(withoutDocument(both, 'b')).toEqual([document('a')])
  })

  it('stays within what one question may name', () => {
    const full = Array.from({ length: MAX_SCOPE }, (_, index) => document(`doc-${index}`))

    expect(toggleDocument(full, document('extra'))).toBe(full)
    expect(toggleDocument(full, full[0])).toHaveLength(MAX_SCOPE - 1)
  })
})
