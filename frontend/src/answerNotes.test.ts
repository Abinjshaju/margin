import { describe, expect, it } from 'vitest'
import { answerNotes } from './answerNotes'

describe('answerNotes', () => {
  it('says nothing about an ordinary answer, or before anything is known', () => {
    expect(answerNotes()).toEqual([])
    expect(answerNotes({ reranked: true, keyword_only: false, cached: null, answered: true, invalid_citations: [], grounded: null })).toEqual([])
  })

  it('puts doubts about the answer before how it was found', () => {
    const notes = answerNotes({ grounded: false, invalid_citations: [7, 9], keyword_only: true, cached: 'similar' })
    expect(notes).toHaveLength(4)
    expect(notes[0]).toContain('second check')
    expect(notes[1]).toContain('[7], [9]')
    expect(notes[3]).toContain('similar question')
  })
})
