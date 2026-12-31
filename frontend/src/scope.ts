/** The documents a question is limited to. An empty scope means the whole library. */
export type ScopedDocument = { id: string; filename: string }
export type Scope = ScopedDocument[]

/** The API accepts at most this many document IDs in one question. */
export const MAX_SCOPE = 100

export function describeScope(scope: Scope): string {
  if (scope.length === 0) return 'all documents'
  return scope.length === 1 ? scope[0].filename : `${scope.length} documents`
}

export function toggleDocument(scope: Scope, { id, filename }: ScopedDocument): Scope {
  if (scope.some((document) => document.id === id)) return withoutDocument(scope, id)
  return scope.length >= MAX_SCOPE ? scope : [...scope, { id, filename }]
}

export function withoutDocument(scope: Scope, id: string): Scope {
  return scope.filter((document) => document.id !== id)
}
