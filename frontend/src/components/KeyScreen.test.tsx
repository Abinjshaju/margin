import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { KeyScreen } from './KeyScreen'

describe('KeyScreen', () => {
  it('asks for the key in a labelled password field', () => {
    const markup = renderToStaticMarkup(<KeyScreen notice={null} onAccepted={() => undefined} />)

    expect(markup).toContain('<label for="api-key">API key</label>')
    expect(markup).toContain('type="password"')
    expect(markup).not.toContain('role="alert"')
  })

  it('announces why it is shown again', () => {
    const markup = renderToStaticMarkup(<KeyScreen notice="Your key is no longer accepted." onAccepted={() => undefined} />)

    expect(markup).toContain('role="alert"')
    expect(markup).toContain('Your key is no longer accepted.')
  })
})
