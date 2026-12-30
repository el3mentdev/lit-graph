import assert from 'node:assert/strict'
import test from 'node:test'
import { fetchJsonWithTimeout } from '../src/connectors/searxng.js'

test('HTTP errors omit request parameters, user info and response text', async t => {
  t.mock.method(globalThis, 'fetch', async () => new Response('private response', { status: 403 }))
  await assert.rejects(
    fetchJsonWithTimeout('https://reader@example.org/works?query=private'),
    { message: 'HTTP 403 from example.org', status: 403 }
  )
})
