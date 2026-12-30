import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import path from 'node:path'
import fs from 'node:fs'
import os from 'node:os'
import test from 'node:test'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const serverPath = path.resolve(__dirname, '../server.js')

test('MCP stdio server initializes, lists all 13 lit_* tools, and runs lit_status', async t => {
  const cache = fs.mkdtempSync(path.join(os.tmpdir(), 'lit-graph-mcp-'))
  t.after(() => fs.rmSync(cache, { recursive: true, force: true }))
  const offline = 'data:text/javascript,' + encodeURIComponent(
    "globalThis.fetch = async () => { throw new Error('offline test') }"
  )
  const child = spawn(process.execPath, ['--import', offline, serverPath], {
    stdio: ['pipe', 'pipe', 'pipe'],
    env: { LIT_GRAPH_CACHE_DIR: cache },
  })
  const responses = new Map()
  let buffer = ''

  child.stdout.on('data', chunk => {
    buffer += chunk.toString('utf8')
    const lines = buffer.split('\n')
    buffer = lines.pop()
    for (const line of lines) {
      if (!line.trim()) continue
      try {
        const msg = JSON.parse(line)
        if (msg.id !== undefined) responses.set(msg.id, msg)
      } catch { /* ignore non-json */ }
    }
  })

  const rpc = (id, method, params = {}) => new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      clearInterval(check)
      reject(new Error(`Timeout waiting for ${method}`))
    }, 8000)
    const check = setInterval(() => {
      if (responses.has(id)) {
        clearInterval(check)
        clearTimeout(timer)
        resolve(responses.get(id))
      }
    }, 25)
    child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n')
  })

  try {
    const init = await rpc(1, 'initialize', {
      protocolVersion: '2024-11-05',
      capabilities: {},
      clientInfo: { name: 'lit-graph-test', version: '1.0.0' },
    })
    assert.equal(init.result?.serverInfo?.name, 'lit-graph')

    child.stdin.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }) + '\n')

    const listed = await rpc(2, 'tools/list', {})
    const names = (listed.result?.tools || []).map(t => t.name)
    assert.equal(names.length, 13)
    for (const req of ['lit_status', 'lit_search', 'lit_resolve', 'lit_pdf', 'lit_inspect', 'lit_read_span', 'lit_graph_lineage', 'lit_graph_aftermath', 'lit_graph_neighbors', 'lit_graph_bridge', 'lit_compare', 'lit_verify_citation', 'lit_brief']) {
      assert.ok(names.includes(req), `Missing MCP tool ${req}`)
    }

    const st = await rpc(3, 'tools/call', { name: 'lit_status', arguments: {} })
    const parsed = JSON.parse(st.result.content[0].text)
    assert.equal(typeof parsed.stats.papers, 'number')
    assert.equal(parsed.researchAtlasBridge, false)
    assert.ok(!JSON.stringify(parsed).includes(cache))
    fs.mkdirSync(path.join(cache, 'atlas'))
    fs.writeFileSync(path.join(cache, 'atlas', 'corpus.json'), '{"items":[]}')
    const enabled = await rpc(4, 'tools/call', { name: 'lit_status', arguments: {} })
    assert.equal(JSON.parse(enabled.result.content[0].text).researchAtlasBridge, true)
    assert.equal(typeof parsed.apis.openalex.ok, 'boolean')
    assert.equal(typeof parsed.apis.semanticScholar.ok, 'boolean')
  } finally {
    child.kill()
  }
})
