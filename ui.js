#!/usr/bin/env node
import fs from 'node:fs'
import http from 'node:http'
import path from 'node:path'
import { LIT_GRAPH_ROOT } from './src/config.js'
import { createLitGraphTools } from './src/tools.js'

const PORT = Number(process.env.LIT_GRAPH_PORT || 4319)
const HOST = '127.0.0.1'
const tools = createLitGraphTools()
const htmlPath = path.join(LIT_GRAPH_ROOT, 'web', 'index.html')

function sendJson(res, status, obj) {
  const body = JSON.stringify(obj)
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  })
  res.end(body)
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = []
    let len = 0
    req.on('data', c => {
      len += c.length
      if (len > 1_000_000) { reject(new Error('Body too large')); req.destroy(); return }
      chunks.push(c)
    })
    req.on('end', () => {
      try { resolve(chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {}) }
      catch (e) { reject(e) }
    })
    req.on('error', reject)
  })
}

const server = http.createServer(async (req, res) => {
  try {
    const u = new URL(req.url, `http://${HOST}:${PORT}`)

    if (req.method === 'GET' && (u.pathname === '/' || u.pathname === '/index.html')) {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' })
      res.end(fs.readFileSync(htmlPath, 'utf8'))
      return
    }

    if (req.method === 'GET' && u.pathname === '/api/status') {
      return sendJson(res, 200, await tools.lit_status())
    }

    if (req.method === 'POST' && u.pathname.startsWith('/api/tool/')) {
      const toolName = u.pathname.slice('/api/tool/'.length)
      if (!Object.hasOwn(tools, toolName) || typeof tools[toolName] !== 'function') {
        return sendJson(res, 404, { error: `Unknown tool: ${toolName}` })
      }
      const body = await readBody(req)
      const data = await tools[toolName](body)
      return sendJson(res, 200, data)
    }

    // Return a unified graph packet (lineage + aftermath + lateral neighbors + atlas bridge) for the SVG explorer
    if (req.method === 'POST' && u.pathname === '/api/explore') {
      const { paper, depth = 1 } = await readBody(req)
      const [card, lineage, aftermath, neighbors, atlas] = await Promise.all([
        tools.lit_inspect({ paper, view: 'card' }),
        tools.lit_graph_lineage({ paper, depth, topK: 6 }),
        tools.lit_graph_aftermath({ paper, limit: 18 }),
        tools.lit_graph_neighbors({ papers: paper, mode: 'all', limit: 8 }),
        tools.lit_graph_bridge({ source: paper, target: 'atlas' }),
      ])
      return sendJson(res, 200, { card, lineage, aftermath, neighbors, atlas })
    }

    sendJson(res, 404, { error: 'Not found' })
  } catch (err) {
    sendJson(res, 500, { error: err.message })
  }
})

server.listen(PORT, HOST, () => {
  console.log(`lit-graph UI listening on http://${HOST}:${PORT}`)
})
