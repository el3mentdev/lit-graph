import { CONFIG } from './config.js'
import { cosineSimilarity, decodeVector, encodeVector } from './db.js'

// Local dense semantic embeddings via Ollama (default: nomic-embed-text, 768-dim).
// Uses SQLite BLOB caching so each paper is embedded once (~100ms per batch of 24)
// and local vector search scans thousands of papers in <5ms with zero API cost.

const queryVecCache = new Map()
let ollamaUnavailableUntil = 0

function isNomic(model) {
  return /nomic-embed/i.test(model || '')
}

async function ollamaEmbedBatch(inputs, { model = CONFIG.embedModel, timeoutMs = 15000 } = {}) {
  if (!inputs.length) return []
  if (Date.now() < ollamaUnavailableUntil) return null

  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const res = await fetch(`${CONFIG.ollamaUrl}/api/embed`, {
      method: 'POST',
      signal: controller.signal,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model,
        input: inputs,
        keep_alive: '15m',
      }),
    })
    if (!res.ok) {
      ollamaUnavailableUntil = Date.now() + 30_000
      return null
    }
    const data = await res.json()
    if (!Array.isArray(data.embeddings) || data.embeddings.length !== inputs.length) return null
    return data.embeddings.map(v => Float32Array.from(v))
  } catch {
    ollamaUnavailableUntil = Date.now() + 30_000
    return null
  } finally {
    clearTimeout(timer)
  }
}

export async function embeddingHealth(db) {
  const count = db ? db.prepare('SELECT COUNT(*) AS n FROM dense_embeddings WHERE model = ?').get(CONFIG.embedModel).n : 0
  try {
    const res = await fetch(`${CONFIG.ollamaUrl}/api/tags`, { signal: AbortSignal.timeout(2500) })
    if (!res.ok) return { ok: false, model: CONFIG.embedModel, cachedPapers: count }
    const data = await res.json()
    const hasModel = (data.models || []).some(m => (m.name || '').startsWith(CONFIG.embedModel))
    return { ok: hasModel, model: CONFIG.embedModel, modelInstalled: hasModel, cachedPapers: count }
  } catch (err) {
    return { ok: false, model: CONFIG.embedModel, cachedPapers: count, error: err.message }
  }
}

export async function embedQuery(query, { model = CONFIG.embedModel } = {}) {
  const clean = String(query || '').trim()
  if (!clean) return null
  const key = `${model}:${clean.toLowerCase()}`
  if (queryVecCache.has(key)) return queryVecCache.get(key)

  const formatted = isNomic(model) ? `search_query: ${clean}` : clean
  const vecs = await ollamaEmbedBatch([formatted], { model, timeoutMs: 12000 })
  if (!vecs || !vecs[0]) return null

  if (queryVecCache.size > 200) queryVecCache.clear()
  queryVecCache.set(key, vecs[0])
  return vecs[0]
}

export function formatPaperForEmbedding(paper, model = CONFIG.embedModel) {
  const title = String(paper.title || '').trim()
  const body = String(paper.abstract || paper.snippet || '').replace(/\s+/g, ' ').trim().slice(0, 720)
  const mechs = (paper.methodCard?.mechanisms || []).map(m => m.component).join(', ')
  const text = [title, body, mechs ? `Mechanisms: ${mechs}` : ''].filter(Boolean).join('. ')
  return isNomic(model) ? `search_document: ${text}` : text
}

export async function ensurePaperEmbeddings(db, papers, { model = CONFIG.embedModel, maxNew = 40 } = {}) {
  const vecMap = new Map()
  if (!papers.length) return vecMap

  const missing = []
  const sel = db.prepare('SELECT vec_blob FROM dense_embeddings WHERE paper_id = ? AND model = ?')

  for (const p of papers) {
    if (!p?.id || vecMap.has(p.id)) continue
    const row = sel.get(p.id, model)
    if (row?.vec_blob) {
      vecMap.set(p.id, decodeVector(row.vec_blob))
    } else if (missing.length < maxNew && p.title) {
      missing.push(p)
    }
  }

  if (missing.length) {
    const ins = db.prepare('INSERT OR REPLACE INTO dense_embeddings (paper_id, model, vec_blob, updated_at) VALUES (?, ?, ?, ?)')
    const now = new Date().toISOString()
    for (let i = 0; i < missing.length; i += 24) {
      const batch = missing.slice(i, i + 24)
      const texts = batch.map(p => formatPaperForEmbedding(p, model))
      const vecs = await ollamaEmbedBatch(texts, { model, timeoutMs: 14000 })
      if (!vecs) break
      for (let j = 0; j < batch.length; j++) {
        const vec = vecs[j]
        vecMap.set(batch[j].id, vec)
        ins.run(batch[j].id, model, encodeVector(Array.from(vec)), now)
      }
    }
  }

  return vecMap
}

export function searchDenseLocal(db, queryVec, { model = CONFIG.embedModel, fromYear, limit = 15, minSim = 0.52 } = {}) {
  if (!queryVec) return []
  const rows = db.prepare(`
    SELECT e.paper_id, e.vec_blob, p.arxiv_id, p.doi, p.openalex_id, p.s2_id,
           p.title, p.authors_json, p.year, p.published_date, p.venue, p.abstract,
           p.url, p.citation_count, p.source_fidelity
    FROM dense_embeddings e
    JOIN papers p ON p.id = e.paper_id
    WHERE e.model = ?
  `).all(model)

  const scored = []
  for (const r of rows) {
    if (fromYear && r.year && r.year < fromYear) continue
    const vec = decodeVector(r.vec_blob)
    if (!vec || vec.length !== queryVec.length) continue
    const sim = cosineSimilarity(queryVec, vec)
    if (sim < minSim) continue
    scored.push({
      id: r.paper_id,
      arxivId: r.arxiv_id,
      doi: r.doi,
      openAlexId: r.openalex_id,
      s2Id: r.s2_id,
      title: r.title,
      authors: JSON.parse(r.authors_json || '[]'),
      year: r.year,
      publishedDate: r.published_date,
      venue: r.venue,
      abstract: r.abstract,
      url: r.url,
      citationCount: r.citation_count || 0,
      sourceFidelity: r.source_fidelity || 'metadata_only',
      denseSim: Number(sim.toFixed(4)),
      channel: 'local_dense',
    })
  }
  scored.sort((a, b) => b.denseSim - a.denseSim)
  return scored.slice(0, limit)
}
