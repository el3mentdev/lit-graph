import { CONFIG } from '../config.js'
import { cacheGet, cacheSet } from '../db.js'
import { canonicalId, extractArxivId, extractDoi, extractOpenAlexId } from '../ids.js'
import { fetchJsonWithTimeout } from './searxng.js'

// OpenAlex API connector: fast 100 RPS metadata, citation counts,
// referenced_works (for bibliographic coupling!), and forward citations.

const OA_BASE = 'https://api.openalex.org'
const oaState = {
  status: 'untested', // 'untested' | 'ok' | 'rate_limited' | 'auth_error' | 'error'
  lastStatusCode: null,
  lastError: null,
  resetHint: null,
  cooldownUntil: 0,
  rateLimitHits: 0,
}

function recordOaSuccess() {
  oaState.status = 'ok'
  oaState.lastStatusCode = 200
  oaState.lastError = null
  oaState.resetHint = null
  oaState.cooldownUntil = 0
}

function recordOaError(err) {
  const code = err?.status || null
  oaState.lastStatusCode = code
  const body = String(err?.body || err?.message || '')
  const resetMatch = body.match(/resets?\s+at\s+([^."')]+)/i)
  if (resetMatch) oaState.resetHint = resetMatch[1].trim()

  if (code === 429) {
    oaState.status = 'rate_limited'
    oaState.rateLimitHits++
    oaState.cooldownUntil = Date.now() + 60_000
    const hint = oaState.resetHint ? ` (resets at ${oaState.resetHint})` : ''
    oaState.lastError = CONFIG.openAlexApiKey
      ? `OpenAlex HTTP 429 rate limit exceeded${hint}.`
      : `OpenAlex HTTP 429: unauthenticated daily IP budget exhausted${hint}. Set OPENALEX_API_KEY (free at https://openalex.org/settings/api) to restore full citation-graph expansion.`
  } else if (code === 401 || code === 403) {
    oaState.status = 'auth_error'
    oaState.cooldownUntil = Date.now() + 60_000
    oaState.lastError = `OpenAlex HTTP ${code}: check OPENALEX_API_KEY validity.`
  } else {
    oaState.status = 'error'
    oaState.lastError = err?.message || 'OpenAlex request failed'
  }
}

async function oaFetch(url, timeoutMs = CONFIG.requestTimeoutMs) {
  if (Date.now() < oaState.cooldownUntil) {
    const err = new Error(oaState.lastError || 'OpenAlex in rate-limit cooldown')
    err.status = oaState.lastStatusCode || 429
    err.fromCooldown = true
    throw err
  }
  try {
    const data = await fetchJsonWithTimeout(url, {}, timeoutMs)
    recordOaSuccess()
    return data
  } catch (err) {
    recordOaError(err)
    throw err
  }
}

export function getOpenAlexStatus() {
  const degraded = oaState.status === 'rate_limited' || oaState.status === 'auth_error'
  return {
    ok: oaState.status === 'ok' || oaState.status === 'untested',
    status: oaState.status,
    authenticated: Boolean(CONFIG.openAlexApiKey),
    lastStatusCode: oaState.lastStatusCode,
    rateLimitHits: oaState.rateLimitHits,
    resetHint: oaState.resetHint,
    warning: degraded ? oaState.lastError : null,
  }
}

export async function openAlexHealth() {
  if (Date.now() < oaState.cooldownUntil && oaState.status === 'rate_limited') {
    return getOpenAlexStatus()
  }
  try {
    await oaFetch(oaUrl('/works', { 'per-page': '1', select: 'id' }), 4500)
  } catch {
    // state already recorded
  }
  return getOpenAlexStatus()
}
const SELECT_FIELDS = [
  'id', 'doi', 'title', 'display_name', 'publication_year', 'publication_date',
  'ids', 'primary_location', 'locations', 'authorships', 'cited_by_count',
  'referenced_works_count', 'referenced_works', 'abstract_inverted_index',
  'is_retracted', 'topics', 'open_access',
].join(',')

function oaUrl(endpoint, params = {}) {
  const p = new URLSearchParams(params)
  if (CONFIG.openAlexMailto) p.set('mailto', CONFIG.openAlexMailto)
  if (CONFIG.openAlexApiKey) p.set('api_key', CONFIG.openAlexApiKey)
  return `${OA_BASE}${endpoint}?${p.toString()}`
}

export function reconstructAbstract(inv) {
  if (!inv || typeof inv !== 'object') return null
  const pairs = []
  for (const [word, positions] of Object.entries(inv)) {
    for (const pos of positions) pairs.push([pos, word])
  }
  if (!pairs.length) return null
  pairs.sort((a, b) => a[0] - b[0])
  return pairs.map(p => p[1]).join(' ')
}

export function normalizeOpenAlexWork(w) {
  if (!w || !w.id) return null
  const oaId = extractOpenAlexId(w.id)
  const doi = extractDoi(w.doi || w.ids?.doi)
  let arxiv = extractArxivId(doi)
  if (!arxiv) {
    for (const loc of (w.locations || [])) {
      const a = extractArxivId(loc.landing_page_url) || extractArxivId(loc.pdf_url)
      if (a) { arxiv = a; break }
    }
  }
  const venue = w.primary_location?.source?.display_name || (arxiv ? 'arXiv' : null)
  const pdfUrl = w.open_access?.oa_url || w.primary_location?.pdf_url || (arxiv ? `https://arxiv.org/pdf/${arxiv.base}.pdf` : null)
  const url = arxiv ? `https://arxiv.org/abs/${arxiv.base}` : (w.primary_location?.landing_page_url || (doi ? `https://doi.org/${doi}` : w.id))
  const authors = (w.authorships || []).map(a => a.author?.display_name).filter(Boolean).slice(0, 25)
  const referencedOaIds = (w.referenced_works || []).map(extractOpenAlexId).filter(Boolean)

  return {
    id: canonicalId({ arxivId: arxiv?.base, doi, openAlexId: oaId, url, title: w.display_name || w.title }),
    arxivId: arxiv?.base || null,
    arxivVersion: arxiv?.version || null,
    doi: doi || null,
    openAlexId: oaId,
    title: (w.display_name || w.title || '').replace(/\s+/g, ' ').trim(),
    authors,
    year: w.publication_year || null,
    publishedDate: w.publication_date || null,
    venue,
    abstract: reconstructAbstract(w.abstract_inverted_index),
    url,
    pdfUrl,
    citationCount: w.cited_by_count || 0,
    referenceCount: w.referenced_works_count || referencedOaIds.length,
    rawMeta: {
      isRetracted: Boolean(w.is_retracted),
      referencedOaIds,
      topics: (w.topics || []).slice(0, 5).map(t => t.display_name),
    },
  }
}

export async function openAlexGetWork(db, { arxivId, doi, openAlexId }) {
  let lookup = null
  if (openAlexId) lookup = extractOpenAlexId(openAlexId)
  else if (arxivId) lookup = `https://doi.org/10.48550/arXiv.${extractArxivId(arxivId)?.base || arxivId}`
  else if (doi) lookup = `https://doi.org/${extractDoi(doi) || doi}`
  if (!lookup) return null

  const cacheKey = `oa:work:${lookup.toLowerCase()}`
  if (db) {
    const cached = cacheGet(db, cacheKey)
    if (cached) return cached
  }

  try {
    const url = oaUrl(`/works/${encodeURIComponent(lookup)}`, { select: SELECT_FIELDS })
    const raw = await oaFetch(url)
    const norm = normalizeOpenAlexWork(raw)
    if (norm && db) cacheSet(db, cacheKey, 'openalex', norm, CONFIG.ttl.openalex)
    return norm
  } catch {
    return null
  }
}

const OA_FILLER = new Set(['the', 'and', 'for', 'with', 'that', 'this', 'from', 'llm', 'llms', 'large', 'language', 'model', 'models', 'paper', 'papers', 'using', 'via'])

function condenseOpenAlexQuery(query) {
  const toks = (String(query || '').match(/[A-Za-z0-9_+-]{2,}/g) || [])
    .filter(t => !OA_FILLER.has(t.toLowerCase()))
  const uniq = [...new Set(toks)]
  return uniq.slice(0, 5).join(' ')
}

export async function openAlexSearch(db, query, { limit = 15, fromYear, sort } = {}) {
  const run = async q => {
    const filters = []
    if (fromYear) filters.push(`from_publication_date:${fromYear}-01-01`)
    const params = {
      search: q,
      'per-page': String(Math.min(limit, 50)),
      select: SELECT_FIELDS,
    }
    if (filters.length) params.filter = filters.join(',')
    if (sort) params.sort = sort

    const cacheKey = `oa:search:v2:${q.toLowerCase().trim()}:${fromYear || ''}:${sort || ''}:${limit}`
    if (db) {
      const cached = cacheGet(db, cacheKey)
      if (cached) return cached
    }
    const raw = await oaFetch(oaUrl('/works', params))
    const works = (raw.results || []).map(normalizeOpenAlexWork).filter(Boolean)
    if (db) cacheSet(db, cacheKey, 'openalex', works, CONFIG.ttl.openalex)
    return works
  }

  try {
    let works = await run(query)
    if (works.length < 3) {
      const condensed = condenseOpenAlexQuery(query)
      if (condensed && condensed.toLowerCase() !== query.toLowerCase().trim()) {
        const extra = await run(condensed)
        const seen = new Set(works.map(w => w.id))
        for (const w of extra) {
          if (!seen.has(w.id)) { seen.add(w.id); works.push(w) }
        }
      }
    }
    return works
  } catch {
    return []
  }
}

export async function openAlexBatchGet(db, oaIds) {
  const clean = [...new Set(oaIds.map(extractOpenAlexId).filter(Boolean))]
  if (!clean.length) return []
  const out = []
  const missing = []
  for (const id of clean) {
    const cached = db ? cacheGet(db, `oa:work:${id.toLowerCase()}`) : null
    if (cached) out.push(cached)
    else missing.push(id)
  }
  for (let i = 0; i < missing.length; i += 45) {
    const chunk = missing.slice(i, i + 45)
    try {
      const url = oaUrl('/works', {
        filter: `openalex:${chunk.join('|')}`,
        'per-page': '50',
        select: SELECT_FIELDS,
      })
      const raw = await oaFetch(url)
      for (const w of raw.results || []) {
        const norm = normalizeOpenAlexWork(w)
        if (norm) {
          out.push(norm)
          if (db && norm.openAlexId) {
            cacheSet(db, `oa:work:${norm.openAlexId.toLowerCase()}`, 'openalex', norm, CONFIG.ttl.openalex)
          }
        }
      }
    } catch {
      // Partial batch resilience
    }
  }
  return out
}

export async function openAlexGetCitations(db, openAlexId, { limit = 40, sort = 'cited_by_count:desc' } = {}) {
  const oaId = extractOpenAlexId(openAlexId)
  if (!oaId) return []
  const cacheKey = `oa:cites:${oaId}:${sort}:${limit}`
  if (db) {
    const cached = cacheGet(db, cacheKey)
    if (cached) return cached
  }
  try {
    const url = oaUrl('/works', {
      filter: `cites:${oaId}`,
      sort,
      'per-page': String(Math.min(limit, 50)),
      select: SELECT_FIELDS,
    })
    const raw = await oaFetch(url)
    const works = (raw.results || []).map(normalizeOpenAlexWork).filter(Boolean)
    if (db) cacheSet(db, cacheKey, 'openalex', works, CONFIG.ttl.openalex)
    return works
  } catch {
    return []
  }
}

// Find works that cite a set of key references (core engine for IDF bibliographic coupling!)
export async function openAlexFindBySharedReferences(db, refOaIds, { limit = 30, fromYear } = {}) {
  const ids = [...new Set(refOaIds.map(extractOpenAlexId).filter(Boolean))].slice(0, 12)
  if (!ids.length) return []
  const filterParts = [`cites:${ids.join('|')}`]
  if (fromYear) filterParts.push(`from_publication_date:${fromYear}-01-01`)
  const cacheKey = `oa:sharedrefs:${ids.sort().join(',')}:${fromYear || ''}:${limit}`
  if (db) {
    const cached = cacheGet(db, cacheKey)
    if (cached) return cached
  }
  try {
    const url = oaUrl('/works', {
      filter: filterParts.join(','),
      sort: 'publication_date:desc',
      'per-page': String(Math.min(limit, 50)),
      select: SELECT_FIELDS,
    })
    const raw = await oaFetch(url)
    const works = (raw.results || []).map(normalizeOpenAlexWork).filter(Boolean)
    if (db) cacheSet(db, cacheKey, 'openalex', works, CONFIG.ttl.openalex)
    return works
  } catch {
    return []
  }
}

// Graph-Constrained Forward Search: find papers that CITE any of the anchor OpenAlex IDs
// AND match the query concepts — jumps forward into recent follow-ups without off-topic noise!
export async function openAlexGraphConstrainedSearch(db, anchorOaIds, query, { limit = 20, fromYear } = {}) {
  const ids = [...new Set(anchorOaIds.map(extractOpenAlexId).filter(Boolean))].slice(0, 10)
  const q = String(query || '').trim()
  if (!ids.length || !q) return []

  const filterParts = [`cites:${ids.join('|')}`]
  if (fromYear) filterParts.push(`from_publication_date:${fromYear}-01-01`)
  const cacheKey = `oa:graphfwd:${ids.sort().join(',')}:${q.toLowerCase()}:${fromYear || ''}:${limit}`
  if (db) {
    const cached = cacheGet(db, cacheKey)
    if (cached) return cached
  }
  try {
    const url = oaUrl('/works', {
      filter: filterParts.join(','),
      search: q,
      'per-page': String(Math.min(limit, 30)),
      select: SELECT_FIELDS,
    })
    const raw = await oaFetch(url)
    const works = (raw.results || []).map(normalizeOpenAlexWork).filter(Boolean)
    if (db) cacheSet(db, cacheKey, 'openalex', works, CONFIG.ttl.openalex)
    return works
  } catch {
    return []
  }
}
