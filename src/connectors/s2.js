import { CONFIG } from '../config.js'
import { cacheGet, cacheSet } from '../db.js'
import { canonicalId, extractArxivId, extractDoi } from '../ids.js'
import { fetchJsonWithTimeout } from './searxng.js'

// Semantic Scholar Academic Graph API connector.
// Provides citation contexts, intents, isInfluential, and SPECTER2 embeddings.
// Handles unauthenticated 429 rate-limiting gracefully without blocking the pipeline.

const S2_BASE = 'https://api.semanticscholar.org/graph/v1'
const s2State = {
  status: 'untested', // 'untested' | 'ok' | 'rate_limited' | 'auth_error' | 'error'
  lastStatusCode: null,
  lastError: null,
  cooldownUntil: 0,
  rateLimitHits: 0,
}

function s2Headers() {
  const h = { 'User-Agent': CONFIG.userAgent, Accept: 'application/json' }
  if (CONFIG.s2ApiKey) h['x-api-key'] = CONFIG.s2ApiKey
  return h
}

async function s2Fetch(url, timeoutMs = 10000) {
  if (Date.now() < s2State.cooldownUntil) return null
  try {
    const data = await fetchJsonWithTimeout(url, { headers: s2Headers() }, timeoutMs)
    s2State.status = 'ok'
    s2State.lastStatusCode = 200
    s2State.lastError = null
    s2State.cooldownUntil = 0
    return data
  } catch (err) {
    s2State.lastStatusCode = err.status || null
    if (err.status === 429) {
      // Cool down briefly instead of hammering S2's unauthenticated pool
      s2State.status = 'rate_limited'
      s2State.rateLimitHits++
      s2State.cooldownUntil = Date.now() + 25_000
      s2State.lastError = CONFIG.s2ApiKey
        ? 'Semantic Scholar HTTP 429 rate limit exceeded.'
        : 'Semantic Scholar HTTP 429 (shared public pool). Set SEMANTIC_SCHOLAR_API_KEY for dedicated citation-context quota.'
    } else if (err.status === 401 || err.status === 403) {
      s2State.status = 'auth_error'
      s2State.cooldownUntil = Date.now() + 60_000
      s2State.lastError = `Semantic Scholar HTTP ${err.status}: check SEMANTIC_SCHOLAR_API_KEY validity.`
    } else {
      s2State.status = 'error'
      s2State.lastError = err.message || 'Semantic Scholar request failed'
    }
    return null
  }
}

export function getS2Status() {
  const degraded = s2State.status === 'rate_limited' || s2State.status === 'auth_error'
  return {
    ok: s2State.status === 'ok' || s2State.status === 'untested',
    status: s2State.status,
    authenticated: Boolean(CONFIG.s2ApiKey),
    lastStatusCode: s2State.lastStatusCode,
    rateLimitHits: s2State.rateLimitHits,
    warning: degraded ? s2State.lastError : null,
  }
}

export async function s2Health() {
  if (Date.now() < s2State.cooldownUntil && s2State.status === 'rate_limited') {
    return getS2Status()
  }
  await s2Fetch(`${S2_BASE}/paper/ARXIV:1707.06347?fields=paperId`, 4500)
  return getS2Status()
}

export function normalizeS2Paper(p) {
  if (!p || !p.paperId) return null
  const ext = p.externalIds || {}
  const arxiv = extractArxivId(ext.ArXiv) || extractArxivId(p.url)
  const doi = extractDoi(ext.DOI)
  const title = (p.title || '').replace(/\s+/g, ' ').trim()
  if (!title) return null
  return {
    id: canonicalId({ arxivId: arxiv?.base, doi, s2Id: p.paperId, url: p.url, title }),
    arxivId: arxiv?.base || null,
    arxivVersion: arxiv?.version || null,
    doi: doi || null,
    s2Id: p.paperId,
    title,
    authors: (p.authors || []).map(a => a.name).filter(Boolean).slice(0, 25),
    year: p.year || null,
    publishedDate: p.publicationDate || null,
    venue: p.venue || (arxiv ? 'arXiv' : null),
    abstract: p.abstract || null,
    url: arxiv ? `https://arxiv.org/abs/${arxiv.base}` : (p.url || `https://www.semanticscholar.org/paper/${p.paperId}`),
    pdfUrl: p.openAccessPdf?.url || (arxiv ? `https://arxiv.org/pdf/${arxiv.base}.pdf` : null),
    citationCount: p.citationCount || 0,
    referenceCount: p.referenceCount || 0,
    influentialCitationCount: p.influentialCitationCount || 0,
    specter2: Array.isArray(p.embedding?.vector) ? p.embedding.vector : null,
    rawMeta: {
      tldr: p.tldr?.text || null,
      s2FieldsOfStudy: (p.s2FieldsOfStudy || []).map(f => f.category),
    },
  }
}

function s2LookupKey({ arxivId, doi, s2Id }) {
  if (s2Id) return s2Id
  if (arxivId) return `ARXIV:${extractArxivId(arxivId)?.base || arxivId}`
  if (doi) return `DOI:${extractDoi(doi) || doi}`
  return null
}

const PAPER_FIELDS = [
  'paperId', 'externalIds', 'title', 'abstract', 'year', 'publicationDate',
  'venue', 'url', 'openAccessPdf', 'authors', 'citationCount', 'referenceCount',
  'influentialCitationCount', 'embedding.specterv2', 'tldr', 's2FieldsOfStudy',
].join(',')

const CIT_FIELDS = [
  'contexts', 'intents', 'isInfluential',
  'paperId', 'externalIds', 'title', 'year', 'publicationDate', 'venue',
  'citationCount', 'influentialCitationCount', 'authors', 'url', 'abstract',
].join(',')

export async function s2GetPaper(db, ids) {
  const key = s2LookupKey(ids)
  if (!key) return null
  const cacheKey = `s2:paper:${key.toLowerCase()}`
  if (db) {
    const cached = cacheGet(db, cacheKey)
    if (cached) return cached
  }
  const raw = await s2Fetch(`${S2_BASE}/paper/${encodeURIComponent(key)}?fields=${encodeURIComponent(PAPER_FIELDS)}`)
  const norm = normalizeS2Paper(raw)
  if (norm && db) cacheSet(db, cacheKey, 's2', norm, CONFIG.ttl.s2)
  return norm
}

export async function s2GetReferences(db, ids, { limit = 80 } = {}) {
  const key = s2LookupKey(ids)
  if (!key) return []
  const cacheKey = `s2:refs:${key.toLowerCase()}:${limit}`
  if (db) {
    const cached = cacheGet(db, cacheKey)
    if (cached) return cached
  }
  const raw = await s2Fetch(`${S2_BASE}/paper/${encodeURIComponent(key)}/references?fields=${encodeURIComponent(CIT_FIELDS)}&limit=${Math.min(limit, 100)}`)
  if (!raw || !Array.isArray(raw.data)) return []
  const out = raw.data
    .map(item => ({
      paper: normalizeS2Paper(item.citedPaper),
      contexts: item.contexts || [],
      intents: item.intents || [],
      isInfluential: Boolean(item.isInfluential),
    }))
    .filter(x => x.paper)
  if (db) cacheSet(db, cacheKey, 's2', out, CONFIG.ttl.s2)
  return out
}

export async function s2GetCitations(db, ids, { limit = 80 } = {}) {
  const key = s2LookupKey(ids)
  if (!key) return []
  const cacheKey = `s2:cites:${key.toLowerCase()}:${limit}`
  if (db) {
    const cached = cacheGet(db, cacheKey)
    if (cached) return cached
  }
  const raw = await s2Fetch(`${S2_BASE}/paper/${encodeURIComponent(key)}/citations?fields=${encodeURIComponent(CIT_FIELDS)}&limit=${Math.min(limit, 100)}`)
  if (!raw || !Array.isArray(raw.data)) return []
  const out = raw.data
    .map(item => ({
      paper: normalizeS2Paper(item.citingPaper),
      contexts: item.contexts || [],
      intents: item.intents || [],
      isInfluential: Boolean(item.isInfluential),
    }))
    .filter(x => x.paper)
  if (db) cacheSet(db, cacheKey, 's2', out, CONFIG.ttl.s2)
  return out
}

export async function s2Search(db, query, { limit = 15 } = {}) {
  const cacheKey = `s2:search:${query.toLowerCase().trim()}:${limit}`
  if (db) {
    const cached = cacheGet(db, cacheKey)
    if (cached) return cached
  }
  const fields = 'paperId,externalIds,title,abstract,year,publicationDate,venue,url,openAccessPdf,authors,citationCount,referenceCount,influentialCitationCount'
  const raw = await s2Fetch(`${S2_BASE}/paper/search?query=${encodeURIComponent(query)}&limit=${Math.min(limit, 30)}&fields=${encodeURIComponent(fields)}`)
  const out = (raw?.data || []).map(normalizeS2Paper).filter(Boolean)
  if (out.length && db) cacheSet(db, cacheKey, 's2', out, CONFIG.ttl.s2)
  return out
}
