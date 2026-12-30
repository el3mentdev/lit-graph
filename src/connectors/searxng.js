import { CONFIG } from '../config.js'
import { cacheGet, cacheSet } from '../db.js'
import { extractArxivId, extractDoi, extractOpenReviewId } from '../ids.js'

// Multi-profile SearXNG meta-search client.
// Uses the user's local SearXNG container (default http://127.0.0.1:8888)
// with domain-tuned engine profiles instead of noisy default web search.

export const SEARXNG_PROFILES = {
  papers: {
    engines: 'arxiv,openalex,crossref,semantic scholar',
    categories: 'science',
  },
  arxiv_web: {
    engines: 'google,brave,duckduckgo',
    categories: 'general',
  },
  fresh_arxiv: {
    engines: 'arxiv',
    categories: 'science',
  },
  critiques: {
    engines: 'arxiv,semantic scholar,google,brave,duckduckgo,hackernews',
    categories: 'general,science',
  },
  code: {
    engines: 'github,huggingface,huggingface datasets,huggingface spaces',
    categories: 'it',
  },
  openreview: {
    engines: 'google,brave,duckduckgo',
    categories: 'general',
  },
  web: {
    engines: 'google,brave,duckduckgo,hackernews,lobste.rs',
    categories: 'general,it',
  },
}

export async function fetchJsonWithTimeout(url, options = {}, timeoutMs = CONFIG.requestTimeoutMs) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const res = await fetch(url, {
      ...options,
      signal: controller.signal,
      headers: {
        'User-Agent': CONFIG.userAgent,
        Accept: 'application/json',
        ...(options.headers || {}),
      },
    })
    if (!res.ok) {
      const text = await res.text().catch(() => '')
      const err = new Error(`HTTP ${res.status} from ${new URL(url).hostname}`)
      err.status = res.status
      err.body = text.slice(0, 600)
      throw err
    }
    return await res.json()
  } finally {
    clearTimeout(timer)
  }
}

export async function searxngHealth() {
  try {
    const data = await fetchJsonWithTimeout(`${CONFIG.searxngUrl}/config`, {}, 3500)
    const sciEngines = (data.engines || [])
      .filter(e => !e.disabled && /arxiv|scholar|openalex|crossref|github|huggingface|brave|google|duckduckgo/i.test(e.name))
      .map(e => e.name)
    return { ok: true, engines: sciEngines }
  } catch (err) {
    return { ok: false, error: err.message }
  }
}

export async function searxngSearch(db, query, {
  profile = 'papers',
  engines,
  timeRange,
  limit = 15,
  bypassCache = false,
  timeoutMs = CONFIG.requestTimeoutMs,
} = {}) {
  const prof = SEARXNG_PROFILES[profile] || SEARXNG_PROFILES.papers
  const engineStr = engines || prof.engines
  const params = new URLSearchParams({
    q: query,
    format: 'json',
    engines: engineStr,
  })
  if (timeRange && ['day', 'week', 'month', 'year'].includes(timeRange)) {
    params.set('time_range', timeRange)
  }

  const cacheKey = `searxng:${profile}:${engineStr}:${timeRange || 'all'}:${query.toLowerCase().trim()}`
  if (!bypassCache && db) {
    const cached = cacheGet(db, cacheKey)
    if (cached) return { ...cached, cached: true }
  }

  const url = `${CONFIG.searxngUrl}/search?${params.toString()}`
  try {
    const raw = await fetchJsonWithTimeout(url, {}, timeoutMs)
    const results = (raw.results || []).slice(0, limit * 2).map((r, idx) => {
      const arxiv = extractArxivId(r.url) || extractArxivId(r.title) || extractArxivId(r.content)
      const doi = extractDoi(r.doi || r.url || r.content)
      const openReviewId = extractOpenReviewId(r.url)
      const isCode = /github\.com\/[^/]+\/[^/]+|huggingface\.co\//i.test(r.url || '')
      return {
        rank: idx + 1,
        title: (r.title || '').replace(/\s+/g, ' ').trim(),
        url: r.url || '',
        snippet: (r.content || '').replace(/\s+/g, ' ').trim(),
        engine: r.engine || (r.engines || [])[0] || 'searxng',
        engines: r.engines || (r.engine ? [r.engine] : []),
        score: r.score ?? (1 / (idx + 1)),
        publishedDate: r.publishedDate || null,
        authors: Array.isArray(r.authors) ? r.authors : [],
        arxivId: arxiv?.base || null,
        arxivVersion: arxiv?.version || null,
        doi: doi || null,
        openReviewId: openReviewId || null,
        isCode,
        isOpenReview: Boolean(openReviewId),
        journal: r.journal || null,
      }
    })

    // Deduplicate by arxivId or normalized URL while preserving engine votes
    const dedup = new Map()
    for (const item of results) {
      const key = item.arxivId ? `arxiv:${item.arxivId}` : item.url.replace(/^https?:\/\//, '').replace(/\/+$/, '').toLowerCase()
      if (!dedup.has(key)) {
        dedup.set(key, item)
      } else {
        const prev = dedup.get(key)
        prev.engines = [...new Set([...prev.engines, ...item.engines])]
        prev.score = Math.max(prev.score, item.score) + 0.25
        if (!prev.snippet && item.snippet) prev.snippet = item.snippet
        if (!prev.authors.length && item.authors.length) prev.authors = item.authors
        if (!prev.doi && item.doi) prev.doi = item.doi
        if (!prev.publishedDate && item.publishedDate) prev.publishedDate = item.publishedDate
      }
    }

    const out = {
      ok: true,
      query,
      profile,
      results: [...dedup.values()].slice(0, limit),
      unresponsiveEngines: raw.unresponsive_engines || [],
    }
    if (db) cacheSet(db, cacheKey, 'searxng', out, CONFIG.ttl.searxng)
    return out
  } catch (err) {
    return {
      ok: false,
      query,
      profile,
      results: [],
      unresponsiveEngines: [],
      error: err.message,
    }
  }
}
