import { CONFIG } from '../config.js'
import { cacheGet, cacheSet } from '../db.js'
import { extractOpenReviewId, titleSimilarity } from '../ids.js'
import { searxngSearch } from './searxng.js'

// OpenReview reviewer critiques & author rebuttals fetcher.
// Uses SearXNG to discover forum IDs and OpenReview API v2 GET to pull reviews/rebuttals.

async function orFetchJson(url) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), 10000)
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      headers: {
        'User-Agent': 'Mozilla/5.0 (compatible; lit-graph/1.0)',
        Accept: 'application/json',
      },
    })
    if (!res.ok) return null
    return await res.json()
  } catch {
    return null
  } finally {
    clearTimeout(timer)
  }
}

function val(field) {
  if (field == null) return ''
  if (typeof field === 'object' && 'value' in field) return String(field.value ?? '')
  return String(field)
}

export async function findOpenReviewForum(db, { title, openReviewId }) {
  if (openReviewId) return openReviewId
  if (!title) return null
  const cacheKey = `or:find:${title.toLowerCase().trim()}`
  if (db) {
    const cached = cacheGet(db, cacheKey)
    if (cached !== null) return cached.forumId
  }

  // 1. Direct OpenReview API v2 search (API v2 uses `term=` and `source=forum`)
  const direct = await orFetchJson(`https://api2.openreview.net/notes/search?term=${encodeURIComponent(title.slice(0, 140))}&source=forum&limit=6`)
  if (direct?.notes?.length) {
    for (const n of direct.notes) {
      const nt = val(n.content?.title)
      if (titleSimilarity(nt, title) >= 0.72) {
        const forumId = n.forum || n.id
        if (db) cacheSet(db, cacheKey, 'openreview', { forumId }, CONFIG.ttl.openreview)
        return forumId
      }
    }
  }

  // 2. Fallback: SearXNG discovery on openreview.net
  const sx = await searxngSearch(db, `site:openreview.net "${title.slice(0, 100)}"`, { profile: 'openreview', limit: 5 })
  for (const r of sx.results || []) {
    const id = extractOpenReviewId(r.url)
    if (id && titleSimilarity(r.title, title) >= 0.55) {
      if (db) cacheSet(db, cacheKey, 'openreview', { forumId: id }, CONFIG.ttl.openreview)
      return id
    }
  }

  if (db) cacheSet(db, cacheKey, 'openreview', { forumId: null }, 24 * 3600)
  return null
}

export async function getOpenReviewSummary(db, { title, openReviewId }) {
  const forumId = await findOpenReviewForum(db, { title, openReviewId })
  if (!forumId) return null

  const cacheKey = `or:forum:${forumId}`
  if (db) {
    const cached = cacheGet(db, cacheKey)
    if (cached) return cached
  }

  const data = await orFetchJson(`https://api2.openreview.net/notes?forum=${encodeURIComponent(forumId)}&limit=40`)
  if (!data?.notes?.length) return { forumId, url: `https://openreview.net/forum?id=${forumId}`, reviews: [], decisions: [] }

  const reviews = []
  const decisions = []
  const rebuttals = []

  for (const n of data.notes) {
    const inv = (n.invitations || [n.invitation || '']).join(' ').toLowerCase()
    const c = n.content || {}
    if (/decision|meta_review/.test(inv)) {
      decisions.push({
        decision: val(c.decision),
        comment: val(c.comment || c.metareview || c.summary).slice(0, 1200),
      })
    } else if (/official_review|review/.test(inv) && (c.weaknesses || c.strengths || c.rating || c.review)) {
      reviews.push({
        rating: val(c.rating || c.soundness || c.overall_assessment),
        confidence: val(c.confidence),
        strengths: val(c.strengths).slice(0, 800),
        weaknesses: val(c.weaknesses || c.review).slice(0, 1200),
        questions: val(c.questions).slice(0, 600),
      })
    } else if (/rebuttal|official_comment/.test(inv) && (c.comment || c.rebuttal)) {
      rebuttals.push({
        title: val(c.title),
        comment: val(c.comment || c.rebuttal).slice(0, 800),
      })
    }
  }

  const out = {
    forumId,
    url: `https://openreview.net/forum?id=${forumId}`,
    decisions,
    reviews: reviews.slice(0, 8),
    rebuttals: rebuttals.slice(0, 6),
  }
  if (db) cacheSet(db, cacheKey, 'openreview', out, CONFIG.ttl.openreview)
  return out
}
