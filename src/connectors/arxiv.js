import fs from 'node:fs'
import path from 'node:path'
import { CONFIG, SOURCE_CACHE_DIR } from '../config.js'
import { cacheGet, cacheSet } from '../db.js'
import { extractArxivId, canonicalId } from '../ids.js'

// arXiv Atom API + direct source (/e-print/) + HTML (/html/) + version history connector.

function decodeXmlEntities(s) {
  return String(s || '')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&amp;/g, '&')
}

function tagText(block, tag) {
  const m = block.match(new RegExp(`<${tag}(?:\\s[^>]*)?>([\\s\\S]*?)</${tag}>`, 'i'))
  return m ? decodeXmlEntities(m[1]).replace(/\s+/g, ' ').trim() : null
}

function parseAtomEntries(xml) {
  const entries = []
  const re = /<entry>([\s\S]*?)<\/entry>/gi
  let m
  while ((m = re.exec(xml)) !== null) {
    const block = m[1]
    const rawId = tagText(block, 'id') || ''
    const ax = extractArxivId(rawId)
    if (!ax) continue
    const title = tagText(block, 'title') || ''
    const abstract = tagText(block, 'summary') || ''
    const published = tagText(block, 'published') || null
    const updated = tagText(block, 'updated') || null
    const comment = tagText(block, 'arxiv:comment') || null
    const journalRef = tagText(block, 'arxiv:journal_ref') || null
    const doi = tagText(block, 'arxiv:doi') || null

    const authors = []
    const authRe = /<author>[\s\S]*?<name>([\s\S]*?)<\/name>[\s\S]*?<\/author>/gi
    let am
    while ((am = authRe.exec(block)) !== null) {
      authors.push(decodeXmlEntities(am[1]).replace(/\s+/g, ' ').trim())
    }

    const categories = []
    const catRe = /<category[^>]*term="([^"]+)"/gi
    let cm
    while ((cm = catRe.exec(block)) !== null) categories.push(cm[1])

    const publishedDate = published ? published.slice(0, 10) : null
    const year = publishedDate ? Number(publishedDate.slice(0, 4)) : null

    entries.push({
      id: canonicalId({ arxivId: ax.base }),
      arxivId: ax.base,
      arxivVersion: ax.version || 'v1',
      doi: doi || null,
      title,
      authors,
      year,
      publishedDate,
      venue: journalRef || (categories[0] ? `arXiv:${categories[0]}` : 'arXiv'),
      abstract,
      url: `https://arxiv.org/abs/${ax.base}`,
      pdfUrl: `https://arxiv.org/pdf/${ax.base}.pdf`,
      rawMeta: {
        arxivCategories: categories,
        arxivUpdated: updated,
        arxivComment: comment,
      },
    })
  }
  return entries
}

async function fetchText(url, timeoutMs = CONFIG.requestTimeoutMs) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      redirect: 'follow',
      headers: { 'User-Agent': CONFIG.userAgent },
    })
    if (!res.ok) {
      const err = new Error(`HTTP ${res.status} for ${url}`)
      err.status = res.status
      throw err
    }
    return await res.text()
  } finally {
    clearTimeout(timer)
  }
}

export async function arxivFetchById(db, arxivId) {
  const ax = extractArxivId(arxivId)
  if (!ax) return null
  const cacheKey = `arxiv:id:${ax.base}`
  if (db) {
    const cached = cacheGet(db, cacheKey)
    if (cached) return cached
  }
  try {
    const xml = await fetchText(`https://export.arxiv.org/api/query?id_list=${encodeURIComponent(ax.base)}`)
    const entries = parseAtomEntries(xml)
    const paper = entries[0] || null
    if (paper && db) cacheSet(db, cacheKey, 'arxiv', paper, CONFIG.ttl.arxivApi)
    return paper
  } catch {
    return null
  }
}

const ARXIV_STOP = new Set([
  'the', 'and', 'for', 'with', 'that', 'this', 'from', 'are', 'our', 'can', 'using', 'based',
  'via', 'into', 'over', 'under', 'about', 'how', 'what', 'why', 'when', 'where', 'which',
  'paper', 'papers', 'study', 'method', 'methods', 'approach', 'approaches', 'model', 'models',
  'llm', 'llms', 'large', 'language', 'neural', 'network', 'networks', 'training', 'learning',
])

function buildArxivTerms(rawQuery, maxTerms = 5) {
  const qClean = String(rawQuery || '').trim()
  if (/\b(?:all|ti|abs|au|cat):/.test(qClean)) return qClean
  // Preserve explicit quoted phrases
  const phrases = [...qClean.matchAll(/"([^"]+)"/g)].map(m => `all:"${m[1].trim()}"`)
  const remainder = qClean.replace(/"[^"]+"/g, ' ')
  // Respect explicit boolean OR groups if caller passed them (e.g. "Fisher OR anchor")
  if (/\bOR\b/.test(remainder)) {
    const parts = remainder.split(/\s+AND\s+/i).map(p => p.trim()).filter(Boolean)
    const clauses = [...phrases]
    for (const part of parts) {
      if (/\bOR\b/.test(part)) {
        const alts = part.split(/\s+OR\s+/).map(x => x.replace(/[()]/g, '').trim()).filter(Boolean)
        const formatted = alts.map(a => a.includes(' ') ? `all:"${a}"` : `all:${a}`)
        if (formatted.length) clauses.push(`(${formatted.join(' OR ')})`)
      } else {
        const toks = (part.match(/[A-Za-z0-9_+-]{2,}/g) || []).filter(t => !ARXIV_STOP.has(t.toLowerCase()))
        for (const tok of toks.slice(0, maxTerms)) clauses.push(`all:${tok}`)
      }
    }
    return clauses.join(' AND ')
  }
  const tokens = (remainder.match(/[A-Za-z0-9_+-]{2,}/g) || [])
  const distinct = [...new Set(tokens.filter(t => !ARXIV_STOP.has(t.toLowerCase())))]
  const chosen = distinct.length ? distinct : tokens
  // Prefer high-signal acronyms / longer technical terms first
  chosen.sort((a, b) => {
    const score = w => (/^[A-Z0-9-]{2,}$/.test(w) ? 20 : 0) + Math.min(12, w.length)
    return score(b) - score(a)
  })
  const parts = [...phrases, ...chosen.slice(0, maxTerms).map(t => `all:${t}`)]
  return parts.length ? parts.join(' AND ') : `all:${qClean}`
}

export async function arxivSearch(db, query, {
  categories = [],
  maxResults = 15,
  sortBy = 'relevance', // relevance | submittedDate | lastUpdatedDate
} = {}) {
  const catFilter = categories.length ? ` AND (${categories.map(c => `cat:${c}`).join(' OR ')})` : ''
  const runOnce = async searchQuery => {
    const cacheKey = `arxiv:search:v2:${sortBy}:${maxResults}:${searchQuery.toLowerCase()}`
    if (db) {
      const cached = cacheGet(db, cacheKey)
      if (cached) return cached
    }
    const url = `https://export.arxiv.org/api/query?search_query=${encodeURIComponent(searchQuery)}&start=0&max_results=${maxResults}&sortBy=${sortBy}&sortOrder=descending`
    const xml = await fetchText(url)
    const entries = parseAtomEntries(xml)
    if (db) cacheSet(db, cacheKey, 'arxiv', entries, CONFIG.ttl.arxivApi)
    return entries
  }

  try {
    const primaryTerms = buildArxivTerms(query, 4)
    let entries = await runOnce(`${primaryTerms}${catFilter}`)
    // Graceful relaxation: if 4-term AND was too narrow, relax to top 2-3 most discriminative terms
    if (entries.length === 0 && !/\b(?:all|ti|abs|au|cat):/.test(query)) {
      const relaxed = buildArxivTerms(query, 2)
      if (relaxed !== primaryTerms) {
        entries = await runOnce(`${relaxed}${catFilter}`)
      }
    }
    return entries
  } catch {
    return []
  }
}

export async function arxivGetVersionHistory(db, arxivId) {
  const ax = extractArxivId(arxivId)
  if (!ax) return []
  const cacheKey = `arxiv:versions:${ax.base}`
  if (db) {
    const cached = cacheGet(db, cacheKey)
    if (cached) return cached
  }
  try {
    const html = await fetchText(`https://arxiv.org/abs/${ax.base}`)
    const versions = []
    const re = /\[(v\d+)\]<\/a><\/strong>\s*([^<(]+?)(?:\s*\(([^)]+)\))?(?=<br|\n|<\/div)/gi
    const reAlt = /<strong>\[(v\d+)\]<\/strong>\s*([^<(]+?)(?:\s*\(([^)]+)\))?(?=<br|\n|<\/div)/gi
    const seen = new Set()
    for (const rx of [re, reAlt]) {
      let m
      while ((m = rx.exec(html)) !== null) {
        if (!seen.has(m[1])) {
          seen.add(m[1])
          versions.push({ version: m[1], date: m[2].trim(), size: m[3]?.trim() || null })
        }
      }
    }
    versions.sort((a, b) => Number(a.version.slice(1)) - Number(b.version.slice(1)))
    if (db) cacheSet(db, cacheKey, 'arxiv', versions, CONFIG.ttl.arxivApi)
    return versions
  } catch {
    return []
  }
}

export async function downloadArxivSource(arxivId, version = null) {
  const ax = extractArxivId(arxivId)
  if (!ax) throw new Error(`Invalid arXiv ID: ${arxivId}`)
  const tag = version ? `${ax.base}${version}` : ax.base
  const safeName = tag.replace(/\//g, '_')
  const dir = path.join(SOURCE_CACHE_DIR, safeName)
  fs.mkdirSync(dir, { recursive: true })
  const bundlePath = path.join(dir, 'eprint.bin')
  const metaPath = path.join(dir, 'eprint.meta.json')

  if (fs.existsSync(bundlePath) && fs.existsSync(metaPath)) {
    const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'))
    return { bundlePath, dir, ...meta, cached: true }
  }

  const url = `https://arxiv.org/e-print/${tag}`
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), Math.max(CONFIG.requestTimeoutMs, 30000))
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      redirect: 'follow',
      headers: { 'User-Agent': CONFIG.userAgent },
    })
    if (!res.ok) throw new Error(`arXiv e-print HTTP ${res.status} for ${tag}`)
    const buf = Buffer.from(await res.arrayBuffer())
    const contentType = res.headers.get('content-type') || ''
    fs.writeFileSync(bundlePath, buf)
    const meta = { contentType, size: buf.length, url, fetchedAt: new Date().toISOString() }
    fs.writeFileSync(metaPath, JSON.stringify(meta, null, 2))
    return { bundlePath, dir, ...meta, cached: false }
  } finally {
    clearTimeout(timer)
  }
}

export async function downloadArxivHtml(arxivId, version = null) {
  const ax = extractArxivId(arxivId)
  if (!ax) return null
  const tag = version ? `${ax.base}${version}` : ax.base
  const safeName = tag.replace(/\//g, '_')
  const dir = path.join(SOURCE_CACHE_DIR, safeName)
  fs.mkdirSync(dir, { recursive: true })
  const htmlPath = path.join(dir, 'paper.html')
  if (fs.existsSync(htmlPath)) {
    return fs.readFileSync(htmlPath, 'utf8')
  }
  try {
    const html = await fetchText(`https://arxiv.org/html/${tag}`, 20000)
    if (html.includes('<article') || html.includes('ltx_document')) {
      fs.writeFileSync(htmlPath, html, 'utf8')
      return html
    }
    return null
  } catch {
    return null
  }
}
