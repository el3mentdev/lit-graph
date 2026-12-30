import { execFileSync } from 'node:child_process'
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { CONFIG, PDF_CACHE_DIR } from './config.js'
import { findPaperByAnyId } from './db.js'
import { extractArxivId, parseIdentifier } from './ids.js'
import { resolvePaper } from './ingest.js'

// Fast local PDF downloader, atomic cache, and lightweight Poppler page-index builder
// so multimodal agents can read papers natively via page_image + page_text in 1-2 calls.

const POPPLER_TIMEOUT_MS = 15000
const MAX_BUFFER = 32 * 1024 * 1024

function safeFileStem(idStr) {
  const clean = String(idStr || 'paper').replace(/[^a-zA-Z0-9._-]+/g, '_').replace(/^_+|_+$/g, '')
  if (clean.length <= 96 && clean.length >= 3) return clean
  return `${clean.slice(0, 64)}_${crypto.createHash('sha1').update(String(idStr)).digest('hex').slice(0, 10)}`
}

function isValidPdfFile(filePath) {
  try {
    const stat = fs.statSync(filePath)
    if (stat.size < 1024) return false
    const fd = fs.openSync(filePath, 'r')
    const head = Buffer.alloc(8)
    fs.readSync(fd, head, 0, 8, 0)
    fs.closeSync(fd)
    return head.toString('ascii').includes('%PDF-')
  } catch {
    return false
  }
}

async function fetchPdfToFile(url, destPath) {
  fs.mkdirSync(path.dirname(destPath), { recursive: true })
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), Math.max(CONFIG.requestTimeoutMs, 30000))
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      redirect: 'follow',
      headers: {
        'User-Agent': CONFIG.userAgent,
        Accept: 'application/pdf,*/*',
      },
    })
    if (!res.ok) {
      const err = new Error(`PDF download HTTP ${res.status} for ${url}`)
      err.status = res.status
      throw err
    }
    const buf = Buffer.from(await res.arrayBuffer())
    if (buf.length < 1024 || !buf.subarray(0, 16).toString('ascii').includes('%PDF-')) {
      throw new Error(`Downloaded response from ${url} is not a valid PDF (size=${buf.length}).`)
    }
    const tmpPath = `${destPath}.${process.pid}.${Date.now()}.tmp`
    fs.writeFileSync(tmpPath, buf)
    fs.renameSync(tmpPath, destPath)
    return { sizeBytes: buf.length, url }
  } finally {
    clearTimeout(timer)
  }
}

function resolveFastPdfTarget(db, queryOrId, version = null) {
  const parsed = parseIdentifier(queryOrId)
  if (parsed.kind === 'arxiv') {
    const ax = parsed.arxiv
    const ver = version || ax.version || null
    const tag = ver ? `${ax.base}${ver}` : ax.base
    const cachedPaper = db ? findPaperByAnyId(db, { id: parsed.id, arxivId: ax.base }) : null
    return {
      paperId: parsed.id,
      arxivId: ax.base,
      version: ver,
      title: cachedPaper?.title || null,
      pdfUrl: `https://arxiv.org/pdf/${tag}.pdf`,
      stem: safeFileStem(`arxiv_${tag}`),
    }
  }
  if (parsed.kind === 'openreview') {
    return {
      paperId: parsed.id,
      arxivId: null,
      version: null,
      title: null,
      pdfUrl: `https://openreview.net/pdf?id=${encodeURIComponent(parsed.openReviewId)}`,
      stem: safeFileStem(`openreview_${parsed.openReviewId}`),
    }
  }
  if (/^https?:\/\/.+\.pdf(?:[?#].*)?$/i.test(String(queryOrId || '').trim())) {
    const u = String(queryOrId).trim()
    const ax = extractArxivId(u)
    if (ax) {
      const ver = version || ax.version || null
      const tag = ver ? `${ax.base}${ver}` : ax.base
      return {
        paperId: `arxiv:${ax.base}`,
        arxivId: ax.base,
        version: ver,
        title: null,
        pdfUrl: `https://arxiv.org/pdf/${tag}.pdf`,
        stem: safeFileStem(`arxiv_${tag}`),
      }
    }
    return {
      paperId: `url:${crypto.createHash('sha1').update(u).digest('hex').slice(0, 12)}`,
      arxivId: null,
      version: null,
      title: null,
      pdfUrl: u,
      stem: safeFileStem(`url_${u.slice(-48)}`),
    }
  }
  return null
}

export async function downloadPaperPdf(db, queryOrId, { version = null, force = false } = {}) {
  let target = resolveFastPdfTarget(db, queryOrId, version)
  let paper = null

  if (!target) {
    paper = await resolvePaper(db, queryOrId, { enrichMetadata: false })
    if (paper.arxivId) {
      const ver = version || null
      const tag = ver ? `${paper.arxivId}${ver}` : paper.arxivId
      target = {
        paperId: paper.id,
        arxivId: paper.arxivId,
        version: ver,
        title: paper.title,
        pdfUrl: `https://arxiv.org/pdf/${tag}.pdf`,
        stem: safeFileStem(`arxiv_${tag}`),
      }
    } else if (paper.pdfUrl) {
      target = {
        paperId: paper.id,
        arxivId: null,
        version: null,
        title: paper.title,
        pdfUrl: paper.pdfUrl,
        stem: safeFileStem(paper.id),
      }
    } else {
      throw new Error(`No PDF URL available for "${paper.title || queryOrId}" (${paper.id}).`)
    }
  }

  fs.mkdirSync(PDF_CACHE_DIR, { recursive: true })
  const pdfPath = path.join(PDF_CACHE_DIR, `${target.stem}.pdf`)
  let cached = false

  if (!force && isValidPdfFile(pdfPath)) {
    cached = true
  } else {
    await fetchPdfToFile(target.pdfUrl, pdfPath)
  }

  const stat = fs.statSync(pdfPath)
  return {
    paperId: target.paperId,
    arxivId: target.arxivId,
    version: target.version,
    title: target.title || paper?.title || null,
    pdfUrl: target.pdfUrl,
    pdfPath,
    sizeBytes: stat.size,
    cached,
  }
}

function readPdfInfo(pdfPath) {
  try {
    const out = execFileSync('pdfinfo', [pdfPath], {
      encoding: 'utf8',
      timeout: POPPLER_TIMEOUT_MS,
      maxBuffer: 2 * 1024 * 1024,
    })
    const info = {}
    for (const line of out.split(/\r?\n/)) {
      const m = line.match(/^([^:]+):\s*(.*)$/)
      if (m) info[m[1].trim().toLowerCase()] = m[2].trim()
    }
    return {
      pageCount: Number(info.pages) || null,
      pdfTitle: info.title || null,
      pdfAuthor: info.author || null,
    }
  } catch {
    return { pageCount: null, pdfTitle: null, pdfAuthor: null }
  }
}

function extractPagesText(pdfPath) {
  try {
    const raw = execFileSync('pdftotext', [pdfPath, '-'], {
      encoding: 'utf8',
      timeout: POPPLER_TIMEOUT_MS,
      maxBuffer: MAX_BUFFER,
    })
    const parts = raw.split('\f')
    // pdftotext appends a trailing \f after the last page
    if (parts.length > 1 && parts[parts.length - 1].trim() === '') parts.pop()
    return parts
  } catch {
    return []
  }
}

// Pure function exported for unit testing
export function parsePdfPageMapFromPages(pages, { pageCountHint = null } = {}) {
  const pageCount = pageCountHint || pages.length
  const sections = []
  const tables = []
  const figures = []
  const codeUrls = []
  const seenSections = new Set()
  const seenTables = new Set()
  const seenFigures = new Set()
  const seenUrls = new Set()

  let referencesPage = null
  let appendixStartPage = null

  const secRe = /^((?:\d{1,2}(?:\.\d{1,2})?|[A-Z](?:\.\d{1,2})?)\.?\s+[A-Z][A-Za-z0-9 ,:\-–—/()'"?]{2,88})$/
  const specialSecRe = /^(Abstract|Introduction|Related Work|Preliminaries|Background|Method|Methodology|Experiments|Experimental Setup|Ablation Study|Ablations|Discussion|Limitations|Conclusion|Conclusions|References|Bibliography|Appendix|Appendices|Acknowledgments|Acknowledgements|Broader Impact|Ethics Statement|Reproducibility Statement)\s*$/i
  const tableRe = /(?:^|\n)\s*(Table\s+(?:[A-Z]\.?\d+|\d+[a-z]?))\s*[:.]\s*([^\n]{5,180})/g
  const figRe = /(?:^|\n)\s*((?:Figure|Fig\.)\s+(?:[A-Z]\.?\d+|\d+[a-z]?))\s*[:.]\s*([^\n]{5,180})/g
  const tableColonRe = /\b(Table\s+(?:[A-Z]\.?\d+|\d+[a-z]?))\s*:\s*([^\n]{5,180})/g
  const figColonRe = /\b((?:Figure|Fig\.)\s+(?:[A-Z]\.?\d+|\d+[a-z]?))\s*:\s*([^\n]{5,180})/g
  const urlRe = /https?:\/\/(?:github\.com|huggingface\.co|gitlab\.com|[\w.-]+\.github\.io)\/[^\s<>()[\]"',;]+/gi

  for (let i = 0; i < pages.length; i++) {
    const pageNum = i + 1
    const text = String(pages[i] || '')
    const lines = text.split(/\r?\n/).map(l => l.trim()).filter(Boolean)

    for (let li = 0; li < lines.length; li++) {
      const line = lines[li]
      if (line.length > 96 || line.length < 4) continue
      // Skip lines that look like table rows or citation years
      if (/\b(?:19|20)\d{2}\b/.test(line) && !/^(?:\d|A|B|C)/.test(line)) continue
      if (/[=.]{2,}|\d+\.\d+\s+\d+\.\d+/.test(line)) continue

      let heading = null
      const sm = line.match(specialSecRe)
      if (sm) {
        heading = sm[1].trim()
      } else {
        const nm = line.match(secRe)
        if (nm) {
          const cand = nm[1].trim()
          // Avoid false positives like "100% of models..." or "2025 Proceedings" or "A model that..."
          if (!/^(?:19|20)\d{2}\b/.test(cand) && !/^[A-Z]\s+[a-z]/.test(cand) && !/[.;]$/.test(cand)) {
            const wordCount = cand.split(/\s+/).length
            if (wordCount <= 12) heading = cand
          }
        }
      }

      if (heading) {
        const norm = heading.toLowerCase().replace(/\s+/g, ' ')
        if (!seenSections.has(norm) && sections.length < 75) {
          seenSections.add(norm)
          sections.push({ page: pageNum, heading })
        }
        if (!referencesPage && /^(?:references|bibliography)$/i.test(heading)) {
          referencesPage = pageNum
        }
        if (!appendixStartPage && (
          /^(?:appendix|appendices)\b/i.test(heading) ||
          (referencesPage && pageNum >= referencesPage && /^[A-Z](?:\.\d)?\.?\s+[A-Z]/.test(heading))
        )) {
          appendixStartPage = pageNum
        }
      }
    }

    // Tables & figures: prefer line-start captions (handles both "Table 1:" and "Table 1."), plus explicit "Table 1:" anywhere
    const collapsed = text.replace(/\r?\n/g, ' ').replace(/\s+/g, ' ')
    for (const [rx, src] of [[tableRe, text], [tableColonRe, collapsed]]) {
      let tm
      rx.lastIndex = 0
      while ((tm = rx.exec(src)) !== null) {
        const label = tm[1].replace(/\s+/g, ' ')
        const key = label.toLowerCase()
        if (!seenTables.has(key) && tables.length < 40) {
          seenTables.add(key)
          tables.push({ page: pageNum, label, caption: tm[2].replace(/\s+/g, ' ').trim().slice(0, 140) })
        }
      }
    }

    for (const [rx, src] of [[figRe, text], [figColonRe, collapsed]]) {
      let fm
      rx.lastIndex = 0
      while ((fm = rx.exec(src)) !== null) {
        const label = fm[1].replace(/\s+/g, ' ')
        const key = label.toLowerCase()
        if (!seenFigures.has(key) && figures.length < 40) {
          seenFigures.add(key)
          figures.push({ page: pageNum, label, caption: fm[2].replace(/\s+/g, ' ').trim().slice(0, 140) })
        }
      }
    }

    let um
    urlRe.lastIndex = 0
    while ((um = urlRe.exec(text)) !== null) {
      const cleanUrl = um[0].replace(/[.)},;:]+$/, '')
      if (!seenUrls.has(cleanUrl) && codeUrls.length < 20) {
        seenUrls.add(cleanUrl)
        codeUrls.push({ page: pageNum, url: cleanUrl })
      }
    }
  }

  const mainBodyEndPage = referencesPage
    ? Math.max(1, referencesPage - 1)
    : Math.min(pageCount, 10)

  const mainWindows = []
  for (let start = 1; start <= mainBodyEndPage; start += 10) {
    mainWindows.push({ startPage: start, endPage: Math.min(mainBodyEndPage, start + 9) })
  }

  return {
    pageCount,
    mainBodyEndPage,
    referencesPage,
    appendixStartPage,
    sections,
    tables,
    figures,
    codeUrls,
    recommendedReadWindows: {
      mainBody: mainWindows,
      appendixStart: appendixStartPage
        ? { startPage: appendixStartPage, endPage: Math.min(pageCount, appendixStartPage + 9) }
        : null,
    },
  }
}

export function searchPdfPages(pages, query, maxHits = 6) {
  const q = String(query || '').trim()
  if (!q) return []
  const qLower = q.toLowerCase()
  const terms = [...new Set((qLower.match(/[a-z0-9_+-]{2,}/g) || []))]
  if (!terms.length) return []

  const scored = []
  for (let i = 0; i < pages.length; i++) {
    const raw = String(pages[i] || '')
    const lower = raw.toLowerCase()
    let score = 0
    let matchedTerms = 0
    let firstPos = -1

    const exactIdx = lower.indexOf(qLower)
    if (exactIdx !== -1) {
      score += 12
      firstPos = exactIdx
    }

    for (const t of terms) {
      let idx = lower.indexOf(t)
      if (idx !== -1) {
        matchedTerms++
        if (firstPos === -1 || idx < firstPos) firstPos = idx
        let count = 0
        while (idx !== -1 && count < 8) {
          count++
          idx = lower.indexOf(t, idx + t.length)
        }
        score += 2 + Math.min(4, count * 0.5)
      }
    }

    if (score > 0) {
      const start = Math.max(0, firstPos - 100)
      const snippet = raw.slice(start, start + 280).replace(/\s+/g, ' ').trim()
      scored.push({
        page: i + 1,
        score: Number(score.toFixed(2)),
        matchedTerms,
        totalTerms: terms.length,
        snippet,
      })
    }
  }

  scored.sort((a, b) => b.matchedTerms - a.matchedTerms || b.score - a.score || a.page - b.page)
  return scored.slice(0, maxHits)
}

export function buildPdfPageMap(pdfPath, { query = null, force = false } = {}) {
  const mapCachePath = `${pdfPath}.pagemap.json`
  const pagesCachePath = `${pdfPath}.pages.json`
  let pageMap = null
  let pages = null

  if (!force && fs.existsSync(mapCachePath)) {
    try {
      pageMap = JSON.parse(fs.readFileSync(mapCachePath, 'utf8'))
    } catch { pageMap = null }
  }

  if (!pageMap) {
    const info = readPdfInfo(pdfPath)
    pages = extractPagesText(pdfPath)
    pageMap = {
      ...parsePdfPageMapFromPages(pages, { pageCountHint: info.pageCount }),
      pdfTitle: info.pdfTitle,
      pdfAuthor: info.pdfAuthor,
    }
    try {
      fs.writeFileSync(mapCachePath, JSON.stringify(pageMap, null, 2))
      fs.writeFileSync(pagesCachePath, JSON.stringify(pages))
    } catch { /* non-fatal cache write error */ }
  }

  let queryHits = null
  if (query) {
    if (!pages) {
      if (fs.existsSync(pagesCachePath)) {
        try { pages = JSON.parse(fs.readFileSync(pagesCachePath, 'utf8')) } catch { pages = null }
      }
      if (!pages) pages = extractPagesText(pdfPath)
    }
    queryHits = searchPdfPages(pages, query)
  }

  return { ...pageMap, ...(query ? { query, queryHits } : {}) }
}

export async function getPaperPdf(db, queryOrId, { version = null, query = null, force = false } = {}) {
  const dl = await downloadPaperPdf(db, queryOrId, { version, force })
  const pageMap = buildPdfPageMap(dl.pdfPath, { query, force })
  return {
    ...dl,
    ...pageMap,
    readHint: `Use read_file on "${dl.pdfPath}" with DocumentOptions: { ContentLayers: ["page_image", "page_text"], StartPage: 1, EndPage: ${Math.min(pageMap.pageCount || 10, pageMap.mainBodyEndPage || 10, 10)}, MediaResolution: "medium" } (bump to "high" on dense equation/table pages).`,
  }
}
