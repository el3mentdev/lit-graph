// Canonical identifier extraction, normalization, and title matching helpers.

const ARXIV_NEW_RE = /(?:arxiv[:/\s]+|abs\/|pdf\/|html\/|src\/|e-print\/|10\.48550\/arXiv\.)?(\d{4}\.\d{4,5})(v\d+)?/i
const ARXIV_OLD_RE = /(?:arxiv[:/\s]+|abs\/|pdf\/)([a-z-]+(?:\.[A-Z]{2})?\/\d{7})(v\d+)?/i
const DOI_RE = /(10\.\d{4,9}\/[-._;()/:A-Za-z0-9]+)/i
const OA_RE = /(?:https?:\/\/openalex\.org\/)?(W\d{6,})/i
const S2_HASH_RE = /^[a-f0-9]{40}$/i

export function extractArxivId(input) {
  if (!input) return null
  const s = String(input).trim()
  // Avoid matching plain years or non-arxiv numbers unless formatted as YYMM.NNNNN
  const clean = s.replace(/^arxiv:/i, '').replace(/\.pdf$/i, '')
  const mNew = clean.match(/(?:^|[\s/:(])(\d{4}\.\d{4,5})(v\d+)?(?=$|[\s/),.\]}?#])/i)
  if (mNew) {
    const yy = Number(mNew[1].slice(0, 2))
    const mm = Number(mNew[1].slice(2, 4))
    if (mm >= 1 && mm <= 12 && (yy >= 7 && yy <= 35)) {
      return { base: mNew[1], version: mNew[2] || null, full: mNew[1] + (mNew[2] || '') }
    }
  }
  const mNew2 = clean.match(ARXIV_NEW_RE)
  if (mNew2 && (/arxiv|abs|pdf|html|e-print|src|48550/i.test(s) || /^\d{4}\.\d{4,5}(v\d+)?$/i.test(clean))) {
    return { base: mNew2[1], version: mNew2[2] || null, full: mNew2[1] + (mNew2[2] || '') }
  }
  const mOld = clean.match(ARXIV_OLD_RE)
  if (mOld && (/arxiv|abs|pdf/i.test(s) || /^[a-z-]+\/\d{7}(v\d+)?$/i.test(clean))) {
    return { base: mOld[1], version: mOld[2] || null, full: mOld[1] + (mOld[2] || '') }
  }
  return null
}

export function extractDoi(input) {
  if (!input) return null
  const s = String(input).trim().replace(/^doi:/i, '').replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, '')
  const m = s.match(DOI_RE)
  if (!m) return null
  return m[1].replace(/[.,;)\]]+$/, '')
}

export function extractOpenAlexId(input) {
  if (!input) return null
  const m = String(input).trim().match(OA_RE)
  return m ? m[1].toUpperCase() : null
}

export function extractS2Id(input) {
  if (!input) return null
  const s = String(input).trim()
  if (/^s2:/i.test(s)) return s.slice(3)
  if (S2_HASH_RE.test(s)) return s.toLowerCase()
  const m = s.match(/semanticscholar\.org\/paper\/(?:[^/]+\/)?([a-f0-9]{40})/i)
  return m ? m[1].toLowerCase() : null
}

export function extractOpenReviewId(input) {
  if (!input) return null
  const m = String(input).match(/openreview\.net\/(?:forum|pdf)\?id=([A-Za-z0-9_-]+)/i)
  return m ? m[1] : null
}

export function canonicalId({ arxivId, doi, openAlexId, s2Id, url, title }) {
  const ax = extractArxivId(arxivId) || extractArxivId(doi) || extractArxivId(url)
  if (ax) return `arxiv:${ax.base}`
  const d = extractDoi(doi) || extractDoi(url)
  if (d) {
    const axFromDoi = extractArxivId(d)
    if (axFromDoi) return `arxiv:${axFromDoi.base}`
    return `doi:${d.toLowerCase()}`
  }
  const oa = extractOpenAlexId(openAlexId)
  if (oa) return `oa:${oa}`
  const s2 = extractS2Id(s2Id)
  if (s2) return `s2:${s2}`
  if (url) return `url:${url.replace(/^https?:\/\//, '').replace(/\/+$/, '').slice(0, 140)}`
  const slug = normalizeTitle(title || 'unknown').slice(0, 80).replace(/\s+/g, '-')
  return `title:${slug}`
}

export function parseIdentifier(raw) {
  const s = String(raw || '').trim()
  if (!s) return { kind: 'empty', raw: s }
  if (/^arxiv:/i.test(s)) {
    const ax = extractArxivId(s)
    if (ax) return { kind: 'arxiv', id: `arxiv:${ax.base}`, arxiv: ax }
  }
  const ax = extractArxivId(s)
  if (ax && (/^\d{4}\.\d{4,5}(v\d+)?$/i.test(s) || /arxiv\.org|10\.48550/i.test(s))) {
    return { kind: 'arxiv', id: `arxiv:${ax.base}`, arxiv: ax }
  }
  if (/^oa:W\d+/i.test(s) || /^https?:\/\/openalex\.org\/W\d+/i.test(s) || /^W\d{7,}$/i.test(s)) {
    const oa = extractOpenAlexId(s)
    return { kind: 'openalex', id: `oa:${oa}`, openAlexId: oa }
  }
  if (/^s2:/i.test(s) || S2_HASH_RE.test(s) || /semanticscholar\.org\/paper\//i.test(s)) {
    const s2 = extractS2Id(s)
    return { kind: 's2', id: `s2:${s2}`, s2Id: s2 }
  }
  if (/^doi:/i.test(s) || /^10\.\d{4,9}\//.test(s) || /doi\.org\//i.test(s)) {
    const d = extractDoi(s)
    const ax2 = extractArxivId(d)
    if (ax2) return { kind: 'arxiv', id: `arxiv:${ax2.base}`, arxiv: ax2, doi: d }
    return { kind: 'doi', id: `doi:${d.toLowerCase()}`, doi: d }
  }
  if (/openreview\.net\//i.test(s)) {
    return { kind: 'openreview', openReviewId: extractOpenReviewId(s), url: s }
  }
  return { kind: 'query', query: s }
}

export function normalizeTitle(title) {
  return String(title || '')
    .toLowerCase()
    .replace(/\{|\}|\\['"`^~=.]/g, '')
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

export function titleSimilarity(a, b) {
  const na = normalizeTitle(a)
  const nb = normalizeTitle(b)
  if (!na || !nb) return 0
  if (na === nb) return 1
  if (na.includes(nb) || nb.includes(na)) {
    const ratio = Math.min(na.length, nb.length) / Math.max(na.length, nb.length)
    if (ratio > 0.65) return 0.9 * ratio + 0.1
  }
  const ta = new Set(na.split(' ').filter(w => w.length > 2))
  const tb = new Set(nb.split(' ').filter(w => w.length > 2))
  if (!ta.size || !tb.size) return 0
  let inter = 0
  for (const w of ta) if (tb.has(w)) inter++
  return (2 * inter) / (ta.size + tb.size)
}
