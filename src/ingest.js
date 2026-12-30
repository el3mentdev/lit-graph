import { arxivFetchById, arxivGetVersionHistory, arxivSearch } from './connectors/arxiv.js'
import { openAlexBatchGet, openAlexGetWork, openAlexSearch } from './connectors/openalex.js'
import { getOpenReviewSummary } from './connectors/openreview.js'
import { s2GetPaper, s2GetReferences } from './connectors/s2.js'
import { searxngSearch } from './connectors/searxng.js'
import { findPaperByAnyId, getPaper, replaceComponents, replaceSpans, upsertCitation, upsertCoCitation, upsertPaper } from './db.js'
import { classifyEpistemicIntent, computeLoadBearingScore } from './epistemic.js'
import { canonicalId, extractArxivId, normalizeTitle, parseIdentifier, titleSimilarity } from './ids.js'
import { diffParsedVersions, diffVersionSequence, parseArxivPaper } from './latex-parser.js'
import { extractMethodCard } from './method-card.js'

// Paper resolution, source-first ingestion, bibkey -> canonical ID linking, and structured inspection.

export async function resolvePaper(db, queryOrId, { enrichMetadata = true } = {}) {
  const parsed = parseIdentifier(queryOrId)
  if (parsed.kind === 'empty') throw new Error('Paper identifier or query is required.')

  // 1. Direct cache lookup if an explicit ID was supplied
  if (parsed.kind === 'arxiv') {
    const cached = findPaperByAnyId(db, { id: parsed.id, arxivId: parsed.arxiv.base })
    if (cached && (!enrichMetadata || (cached.openAlexId && cached.abstract))) {
      return cached
    }
    const [ax, oa, s2] = await Promise.all([
      arxivFetchById(db, parsed.arxiv.base),
      enrichMetadata ? openAlexGetWork(db, { arxivId: parsed.arxiv.base }) : Promise.resolve(null),
      enrichMetadata ? s2GetPaper(db, { arxivId: parsed.arxiv.base }) : Promise.resolve(null),
    ])
    const merged = mergeMetadata({ id: parsed.id, arxivId: parsed.arxiv.base, arxivVersion: parsed.arxiv.version }, ax, oa, s2)
    return upsertPaper(db, merged)
  }

  if (parsed.kind === 'openalex') {
    const cached = findPaperByAnyId(db, { id: parsed.id, openAlexId: parsed.openAlexId })
    if (cached && !enrichMetadata) return cached
    const oa = await openAlexGetWork(db, { openAlexId: parsed.openAlexId })
    if (!oa) throw new Error(`OpenAlex work not found: ${parsed.openAlexId}`)
    const [ax, s2] = await Promise.all([
      oa.arxivId ? arxivFetchById(db, oa.arxivId) : Promise.resolve(null),
      enrichMetadata ? s2GetPaper(db, { arxivId: oa.arxivId, doi: oa.doi }) : Promise.resolve(null),
    ])
    return upsertPaper(db, mergeMetadata(oa, ax, oa, s2))
  }

  if (parsed.kind === 's2') {
    const cached = findPaperByAnyId(db, { id: parsed.id, s2Id: parsed.s2Id })
    if (cached && !enrichMetadata) return cached
    const s2 = await s2GetPaper(db, { s2Id: parsed.s2Id })
    if (!s2) throw new Error(`Semantic Scholar paper not found: ${parsed.s2Id}`)
    const [ax, oa] = await Promise.all([
      s2.arxivId ? arxivFetchById(db, s2.arxivId) : Promise.resolve(null),
      enrichMetadata ? openAlexGetWork(db, { arxivId: s2.arxivId, doi: s2.doi }) : Promise.resolve(null),
    ])
    return upsertPaper(db, mergeMetadata(s2, ax, oa, s2))
  }

  if (parsed.kind === 'doi') {
    const cached = findPaperByAnyId(db, { id: parsed.id, doi: parsed.doi })
    if (cached && !enrichMetadata) return cached
    const [oa, s2] = await Promise.all([
      openAlexGetWork(db, { doi: parsed.doi }),
      enrichMetadata ? s2GetPaper(db, { doi: parsed.doi }) : Promise.resolve(null),
    ])
    if (!oa && !s2) throw new Error(`DOI not found: ${parsed.doi}`)
    const arxivId = oa?.arxivId || s2?.arxivId
    const ax = arxivId ? await arxivFetchById(db, arxivId) : null
    return upsertPaper(db, mergeMetadata(oa || s2, ax, oa, s2))
  }

  // 2. Natural language / title resolution: check local DB first, then SearXNG + OpenAlex + arXiv
  const q = parsed.query || queryOrId
  const localRows = db.prepare('SELECT * FROM papers ORDER BY citation_count DESC LIMIT 400').all()
  let bestLocal = null
  let bestLocalSim = 0
  for (const r of localRows) {
    const sim = titleSimilarity(r.title, q)
    if (sim > bestLocalSim) { bestLocalSim = sim; bestLocal = r }
  }
  if (bestLocal && bestLocalSim >= 0.86) {
    return getPaper(db, bestLocal.id)
  }

  const [sx, oaRes, axRes] = await Promise.all([
    searxngSearch(db, q, { profile: 'papers', limit: 8 }),
    openAlexSearch(db, q, { limit: 6 }),
    arxivSearch(db, q, { maxResults: 6 }),
  ])

  const candidates = []
  for (const r of sx.results || []) {
    if (r.arxivId || r.doi) {
      candidates.push({
        score: titleSimilarity(r.title, q) + (r.arxivId ? 0.15 : 0) + (r.rank <= 3 ? 0.08 : 0),
        arxivId: r.arxivId,
        doi: r.doi,
        title: r.title,
        url: r.url,
      })
    }
  }
  for (const w of oaRes) {
    candidates.push({
      score: titleSimilarity(w.title, q) + (w.arxivId ? 0.12 : 0) + Math.min(0.1, Math.log10((w.citationCount || 0) + 1) * 0.02),
      arxivId: w.arxivId,
      doi: w.doi,
      openAlexId: w.openAlexId,
      title: w.title,
    })
  }
  for (const a of axRes) {
    candidates.push({
      score: titleSimilarity(a.title, q) + 0.14,
      arxivId: a.arxivId,
      title: a.title,
    })
  }

  candidates.sort((a, b) => b.score - a.score)
  const top = candidates[0]
  if (!top || top.score < 0.25) {
    throw new Error(`Could not resolve paper matching "${q}". Try passing an arXiv ID or exact title.`)
  }

  if (top.arxivId) return resolvePaper(db, `arxiv:${top.arxivId}`, { enrichMetadata })
  if (top.openAlexId) return resolvePaper(db, `oa:${top.openAlexId}`, { enrichMetadata })
  if (top.doi) return resolvePaper(db, `doi:${top.doi}`, { enrichMetadata })
  throw new Error(`Resolved candidate "${top.title}" lacked canonical identifiers.`)
}

function mergeMetadata(base, ax, oa, s2) {
  const arxivId = ax?.arxivId || base?.arxivId || oa?.arxivId || s2?.arxivId || null
  const doi = ax?.doi || oa?.doi || s2?.doi || base?.doi || null
  const openAlexId = oa?.openAlexId || base?.openAlexId || null
  const s2Id = s2?.s2Id || base?.s2Id || null
  const title = ax?.title || s2?.title || oa?.title || base?.title || arxivId || openAlexId || doi
  const id = canonicalId({ arxivId, doi, openAlexId, s2Id, title })

  return {
    id,
    arxivId,
    arxivVersion: ax?.arxivVersion || base?.arxivVersion || oa?.arxivVersion || null,
    doi,
    openAlexId,
    s2Id,
    title,
    authors: (ax?.authors?.length ? ax.authors : s2?.authors?.length ? s2.authors : oa?.authors) || [],
    year: ax?.year || oa?.year || s2?.year || base?.year || null,
    publishedDate: ax?.publishedDate || oa?.publishedDate || s2?.publishedDate || base?.publishedDate || null,
    venue: oa?.venue && oa.venue !== 'arXiv' ? oa.venue : (s2?.venue || ax?.venue || oa?.venue || null),
    abstract: pickLongest(ax?.abstract, s2?.abstract, oa?.abstract, base?.abstract),
    url: arxivId ? `https://arxiv.org/abs/${arxivId}` : (oa?.url || s2?.url || base?.url || null),
    pdfUrl: arxivId ? `https://arxiv.org/pdf/${arxivId}.pdf` : (oa?.pdfUrl || s2?.pdfUrl || base?.pdfUrl || null),
    citationCount: Math.max(oa?.citationCount || 0, s2?.citationCount || 0, base?.citationCount || 0),
    referenceCount: Math.max(oa?.referenceCount || 0, s2?.referenceCount || 0, base?.referenceCount || 0),
    influentialCitationCount: Math.max(s2?.influentialCitationCount || 0, base?.influentialCitationCount || 0),
    specter2: s2?.specter2 || null,
    rawMeta: {
      ...(oa?.rawMeta || {}),
      ...(s2?.rawMeta || {}),
      ...(ax?.rawMeta || {}),
    },
  }
}

function pickLongest(...vals) {
  let best = null
  for (const v of vals) {
    if (v && (!best || v.length > best.length)) best = v
  }
  return best
}

// Resolve parsed LaTeX bibkeys against S2 references and OpenAlex referenced_works
async function linkBibkeysToCanonicalPapers(db, paper, parsed) {
  const keyToPaper = new Map()

  // Hydrate known references from OpenAlex + S2 to link bibkeys with real canonical IDs & citation counts
  const refOaIds = paper.rawMeta?.referencedOaIds || []
  const [oaRefs, s2Refs] = await Promise.all([
    refOaIds.length ? openAlexBatchGet(db, refOaIds.slice(0, 90)) : Promise.resolve([]),
    s2GetReferences(db, { arxivId: paper.arxivId, doi: paper.doi, s2Id: paper.s2Id }, { limit: 80 }),
  ])

  const knownRefs = []
  const byArxiv = new Map()
  const byDoi = new Map()

  const addRef = refPaper => {
    if (!refPaper || !refPaper.title) return
    const saved = upsertPaper(db, refPaper)
    knownRefs.push(saved)
    if (saved.arxivId) byArxiv.set(saved.arxivId, saved)
    if (saved.doi) byDoi.set(saved.doi.toLowerCase(), saved)
  }

  for (const w of oaRefs) addRef(w)
  for (const r of s2Refs) {
    addRef(r.paper)
    // Also persist S2 citation edge
    const { intent, cues } = classifyEpistemicIntent({
      contexts: r.contexts,
      s2Intents: r.intents,
      title: r.paper.title,
    })
    const savedRef = findPaperByAnyId(db, r.paper) || r.paper
    upsertCitation(db, {
      citingId: paper.id,
      citedId: savedRef.id,
      citedTitle: savedRef.title,
      citedYear: savedRef.year,
      sectionRole: r.intents?.includes('methodology') ? 'method' : 'unknown',
      epistemicIntent: intent,
      intentCues: cues,
      contexts: (r.contexts || []).map(sentence => ({ sentence, sectionRole: 'unknown' })),
      mentionCount: Math.max(1, (r.contexts || []).length),
      inMethod: r.intents?.includes('methodology'),
      isInfluential: r.isInfluential,
      source: 's2',
      loadBearingScore: computeLoadBearingScore({
        sectionRole: r.intents?.includes('methodology') ? 'method' : 'unknown',
        epistemicIntent: intent,
        mentionCount: Math.max(1, (r.contexts || []).length),
        inMethod: r.intents?.includes('methodology'),
        isInfluential: r.isInfluential,
        citedCitationCount: savedRef.citationCount,
      }),
    })
  }

  // Persist OpenAlex references too (ensures coverage even if S2 is rate-limited)
  for (const w of oaRefs) {
    const savedRef = findPaperByAnyId(db, w) || w
    upsertCitation(db, {
      citingId: paper.id,
      citedId: savedRef.id,
      citedTitle: savedRef.title,
      citedYear: savedRef.year,
      sectionRole: 'unknown',
      epistemicIntent: 'background',
      source: 'openalex',
      loadBearingScore: computeLoadBearingScore({ citedCitationCount: savedRef.citationCount }),
    })
  }

  // Match each LaTeX inline citation bibkey to canonical paper
  for (const ic of parsed.inlineCitations || []) {
    const bib = ic.bib || {}
    let matched = null
    if (bib.arxivId && byArxiv.has(bib.arxivId)) {
      matched = byArxiv.get(bib.arxivId)
    } else if (bib.doi && byDoi.has(bib.doi.toLowerCase())) {
      matched = byDoi.get(bib.doi.toLowerCase())
    } else if (bib.title) {
      let bestSim = 0
      for (const cand of knownRefs) {
        const sim = titleSimilarity(bib.title, cand.title)
        if (sim > bestSim) { bestSim = sim; matched = cand }
      }
      if (bestSim < 0.68) matched = null
    }

    // If bib has an arXiv ID not yet in DB, create a lightweight stub paper node so graph edges stay canonical!
    let citedId
    let citedTitle = bib.title || ic.bibkey
    let citedYear = bib.year || null
    let citedCitationCount = 0

    if (matched) {
      citedId = matched.id
      citedTitle = matched.title
      citedYear = matched.year || citedYear
      citedCitationCount = matched.citationCount || 0
    } else if (bib.arxivId) {
      const stub = upsertPaper(db, {
        id: `arxiv:${bib.arxivId}`,
        arxivId: bib.arxivId,
        doi: bib.doi || null,
        title: bib.title || `arXiv:${bib.arxivId}`,
        authors: bib.authors || [],
        year: bib.year || null,
        url: `https://arxiv.org/abs/${bib.arxivId}`,
        pdfUrl: `https://arxiv.org/pdf/${bib.arxivId}.pdf`,
      })
      citedId = stub.id
      citedTitle = stub.title
    } else {
      citedId = `bib:${paper.id}:${ic.bibkey}`
    }

    keyToPaper.set(ic.bibkey, { citedId, citedTitle })

    // Recompute load-bearing score with actual citationCount IDF!
    const lbScore = computeLoadBearingScore({
      sectionRole: ic.sectionRole,
      epistemicIntent: ic.epistemicIntent,
      mentionCount: ic.mentionCount,
      inMethod: ic.inMethod,
      inTable: ic.inTable,
      nearEquation: ic.nearEquation,
      citedCitationCount,
    })

    upsertCitation(db, {
      citingId: paper.id,
      citedId,
      bibkey: ic.bibkey,
      citedTitle,
      citedYear,
      sectionRole: ic.sectionRole,
      sectionTitle: ic.sectionTitle,
      epistemicIntent: ic.epistemicIntent,
      intentCues: ic.intentCues,
      contexts: ic.contexts,
      mentionCount: ic.mentionCount,
      inMethod: ic.inMethod,
      inTable: ic.inTable,
      nearEquation: ic.nearEquation,
      source: 'latex',
      loadBearingScore: lbScore,
    })
  }

  // Persist canonicalized co-citation pairs!
  for (const pair of parsed.coCitationPairs || []) {
    const a = keyToPaper.get(pair.keyA)?.citedId
    const b = keyToPaper.get(pair.keyB)?.citedId
    if (a && b && a !== b) {
      upsertCoCitation(db, {
        paperA: a,
        paperB: b,
        citingId: paper.id,
        contextType: pair.contextType,
        sentence: pair.sentence,
      })
    }
  }
}

export async function ensurePaperParsed(db, queryOrId, { force = false, includeCodeSearch = false } = {}) {
  let paper
  if (typeof queryOrId === 'string') {
    const parsedId = parseIdentifier(queryOrId)
    const fastCached = parsedId.id ? findPaperByAnyId(db, { id: parsedId.id, arxivId: parsedId.arxiv?.base, openAlexId: parsedId.openAlexId, s2Id: parsedId.s2Id, doi: parsedId.doi }) : null
    if (!force && fastCached && fastCached.sourceFidelity !== 'metadata_only' && fastCached.methodCard) {
      return fastCached
    }
    paper = await resolvePaper(db, queryOrId)
  } else {
    paper = queryOrId
  }
  if (!force && paper.sourceFidelity !== 'metadata_only' && paper.methodCard) {
    return paper
  }

  let parsed = null
  if (paper.arxivId) {
    parsed = await parseArxivPaper(paper.arxivId)
  }

  let extraCodeUrls = parsed?.codeUrls || []
  if (includeCodeSearch && extraCodeUrls.length === 0) {
    const q = paper.arxivId ? `"${paper.arxivId}" OR "${paper.title.slice(0, 70)}"` : `"${paper.title.slice(0, 80)}"`
    const sxCode = await searxngSearch(db, q, { profile: 'code', limit: 5 })
    extraCodeUrls = (sxCode.results || []).filter(r => r.isCode).map(r => r.url).slice(0, 5)
  }

  const spans = parsed?.spans || []
  const { methodCard, dbComponents } = extractMethodCard(paper, spans, extraCodeUrls)

  if (spans.length) replaceSpans(db, paper.id, spans)
  replaceComponents(db, paper.id, dbComponents)

  const updated = upsertPaper(db, {
    ...paper,
    codeUrls: [...new Set([...(paper.codeUrls || []), ...extraCodeUrls])],
    sourceFidelity: parsed?.sourceFidelity || paper.sourceFidelity || 'metadata_only',
    methodCard,
    parsedAt: new Date().toISOString(),
    rawMeta: {
      ...(paper.rawMeta || {}),
      parseStats: parsed?.stats || null,
    },
  })

  if (parsed) {
    await linkBibkeysToCanonicalPapers(db, updated, parsed)
  }

  return getPaper(db, updated.id)
}

export async function inspectPaper(db, queryOrId, { view = 'card', limit = 15, allVersions = true, maxVersions = 6 } = {}) {
  const paper = await ensurePaperParsed(db, queryOrId, { includeCodeSearch: view === 'code' || view === 'card' })

  const header = {
    id: paper.id,
    arxivId: paper.arxivId,
    arxivVersion: paper.arxivVersion,
    doi: paper.doi,
    openAlexId: paper.openAlexId,
    s2Id: paper.s2Id,
    title: paper.title,
    authors: paper.authors.slice(0, 12),
    year: paper.year,
    publishedDate: paper.publishedDate,
    venue: paper.venue,
    citationCount: paper.citationCount,
    referenceCount: paper.referenceCount,
    sourceFidelity: paper.sourceFidelity,
    url: paper.url,
    pdfUrl: paper.pdfUrl,
    codeUrls: paper.codeUrls,
  }

  if (view === 'card') {
    return {
      paper: header,
      abstract: paper.abstract,
      methodCard: paper.methodCard,
      parseStats: paper.rawMeta?.parseStats || null,
    }
  }

  if (view === 'outline') {
    const sections = db.prepare(`
      SELECT span_key, kind, section_title, section_role, line_start, line_end, length(text) AS chars
      FROM spans WHERE paper_id = ? AND kind IN ('section', 'ablation', 'limitation', 'algorithm')
      ORDER BY id ASC
    `).all(paper.id)
    return { paper: header, sections }
  }

  if (view === 'equations') {
    const eqs = db.prepare(`
      SELECT span_key, section_title, section_role, label, line_start, line_end, text, meta_json
      FROM spans WHERE paper_id = ? AND kind = 'equation'
      ORDER BY id ASC LIMIT ?
    `).all(paper.id, limit).map(r => ({
      spanKey: r.span_key,
      sectionTitle: r.section_title,
      sectionRole: r.section_role,
      label: r.label,
      lineStart: r.line_start,
      latex: r.text,
      context: JSON.parse(r.meta_json || '{}').context || '',
    }))
    return { paper: header, totalReturned: eqs.length, equations: eqs }
  }

  if (view === 'tables') {
    const tabs = db.prepare(`
      SELECT span_key, section_title, section_role, label, line_start, text, meta_json
      FROM spans WHERE paper_id = ? AND kind = 'table'
      ORDER BY id ASC LIMIT ?
    `).all(paper.id, limit).map(r => ({
      spanKey: r.span_key,
      sectionTitle: r.section_title,
      label: r.label,
      lineStart: r.line_start,
      caption: JSON.parse(r.meta_json || '{}').caption || '',
      content: r.text,
    }))
    return { paper: header, totalReturned: tabs.length, tables: tabs }
  }

  if (view === 'ablations' || view === 'limitations') {
    const role = view === 'ablations' ? 'ablation' : 'limitation'
    const rows = db.prepare(`
      SELECT span_key, kind, section_title, section_role, line_start, line_end, text
      FROM spans WHERE paper_id = ? AND (section_role = ? OR kind = ? OR lower(text) LIKE ?)
      ORDER BY CASE WHEN section_role = ? THEN 0 ELSE 1 END, id ASC
      LIMIT ?
    `).all(paper.id, role, role, view === 'ablations' ? '%ablation%' : '%limitation%', role, limit)
    return { paper: header, [view]: rows }
  }

  if (view === 'citations') {
    const cits = db.prepare(`
      SELECT cited_id, bibkey, cited_title, cited_year, section_role, epistemic_intent,
             mention_count, in_method, in_table, near_equation, load_bearing_score, contexts_json
      FROM citations WHERE citing_id = ?
      ORDER BY load_bearing_score DESC LIMIT ?
    `).all(paper.id, limit).map(r => ({
      citedId: r.cited_id,
      bibkey: r.bibkey,
      title: r.cited_title,
      year: r.cited_year,
      sectionRole: r.section_role,
      epistemicIntent: r.epistemic_intent,
      mentionCount: r.mention_count,
      inMethod: Boolean(r.in_method),
      inTable: Boolean(r.in_table),
      nearEquation: Boolean(r.near_equation),
      loadBearingScore: r.load_bearing_score,
      sampleContext: JSON.parse(r.contexts_json || '[]')[0]?.sentence || null,
    }))
    return { paper: header, topCitations: cits }
  }

  if (view === 'version_diff') {
    if (!paper.arxivId) return { paper: header, error: 'Version diff requires an arXiv paper.' }
    const versions = await arxivGetVersionHistory(db, paper.arxivId)
    if (versions.length < 2) {
      return { paper: header, versions, note: 'Only one arXiv version exists (no revision diff).' }
    }

    // Choose which versions to inspect: all versions when <= maxVersions (default 6), else v1 + v2 + evenly sampled + penultimate + latest
    let selected = versions
    const cap = Math.max(2, Math.min(maxVersions, 10))
    if (!allVersions) {
      selected = [versions[0], versions[versions.length - 1]]
    } else if (versions.length > cap) {
      const idxSet = new Set([0, 1, versions.length - 2, versions.length - 1])
      const remaining = cap - idxSet.size
      for (let k = 1; k <= remaining; k++) {
        idxSet.add(Math.round((k * (versions.length - 1)) / (remaining + 1)))
      }
      selected = [...idxSet].sort((a, b) => a - b).map(i => versions[i])
    }

    // Parse versions politely in chunks of 3
    const parsedEntries = []
    for (let i = 0; i < selected.length; i += 3) {
      const batch = selected.slice(i, i + 3)
      const results = await Promise.all(batch.map(async v => ({
        ...v,
        parsed: await parseArxivPaper(paper.arxivId, v.version),
      })))
      parsedEntries.push(...results)
    }

    const seq = diffVersionSequence(parsedEntries)
    if (!seq) {
      return { paper: header, versions, error: 'Could not parse LaTeX/HTML for at least two versions.' }
    }

    return {
      paper: header,
      versions,
      inspectedVersions: parsedEntries.filter(e => e.parsed).map(e => e.version),
      diff: seq.overallDiff,
      pairwiseDiffs: seq.pairwiseDiffs,
    }
  }

  if (view === 'rebuttals') {
    const orSummary = await getOpenReviewSummary(db, { title: paper.title, openReviewId: paper.openReviewId })
    if (orSummary?.forumId && !paper.openReviewId) {
      upsertPaper(db, { ...paper, openReviewId: orSummary.forumId })
    }
    return {
      paper: header,
      openReview: orSummary || { found: false, note: 'No matching OpenReview forum found.' },
    }
  }

  if (view === 'code') {
    const q = paper.arxivId ? `"${paper.arxivId}" OR "${paper.title.slice(0, 75)}"` : `"${paper.title.slice(0, 80)}"`
    const sxCode = await searxngSearch(db, q, { profile: 'code', limit: 10 })
    const found = (sxCode.results || []).map(r => ({ title: r.title, url: r.url, engine: r.engine, snippet: r.snippet }))
    return {
      paper: header,
      extractedFromPaper: paper.codeUrls,
      searxngCodeAndModels: found,
    }
  }

  throw new Error(`Unknown inspect view: ${view}`)
}

export async function readPaperSpan(db, queryOrId, { spanKey, query, sectionRole, kind, limit = 8 } = {}) {
  const paper = await ensurePaperParsed(db, queryOrId)

  if (spanKey) {
    const row = db.prepare('SELECT * FROM spans WHERE paper_id = ? AND (span_key = ? OR label = ?)').get(paper.id, spanKey, spanKey)
    if (!row) {
      const avail = db.prepare('SELECT span_key, kind, section_title FROM spans WHERE paper_id = ? LIMIT 30').all(paper.id)
      return { paperId: paper.id, title: paper.title, error: `Span "${spanKey}" not found.`, availableSample: avail }
    }
    return {
      paperId: paper.id,
      title: paper.title,
      sourceFidelity: paper.sourceFidelity,
      span: {
        spanKey: row.span_key,
        kind: row.kind,
        sectionTitle: row.section_title,
        sectionRole: row.section_role,
        label: row.label,
        lineStart: row.line_start,
        lineEnd: row.line_end,
        text: row.text,
        meta: JSON.parse(row.meta_json || '{}'),
      },
    }
  }

  if (query) {
    // Sanitize FTS5 query safely
    const safeTerms = query.match(/[a-zA-Z0-9_+-]{2,}/g) || []
    if (!safeTerms.length) return { paperId: paper.id, title: paper.title, matches: [] }
    const ftsQuery = safeTerms.map(t => `"${t.replace(/"/g, '')}"`).join(' OR ')
    const whereExtra = []
    const params = [ftsQuery, paper.id]
    if (sectionRole) { whereExtra.push('s.section_role = ?'); params.push(sectionRole) }
    if (kind) { whereExtra.push('s.kind = ?'); params.push(kind) }
    params.push(limit)

    const rows = db.prepare(`
      SELECT s.span_key, s.kind, s.section_title, s.section_role, s.label, s.line_start, s.line_end, s.text,
             bm25(spans_fts) AS rank
      FROM spans_fts
      JOIN spans s ON s.paper_id = spans_fts.paper_id AND s.span_key = spans_fts.span_key
      WHERE spans_fts MATCH ? AND spans_fts.paper_id = ? ${whereExtra.length ? 'AND ' + whereExtra.join(' AND ') : ''}
      ORDER BY rank ASC
      LIMIT ?
    `).all(...params)

    return {
      paperId: paper.id,
      title: paper.title,
      sourceFidelity: paper.sourceFidelity,
      query,
      matches: rows.map(r => ({
        spanKey: r.span_key,
        kind: r.kind,
        sectionTitle: r.section_title,
        sectionRole: r.section_role,
        label: r.label,
        lineStart: r.line_start,
        lineEnd: r.line_end,
        text: r.text,
      })),
    }
  }

  // Filter by sectionRole / kind
  const clauses = ['paper_id = ?']
  const params = [paper.id]
  if (sectionRole) { clauses.push('section_role = ?'); params.push(sectionRole) }
  if (kind) { clauses.push('kind = ?'); params.push(kind) }
  params.push(limit)
  const rows = db.prepare(`SELECT * FROM spans WHERE ${clauses.join(' AND ')} ORDER BY id ASC LIMIT ?`).all(...params)
  return {
    paperId: paper.id,
    title: paper.title,
    sourceFidelity: paper.sourceFidelity,
    matches: rows.map(r => ({
      spanKey: r.span_key,
      kind: r.kind,
      sectionTitle: r.section_title,
      sectionRole: r.section_role,
      label: r.label,
      lineStart: r.line_start,
      lineEnd: r.line_end,
      text: r.text,
    })),
  }
}
