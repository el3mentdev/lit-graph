import { arxivSearch } from './connectors/arxiv.js'
import {
  getOpenAlexStatus,
  openAlexBatchGet,
  openAlexFindBySharedReferences,
  openAlexGetWork,
  openAlexGraphConstrainedSearch,
  openAlexSearch,
} from './connectors/openalex.js'
import { getS2Status, s2Search } from './connectors/s2.js'
import { searxngSearch } from './connectors/searxng.js'
import { cosineSimilarity, decodeVector, findPaperByAnyId, getPaper, upsertPaper } from './db.js'
import { embedQuery, ensurePaperEmbeddings, searchDenseLocal } from './embeddings.js'
import { canonicalId, normalizeTitle } from './ids.js'

// Multi-Facet Hybrid + Bidirectional Citation-Graph + Local Dense Semantic Search (v3):
// 1. Multi-facet query decomposition (full query + core proper-noun/acronym terms + generic ML expansions)
// 2. Local SQLite FTS5 + Local Dense Ollama `nomic-embed-text` Cosine Search
// 3. Multi-profile Local SearXNG (science engines + site:arxiv.org web index) + OpenAlex + arXiv AND
// 4. Bidirectional 1-Hop Citation-Graph Consensus Expansion:
//    - Backward consensus (shared ancestors cited by >=2 seeds)
//    - Forward graph-constrained search (OpenAlex cites:<seed+ancestor anchors> + query concepts!)
//    - Bibliographic-coupling twins (papers sharing discriminative non-hub references with seeds)
// 5. Dense Semantic Reranking (`nomic-embed-text` cached in SQLite) to bridge vocabulary gaps!

const ML_SYNONYMS = [
  ['grpo', 'group relative policy optimization', 'dr. grpo', 'dapo', 'gspo'],
  ['rlvr', 'verifiable rewards', 'outcome reward', 'reasoning rl', 'rule-based reward'],
  ['sft', 'supervised fine-tuning', 'cold-start', 'instruction tuning'],
  ['dpo', 'direct preference optimization', 'simpo', 'orpo', 'ipo', 'kto'],
  ['forgetting', 'catastrophic forgetting', 'plasticity', 'retention', 'alignment tax'],
  ['kl', 'kl penalty', 'kl divergence', 'reference policy', 'anchoring'],
  ['length bias', 'response length', 'token-level loss', 'difficulty bias', 'entropy collapse'],
  ['off-policy', 'policy lag', 'staleness', 'asynchronous rl', 'importance sampling'],
  ['moving anchor', 'weight averaged', 'reference reset', 'ema policy', 'policy mirror descent'],
  ['ewc', 'elastic weight consolidation', 'online laplace', 'fisher information', 'k-fac'],
  ['process reward', 'step-level reward', 'process supervision', 'verifier'],
]

// Strictly generic ML/RL/SFT acronym & concept synonym definitions (zero paper titles).
const EXPANSION_MAP = [
  [/\bmoving\s+anchor\b|\bema\b.*\breference\b|\breference\s+policy\b/i, '"weight averaged" OR "moving reference" OR "policy mirror descent" RLHF'],
  [/\brlvr\b/i, '"verifiable rewards" reinforcement learning reasoning LLM'],
  [/\bewc\b/i, '"elastic weight consolidation" Fisher catastrophic forgetting'],
  [/\bdpo\b/i, '"direct preference optimization" preference alignment'],
  [/\bgrpo\b/i, '"group relative policy optimization" reinforcement learning'],
  [/\bsft\b/i, '"supervised fine-tuning" reinforcement learning post-training'],
  [/\bprocess\s+reward\b|\bprm\b/i, '"process reward model" step-level verifier reasoning'],
  [/\boff-?policy\b|\bstaleness\b/i, 'asynchronous off-policy reinforcement learning importance sampling LLM'],
]

const QUERY_STOP = new Set([
  'the', 'and', 'for', 'with', 'that', 'this', 'from', 'are', 'our', 'can', 'using', 'based',
  'via', 'into', 'over', 'under', 'about', 'how', 'what', 'why', 'when', 'where', 'which',
  'or', 'not', 'paper', 'papers', 'llm', 'llms', 'model', 'models', 'learning', 'training',
  'before', 'after', 'during', 'does', 'really',
])

const BENCHMARK_NOISE_RE = /\b(gsm8k|training verifiers to solve math|measuring mathematical problem solving|attention is all you need|adam:\s*a method for stochastic|decoupled weight decay|lora:\s*low-rank|qwen2\.?5?\s+technical|llama\s*3\s+herd|gpt-?4\s+technical|pytorch|vllm|flashattention|imagenet|bert:\s*pre-training)\b/i

export function extractQueryTerms(query) {
  const toks = (String(query || '').toLowerCase().match(/[a-z0-9_+-]{2,}/g) || [])
  const distinctive = [...new Set(toks.filter(t => !QUERY_STOP.has(t)))]
  return distinctive.length ? distinctive : [...new Set(toks)]
}

function extractQueryBigrams(query) {
  const words = (String(query || '').toLowerCase().match(/[a-z0-9_+-]{2,}/g) || [])
  const bigrams = []
  for (let i = 0; i + 1 < words.length; i++) {
    if (!QUERY_STOP.has(words[i]) && !QUERY_STOP.has(words[i + 1])) {
      bigrams.push(`${words[i]} ${words[i + 1]}`)
    }
  }
  return [...new Set(bigrams)]
}

function extractAcronyms(query) {
  return [...new Set((String(query || '').match(/\b[A-Z][A-Za-z0-9-]{1,10}\b/g) || []).filter(w => /[A-Z]{2}|[0-9]/.test(w)))]
}

function extractProperMethodTerms(query) {
  return [...new Set(
    (String(query || '').match(/\b[A-Z][A-Za-z0-9-]{1,14}\b/g) || [])
      .filter(w => !QUERY_STOP.has(w.toLowerCase()))
      .map(w => w.toLowerCase())
  )]
}

export function buildQueryFacets(query) {
  const q = String(query || '').trim()
  const terms = extractQueryTerms(q)
  const acronyms = extractAcronyms(q)
  const properTerms = extractProperMethodTerms(q)
  const bigrams = extractQueryBigrams(q)

  const genericMl = new Set(['reinforcement', 'catastrophic', 'optimization', 'generalization', 'preference', 'alignment', 'continual'])
  const rankedTerms = [...terms].sort((a, b) => {
    const sc = w =>
      (acronyms.some(ac => ac.toLowerCase() === w) ? 24 : 0) +
      (properTerms.includes(w) ? 16 : 0) +
      (genericMl.has(w) ? -4 : 0) +
      Math.min(10, w.length)
    return sc(b) - sc(a)
  })
  const coreTerms = rankedTerms.slice(0, 4).join(' ')
  // Tight 2-3 term query for OpenAlex graph-constrained forward search (cites:anchors & search=...)
  const forwardTerms = rankedTerms.slice(0, 2).join(' ')

  let expandedQuery = null
  for (const [re, exp] of EXPANSION_MAP) {
    if (re.test(q)) {
      expandedQuery = exp
      break
    }
  }
  if (!expandedQuery) {
    const qLow = q.toLowerCase()
    const matchedSyns = ML_SYNONYMS
      .filter(group => group.some(g => qLow.includes(g)))
      .map(group => group.find(g => !qLow.includes(g)))
      .filter(Boolean)
    if (matchedSyns.length) {
      expandedQuery = `${rankedTerms.slice(0, 2).join(' ')} ${matchedSyns[0]}`
    }
  }

  const expandedTerms = new Set(terms)
  const qLow = q.toLowerCase()
  for (const group of ML_SYNONYMS) {
    if (group.some(g => qLow.includes(g))) {
      for (const alias of group) {
        for (const t of extractQueryTerms(alias)) expandedTerms.add(t)
      }
    }
  }

  return {
    full: q,
    core: coreTerms || q,
    forwardQuery: forwardTerms || coreTerms || q,
    expanded: expandedQuery,
    terms,
    bigrams,
    acronyms: acronyms.map(a => a.toLowerCase()),
    expandedTerms: [...expandedTerms],
  }
}

function computeRelevanceSignals(facets, candidate) {
  const { terms, bigrams, acronyms, expandedTerms } = facets
  if (!terms.length) return { hits: 0, titleHits: 0, phraseHits: 0, titlePhraseHits: 0, acronymHits: 0, expandedHits: 0, ratio: 1 }

  const titleLow = String(candidate.title || '').toLowerCase()
  const bodyLow = `${titleLow} ${candidate.snippet || ''} ${candidate._raw?.abstract || ''}`.toLowerCase()

  let hits = 0
  let titleHits = 0
  let acronymHits = 0
  for (const t of terms) {
    const stem = t.length > 5 ? t.slice(0, -1) : t
    if (bodyLow.includes(t) || (stem.length >= 4 && bodyLow.includes(stem))) {
      hits++
      if (titleLow.includes(t) || (stem.length >= 4 && titleLow.includes(stem))) titleHits++
      if (acronyms.includes(t)) acronymHits++
    }
  }

  let phraseHits = 0
  let titlePhraseHits = 0
  for (const bg of bigrams) {
    if (bodyLow.includes(bg)) {
      phraseHits++
      if (titleLow.includes(bg)) titlePhraseHits++
    }
  }

  let expandedHits = 0
  for (const et of expandedTerms) {
    if (bodyLow.includes(et)) expandedHits++
  }

  return { hits, titleHits, phraseHits, titlePhraseHits, acronymHits, expandedHits, ratio: hits / terms.length }
}

function sanitizeFtsQuery(q) {
  const tokens = extractQueryTerms(q)
  if (!tokens.length) return null
  return tokens.map(t => `"${t.replace(/"/g, '')}"`).join(' OR ')
}

function localFtsSearch(db, query, facets, { component, stage, fromYear, limit = 15 } = {}) {
  const byId = new Map()

  const addLocal = (row, channel, spanHit = null) => {
    if (fromYear && row.year && row.year < fromYear) return
    if (!byId.has(row.id)) {
      byId.set(row.id, {
        id: row.id,
        arxivId: row.arxiv_id,
        openAlexId: row.openalex_id,
        title: row.title,
        year: row.year,
        publishedDate: row.published_date,
        venue: row.venue,
        citationCount: row.citation_count,
        url: row.url,
        abstract: row.abstract,
        sourceFidelity: row.source_fidelity,
        spanHit,
        channel,
      })
    } else if (spanHit && !byId.get(row.id).spanHit) {
      byId.get(row.id).spanHit = spanHit
    }
  }

  if (component || stage) {
    const targets = [component, stage].filter(Boolean)
    const placeholders = targets.map(() => '?').join(',')
    const rows = db.prepare(`
      SELECT p.*
      FROM papers p
      JOIN paper_components pc ON pc.paper_id = p.id
      WHERE pc.component IN (${placeholders})
      GROUP BY p.id
      HAVING COUNT(DISTINCT pc.component) >= ?
      ORDER BY p.citation_count DESC
      LIMIT ?
    `).all(...targets, targets.length, limit)
    for (const r of rows) addLocal(r, 'local_component')
  }

  const ftsQ = sanitizeFtsQuery(query)
  if (ftsQ) {
    const minHits = Math.min(2, facets.terms.length)
    try {
      const pRows = db.prepare(`
        SELECT p.*, bm25(papers_fts) AS rank
        FROM papers_fts
        JOIN papers p ON p.id = papers_fts.paper_id
        WHERE papers_fts MATCH ?
        ORDER BY rank ASC
        LIMIT ?
      `).all(ftsQ, limit * 2)
      for (const r of pRows) {
        const sig = computeRelevanceSignals(facets, { title: r.title, snippet: r.abstract || '' })
        if (sig.hits >= minHits || sig.titleHits >= 1) addLocal(r, 'local_fts')
      }
    } catch { /* ignore */ }

    try {
      const sRows = db.prepare(`
        SELECT s.paper_id AS id, s.span_key, s.kind, s.section_title, s.section_role,
               substr(s.text, 1, 260) AS excerpt, p.title, p.arxiv_id, p.openalex_id, p.year, p.published_date,
               p.venue, p.citation_count, p.url, p.abstract, p.source_fidelity,
               bm25(spans_fts) AS rank
        FROM spans_fts
        JOIN spans s ON s.paper_id = spans_fts.paper_id AND s.span_key = spans_fts.span_key
        JOIN papers p ON p.id = s.paper_id
        WHERE spans_fts MATCH ?
        ORDER BY rank ASC
        LIMIT ?
      `).all(ftsQ, limit * 2)
      for (const r of sRows) {
        const sig = computeRelevanceSignals(facets, { title: r.title, snippet: `${r.abstract || ''} ${r.excerpt}` })
        if (sig.hits >= minHits || sig.phraseHits >= 1) {
          addLocal(r, 'local_fts', {
            spanKey: r.span_key, kind: r.kind, sectionRole: r.section_role, sectionTitle: r.section_title, excerpt: r.excerpt,
          })
        }
      }
    } catch { /* ignore */ }
  }

  return [...byId.values()].slice(0, limit)
}

// Bidirectional 1-Hop Citation-Graph Consensus Expansion:
// A) Backward Consensus: papers cited by >=2 top seeds (seminal parents & core baselines)
// B) Forward Graph-Constrained Search: recent papers CITING our seeds or top backward anchors that match query terms!
// C) Bibliographic-Coupling Twins: recent/concurrent papers sharing discriminative non-hub references with our seeds!
async function expandBidirectionalGraph(db, seeds, facets, { fromYear } = {}) {
  const seedIds = new Set(seeds.map(s => s.id))
  const oaVotes = new Map()
  const localVotes = new Map()
  const seedOaIds = []

  const recordVote = (map, targetId, seedTitle) => {
    if (!targetId || seedIds.has(targetId) || targetId.startsWith('bib:')) return
    if (!map.has(targetId)) map.set(targetId, new Set())
    map.get(targetId).add(seedTitle)
  }

  // Hydrate referencedOaIds & openAlexId for top 6 seeds in parallel
  const enrichedSeeds = await Promise.all(seeds.slice(0, 6).map(async s => {
    const cached = findPaperByAnyId(db, s)
    let refOaIds = cached?.rawMeta?.referencedOaIds || s._raw?.rawMeta?.referencedOaIds || []
    let oaId = cached?.openAlexId || s.openAlexId || null
    if ((!refOaIds.length || !oaId) && (s.arxivId || oaId || s.doi)) {
      const oa = await openAlexGetWork(db, { arxivId: s.arxivId, openAlexId: oaId, doi: s.doi })
      if (oa) {
        upsertPaper(db, oa)
        refOaIds = oa.rawMeta?.referencedOaIds || []
        oaId = oa.openAlexId || oaId
      }
    }
    if (oaId) seedOaIds.push(oaId)
    return { seed: s, oaId, refOaIds }
  }))

  for (const { seed, refOaIds } of enrichedSeeds) {
    for (const refOa of refOaIds) recordVote(oaVotes, refOa, seed.title)
    const outRows = db.prepare(`SELECT cited_id FROM citations WHERE citing_id = ? AND cited_id NOT LIKE 'bib:%'`).all(seed.id)
    for (const r of outRows) recordVote(localVotes, r.cited_id, seed.title)
    const inRows = db.prepare(`SELECT citing_id FROM citations WHERE cited_id = ?`).all(seed.id)
    for (const r of inRows) recordVote(localVotes, r.citing_id, seed.title)
    const coRows = db.prepare(`SELECT CASE WHEN paper_a = ? THEN paper_b ELSE paper_a END AS other_id FROM co_citations WHERE paper_a = ? OR paper_b = ?`).all(seed.id, seed.id, seed.id)
    for (const r of coRows) recordVote(localVotes, r.other_id, seed.title)
  }

  // 2A. Backward Consensus (papers cited by >=2 seeds)
  const hotOaIds = [...oaVotes.entries()]
    .filter(([, voters]) => voters.size >= 2)
    .sort((a, b) => b[1].size - a[1].size)
    .slice(0, 35)
    .map(([oaId]) => oaId)

  const resolvedOa = hotOaIds.length ? await openAlexBatchGet(db, hotOaIds) : []

  // Deduplicate same-title backward candidates keeping the canonical higher-cited edition
  // (prevents 0-cite same-title reuploads like 2507.10485 from shadowing EWC 1612.00796!)
  const backwardByTitle = new Map()
  for (const w of resolvedOa) {
    const nt = normalizeTitle(w.title)
    const prev = backwardByTitle.get(nt)
    if (!prev || (w.citationCount || 0) > (prev.citationCount || 0)) {
      backwardByTitle.set(nt, w)
    }
  }

  const backwardItems = []
  const backwardAnchorOaIds = []
  const seen = new Set(seedIds)

  const considerBackward = (paperObj, voterSet) => {
    if (!paperObj || !paperObj.title || seen.has(paperObj.id)) return
    if (fromYear && paperObj.year && paperObj.year < fromYear) return
    const isGenericHub = BENCHMARK_NOISE_RE.test(paperObj.title) && !facets.terms.some(t => t.length >= 4 && paperObj.title.toLowerCase().includes(t))
    if (isGenericHub) return

    const sig = computeRelevanceSignals(facets, { title: paperObj.title, snippet: paperObj.abstract || '' })
    if ((paperObj.citationCount || 0) > 65000 && sig.titleHits === 0 && sig.hits < 2) return

    // Keep candidates with either direct lexical match, synonym match, OR strong >=3 seed consensus
    // (dense reranking will subsequently verify semantic alignment for vocabulary-gap classics like "Let's Verify Step by Step"!)
    const votes = voterSet.size
    if (sig.hits === 0 && sig.expandedHits < 2 && votes < 3) return

    seen.add(paperObj.id)
    if (paperObj.openAlexId && (paperObj.citationCount || 0) < 40000) {
      backwardAnchorOaIds.push(paperObj.openAlexId)
    }
    const idf = 1 / Math.log(Math.E + (paperObj.citationCount || 0) / 1500)
    const consensusScore = votes * (1 + sig.hits * 0.65 + sig.titleHits * 0.85 + sig.expandedHits * 0.25) * Math.max(0.35, idf)

    backwardItems.push({
      ...paperObj,
      graphConsensus: {
        direction: 'backward',
        seedVotes: votes,
        viaSeeds: [...voterSet].slice(0, 4),
      },
      _consensusScore: consensusScore,
    })
  }

  for (const w of backwardByTitle.values()) {
    considerBackward(w, oaVotes.get(w.openAlexId) || new Set())
  }
  for (const [cid, voters] of localVotes.entries()) {
    if (voters.size >= 2 && !seen.has(cid)) {
      const p = getPaper(db, cid)
      if (p) considerBackward(p, voters)
    }
  }
  backwardItems.sort((a, b) => b._consensusScore - a._consensusScore)

  // 2B & 2C in parallel: Forward Graph-Constrained Search + Discriminative Bibliographic Coupling!
  const forwardAnchors = [...new Set([...seedOaIds.slice(0, 4), ...backwardAnchorOaIds.slice(0, 4)])]
  const discriminativeRefs = [...backwardByTitle.values()]
    .filter(w => w.openAlexId && (w.citationCount || 0) > 0 && (w.citationCount || 0) < 12000)
    .sort((a, b) => (oaVotes.get(b.openAlexId)?.size || 0) - (oaVotes.get(a.openAlexId)?.size || 0) || (a.citationCount || 0) - (b.citationCount || 0))
    .slice(0, 6)
    .map(w => w.openAlexId)

  const [fwdCore, fwdFull, coupledRaw] = await Promise.all([
    forwardAnchors.length ? openAlexGraphConstrainedSearch(db, forwardAnchors, facets.forwardQuery, { limit: 15, fromYear }) : Promise.resolve([]),
    forwardAnchors.length && facets.core !== facets.forwardQuery
      ? openAlexGraphConstrainedSearch(db, forwardAnchors, facets.core, { limit: 12, fromYear })
      : Promise.resolve([]),
    discriminativeRefs.length >= 2
      ? openAlexFindBySharedReferences(db, discriminativeRefs, { limit: 25, fromYear: fromYear || 2024 })
      : Promise.resolve([]),
  ])

  const forwardItems = []
  const fwdSeen = new Set([...seedIds, ...backwardItems.map(b => b.id)])
  for (const w of [...fwdCore, ...fwdFull]) {
    if (!w || !w.title || fwdSeen.has(w.id)) continue
    const sig = computeRelevanceSignals(facets, { title: w.title, snippet: w.abstract || '' })
    if (sig.hits === 0 && sig.expandedHits < 2) continue
    fwdSeen.add(w.id)
    forwardItems.push({
      ...w,
      graphConsensus: {
        direction: 'forward',
        seedVotes: 2,
        viaSeeds: ['graph-constrained forward search from seed & ancestor anchors'],
      },
      _consensusScore: (sig.hits * 1.4 + sig.titleHits * 1.5 + Math.log10((w.citationCount || 0) + 1) * 0.4 + ((w.year || 0) >= 2025 ? 0.8 : 0)),
    })
  }
  forwardItems.sort((a, b) => b._consensusScore - a._consensusScore)

  // Score bibliographic-coupling twins (catches 0-citation brand-new Dec 2026 drops!)
  const discSet = new Set(discriminativeRefs)
  const coupledItems = []
  for (const w of coupledRaw) {
    if (!w || !w.title || fwdSeen.has(w.id)) continue
    const shared = (w.rawMeta?.referencedOaIds || []).filter(id => discSet.has(id)).length
    if (shared < 2) continue
    const sig = computeRelevanceSignals(facets, { title: w.title, snippet: w.abstract || '' })
    if (sig.hits === 0 && sig.expandedHits < 2) continue
    fwdSeen.add(w.id)
    coupledItems.push({
      ...w,
      graphConsensus: {
        direction: 'bib_coupling',
        seedVotes: shared,
        viaSeeds: [`shares ${shared} discriminative non-hub references with seeds`],
      },
      _consensusScore: shared * 1.2 + sig.hits + sig.titleHits * 1.2,
    })
  }
  coupledItems.sort((a, b) => b._consensusScore - a._consensusScore)

  return {
    backward: backwardItems.slice(0, 10),
    forward: forwardItems.slice(0, 8),
    bibCoupling: coupledItems.slice(0, 6),
  }
}

export async function hybridSearch(db, query, {
  mode = 'hybrid', // hybrid | graph | local | fresh_arxiv | critiques | code | component
  graphExpand,     // defaults to true in hybrid/graph modes; pass false for pure flat search
  denseRerank = true,
  component,
  stage,
  fromYear,
  sort = 'relevance', // relevance | recent | citations
  anchorPaperId,
  limit = 15,
} = {}) {
  const useGraphExpand = graphExpand !== undefined ? Boolean(graphExpand) : (mode === 'graph' || mode === 'hybrid')
  const facets = buildQueryFacets(query)
  const RRF_K = 40
  const fused = new Map()
  const channelStatus = {}

  const addCandidate = (item, rank, channelName, weight = 1.0) => {
    if (!item || !item.title) return
    if (fromYear && item.year && item.year < fromYear) return

    const normT = normalizeTitle(item.title)
    const id = item.id || canonicalId({ arxivId: item.arxivId, doi: item.doi, openAlexId: item.openAlexId, s2Id: item.s2Id, url: item.url, title: item.title })
    let key = id
    if (!fused.has(key)) {
      for (const [existingKey, existingVal] of fused.entries()) {
        if (normT && existingVal._normTitle === normT) { key = existingKey; break }
      }
    }

    const rrfDelta = weight / (RRF_K + rank)
    if (!fused.has(key)) {
      fused.set(key, {
        id,
        arxivId: item.arxivId || null,
        doi: item.doi || null,
        openAlexId: item.openAlexId || null,
        s2Id: item.s2Id || null,
        title: item.title,
        authors: item.authors || [],
        year: item.year || (item.publishedDate ? Number(String(item.publishedDate).slice(0, 4)) || null : null),
        publishedDate: item.publishedDate || null,
        venue: item.venue || null,
        citationCount: item.citationCount || 0,
        url: item.url || (item.arxivId ? `https://arxiv.org/abs/${item.arxivId}` : null),
        snippet: item.snippet || (item.abstract ? item.abstract.slice(0, 320) : null),
        sourceFidelity: item.sourceFidelity || 'metadata_only',
        spanHits: item.spanHit ? [item.spanHit] : [],
        graphConsensus: item.graphConsensus || null,
        channels: [channelName],
        rrfScore: rrfDelta,
        _localRrf: channelName.startsWith('local') ? rrfDelta : 0,
        _normTitle: normT,
        _raw: item,
      })
    } else {
      const cur = fused.get(key)
      cur.rrfScore += rrfDelta
      if (channelName.startsWith('local')) cur._localRrf = (cur._localRrf || 0) + rrfDelta
      if (!cur.channels.includes(channelName)) cur.channels.push(channelName)
      // Prefer canonical arXiv edition with higher citation count on same-title collision
      if (item.arxivId && (!cur.arxivId || (item.citationCount || 0) > (cur.citationCount || 0))) {
        cur.arxivId = item.arxivId
        cur.id = `arxiv:${item.arxivId}`
      }
      if (!cur.doi && item.doi) cur.doi = item.doi
      if (!cur.openAlexId && item.openAlexId) cur.openAlexId = item.openAlexId
      if (!cur.s2Id && item.s2Id) cur.s2Id = item.s2Id
      if (!cur.year && item.year) cur.year = item.year
      if (!cur.publishedDate && item.publishedDate) cur.publishedDate = item.publishedDate
      if (!cur.venue && item.venue) cur.venue = item.venue
      if ((item.citationCount || 0) > cur.citationCount) cur.citationCount = item.citationCount
      if (!cur.authors.length && item.authors?.length) cur.authors = item.authors
      if (!cur.snippet && (item.snippet || item.abstract)) cur.snippet = item.snippet || item.abstract.slice(0, 320)
      if (item.sourceFidelity && cur.sourceFidelity === 'metadata_only') cur.sourceFidelity = item.sourceFidelity
      if (item.spanHit && cur.spanHits.length < 3) cur.spanHits.push(item.spanHit)
      if (item.graphConsensus && !cur.graphConsensus) cur.graphConsensus = item.graphConsensus
    }
  }

  // Kick off local query embedding immediately in parallel with API fetches
  const queryVecPromise = (denseRerank && query?.trim()) ? embedQuery(query) : Promise.resolve(null)

  // Channel 1: Non-flooding Local SQLite FTS5 + Components
  const localHits = localFtsSearch(db, query, facets, { component, stage, fromYear, limit })
  channelStatus.local = { count: localHits.length }
  localHits.forEach((h, i) => addCandidate(h, i + 1, h.channel, 0.95))

  if (mode !== 'local' && mode !== 'component' && query?.trim()) {
    const tasks = []
    const isStandard = mode === 'hybrid' || mode === 'graph'

    // Channel 2A: SearXNG Science Profile
    const sxProfile = mode === 'critiques' ? 'critiques' : mode === 'code' ? 'code' : mode === 'fresh_arxiv' ? 'fresh_arxiv' : 'papers'
    tasks.push(
      searxngSearch(db, facets.full, { profile: sxProfile, limit: Math.max(limit, 15) }).then(res => {
        channelStatus.searxng = { ok: res.ok, profile: sxProfile, count: res.results.length, unresponsive: res.unresponsiveEngines, error: res.error }
        res.results.forEach((r, i) => addCandidate(r, i + 1, `searxng:${r.engine}`, r.arxivId ? 1.25 : 1.0))
      })
    )

    // Channel 2B: SearXNG site:arxiv.org via Google/Brave/DDG
    if (isStandard) {
      tasks.push(
        searxngSearch(db, `site:arxiv.org ${facets.core}`, { profile: 'arxiv_web', limit: 12, timeoutMs: 6500 }).then(res => {
          const axOnly = (res.results || []).filter(r => r.arxivId)
          channelStatus.searxng_arxiv_web = { ok: res.ok, count: axOnly.length }
          axOnly.forEach((r, i) => addCandidate(r, i + 1, 'searxng:arxiv_web', 1.3))
        })
      )
      if (facets.expanded) {
        tasks.push(
          searxngSearch(db, `site:arxiv.org ${facets.expanded}`, { profile: 'arxiv_web', limit: 8, timeoutMs: 6500 }).then(res => {
            const axOnly = (res.results || []).filter(r => r.arxivId)
            channelStatus.searxng_expanded = { ok: res.ok, query: facets.expanded, count: axOnly.length }
            axOnly.forEach((r, i) => addCandidate(r, i + 1, 'searxng:expanded', 1.15))
          })
        )
      }
    }

    // Channel 3: OpenAlex
    if (isStandard || mode === 'critiques') {
      const oaSort = sort === 'recent' ? 'publication_date:desc' : sort === 'citations' ? 'cited_by_count:desc' : undefined
      tasks.push(
        openAlexSearch(db, facets.core, { limit: Math.max(limit, 15), fromYear, sort: oaSort }).then(works => {
          channelStatus.openalex = { ok: true, query: facets.core, count: works.length }
          works.forEach((w, i) => addCandidate(w, i + 1, 'openalex', 1.2))
        })
      )
    }

    // Channel 4: arXiv API
    if (isStandard || mode === 'fresh_arxiv' || mode === 'critiques') {
      const axSort = mode === 'fresh_arxiv' || sort === 'recent' ? 'submittedDate' : 'relevance'
      const cats = mode === 'fresh_arxiv' ? ['cs.LG', 'cs.CL', 'cs.AI', 'stat.ML'] : []
      tasks.push(
        arxivSearch(db, facets.core, { categories: cats, maxResults: Math.max(limit, 12), sortBy: axSort }).then(entries => {
          channelStatus.arxiv = { ok: true, count: entries.length, sortBy: axSort }
          entries.forEach((e, i) => addCandidate(e, i + 1, 'arxiv_api', mode === 'fresh_arxiv' ? 1.4 : 1.15))
        })
      )
    }

    // Channel 5: S2 supplement
    if (isStandard) {
      tasks.push(
        s2Search(db, facets.core, { limit: 10 }).then(papers => {
          channelStatus.s2 = { count: papers.length }
          papers.forEach((p, i) => addCandidate(p, i + 1, 's2', 1.1))
        })
      )
    }

    await Promise.all(tasks)
  }

  // Channel 6: Local Dense Semantic Search over cached SQLite embeddings (instant <5ms!)
  // Uses 'local_fts' unified local channel name if already hit locally so local cache never double-votes!
  const queryVec = await queryVecPromise
  if (queryVec) {
    const denseLocal = searchDenseLocal(db, queryVec, { fromYear, limit: 10, minSim: 0.62 })
    channelStatus.local_dense = { ok: true, count: denseLocal.length }
    denseLocal.forEach((d, i) => {
      const alreadyLocal = fused.has(d.id) && fused.get(d.id).channels.some(ch => ch.startsWith('local'))
      if (!alreadyLocal) addCandidate(d, i + 1, 'local_dense', 0.85)
    })
  }

  // Stage 2: Bidirectional 1-Hop Citation-Graph Consensus Expansion (Backward + Forward + Bib-Coupling!)
  // Seed strictly from live external search hits (OpenAlex/arXiv/SearXNG/S2) so local cache never hijacks graph seeds!
  if (useGraphExpand && mode !== 'local' && mode !== 'component' && fused.size >= 2) {
    const prelimSeeds = [...fused.values()]
      .filter(c => c.channels.some(ch => !ch.startsWith('local')))
      .map(c => ({ c, sig: computeRelevanceSignals(facets, c) }))
      .filter(x => x.sig.hits >= 1 || x.c.channels.length >= 2)
      .sort((a, b) => (b.c.rrfScore - (b.c._localRrf || 0) + b.sig.ratio * 0.04) - (a.c.rrfScore - (a.c._localRrf || 0) + a.sig.ratio * 0.04))
      .slice(0, 6)
      .map(x => x.c)

    if (prelimSeeds.length >= 2) {
      const expanded = await expandBidirectionalGraph(db, prelimSeeds, facets, { fromYear })
      channelStatus.graph_consensus = {
        seedsUsed: prelimSeeds.length,
        backward: expanded.backward.length,
        forward: expanded.forward.length,
        bibCoupling: expanded.bibCoupling.length,
      }
      expanded.backward.forEach((item, i) => addCandidate(item, i + 1, 'graph_backward', 1.45))
      expanded.forward.forEach((item, i) => addCandidate(item, i + 1, 'graph_forward', 1.5))
      expanded.bibCoupling.forEach((item, i) => addCandidate(item, i + 1, 'graph_bib_coupling', 1.35))
    }
  }

  // Stage 3: Dense Semantic Reranking via local Ollama `nomic-embed-text` (cached in SQLite!)
  const allCandidates = [...fused.values()]
  // Persist canonical academic papers first so dense embeddings attach to stable IDs
  for (const c of allCandidates) {
    if (c.arxivId || c.openAlexId || c.doi) {
      const existing = findPaperByAnyId(db, c)
      if (!existing) {
        upsertPaper(db, {
          id: c.id,
          arxivId: c.arxivId,
          doi: c.doi,
          openAlexId: c.openAlexId,
          s2Id: c.s2Id,
          title: c.title,
          authors: c.authors,
          year: c.year,
          publishedDate: c.publishedDate,
          venue: c.venue,
          abstract: c._raw?.abstract || c.snippet,
          url: c.url,
          citationCount: c.citationCount,
          rawMeta: c._raw?.rawMeta || {},
        })
      }
    }
  }

  let denseVecs = new Map()
  if (queryVec && denseRerank) {
    // Batch-embed top 60 candidates (cached papers cost <1ms; uncached run in <=3 fast Ollama batches)
    const topForEmbed = [...allCandidates]
      .sort((a, b) => (b.rrfScore + (b.graphConsensus ? 0.025 : 0)) - (a.rrfScore + (a.graphConsensus ? 0.025 : 0)))
      .slice(0, 60)
    denseVecs = await ensurePaperEmbeddings(db, topForEmbed, { maxNew: 56 })
    channelStatus.dense_rerank = { ok: denseVecs.size > 0, embeddedScored: denseVecs.size }
  }

  let anchorVec = null
  if (anchorPaperId) {
    const row = db.prepare('SELECT specter2_blob FROM papers WHERE id = ?').get(anchorPaperId)
    anchorVec = decodeVector(row?.specter2_blob)
  }

  let ranked = allCandidates.map(c => {
    const sig = computeRelevanceSignals(facets, c)
    // Eliminate Cache Echo Amplification:
    // If a metadata_only paper came from an external channel (openalex/searxng/arxiv/graph),
    // ignore redundant local_fts/local_dense echoes so cached papers never self-amplify!
    // Keep local weight ONLY when deeply parsed (LaTeX/HTML spans) or when local is the sole source.
    const externalChannels = c.channels.filter(ch => !ch.startsWith('local'))
    const hasParsedLocalHit = c.sourceFidelity !== 'metadata_only' && (c.spanHits.length > 0 || c.channels.includes('local_component'))
    const effectiveRrf = (externalChannels.length > 0 && !hasParsedLocalHit)
      ? Math.max(0, c.rrfScore - (c._localRrf || 0))
      : c.rrfScore
    const distinctSources = new Set(
      (externalChannels.length > 0 && !hasParsedLocalHit ? externalChannels : c.channels)
        .map(ch => ch.startsWith('local') ? 'local' : ch)
    )
    const consensusBonus = Math.min(0.036, (distinctSources.size - 1) * 0.011)
    const lexicalBoost = facets.terms.length
      ? (sig.ratio * 0.035 + Math.min(0.028, sig.titleHits * 0.011) + Math.min(0.024, sig.phraseHits * 0.013) + Math.min(0.02, sig.titlePhraseHits * 0.016))
      : 0
    const authorityBoost = sort === 'relevance' ? Math.min(0.015, Math.log10((c.citationCount || 0) + 1) * 0.0035) : 0
    const graphVoteBoost = c.graphConsensus ? Math.min(0.026, (c.graphConsensus.seedVotes || 1) * 0.008) : 0

    let denseSim = null
    let denseBoost = 0
    if (queryVec && denseVecs.has(c.id)) {
      denseSim = Number(cosineSimilarity(queryVec, denseVecs.get(c.id)).toFixed(4))
      // Asymmetric semantic calibration for general-purpose nomic-embed-text:
      // strongly demote off-topic candidates (<0.55) to protect P@5, while adding a gentle
      // positive tie-breaker (<= +0.009) so general embeddings never override multi-seed citation consensus!
      denseBoost = denseSim < 0.55
        ? Math.max(-0.024, (denseSim - 0.55) * 0.14)
        : Math.min(0.009, (denseSim - 0.55) * 0.03)
    }

    let specterSim = null
    let specterBoost = 0
    if (anchorVec) {
      const existing = db.prepare('SELECT specter2_blob FROM papers WHERE id = ?').get(c.id)
      const v = decodeVector(existing?.specter2_blob)
      if (v) {
        specterSim = Number(cosineSimilarity(anchorVec, v).toFixed(4))
        specterBoost = specterSim * 0.03
      }
    }

    const finalScore = Number((effectiveRrf + consensusBonus + lexicalBoost + authorityBoost + graphVoteBoost + denseBoost + specterBoost).toFixed(5))

    return {
      id: c.id,
      arxivId: c.arxivId,
      title: c.title,
      authors: c.authors.slice(0, 6),
      year: c.year,
      publishedDate: c.publishedDate,
      venue: c.venue,
      citationCount: c.citationCount,
      url: c.url,
      sourceFidelity: c.sourceFidelity,
      channels: c.channels,
      score: finalScore,
      denseSimilarity: denseSim,
      termOverlap: facets.terms.length ? `${sig.hits}/${facets.terms.length}` : undefined,
      graphConsensus: c.graphConsensus || undefined,
      _overlapHits: sig.hits,
      _titleHits: sig.titleHits,
      _denseSim: denseSim ?? 0,
      specterSimilarity: specterSim,
      spanHits: c.spanHits.length ? c.spanHits : undefined,
      snippet: c.snippet,
    }
  })

  // Relevance guard: keep lexical hits OR strong dense semantic matches OR graph consensus with semantic check
  if (facets.terms.length >= 2 && mode !== 'component') {
    const relevant = ranked.filter(r =>
      r._overlapHits >= 1 ||
      r._denseSim >= 0.56 ||
      (r.graphConsensus && (r._denseSim === 0 || r._denseSim >= 0.50)) ||
      r.channels.includes('local_component') ||
      (r.specterSimilarity ?? 0) >= 0.75
    )
    if (relevant.length >= 3) ranked = relevant
  }

  if (sort === 'recent') {
    if (facets.terms.length >= 2) {
      const minHits = Math.min(2, facets.terms.length)
      const highRel = ranked.filter(r => r._overlapHits >= minHits || r._titleHits >= 1 || r._denseSim >= 0.62 || r.graphConsensus)
      if (highRel.length >= Math.min(5, limit)) ranked = highRel
    }
    ranked.sort((a, b) => {
      const da = a.publishedDate || `${a.year || 0}-00-00`
      const dbStr = b.publishedDate || `${b.year || 0}-00-00`
      return dbStr.slice(0, 7).localeCompare(da.slice(0, 7)) || b.score - a.score
    })
  } else if (sort === 'citations') {
    if (facets.terms.length >= 2) {
      const highRel = ranked.filter(r => r._overlapHits >= Math.min(2, facets.terms.length) || r._titleHits >= 1 || r._denseSim >= 0.62 || r.graphConsensus)
      if (highRel.length >= Math.min(5, limit)) ranked = highRel
    }
    ranked.sort((a, b) => (b.citationCount || 0) - (a.citationCount || 0) || b.score - a.score)
  } else {
    ranked.sort((a, b) => b.score - a.score)
  }

  // Budgeted bidirectional graph slot cap: allow up to 40% graph-only additions (max 2 backward + 2 forward/bib_coupling)
  // so backward classics AND forward 2026 breakthroughs BOTH appear without crowding out direct hits!
  let selected
  if (useGraphExpand && sort === 'relevance') {
    const backCap = Math.min(2, Math.max(1, Math.floor(limit * 0.2)))
    const fwdCap = Math.min(3, Math.max(1, Math.floor(limit * 0.25)))
    selected = []
    let backUsed = 0
    let fwdUsed = 0
    for (const item of ranked) {
      if (selected.length >= limit) break
      const onlyGraph = item.channels.every(ch => ch.startsWith('graph_'))
      if (onlyGraph) {
        const isBack = item.graphConsensus?.direction === 'backward'
        if (isBack) {
          if (backUsed >= backCap) continue
          backUsed++
        } else {
          if (fwdUsed >= fwdCap) continue
          fwdUsed++
        }
      }
      selected.push(item)
    }
  } else {
    selected = ranked.slice(0, limit)
  }

  const cleaned = selected.map(({ _overlapHits, _titleHits, _denseSim, ...rest }) => rest)

  const qLow = String(query || '').toLowerCase()
  const relatedTerms = [...new Set(
    ML_SYNONYMS.filter(group => group.some(t => qLow.includes(t))).flat().filter(t => !qLow.includes(t))
  )].slice(0, 8)

  const apiWarnings = [getOpenAlexStatus().warning, getS2Status().warning].filter(Boolean)

  return {
    query,
    mode,
    graphExpand: useGraphExpand,
    denseRerank: Boolean(queryVec && denseRerank),
    facetsUsed: { core: facets.core, forwardQuery: facets.forwardQuery, expanded: facets.expanded },
    channels: channelStatus,
    ...(apiWarnings.length ? { warnings: apiWarnings } : {}),
    relatedTermsSuggested: relatedTerms.length ? relatedTerms : undefined,
    totalCandidates: ranked.length,
    results: cleaned,
  }
}
