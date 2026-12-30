import fs from 'node:fs'
import path from 'node:path'
import { ATLAS_DIR } from './config.js'
import { arxivSearch } from './connectors/arxiv.js'
import { getOpenAlexStatus, openAlexBatchGet, openAlexFindBySharedReferences, openAlexGetCitations } from './connectors/openalex.js'
import { getS2Status, s2GetCitations, s2GetReferences } from './connectors/s2.js'
import { searxngSearch } from './connectors/searxng.js'
import { cosineSimilarity, decodeVector, findPaperByAnyId, getPaper, upsertCitation, upsertPaper } from './db.js'
import { classifyAftermathBucket, classifyEpistemicIntent, computeLoadBearingScore } from './epistemic.js'
import { extractArxivId, normalizeTitle, titleSimilarity } from './ids.js'
import { ensurePaperParsed, readPaperSpan, resolvePaper } from './ingest.js'

// All 6 first-class scientific citation-graph traversal mechanisms:
// 1. traceLineage        — Load-bearing backward DAG (IDF + section + intent weighted)
// 2. traceAftermath      — Forward evolution, refutations & fixes (+ Fresh-arXiv & SearXNG critiques!)
// 3. findLateralNeighbors — Bibliographic coupling, same-sentence co-citation, Personalized PageRank, components & SPECTER2
// 4. findBridgePaths     — Shortest weighted multi-hop paths (Paper<->Paper or Paper<->Research Atlas)
// 5. buildDeltaMatrix    — Controlled equation, component, protocol & confound comparison matrix
// 6. verifyCitationClaim — Anti-telephone-game primary-source citation claim verifier

function shortPaper(p) {
  if (!p) return null
  return {
    id: p.id,
    arxivId: p.arxivId || null,
    title: p.title,
    year: p.year || null,
    publishedDate: p.publishedDate || null,
    venue: p.venue || null,
    citationCount: p.citationCount || 0,
    sourceFidelity: p.sourceFidelity || 'metadata_only',
    url: p.url || null,
  }
}

// Derive a precise method acronym / handle from a paper's title & abstract for Fresh-arXiv / SearXNG aftermath queries.
function extractPaperHandle(title, abstract = '') {
  const t = String(title || '').trim()
  const abs = String(abstract || '')

  // 1. Explicit colon/em-dash prefix acronym (e.g. "DAPO: An Open-Source...", "DeepSeekMath: Pushing...")
  const colon = t.match(/^([A-Za-z0-9.+-]{2,22})\s*(?::|—|\s+–\s+)/)
  if (colon && !/^(understanding|towards|revisiting|beyond|analyzing|learning|training|improving|scaling|on|a|an|the|why|how|when|what)$/i.test(colon[1].trim())) {
    return colon[1].trim()
  }

  // 2. Parenthesized acronym in title (e.g. "Group Relative Policy Optimization (GRPO)")
  const paren = t.match(/\(([A-Z][A-Za-z0-9.+-]{2,14})\)/)
  if (paren) return paren[1].trim()

  // 3. Method explicitly introduced in the abstract (e.g. "we introduce Dr. GRPO", "we propose DAPO")
  const intro = abs.match(/\b(?:we\s+(?:introduce|propose|present|develop|name\s+it|call\s+it))\s+((?:Dr\.?\s*)?[A-Z][A-Za-z0-9.+-]{2,18}(?:\s+[A-Z][A-Za-z0-9.+-]{1,12})?)(?=[\s,.;:])/)
  if (intro && !/^(The|This|Our|An|A|New|Simple|Novel|Minimalist|First|Second|Two|Three|Large|Reinforcement|Supervised)\b/.test(intro[1])) {
    return intro[1].trim()
  }

  // 4. Distinctive title prefix before colon (up to 6 words, min 12 chars)
  const beforeColon = t.split(/[:—]/)[0].trim()
  if (beforeColon.length >= 12 && beforeColon.length <= 55) return beforeColon
  return t.split(/\s+/).slice(0, 6).join(' ')
}

function inferYearFromPaper(p) {
  if (p?.year) return Number(p.year)
  if (p?.publishedDate && /^\d{4}/.test(String(p.publishedDate))) return Number(String(p.publishedDate).slice(0, 4))
  const ax = extractArxivId(p?.arxivId || p?.id)
  if (ax && /^\d{4}\./.test(ax.base)) return 2000 + Number(ax.base.slice(0, 2))
  return null
}

function getMergedOutgoingEdges(db, citingId) {
  const rows = db.prepare(`
    SELECT c.*, p.title AS p_title, p.year AS p_year, p.arxiv_id AS p_arxiv, p.citation_count AS p_cites,
           p.venue AS p_venue, p.url AS p_url, p.source_fidelity AS p_fidelity
    FROM citations c
    LEFT JOIN papers p ON p.id = c.cited_id
    WHERE c.citing_id = ?
  `).all(citingId)

  // Merge edges across sources (latex, s2, openalex) per cited_id
  const merged = new Map()
  const sourceRank = { latex: 3, s2: 2, openalex: 1, searxng: 1, fresh_arxiv: 1 }

  for (const r of rows) {
    const key = r.cited_id
    const contexts = JSON.parse(r.contexts_json || '[]')
    const cues = JSON.parse(r.intent_cues_json || '[]')
    const citedCites = r.p_cites || 0

    if (!merged.has(key)) {
      merged.set(key, {
        citingId,
        citedId: r.cited_id,
        bibkey: r.bibkey,
        title: r.p_title || r.cited_title || r.bibkey || r.cited_id,
        year: r.p_year || r.cited_year || null,
        arxivId: r.p_arxiv || extractArxivId(r.cited_id)?.base || null,
        venue: r.p_venue || null,
        url: r.p_url || (r.p_arxiv ? `https://arxiv.org/abs/${r.p_arxiv}` : null),
        citationCount: citedCites,
        sourceFidelity: r.p_fidelity || 'metadata_only',
        sectionRole: r.section_role,
        sectionTitle: r.section_title,
        epistemicIntent: r.epistemic_intent,
        intentCues: cues,
        contexts,
        mentionCount: r.mention_count || 1,
        inMethod: Boolean(r.in_method),
        inTable: Boolean(r.in_table),
        nearEquation: Boolean(r.near_equation),
        isInfluential: Boolean(r.is_influential),
        sources: [r.source],
        _bestSourceRank: sourceRank[r.source] || 0,
      })
    } else {
      const cur = merged.get(key)
      if (!cur.sources.includes(r.source)) cur.sources.push(r.source)
      cur.mentionCount = Math.max(cur.mentionCount, r.mention_count || 1)
      cur.inMethod = cur.inMethod || Boolean(r.in_method)
      cur.inTable = cur.inTable || Boolean(r.in_table)
      cur.nearEquation = cur.nearEquation || Boolean(r.near_equation)
      cur.isInfluential = cur.isInfluential || Boolean(r.is_influential)
      if (r.bibkey && !cur.bibkey) cur.bibkey = r.bibkey
      if (contexts.length > cur.contexts.length) cur.contexts = contexts
      cur.intentCues = [...new Set([...cur.intentCues, ...cues])]
      if ((sourceRank[r.source] || 0) > cur._bestSourceRank) {
        cur._bestSourceRank = sourceRank[r.source] || 0
        if (r.section_role !== 'unknown') cur.sectionRole = r.section_role
        if (r.section_title) cur.sectionTitle = r.section_title
        if (r.epistemic_intent !== 'background') cur.epistemicIntent = r.epistemic_intent
      } else if (cur.epistemicIntent === 'background' && r.epistemic_intent !== 'background') {
        cur.epistemicIntent = r.epistemic_intent
      }
    }
  }

  // Recompute unified load-bearing score using merged signals + true citationCount IDF
  const out = [...merged.values()].map(e => {
    const score = computeLoadBearingScore({
      sectionRole: e.sectionRole,
      epistemicIntent: e.epistemicIntent,
      mentionCount: e.mentionCount,
      inMethod: e.inMethod,
      inTable: e.inTable,
      nearEquation: e.nearEquation,
      isInfluential: e.isInfluential,
      citedCitationCount: e.citationCount,
    })
    delete e._bestSourceRank
    return { ...e, loadBearingScore: score }
  })

  out.sort((a, b) => b.loadBearingScore - a.loadBearingScore)
  return out
}

// 1. TRACE LINEAGE (Load-Bearing Backward DAG)
export async function traceLineage(db, queryOrId, { depth = 2, topK = 6, deepParseAncestors = false } = {}) {
  const root = await ensurePaperParsed(db, queryOrId)
  const clampedDepth = Math.min(Math.max(depth, 1), 3)

  const nodes = new Map([[root.id, { ...shortPaper(root), hop: 0, role: 'anchor' }]])
  const edges = []
  const foundations = []
  const seenFoundations = new Set()

  let frontier = [root]

  for (let hop = 1; hop <= clampedDepth; hop++) {
    const nextFrontier = []

    for (const current of frontier) {
      let outgoing = getMergedOutgoingEdges(db, current.id)

      // If this ancestor hasn't had its references hydrated yet, hydrate from S2/OpenAlex (or LaTeX if deepParseAncestors)
      if (outgoing.length === 0) {
        if (deepParseAncestors && current.arxivId) {
          await ensurePaperParsed(db, current)
        } else {
          const refOaIds = current.rawMeta?.referencedOaIds || []
          const [oaRefs, s2Refs] = await Promise.all([
            refOaIds.length ? openAlexBatchGet(db, refOaIds.slice(0, 50)) : Promise.resolve([]),
            s2GetReferences(db, { arxivId: current.arxivId, doi: current.doi, s2Id: current.s2Id }, { limit: 50 }),
          ])
          for (const r of s2Refs) {
            const saved = upsertPaper(db, r.paper)
            const { intent, cues } = classifyEpistemicIntent({ contexts: r.contexts, s2Intents: r.intents, title: saved.title })
            upsertCitation(db, {
              citingId: current.id,
              citedId: saved.id,
              citedTitle: saved.title,
              citedYear: saved.year,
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
                isInfluential: r.isInfluential,
                citedCitationCount: saved.citationCount,
              }),
            })
          }
          for (const w of oaRefs) {
            const saved = upsertPaper(db, w)
            upsertCitation(db, {
              citingId: current.id,
              citedId: saved.id,
              citedTitle: saved.title,
              citedYear: saved.year,
              source: 'openalex',
              loadBearingScore: computeLoadBearingScore({ citedCitationCount: saved.citationCount }),
            })
          }
        }
        outgoing = getMergedOutgoingEdges(db, current.id)
      }

      // Separate mega-hub foundations (>12,000 cites) from direct load-bearing lineage parents
      const nonHub = []
      for (const e of outgoing) {
        if (e.citationCount >= 12000 && (e.inMethod || e.isInfluential || e.mentionCount >= 2)) {
          if (!seenFoundations.has(e.citedId)) {
            seenFoundations.add(e.citedId)
            foundations.push({
              id: e.citedId,
              title: e.title,
              year: e.year,
              citationCount: e.citationCount,
              citedBy: current.id,
              epistemicIntent: e.epistemicIntent,
              sampleContext: e.contexts[0]?.sentence || null,
            })
          }
          // Still allow hubs if very high method/equation score (e.g. PPO for GRPO!)
          if (e.loadBearingScore >= 22) nonHub.push(e)
        } else {
          nonHub.push(e)
        }
      }

      const branchK = hop === 1 ? topK : Math.max(3, Math.ceil(topK / 2))
      const selected = nonHub.slice(0, branchK)

      for (const e of selected) {
        edges.push({
          from: current.id,
          to: e.citedId,
          hop,
          sectionRole: e.sectionRole,
          epistemicIntent: e.epistemicIntent,
          intentCues: e.intentCues,
          mentionCount: e.mentionCount,
          inMethod: e.inMethod,
          inTable: e.inTable,
          nearEquation: e.nearEquation,
          isInfluential: e.isInfluential,
          loadBearingScore: e.loadBearingScore,
          sampleContext: e.contexts[0]?.sentence || null,
          sources: e.sources,
        })

        if (!nodes.has(e.citedId)) {
          const pRow = getPaper(db, e.citedId)
          nodes.set(e.citedId, {
            id: e.citedId,
            arxivId: e.arxivId,
            title: e.title,
            year: e.year,
            venue: e.venue,
            citationCount: e.citationCount,
            url: e.url,
            hop,
            role: 'ancestor',
            epistemicIntentFromChild: e.epistemicIntent,
          })
          if (hop < clampedDepth && pRow && !e.citedId.startsWith('bib:')) {
            nextFrontier.push(pRow)
          }
        }
      }
    }

    frontier = nextFrontier.slice(0, 5)
    if (!frontier.length) break
  }

  const apiWarnings = [getOpenAlexStatus().warning, getS2Status().warning].filter(Boolean)
  return {
    anchor: shortPaper(root),
    depth: clampedDepth,
    totalOutgoingIndexed: db.prepare('SELECT COUNT(DISTINCT cited_id) AS n FROM citations WHERE citing_id = ?').get(root.id).n,
    ...(apiWarnings.length ? { warnings: apiWarnings } : {}),
    nodes: [...nodes.values()],
    edges,
    foundations: foundations.slice(0, 8),
  }
}

// 2. TRACE AFTERMATH (Post-Publication Evolution, Refutations, Fixes & Fresh-arXiv Catcher)
export async function traceAftermath(db, queryOrId, {
  limit = 25,
  includeSearxngCritiques = true,
  includeFreshArxiv = true,
} = {}) {
  const root = await resolvePaper(db, queryOrId)
  const rootYear = inferYearFromPaper(root)
  const handle = extractPaperHandle(root.title, root.abstract)
  const handleRe = new RegExp(handle.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/\s+/g, '\\s+'), 'i')
  const tasks = []

  const candidates = new Map() // paperId -> rich aftermath record
  const communityCritiques = []

  const registerCiter = (paperObj, { contexts = [], s2Intents = [], isInfluential = false, source, isAbstractFallback = false }) => {
    if (!paperObj || !paperObj.title) return
    if (paperObj.id === root.id || titleSimilarity(paperObj.title, root.title) > 0.9) return
    // Exclude papers published clearly before the target (including inferred arXiv YYMM year!)
    const candYear = inferYearFromPaper(paperObj)
    if (rootYear && candYear && candYear < rootYear) return
    if (!paperObj.year && candYear) paperObj.year = candYear

    const saved = upsertPaper(db, paperObj)
    const { intent, cues } = classifyEpistemicIntent({
      contexts,
      s2Intents,
      title: saved.title,
      isAbstractFallback,
    })

    // Persist forward citation edge
    upsertCitation(db, {
      citingId: saved.id,
      citedId: root.id,
      citedTitle: root.title,
      citedYear: rootYear,
      epistemicIntent: intent,
      intentCues: cues,
      contexts: contexts.map(sentence => ({ sentence, sectionRole: 'unknown' })),
      mentionCount: Math.max(1, contexts.length),
      isInfluential,
      source,
    })

    const bucket = classifyAftermathBucket({ intent, title: saved.title, contexts: isAbstractFallback ? [] : contexts })
    // Recency + epistemic critique velocity scoring (critiques & fixes rise above shallow high-cite surveys!)
    const currentYear = new Date().getFullYear()
    const recencyBoost = saved.year ? Math.max(0.5, 2.2 - (currentYear - saved.year) * 0.45) : 1.0
    const bucketBonus = bucket === 'refutations_and_caveats' ? 3.5 : bucket === 'fixes_and_successors' ? 2.8 : bucket === 'replications_and_comparisons' ? 1.8 : 0.8
    const impactScore = Number((
      bucketBonus * recencyBoost *
      (1 + Math.log10((saved.citationCount || 0) + 1) * 0.45) *
      (isInfluential ? 1.5 : 1.0) *
      (contexts.length && !isAbstractFallback ? 1.25 : 1.0)
    ).toFixed(3))

    if (!candidates.has(saved.id)) {
      candidates.set(saved.id, {
        ...shortPaper(saved),
        epistemicIntent: intent,
        intentCues: cues,
        bucket,
        isInfluential,
        contexts: contexts.slice(0, 4),
        sources: [source],
        aftermathScore: impactScore,
      })
    } else {
      const cur = candidates.get(saved.id)
      if (!cur.sources.includes(source)) cur.sources.push(source)
      cur.isInfluential = cur.isInfluential || isInfluential
      if (contexts.length > cur.contexts.length) cur.contexts = contexts.slice(0, 4)
      cur.intentCues = [...new Set([...cur.intentCues, ...cues])]
      if (impactScore > cur.aftermathScore) {
        cur.aftermathScore = impactScore
        cur.epistemicIntent = intent
        cur.bucket = bucket
      }
    }
  }

  // Source A: Semantic Scholar forward citations (with contexts & intents)
  tasks.push(
    s2GetCitations(db, { arxivId: root.arxivId, doi: root.doi, s2Id: root.s2Id }, { limit: 80 }).then(rows => {
      for (const r of rows) {
        registerCiter(r.paper, { contexts: r.contexts, s2Intents: r.intents, isInfluential: r.isInfluential, source: 's2' })
      }
    })
  )

  // Source B: OpenAlex forward citations (both highest-cited AND most-recent!)
  if (root.openAlexId) {
    tasks.push(
      openAlexGetCitations(db, root.openAlexId, { limit: 35, sort: 'cited_by_count:desc' }).then(works => {
        for (const w of works) registerCiter(w, { source: 'openalex', isAbstractFallback: true })
      })
    )
    tasks.push(
      openAlexGetCitations(db, root.openAlexId, { limit: 35, sort: 'publication_date:desc' }).then(works => {
        for (const w of works) registerCiter(w, { source: 'openalex_recent', isAbstractFallback: true })
      })
    )
  }

  // Source C: Fresh-arXiv Catcher (catches brand-new preprints explicitly mentioning the method handle!)
  if (includeFreshArxiv && handle.length >= 3) {
    const freshQuery = `"${handle}"`
    tasks.push(
      arxivSearch(db, freshQuery, { categories: ['cs.LG', 'cs.CL', 'cs.AI'], maxResults: 20, sortBy: 'submittedDate' }).then(entries => {
        for (const e of entries) {
          const mentionText = `${e.title} ${e.abstract || ''}`
          if (!handleRe.test(mentionText)) continue
          // Extract only the sentence(s) mentioning the handle so intent classification is targeted
          const sentences = (e.abstract || '').split(/(?<=[.!?])\s+/).filter(s => handleRe.test(s))
          registerCiter(e, {
            contexts: sentences.length ? sentences.slice(0, 2) : [e.title],
            source: 'fresh_arxiv',
            isAbstractFallback: sentences.length === 0,
          })
        }
      })
    )
  }

  // Source D: SearXNG Critiques & Follow-ups Catcher (finds fresh bias/failure papers + OpenReview/blogs!)
  if (includeSearxngCritiques && handle.length >= 3) {
    const qCritique = `"${handle}" (bias OR failure OR collapse OR limitation OR revisiting OR impossibility OR fix OR openreview)`
    tasks.push(
      searxngSearch(db, qCritique, { profile: 'critiques', limit: 15 }).then(res => {
        for (const r of res.results || []) {
          const combined = `${r.title} ${r.snippet || ''} ${r.url || ''}`
          const mentionsHandle = handleRe.test(combined) || (root.arxivId && combined.includes(root.arxivId))
          if (r.arxivId && mentionsHandle) {
            registerCiter({
              id: `arxiv:${r.arxivId}`,
              arxivId: r.arxivId,
              title: r.title,
              year: inferYearFromPaper({ arxivId: r.arxivId, publishedDate: r.publishedDate }),
              publishedDate: r.publishedDate,
              url: `https://arxiv.org/abs/${r.arxivId}`,
              abstract: r.snippet,
            }, {
              contexts: r.snippet ? [r.snippet] : [],
              source: 'searxng',
              isAbstractFallback: true,
            })
          } else if (mentionsHandle && r.url && /openreview|huggingface|blog|substack|lesswrong|news\.ycombinator|github/i.test(r.url)) {
            communityCritiques.push({
              title: r.title,
              url: r.url,
              engine: r.engine,
              snippet: r.snippet,
              isOpenReview: r.isOpenReview,
            })
          }
        }
      })
    )
  }

  await Promise.all(tasks)

  const all = [...candidates.values()].sort((a, b) => b.aftermathScore - a.aftermathScore)
  const buckets = {
    refutations_and_caveats: [],
    fixes_and_successors: [],
    replications_and_comparisons: [],
    derivative_applications: [],
  }
  for (const item of all) {
    buckets[item.bucket].push(item)
  }

  const perBucket = Math.max(5, Math.ceil(limit / 2))
  const apiWarnings = [getOpenAlexStatus().warning, getS2Status().warning].filter(Boolean)
  return {
    anchor: shortPaper(root),
    searchHandleUsed: handle,
    totalAftermathCandidates: all.length,
    ...(apiWarnings.length ? { warnings: apiWarnings } : {}),
    bucketCounts: {
      refutations_and_caveats: buckets.refutations_and_caveats.length,
      fixes_and_successors: buckets.fixes_and_successors.length,
      replications_and_comparisons: buckets.replications_and_comparisons.length,
      derivative_applications: buckets.derivative_applications.length,
    },
    refutations_and_caveats: buckets.refutations_and_caveats.slice(0, perBucket),
    fixes_and_successors: buckets.fixes_and_successors.slice(0, perBucket),
    replications_and_comparisons: buckets.replications_and_comparisons.slice(0, Math.ceil(perBucket * 0.75)),
    derivative_applications_sample: buckets.derivative_applications.slice(0, 5),
    communityCritiquesAndDiscussions: communityCritiques.slice(0, 8),
  }
}

// 3. FIND LATERAL NEIGHBORS (Bibliographic Coupling + Co-Citation + Personalized PageRank + Components + SPECTER2)
export async function findLateralNeighbors(db, queryOrIds, { mode = 'all', limit = 12 } = {}) {
  const inputList = Array.isArray(queryOrIds) ? queryOrIds : [queryOrIds]
  const seeds = []
  for (const q of inputList) {
    seeds.push(await ensurePaperParsed(db, q))
  }
  const seedIds = new Set(seeds.map(s => s.id))
  const primary = seeds[0]
  const result = {
    seeds: seeds.map(shortPaper),
    mode,
  }

  // Mode A: IDF-Weighted Bibliographic Coupling (finds concurrent arXiv drops & hidden twins!)
  if (mode === 'all' || mode === 'bib_coupling') {
    const seedRefOaIds = [...new Set(seeds.flatMap(s => s.rawMeta?.referencedOaIds || []))]
    if (seedRefOaIds.length) {
      const refPapers = await openAlexBatchGet(db, seedRefOaIds.slice(0, 60))
      // Compute IDF weight for each reference and pick non-mega-hub discriminative refs
      const refIdf = new Map()
      for (const rp of refPapers) {
        if (!rp.openAlexId) continue
        const idf = 1 / Math.log(Math.E + (rp.citationCount || 0) / 150)
        refIdf.set(rp.openAlexId, { idf, title: rp.title, citations: rp.citationCount || 0 })
      }
      const discriminativeRefs = [...refIdf.entries()]
        .filter(([, meta]) => meta.citations < 8000)
        .sort((a, b) => b[1].idf - a[1].idf)
        .slice(0, 10)
        .map(([id]) => id)

      const fromYear = primary.year ? Math.max(2018, primary.year - 1) : undefined
      const coupledCandidates = await openAlexFindBySharedReferences(db, discriminativeRefs, { limit: 45, fromYear })
      const seedRefSet = new Set(seedRefOaIds)

      const scored = []
      for (const cand of coupledCandidates) {
        if (seedIds.has(cand.id) || titleSimilarity(cand.title, primary.title) > 0.9) continue
        const candRefs = cand.rawMeta?.referencedOaIds || []
        let idfOverlap = 0
        const sharedTitles = []
        for (const rId of candRefs) {
          if (seedRefSet.has(rId)) {
            const meta = refIdf.get(rId)
            idfOverlap += meta ? meta.idf : 0.3
            if (meta && sharedTitles.length < 5) sharedTitles.push(meta.title)
          }
        }
        if (idfOverlap > 0.4) {
          upsertPaper(db, cand)
          const isConcurrent = primary.year && cand.year && Math.abs(cand.year - primary.year) <= 1
          scored.push({
            ...shortPaper(cand),
            bibCouplingScore: Number(idfOverlap.toFixed(3)),
            sharedRefCount: candRefs.filter(r => seedRefSet.has(r)).length,
            isConcurrent,
            sharedKeyReferences: sharedTitles,
          })
        }
      }
      scored.sort((a, b) => b.bibCouplingScore - a.bibCouplingScore)
      result.bibliographicCoupling = scored.slice(0, limit)
    } else {
      result.bibliographicCoupling = []
    }
  }

  // Mode B: Same-Sentence / Same-Table Co-Citation (finds direct head-to-head competitors!)
  if (mode === 'all' || mode === 'co_citation') {
    const coMap = new Map()
    for (const s of seeds) {
      const rows = db.prepare(`
        SELECT CASE WHEN paper_a = ? THEN paper_b ELSE paper_a END AS other_id,
               context_type, sentence, citing_id
        FROM co_citations
        WHERE paper_a = ? OR paper_b = ?
      `).all(s.id, s.id, s.id)
      for (const r of rows) {
        if (seedIds.has(r.other_id)) continue
        const cur = coMap.get(r.other_id) || { id: r.other_id, count: 0, tableHits: 0, sampleSentence: null }
        cur.count++
        if (r.context_type === 'same_table') cur.tableHits++
        if (!cur.sampleSentence && r.sentence) cur.sampleSentence = r.sentence
        coMap.set(r.other_id, cur)
      }
    }

    // Also include sibling papers cited by the same forward citers in our SQLite citations table!
    for (const s of seeds) {
      const siblingRows = db.prepare(`
        SELECT c2.cited_id AS other_id, COUNT(DISTINCT c1.citing_id) AS co_count
        FROM citations c1
        JOIN citations c2 ON c1.citing_id = c2.citing_id AND c2.cited_id != c1.cited_id
        WHERE c1.cited_id = ? AND c2.cited_id NOT LIKE 'bib:%'
        GROUP BY c2.cited_id
        ORDER BY co_count DESC
        LIMIT 25
      `).all(s.id)
      for (const r of siblingRows) {
        if (seedIds.has(r.other_id)) continue
        const cur = coMap.get(r.other_id) || { id: r.other_id, count: 0, tableHits: 0, sampleSentence: null }
        cur.count += r.co_count
        coMap.set(r.other_id, cur)
      }
    }

    const coList = [...coMap.values()]
      .map(item => {
        const p = getPaper(db, item.id)
        return {
          ...(p ? shortPaper(p) : { id: item.id, title: item.id }),
          coCitationCount: item.count,
          sameTableCount: item.tableHits,
          sampleContext: item.sampleSentence,
        }
      })
      .sort((a, b) => (b.coCitationCount + b.sameTableCount * 2) - (a.coCitationCount + a.sameTableCount * 2))
      .slice(0, limit)
    result.coCitations = coList
  }

  // Mode C: Hub-Dampened Personalized PageRank (PPR) over local citation + component graph
  if (mode === 'all' || mode === 'ppr') {
    const adj = new Map() // node -> Map(neighbor -> weight)
    const addEdge = (u, v, w) => {
      if (!u || !v || u === v || u.startsWith('bib:') || v.startsWith('bib:')) return
      if (!adj.has(u)) adj.set(u, new Map())
      if (!adj.has(v)) adj.set(v, new Map())
      adj.get(u).set(v, (adj.get(u).get(v) || 0) + w)
      adj.get(v).set(u, (adj.get(v).get(u) || 0) + w)
    }

    // Build 2-hop local graph from SQLite
    const hop1Nodes = new Set(seedIds)
    const citRows = db.prepare(`
      SELECT citing_id, cited_id, load_bearing_score, is_influential
      FROM citations
      WHERE cited_id NOT LIKE 'bib:%'
      LIMIT 8000
    `).all()
    for (const r of citRows) {
      if (seedIds.has(r.citing_id) || seedIds.has(r.cited_id)) {
        hop1Nodes.add(r.citing_id)
        hop1Nodes.add(r.cited_id)
      }
    }
    for (const r of citRows) {
      if (hop1Nodes.has(r.citing_id) || hop1Nodes.has(r.cited_id)) {
        const w = Math.max(1, Math.min(8, (r.load_bearing_score || 1) / 3)) * (r.is_influential ? 1.5 : 1)
        addEdge(r.citing_id, r.cited_id, w)
      }
    }

    // Add MethodComponent bipartite bridges (down-weighted so direct citations lead)
    const compRows = db.prepare(`
      SELECT a.paper_id AS p1, b.paper_id AS p2, COUNT(*) AS shared
      FROM paper_components a
      JOIN paper_components b ON a.component = b.component AND a.paper_id < b.paper_id
      WHERE a.category IN ('rl_mechanism', 'pref_sft', 'optimization')
      GROUP BY a.paper_id, b.paper_id
      HAVING shared >= 2
      LIMIT 3000
    `).all()
    for (const r of compRows) {
      if (hop1Nodes.has(r.p1) || hop1Nodes.has(r.p2)) {
        addEdge(r.p1, r.p2, r.shared * 0.8)
      }
    }

    // Run 20 iterations of Personalized PageRank with alpha=0.25 and degree dampening
    const alpha = 0.25
    let rank = new Map()
    for (const sid of seedIds) rank.set(sid, 1 / seedIds.size)

    for (let iter = 0; iter < 20; iter++) {
      const next = new Map()
      for (const sid of seedIds) next.set(sid, alpha / seedIds.size)
      for (const [u, score] of rank.entries()) {
        const nbrs = adj.get(u)
        if (!nbrs || !nbrs.size) continue
        let totalW = 0
        for (const w of nbrs.values()) totalW += w
        // Slight hub dampening on very high-degree nodes
        const hubFactor = 1 / Math.pow(nbrs.size, 0.15)
        for (const [v, w] of nbrs.entries()) {
          next.set(v, (next.get(v) || 0) + (1 - alpha) * score * (w / totalW) * hubFactor)
        }
      }
      rank = next
    }

    const pprRanked = [...rank.entries()]
      .filter(([id]) => !seedIds.has(id))
      .sort((a, b) => b[1] - a[1])
      .slice(0, limit)
      .map(([id, score]) => {
        const p = getPaper(db, id)
        return { ...(p ? shortPaper(p) : { id, title: id }), pprScore: Number(score.toFixed(5)) }
      })
    result.personalizedPageRank = pprRanked
  }

  // Mode D: Shared ML/RL/SFT MethodComponents & SPECTER2 Cosine Neighbors
  if (mode === 'all' || mode === 'shared_component' || mode === 'specter2') {
    const seedComps = db.prepare(`
      SELECT DISTINCT component FROM paper_components
      WHERE paper_id IN (${[...seedIds].map(() => '?').join(',')})
        AND category IN ('rl_mechanism', 'pref_sft', 'optimization', 'pipeline_stage')
    `).all(...seedIds).map(r => r.component)

    if (seedComps.length) {
      const rows = db.prepare(`
        SELECT paper_id, GROUP_CONCAT(component, ', ') AS shared, COUNT(*) AS n
        FROM paper_components
        WHERE component IN (${seedComps.map(() => '?').join(',')})
          AND paper_id NOT IN (${[...seedIds].map(() => '?').join(',')})
        GROUP BY paper_id
        ORDER BY n DESC
        LIMIT ?
      `).all(...seedComps, ...seedIds, limit)
      result.sharedComponentNeighbors = rows.map(r => ({
        ...shortPaper(getPaper(db, r.paper_id)),
        sharedCount: r.n,
        sharedComponents: r.shared.split(', '),
      }))
    } else {
      result.sharedComponentNeighbors = []
    }

    // SPECTER2 vector cosine neighbors among cached papers
    const seedBlob = db.prepare('SELECT specter2_blob FROM papers WHERE id = ?').get(primary.id)?.specter2_blob
    const seedVec = decodeVector(seedBlob)
    if (seedVec) {
      const vecRows = db.prepare('SELECT id, specter2_blob FROM papers WHERE specter2_blob IS NOT NULL AND id != ?').all(primary.id)
      const sims = vecRows.map(r => ({
        id: r.id,
        similarity: Number(cosineSimilarity(seedVec, decodeVector(r.specter2_blob)).toFixed(4)),
      })).sort((a, b) => b.similarity - a.similarity).slice(0, limit)
      result.specter2Neighbors = sims.map(s => ({ ...shortPaper(getPaper(db, s.id)), specterSimilarity: s.similarity }))
    }
  }

  const apiWarnings = [getOpenAlexStatus().warning, getS2Status().warning].filter(Boolean)
  if (apiWarnings.length) result.warnings = apiWarnings
  return result
}

// 4. FIND BRIDGE PATHS (Paper <-> Paper shortest paths OR Paper <-> Research Atlas bridge!)
export async function findBridgePaths(db, sourceQueryOrId, targetQueryOrConcept, { maxHops = 3 } = {}) {
  const source = await ensurePaperParsed(db, sourceQueryOrId)

  // Special mode: Bridge external arXiv paper directly to local Research Atlas!
  if (!targetQueryOrConcept || /^atlas$/i.test(targetQueryOrConcept.trim())) {
    return bridgePaperToResearchAtlas(db, source)
  }

  // Try resolving target as a paper; if it fails, treat as a concept + Research Atlas search
  let target = null
  try {
    target = await ensurePaperParsed(db, targetQueryOrConcept)
  } catch {
    return bridgePaperToResearchAtlas(db, source, targetQueryOrConcept)
  }

  // Build weighted undirected graph of papers + components
  const adj = new Map()
  const addEdge = (u, v, cost, via) => {
    if (!u || !v || u === v || u.startsWith('bib:') || v.startsWith('bib:')) return
    if (!adj.has(u)) adj.set(u, [])
    if (!adj.has(v)) adj.set(v, [])
    adj.get(u).push({ to: v, cost, via })
    adj.get(v).push({ to: u, cost, via })
  }

  const citRows = db.prepare(`
    SELECT citing_id, cited_id, epistemic_intent, load_bearing_score
    FROM citations WHERE cited_id NOT LIKE 'bib:%'
  `).all()
  for (const r of citRows) {
    const cost = Math.max(0.3, 2.0 - Math.min(1.5, (r.load_bearing_score || 1) / 12))
    addEdge(r.citing_id, r.cited_id, cost, `cites:${r.epistemic_intent}`)
  }

  const coRows = db.prepare('SELECT paper_a, paper_b, context_type FROM co_citations').all()
  for (const r of coRows) {
    addEdge(r.paper_a, r.paper_b, 0.9, `co_cited:${r.context_type}`)
  }

  const compRows = db.prepare(`
    SELECT paper_id, component FROM paper_components
    WHERE category IN ('rl_mechanism', 'pref_sft', 'optimization')
  `).all()
  for (const r of compRows) {
    addEdge(r.paper_id, `comp:${r.component}`, 1.1, `uses_component:${r.component}`)
  }

  // Dijkstra up to maxHops (allowing component hops as +0.5 step)
  const dist = new Map([[source.id, 0]])
  const prev = new Map()
  const hops = new Map([[source.id, 0]])
  const pq = [{ node: source.id, d: 0, h: 0 }]

  while (pq.length) {
    pq.sort((a, b) => a.d - b.d)
    const { node, d, h } = pq.shift()
    if (d > (dist.get(node) ?? Infinity)) continue
    if (node === target.id) break
    if (h >= maxHops + 1) continue

    for (const edge of adj.get(node) || []) {
      const nextH = h + (edge.to.startsWith('comp:') ? 0.5 : 1)
      if (nextH > maxHops + 0.5) continue
      const nd = d + edge.cost
      if (nd < (dist.get(edge.to) ?? Infinity)) {
        dist.set(edge.to, nd)
        hops.set(edge.to, nextH)
        prev.set(edge.to, { from: node, via: edge.via })
        pq.push({ node: edge.to, d: nd, h: nextH })
      }
    }
  }

  const pathNodes = []
  if (prev.has(target.id)) {
    let cur = target.id
    while (cur) {
      const step = prev.get(cur)
      const p = cur.startsWith('comp:') ? { id: cur, title: `MethodComponent: ${cur.slice(5)}`, kind: 'component' } : shortPaper(getPaper(db, cur))
      pathNodes.unshift({ node: p || { id: cur }, viaFromPrev: step?.via || null })
      cur = step?.from
    }
  }

  // Also compute direct shared MethodComponents & shared references
  const compsA = new Set(db.prepare('SELECT component FROM paper_components WHERE paper_id = ?').all(source.id).map(r => r.component))
  const compsB = new Set(db.prepare('SELECT component FROM paper_components WHERE paper_id = ?').all(target.id).map(r => r.component))
  const sharedComponents = [...compsA].filter(c => compsB.has(c))

  const refsA = new Set(source.rawMeta?.referencedOaIds || [])
  const refsB = new Set(target.rawMeta?.referencedOaIds || [])
  const sharedRefOaIds = [...refsA].filter(id => refsB.has(id))
  const sharedRefs = sharedRefOaIds.length ? (await openAlexBatchGet(db, sharedRefOaIds.slice(0, 10))).map(shortPaper) : []

  return {
    source: shortPaper(source),
    target: shortPaper(target),
    foundPath: pathNodes.length > 0,
    path: pathNodes,
    sharedComponents,
    sharedReferences: sharedRefs,
  }
}

export function bridgePaperToResearchAtlas(db, paper, conceptFilter = '') {
  const corpusPath = path.join(ATLAS_DIR, 'corpus.json')
  const libraryPath = path.join(ATLAS_DIR, 'library.json')
  if (!fs.existsSync(corpusPath)) {
    return { paper: shortPaper(paper), atlasAvailable: false, note: 'Set LIT_GRAPH_ATLAS_DIR to a directory containing corpus.json to enable this optional bridge.' }
  }

  const corpus = JSON.parse(fs.readFileSync(corpusPath, 'utf8'))
  const library = fs.existsSync(libraryPath) ? JSON.parse(fs.readFileSync(libraryPath, 'utf8')) : []

  const paperComps = db.prepare('SELECT component FROM paper_components WHERE paper_id = ?').all(paper.id).map(r => r.component)
  const paperText = `${paper.title} ${paper.abstract || ''} ${paperComps.join(' ')} ${conceptFilter}`.toLowerCase()
  const paperTokens = new Set((paperText.match(/[a-z0-9]{3,}/g) || []).filter(w => !['the', 'and', 'for', 'with', 'that', 'this', 'from', 'are', 'our', 'can', 'using', 'based'].includes(w)))

  const exactArxivMatches = []
  const scoredAtlas = []

  for (const item of corpus.items || []) {
    const linksText = (item.links || []).flat().join(' ')
    const directArxivHit = paper.arxivId && linksText.includes(paper.arxivId)
    const itemText = `${item.title} ${item.summary || ''} ${(item.tags || []).join(' ')} ${item.limit || ''} ${linksText}`.toLowerCase()
    const itemTokens = new Set((itemText.match(/[a-z0-9]{3,}/g) || []))

    let overlap = 0
    const matchedTerms = []
    for (const t of itemTokens) {
      if (paperTokens.has(t) && t.length >= 4) {
        overlap++
        if (matchedTerms.length < 10) matchedTerms.push(t)
      }
    }

    // Boost domain-critical ML/RL/forgetting/curvature/verification terms
    const highSignal = ['rlvr', 'grpo', 'dpo', 'sft', 'forgetting', 'curvature', 'fisher', 'anchoring', 'kl', 'entropy', 'verification', 'transfer', 'ablation', 'continual', 'alignment', 'plasticity', 'retention']
    let domainBoost = 0
    for (const hs of highSignal) {
      if (itemText.includes(hs) && paperText.includes(hs)) {
        domainBoost += 3
        if (!matchedTerms.includes(hs)) matchedTerms.unshift(hs)
      }
    }

    const score = (directArxivHit ? 100 : 0) + overlap + domainBoost
    if (directArxivHit) {
      exactArxivMatches.push({ id: item.id, title: item.title, kind: item.kind, group: item.group, summary: item.summary })
    }
    if (score >= 6) {
      scoredAtlas.push({
        id: item.id,
        title: item.title,
        kind: item.kind,
        group: item.group,
        tags: item.tags,
        summary: item.summary,
        limit: item.limit,
        score,
        directArxivHit,
        matchedTerms: matchedTerms.slice(0, 8),
      })
    }
  }

  scoredAtlas.sort((a, b) => b.score - a.score)

  const matchingLibrary = library
    .filter(ref => (paper.arxivId && String(ref.url || '').includes(paper.arxivId)) ||
      (ref.tags || []).some(t => paperText.includes(t.toLowerCase())))
    .slice(0, 6)
    .map(ref => ({ id: ref.id, title: ref.title, url: ref.url, tags: ref.tags, note: ref.note }))

  return {
    paper: shortPaper(paper),
    atlasAvailable: true,
    alreadyInAtlas: exactArxivMatches.length > 0,
    exactArxivMatches,
    relatedAtlasRecords: scoredAtlas.slice(0, 8),
    relatedLibraryEntries: matchingLibrary,
  }
}

// 5. BUILD DELTA MATRIX (Controlled Method, Equation, Protocol & Confound Diff)
export async function buildDeltaMatrix(db, paperIds) {
  if (!Array.isArray(paperIds) || paperIds.length < 2) {
    throw new Error('Provide 2 to 6 paper IDs or titles to compare.')
  }
  const papers = []
  for (const id of paperIds.slice(0, 6)) {
    papers.push(await ensurePaperParsed(db, id))
  }
  const idSet = new Set(papers.map(p => p.id))

  // Direct citation relationships between the compared papers
  const directEdges = []
  for (const p of papers) {
    const out = getMergedOutgoingEdges(db, p.id)
    for (const e of out) {
      if (idSet.has(e.citedId)) {
        directEdges.push({
          citing: p.id,
          cited: e.citedId,
          sectionRole: e.sectionRole,
          epistemicIntent: e.epistemicIntent,
          inTable: e.inTable,
          nearEquation: e.nearEquation,
          sampleContext: e.contexts[0]?.sentence || null,
        })
      }
    }
  }

  // Component set diff
  const compSets = papers.map(p => new Set([
    ...(p.methodCard?.pipelineStages || []),
    ...(p.methodCard?.mechanisms || []).map(m => m.component),
  ]))
  const allComps = new Set(compSets.flatMap(s => [...s]))
  const sharedComponents = [...allComps].filter(c => compSets.every(s => s.has(c)))
  const differentiatingComponents = [...allComps].filter(c => !sharedComponents.includes(c))

  // Comparability & confound warnings!
  const comparabilityWarnings = []
  const modelSets = papers.map(p => new Set((p.methodCard?.baseModels || []).map(m => m.toLowerCase())))
  const benchSets = papers.map(p => new Set(p.methodCard?.benchmarks || []))
  const allModels = new Set(modelSets.flatMap(s => [...s]))
  const commonModels = [...allModels].filter(m => modelSets.every(s => s.has(m)))
  const allBench = new Set(benchSets.flatMap(s => [...s]))
  const commonBench = [...allBench].filter(b => benchSets.every(s => s.has(b)))

  if (allModels.size > 0 && commonModels.length === 0) {
    comparabilityWarnings.push('No shared base model detected across all compared papers — beware apples-to-oranges benchmark gains.')
  }
  if (allBench.size > 0 && commonBench.length === 0) {
    comparabilityWarnings.push('No shared benchmark detected across all compared papers.')
  }
  const metaOnly = papers.filter(p => p.sourceFidelity === 'metadata_only').map(p => p.id)
  if (metaOnly.length) {
    comparabilityWarnings.push(`Metadata-only papers (${metaOnly.join(', ')}) lack full-text LaTeX/HTML parsing; equations and ablations could not be verified directly.`)
  }

  return {
    papers: papers.map((p, idx) => ({
      ...shortPaper(p),
      pipelineStages: p.methodCard?.pipelineStages || [],
      uniqueComponents: differentiatingComponents.filter(c => compSets[idx].has(c)),
      baseModels: p.methodCard?.baseModels || [],
      benchmarks: p.methodCard?.benchmarks || [],
      protocolHints: p.methodCard?.protocolHints || {},
      topEquations: (p.methodCard?.keyEquations || []).slice(0, 3).map(eq => ({
        spanKey: eq.spanKey,
        section: eq.sectionTitle,
        latex: eq.latex,
      })),
      limitations: (p.methodCard?.limitations || []).slice(0, 2),
      codeUrls: p.codeUrls || [],
    })),
    directCitationEdges: directEdges,
    sharedComponents,
    differentiatingComponents,
    commonBaseModels: commonModels,
    commonBenchmarks: commonBench,
    comparabilityWarnings,
  }
}

// 6. VERIFY CITATION CLAIM (Anti-Telephone-Game Primary-Source Verifier)
export async function verifyCitationClaim(db, citingQueryOrId, citedQueryOrId, { claimHint = '' } = {}) {
  const citing = await ensurePaperParsed(db, citingQueryOrId)
  const cited = await ensurePaperParsed(db, citedQueryOrId)

  // Locate every citation edge from citing -> cited (by canonical ID or title similarity on bibkeys)
  const outgoing = getMergedOutgoingEdges(db, citing.id)
  let edge = outgoing.find(e => e.citedId === cited.id || (cited.arxivId && e.arxivId === cited.arxivId))
  if (!edge) {
    let bestSim = 0
    for (const e of outgoing) {
      const sim = titleSimilarity(e.title, cited.title)
      if (sim > bestSim) { bestSim = sim; edge = e }
    }
    if (bestSim < 0.6) edge = null
  }

  const citingContexts = edge?.contexts || []
  const probeQuery = [
    claimHint,
    ...citingContexts.map(c => c.sentence),
  ].filter(Boolean).join(' ').slice(0, 400)

  // Search inside the CITED primary paper for verbatim equations, tables, ablations, and sections
  const citedSpans = probeQuery
    ? await readPaperSpan(db, cited, { query: probeQuery, limit: 6 })
    : await readPaperSpan(db, cited, { sectionRole: 'method', limit: 4 })

  // Check known caveats/limitations in cited paper + any forward refutations of cited paper in cache
  const citedCaveats = db.prepare(`
    SELECT c.citing_id, p.title, p.year, c.epistemic_intent, c.contexts_json
    FROM citations c
    LEFT JOIN papers p ON p.id = c.citing_id
    WHERE c.cited_id = ? AND c.epistemic_intent IN ('contradicts', 'qualifies', 'modifies_or_fixes')
    LIMIT 6
  `).all(cited.id).map(r => ({
    paperId: r.citing_id,
    title: r.title,
    year: r.year,
    intent: r.epistemic_intent,
    sampleContext: JSON.parse(r.contexts_json || '[]')[0]?.sentence || null,
  }))

  return {
    citingPaper: shortPaper(citing),
    citedPaper: shortPaper(cited),
    citationEdgeFound: Boolean(edge),
    edgeSummary: edge ? {
      sectionRole: edge.sectionRole,
      epistemicIntent: edge.epistemicIntent,
      intentCues: edge.intentCues,
      mentionCount: edge.mentionCount,
      inTable: edge.inTable,
      nearEquation: edge.nearEquation,
    } : null,
    citingContexts,
    citedPrimaryEvidence: citedSpans.matches || [],
    citedLimitationsFromPrimarySource: (cited.methodCard?.limitations || []).slice(0, 3),
    knownLaterCaveatsOnCitedPaper: citedCaveats,
    verificationGuidance: 'Compare the exact scope, base model, and equations in citingContexts against citedPrimaryEvidence before accepting the citing paper’s characterization.',
  }
}
