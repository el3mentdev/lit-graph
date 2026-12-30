import fs from 'node:fs'
import path from 'node:path'
import { ATLAS_DIR, CONFIG, DB_PATH } from './config.js'
import { getOpenAlexStatus, openAlexHealth } from './connectors/openalex.js'
import { getS2Status, s2Health } from './connectors/s2.js'
import { searxngHealth } from './connectors/searxng.js'
import { getDbStats, openDb } from './db.js'
import { embeddingHealth } from './embeddings.js'
import {
  bridgePaperToResearchAtlas,
  buildDeltaMatrix,
  findBridgePaths,
  findLateralNeighbors,
  traceAftermath,
  traceLineage,
  verifyCitationClaim,
} from './graph.js'
import { ensurePaperParsed, inspectPaper, readPaperSpan, resolvePaper } from './ingest.js'
import { getPaperPdf } from './pdf.js'
import { hybridSearch } from './search.js'

// Unified tool registry shared by MCP server, CLI, and Web UI API.

export function createLitGraphTools(dbPath = DB_PATH) {
  const db = openDb(dbPath)

  return {
    db,

    async lit_status() {
      const [sx, emb, oa, s2] = await Promise.all([
        searxngHealth(),
        embeddingHealth(db),
        openAlexHealth(),
        s2Health(),
      ])
      const warnings = [
        !sx.ok ? `SearXNG unavailable: ${sx.error}` : null,
        oa.warning,
        s2.warning,
      ].filter(Boolean)
      return {
        stats: getDbStats(db),
        searxng: sx,
        embeddings: emb,
        apis: {
          openalex: oa,
          arxiv: { ok: true, status: 'ok' },
          semanticScholar: s2,
          openreview: { ok: true, status: 'search_only_notes_challenge_gated' },
        },
        ...(warnings.length ? { warnings } : {}),
        researchAtlasBridge: fs.existsSync(path.join(ATLAS_DIR, 'corpus.json')),
      }
    },

    async lit_search(args) {
      return hybridSearch(db, args.query || '', {
        mode: args.mode || 'hybrid',
        graphExpand: args.graphExpand,
        denseRerank: args.denseRerank,
        component: args.component,
        stage: args.stage,
        fromYear: args.fromYear,
        sort: args.sort || 'relevance',
        anchorPaperId: args.anchorPaperId,
        limit: args.limit || 15,
      })
    },

    async lit_resolve(args) {
      const paper = await resolvePaper(db, args.paper, { enrichMetadata: args.enrichMetadata !== false })
      return paper
    },

    async lit_pdf(args) {
      return getPaperPdf(db, args.paper, {
        version: args.version || null,
        query: args.query || null,
        force: Boolean(args.force),
      })
    },

    async lit_inspect(args) {
      if (args.view === 'pdf') {
        return getPaperPdf(db, args.paper, {
          version: args.version || null,
          query: args.query || null,
        })
      }
      return inspectPaper(db, args.paper, {
        view: args.view || 'card',
        limit: args.limit || 15,
        allVersions: args.allVersions !== false,
        maxVersions: args.maxVersions || 6,
      })
    },

    async lit_read_span(args) {
      return readPaperSpan(db, args.paper, {
        spanKey: args.spanKey,
        query: args.query,
        sectionRole: args.sectionRole,
        kind: args.kind,
        limit: args.limit || 8,
      })
    },

    async lit_graph_lineage(args) {
      return traceLineage(db, args.paper, {
        depth: args.depth ?? 2,
        topK: args.topK ?? 6,
        deepParseAncestors: Boolean(args.deepParseAncestors),
      })
    },

    async lit_graph_aftermath(args) {
      return traceAftermath(db, args.paper, {
        limit: args.limit ?? 25,
        includeSearxngCritiques: args.includeSearxngCritiques !== false,
        includeFreshArxiv: args.includeFreshArxiv !== false,
      })
    },

    async lit_graph_neighbors(args) {
      return findLateralNeighbors(db, args.papers || args.paper, {
        mode: args.mode || 'all',
        limit: args.limit ?? 12,
      })
    },

    async lit_graph_bridge(args) {
      return findBridgePaths(db, args.source, args.target || 'atlas', {
        maxHops: args.maxHops ?? 3,
      })
    },

    async lit_compare(args) {
      return buildDeltaMatrix(db, args.papers)
    },

    async lit_verify_citation(args) {
      return verifyCitationClaim(db, args.citing, args.cited, {
        claimHint: args.claimHint || '',
      })
    },

    async lit_brief(args) {
      const paper = await ensurePaperParsed(db, args.paper, { includeCodeSearch: true })
      const [card, lineage, aftermath] = await Promise.all([
        inspectPaper(db, paper, { view: 'card' }),
        traceLineage(db, paper, { depth: args.depth ?? 1, topK: 6 }),
        traceAftermath(db, paper, { limit: 16 }),
      ])
      const atlasBridge = bridgePaperToResearchAtlas(db, paper)
      const apiWarnings = [getOpenAlexStatus().warning, getS2Status().warning].filter(Boolean)
      return {
        paper: card.paper,
        abstract: card.abstract,
        methodCard: card.methodCard,
        ...(apiWarnings.length ? { warnings: apiWarnings } : {}),
        lineage: {
          depth: lineage.depth,
          loadBearingAncestors: lineage.edges.filter(e => e.hop === 1).map(e => ({
            id: e.to,
            title: lineage.nodes.find(n => n.id === e.to)?.title || e.to,
            year: lineage.nodes.find(n => n.id === e.to)?.year || null,
            sectionRole: e.sectionRole,
            epistemicIntent: e.epistemicIntent,
            loadBearingScore: e.loadBearingScore,
            sampleContext: e.sampleContext,
          })),
          foundations: lineage.foundations.slice(0, 5),
        },
        aftermath: {
          bucketCounts: aftermath.bucketCounts,
          refutations_and_caveats: aftermath.refutations_and_caveats.slice(0, 6),
          fixes_and_successors: aftermath.fixes_and_successors.slice(0, 6),
          communityCritiquesAndDiscussions: aftermath.communityCritiquesAndDiscussions.slice(0, 4),
        },
        researchAtlasBridge: atlasBridge.atlasAvailable ? {
          alreadyInAtlas: atlasBridge.alreadyInAtlas,
          topMatches: atlasBridge.relatedAtlasRecords.slice(0, 5),
        } : null,
      }
    },
  }
}
