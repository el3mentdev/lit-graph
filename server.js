import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js'
import { z } from 'zod'
import { createLitGraphTools } from './src/tools.js'

const tools = createLitGraphTools()
const server = new McpServer({ name: 'lit-graph', version: '1.0.0' })

const paperRef = z.string().min(1).max(400).describe('arXiv ID (e.g. 2402.03300), canonical ID (arxiv:2402.03300), DOI, OpenAlex ID, URL, or paper title')

function reg(name, description, inputSchema) {
  server.registerTool(
    name,
    { description, inputSchema, annotations: { readOnlyHint: true, openWorldHint: true } },
    async input => {
      try {
        const data = await tools[name](input || {})
        return { content: [{ type: 'text', text: JSON.stringify(data, null, 2) }] }
      } catch (err) {
        return {
          isError: true,
          content: [{ type: 'text', text: JSON.stringify({ error: err.message }, null, 2) }],
        }
      }
    }
  )
}

reg(
  'lit_status',
  'Check lit-graph health: local SearXNG container status and enabled science engines, SQLite citation graph counts, scholarly API status, and Research Atlas bridge status.',
  {}
)

reg(
  'lit_search',
  'Multi-facet hybrid + citation-graph scientific literature search fusing local SQLite FTS5, local SearXNG (science engines + site:arxiv.org web index + critiques/code), live OpenAlex, and zero-lag arXiv API. Use mode="graph" (or graphExpand=true) to run 1-hop citation-graph consensus expansion from top seeds—surfacing seminal/sibling papers whose titles use different terminology. Use mode="fresh_arxiv" for brand-new preprints, mode="critiques" for bias/failure analyses, mode="code" for repos.',
  {
    query: z.string().max(500).optional(),
    mode: z.enum(['hybrid', 'graph', 'local', 'fresh_arxiv', 'critiques', 'code', 'component']).optional(),
    graphExpand: z.boolean().optional().describe('Enable bidirectional 1-hop citation-graph consensus expansion (backward + forward + bib coupling; defaults true in hybrid/graph)'),
    denseRerank: z.boolean().optional().describe('Enable local Ollama nomic-embed-text dense semantic search & reranking (defaults true)'),
    component: z.string().max(80).optional().describe('Canonical ML/RL/SFT component tag (e.g. grpo_group_norm, asymmetric_clip, length_norm_or_bias, kl_free, sft_warmstart, dpo_family, curvature_fisher_anchoring)'),
    stage: z.string().max(80).optional().describe('Pipeline stage (pretraining, mid_training, sft, preference_optimization, online_rl, rlvr, continual_learning, distillation, inference_time_scaling)'),
    fromYear: z.number().int().min(1990).max(2035).optional(),
    sort: z.enum(['relevance', 'recent', 'citations']).optional(),
    anchorPaperId: z.string().max(120).optional().describe('Optional cached paper ID to boost results by SPECTER2 embedding similarity'),
    limit: z.number().int().min(1).max(40).optional(),
  }
)

reg(
  'lit_resolve',
  'Resolve any arXiv ID, URL, DOI, OpenAlex ID, Semantic Scholar ID, or paper title to canonical IDs and merged metadata (including citation counts, SPECTER2 embeddings, and referenced works).',
  {
    paper: paperRef,
    enrichMetadata: z.boolean().optional(),
  }
)

reg(
  'lit_pdf',
  'Fast local PDF fetch + instant Poppler page-map index (sections, tables, figures, code URLs, main-body page windows, and optional keyword->page search). Returns an absolute pdfPath ready for direct multimodal read_file(..., DocumentOptions: { ContentLayers: ["page_image", "page_text"], StartPage, EndPage, MediaResolution }) in 1-2 calls — seeing plots, curves, expanded macros, and complex tables natively.',
  {
    paper: paperRef,
    version: z.string().max(16).optional().describe('Optional arXiv version suffix such as "v1" or "v3" (defaults to latest)'),
    query: z.string().max(300).optional().describe('Optional keyword query to locate exact page numbers inside the PDF (e.g. "Table 5 hyperparameters")'),
    force: z.boolean().optional().describe('Force re-download and re-index even if cached'),
  }
)

reg(
  'lit_inspect',
  'Source-first deep inspection of a paper using arXiv LaTeX/HTML (with PDF fallback). Views: "card" (structured span-grounded ML/RL/SFT Method Card), "outline", "equations" (verbatim LaTeX), "tables" (parsed tabular benchmarks/ablations), "ablations", "limitations", "citations" (load-bearing inline citations), "version_diff" (overall v1->latest plus pairwise v1->v2->...->vN intermediate transitions & micro-edits), "rebuttals" (OpenReview critiques & decisions), "code" (GitHub/HuggingFace repos), "pdf" (local PDF path + page map).',
  {
    paper: paperRef,
    view: z.enum(['card', 'outline', 'equations', 'tables', 'ablations', 'limitations', 'citations', 'version_diff', 'rebuttals', 'code', 'pdf']).optional(),
    limit: z.number().int().min(1).max(40).optional(),
    allVersions: z.boolean().optional().describe('For view="version_diff": diff every intermediate version pairwise v1->v2->...->vN (default true; set false for v1->latest only)'),
    maxVersions: z.number().int().min(2).max(10).optional().describe('For view="version_diff": cap how many versions to parse (default 6)'),
  }
)

reg(
  'lit_read_span',
  'Read verbatim line-numbered spans (equations, tables, sections, paragraphs) from a parsed paper by spanKey/label (e.g. eq:4, tab:2, sec:3) or search inside the paper full text using FTS5.',
  {
    paper: paperRef,
    spanKey: z.string().max(80).optional(),
    query: z.string().max(300).optional(),
    sectionRole: z.enum(['abstract', 'intro', 'related_work', 'preliminaries', 'method', 'experiments', 'ablation', 'limitation', 'conclusion', 'appendix', 'other']).optional(),
    kind: z.enum(['section', 'equation', 'table', 'algorithm', 'paragraph', 'limitation', 'ablation']).optional(),
    limit: z.number().int().min(1).max(25).optional(),
  }
)

reg(
  'lit_graph_lineage',
  'Traverse backward in the citation graph to isolate the 3-6 truly load-bearing intellectual ancestors per hop (pruning Related Work noise via section weight × epistemic intent × frequency × IDF hub dampening). Separates mega-hub foundations from direct methodological parents.',
  {
    paper: paperRef,
    depth: z.number().int().min(1).max(3).optional(),
    topK: z.number().int().min(2).max(15).optional(),
    deepParseAncestors: z.boolean().optional().describe('Set true to parse depth-1 ancestor arXiv LaTeX sources for deeper inline context'),
  }
)

reg(
  'lit_graph_aftermath',
  'Traverse forward from a paper using Semantic Scholar, OpenAlex (top + recent), Fresh-arXiv Catcher, and SearXNG critiques. Partitions downstream work into 4 buckets surfacing refutations_and_caveats and fixes_and_successors first, plus community OpenReview/blog discussions.',
  {
    paper: paperRef,
    limit: z.number().int().min(5).max(50).optional(),
    includeSearxngCritiques: z.boolean().optional(),
    includeFreshArxiv: z.boolean().optional(),
  }
)

reg(
  'lit_graph_neighbors',
  'Find lateral neighbors that may not directly cite the seed paper(s): IDF-weighted bibliographic coupling (concurrent arXiv twins), same-sentence/same-table co-citation (true competitors), hub-dampened Personalized PageRank, shared ML/RL MethodComponents, and SPECTER2 cosine neighbors.',
  {
    papers: z.union([paperRef, z.array(paperRef).min(1).max(5)]),
    mode: z.enum(['all', 'bib_coupling', 'co_citation', 'ppr', 'shared_component', 'specter2']).optional(),
    limit: z.number().int().min(3).max(30).optional(),
  }
)

reg(
  'lit_graph_bridge',
  'Find shortest mechanistic bridge paths between two papers across citations, co-citations, and shared ML/RL MethodComponents—or pass target="atlas" (or omit target) to bridge an external arXiv paper directly to your local Research Atlas records and library.',
  {
    source: paperRef,
    target: z.string().max(400).optional().describe('Second paper ID/title, concept string, or "atlas" to bridge into local Research Atlas'),
    maxHops: z.number().int().min(1).max(4).optional(),
  }
)

reg(
  'lit_compare',
  'Build a controlled Delta Matrix comparing 2-6 papers side-by-side: direct citation edges with verbatim contexts, shared vs differentiating ML/RL components, core equations, base models, benchmarks, decoding protocols, limitations, and automatic comparability/confound warnings.',
  {
    papers: z.array(paperRef).min(2).max(6),
  }
)

reg(
  'lit_verify_citation',
  'Anti-telephone-game primary-source citation verifier: extracts every verbatim sentence where citing cites cited, then retrieves matching primary passages/equations/tables and known caveats from the cited paper to check whether the characterization holds.',
  {
    citing: paperRef,
    cited: paperRef,
    claimHint: z.string().max(400).optional(),
  }
)

reg(
  'lit_brief',
  'One-shot grounded research briefing on a target paper: deeply parses its arXiv LaTeX/HTML, builds its ML/RL/SFT Method Card, traces load-bearing ancestors, surfaces forward refutations & fixes (via S2 + OpenAlex + Fresh-arXiv + SearXNG), and checks overlap with your local Research Atlas.',
  {
    paper: paperRef,
    depth: z.number().int().min(1).max(2).optional(),
  }
)

await server.connect(new StdioServerTransport())
