#!/usr/bin/env node
import { createLitGraphTools } from './src/tools.js'

const tools = createLitGraphTools()
const [, , cmd, ...rest] = process.argv

function parseFlags(argv) {
  const pos = []
  const flags = {}
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a.startsWith('--')) {
      const key = a.slice(2)
      const next = argv[i + 1]
      if (!next || next.startsWith('--')) {
        flags[key] = true
      } else {
        flags[key] = next
        i++
      }
    } else {
      pos.push(a)
    }
  }
  return { pos, flags }
}

const { pos, flags } = parseFlags(rest)

const usage = `lit-graph CLI — Source-first ML/RL/SFT literature search & citation graph engine

Commands:
  status
  search <query> [--mode hybrid|local|fresh_arxiv|critiques|code|component] [--component TAG] [--stage STAGE] [--from-year YYYY] [--sort relevance|recent|citations] [--limit N]
  resolve <paper>
  pdf <paper> [--version v1] [--query "Table 5 hyperparameters"] [--force]
  inspect <paper> [--view card|outline|equations|tables|ablations|limitations|citations|version_diff|rebuttals|code|pdf] [--limit N] [--first-last-only] [--max-versions N]
  span <paper> [--key eq:1] [--query "length bias"] [--role method] [--kind equation]
  lineage <paper> [--depth 2] [--top-k 6] [--deep]
  aftermath <paper> [--limit 25]
  neighbors <paper...> [--mode all|bib_coupling|co_citation|ppr|shared_component|specter2] [--limit 12]
  bridge <source> [target|atlas] [--max-hops 3]
  compare <paper1> <paper2> [paper3...]
  verify <citing> <cited> [--claim "hint"]
  brief <paper> [--depth 1]
`

try {
  let out
  switch (cmd) {
    case 'status':
      out = await tools.lit_status()
      break
    case 'search':
      out = await tools.lit_search({
        query: pos.join(' '),
        mode: flags.mode,
        graphExpand: flags['graph-expand'] ? true : (flags['no-graph-expand'] ? false : undefined),
        component: flags.component,
        stage: flags.stage,
        fromYear: flags['from-year'] ? Number(flags['from-year']) : undefined,
        sort: flags.sort,
        anchorPaperId: flags.anchor,
        limit: flags.limit ? Number(flags.limit) : undefined,
      })
      break
    case 'resolve':
      out = await tools.lit_resolve({ paper: pos.join(' ') })
      break
    case 'pdf':
      out = await tools.lit_pdf({
        paper: pos.join(' '),
        version: flags.version,
        query: flags.query,
        force: Boolean(flags.force),
      })
      break
    case 'inspect':
      out = await tools.lit_inspect({
        paper: pos.join(' '),
        view: flags.view || 'card',
        limit: flags.limit ? Number(flags.limit) : undefined,
        allVersions: flags['first-last-only'] ? false : true,
        maxVersions: flags['max-versions'] ? Number(flags['max-versions']) : undefined,
      })
      break
    case 'span':
      out = await tools.lit_read_span({
        paper: pos[0],
        spanKey: flags.key,
        query: flags.query || pos.slice(1).join(' ') || undefined,
        sectionRole: flags.role,
        kind: flags.kind,
        limit: flags.limit ? Number(flags.limit) : undefined,
      })
      break
    case 'lineage':
      out = await tools.lit_graph_lineage({
        paper: pos.join(' '),
        depth: flags.depth ? Number(flags.depth) : undefined,
        topK: flags['top-k'] ? Number(flags['top-k']) : undefined,
        deepParseAncestors: Boolean(flags.deep),
      })
      break
    case 'aftermath':
      out = await tools.lit_graph_aftermath({
        paper: pos.join(' '),
        limit: flags.limit ? Number(flags.limit) : undefined,
      })
      break
    case 'neighbors':
      out = await tools.lit_graph_neighbors({
        papers: pos.length > 1 ? pos : pos[0],
        mode: flags.mode || 'all',
        limit: flags.limit ? Number(flags.limit) : undefined,
      })
      break
    case 'bridge':
      out = await tools.lit_graph_bridge({
        source: pos[0],
        target: pos[1] || 'atlas',
        maxHops: flags['max-hops'] ? Number(flags['max-hops']) : undefined,
      })
      break
    case 'compare':
      out = await tools.lit_compare({ papers: pos })
      break
    case 'verify':
      out = await tools.lit_verify_citation({
        citing: pos[0],
        cited: pos[1],
        claimHint: flags.claim || '',
      })
      break
    case 'brief':
      out = await tools.lit_brief({
        paper: pos.join(' '),
        depth: flags.depth ? Number(flags.depth) : undefined,
      })
      break
    default:
      process.stderr.write(usage)
      process.exit(cmd ? 1 : 0)
  }
  process.stdout.write(JSON.stringify(out, null, 2) + '\n')
} catch (err) {
  process.stderr.write(`Error: ${err.message}\n`)
  process.exit(1)
}
