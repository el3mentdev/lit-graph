import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import test from 'node:test'
import { openDb, replaceComponents, replaceSpans, upsertCitation, upsertCoCitation, upsertPaper } from '../src/db.js'
import { classifyAftermathBucket, classifyEpistemicIntent, computeLoadBearingScore } from '../src/epistemic.js'
import { findBridgePaths, findLateralNeighbors } from '../src/graph.js'
import { canonicalId, extractArxivId, parseIdentifier } from '../src/ids.js'
import { diffParsedVersions, diffVersionSequence, parseLatexString } from '../src/latex-parser.js'
import { getOpenAlexStatus } from '../src/connectors/openalex.js'
import { getS2Status } from '../src/connectors/s2.js'
import { extractMethodCard } from '../src/method-card.js'
import { parsePdfPageMapFromPages, searchPdfPages } from '../src/pdf.js'
import { buildQueryFacets } from '../src/search.js'

test('canonical identifier parsing handles arXiv, DOI, OpenAlex, S2, OpenReview', () => {
  assert.equal(extractArxivId('https://arxiv.org/abs/2402.03300v3')?.base, '2402.03300')
  assert.equal(extractArxivId('https://arxiv.org/abs/2402.03300v3')?.version, 'v3')
  assert.equal(canonicalId({ doi: '10.48550/arXiv.2503.20783' }), 'arxiv:2503.20783')
  assert.equal(parseIdentifier('2503.14476').id, 'arxiv:2503.14476')
  assert.equal(parseIdentifier('https://openalex.org/W4391500001').openAlexId, 'W4391500001')
  assert.equal(parseIdentifier('https://openreview.net/forum?id=abc123XYZ').openReviewId, 'abc123XYZ')
})

test('LaTeX parser extracts equations, tables, inline citations, co-citations, and Method Cards', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lit-graph-test-'))
  const bibPath = path.join(tmpDir, 'refs.bib')
  fs.writeFileSync(bibPath, `
@article{shao2024deepseekmath,
  title={DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models},
  author={Shao, Zhihong and Wang, Peiyi},
  year={2024},
  eprint={2402.03300}
}
@article{schulman2017ppo,
  title={Proximal Policy Optimization Algorithms},
  author={Schulman, John},
  year={2017},
  eprint={1707.06347}
}
@article{yu2025dapo,
  title={DAPO: An Open-Source LLM Reinforcement Learning System at Scale},
  author={Yu, Qiying},
  year={2025},
  eprint={2503.14476}
}
`)

  const sampleTex = `
\\documentclass{article}
\\begin{document}
\\begin{abstract}
We analyze Group Relative Policy Optimization (GRPO) for RLVR on Qwen2.5-Math-7B and show that removing response-length normalization and group standard deviation normalization eliminates length bias on AIME24 and MATH-500.
\\end{abstract}
\\section{Introduction}
Recent reasoning models adopt GRPO \\citep{shao2024deepseekmath} without an explicit critic. Code at https://github.com/example/dr-grpo.
\\section{Method}
Unlike PPO \\citep{schulman2017ppo}, GRPO \\citep{shao2024deepseekmath} suffers from a length bias and question-level difficulty bias. We remove the $1/|o_i|$ factor and standard deviation normalization and also compare asymmetric clip-higher \\citep{yu2025dapo,shao2024deepseekmath}.
\\begin{equation}\\label{eq:drgrpo}
\\mathcal{J}(\\theta) = \\mathbb{E} \\left[ \\min\\left(r_t(\\theta) \\hat{A}_i, \\mathrm{clip}(r_t(\\theta), 1-\\epsilon_{\\text{low}}, 1+\\epsilon_{\\text{high}}) \\hat{A}_i\\right) - \\beta D_{\\mathrm{KL}}(\\pi_\\theta \\| \\pi_{\\text{ref}}) \\right]
\\end{equation}
\\section{Experiments}
\\begin{table}
\\caption{Pass@1 accuracy on AIME24 and MATH-500 with Qwen2.5-Math-7B.}
\\label{tab:main}
\\begin{tabular}{lcc}
\\toprule
Method & AIME24 & MATH-500 \\\\
\\midrule
GRPO \\citep{shao2024deepseekmath} & 38.0 & 79.2 \\\\
DAPO \\citep{yu2025dapo} & 41.5 & 80.1 \\\\
Ours & 43.3 & 81.0 \\\\
\\bottomrule
\\end{tabular}
\\end{table}
\\section{Limitations}
Our experiments focus on verifiable math rewards with 8192 tokens context and KL-free training may still face entropy collapse on open-ended tasks.
\\end{document}
`
  const parsed = parseLatexString(sampleTex, [bibPath])
  assert.equal(parsed.sourceFidelity, 'latex')
  assert.equal(parsed.stats.equations, 1)
  assert.equal(parsed.stats.tables, 1)
  assert.equal(parsed.stats.bibEntries, 3)
  assert.ok(parsed.codeUrls.includes('https://github.com/example/dr-grpo'))

  const shaoCite = parsed.inlineCitations.find(c => c.bibkey === 'shao2024deepseekmath')
  assert.ok(shaoCite)
  assert.equal(shaoCite.bib.arxivId, '2402.03300')
  assert.equal(shaoCite.inMethod, true)
  assert.equal(shaoCite.inTable, true)
  assert.ok(['modifies_or_fixes', 'contradicts'].includes(shaoCite.epistemicIntent))
  assert.ok(shaoCite.intentCues.some(c => c.startsWith('contradicts:')))
  assert.ok(parsed.coCitationPairs.some(p =>
    (p.keyA === 'yu2025dapo' && p.keyB === 'shao2024deepseekmath') ||
    (p.keyA === 'shao2024deepseekmath' && p.keyB === 'yu2025dapo')
  ))

  const { methodCard } = extractMethodCard({ title: 'Dr. GRPO', codeUrls: [] }, parsed.spans, parsed.codeUrls)
  assert.ok(methodCard.pipelineStages.includes('rlvr'))
  const mechNames = methodCard.mechanisms.map(m => m.component)
  assert.ok(mechNames.includes('grpo_group_norm'))
  assert.ok(mechNames.includes('length_norm_or_bias'))
  assert.ok(mechNames.includes('std_norm_removal'))
  assert.ok(mechNames.includes('asymmetric_clip'))
  assert.ok(methodCard.benchmarks.includes('AIME24'))
  assert.ok(methodCard.benchmarks.includes('MATH-500'))
  assert.ok(methodCard.baseModels.some(m => /Qwen2\.5-Math-7B/i.test(m)))

  // Test multi-version pairwise sequence diffing (v1 -> v2 structural + v2 -> v3 micro-edit)
  const v2Tex = sampleTex.replace('\\section{Limitations}', '\\section{Ablation Study}\nWe ablate group size G=16 across all math benchmarks.\n\\section{Limitations}')
  const v3Tex = v2Tex.replace('entropy collapse on open-ended tasks.', 'entropy collapse on open-ended tasks. We thank Yi Ren for insightful discussions on linear dynamics.')
  const parsedV2 = parseLatexString(v2Tex, [bibPath])
  const parsedV3 = parseLatexString(v3Tex, [bibPath])
  const diff = diffParsedVersions(parsed, parsedV2, 'v1', 'v2')
  assert.equal(diff.sectionsAdded.length, 1)
  assert.equal(diff.sectionsAdded[0].title, 'Ablation Study')

  const seq = diffVersionSequence([
    { version: 'v1', date: '2025-01-01', parsed },
    { version: 'v2', date: '2025-02-01', parsed: parsedV2 },
    { version: 'v3', date: '2025-03-01', parsed: parsedV3 },
  ])
  assert.equal(seq.pairwiseDiffs.length, 2)
  assert.equal(seq.pairwiseDiffs[0].from, 'v1')
  assert.equal(seq.pairwiseDiffs[0].to, 'v2')
  assert.equal(seq.pairwiseDiffs[0].sectionsAdded[0].title, 'Ablation Study')
  assert.equal(seq.pairwiseDiffs[1].from, 'v2')
  assert.equal(seq.pairwiseDiffs[1].to, 'v3')
  assert.equal(seq.pairwiseDiffs[1].sectionsAdded.length, 0)
  assert.ok(seq.pairwiseDiffs[1].textChangesSample.added.some(x => /Yi Ren/i.test(x.text)))

  const oaSt = getOpenAlexStatus()
  const s2St = getS2Status()
  assert.equal(typeof oaSt.ok, 'boolean')
  assert.equal(typeof s2St.ok, 'boolean')

  fs.rmSync(tmpDir, { recursive: true, force: true })
})

test('epistemic scoring dampens mega-hubs and classifies aftermath buckets', () => {
  const methodScore = computeLoadBearingScore({
    sectionRole: 'method', epistemicIntent: 'modifies_or_fixes', mentionCount: 4, inMethod: true, nearEquation: true, citedCitationCount: 300,
  })
  const relatedScore = computeLoadBearingScore({
    sectionRole: 'related_work', epistemicIntent: 'background', mentionCount: 1, citedCitationCount: 120000,
  })
  assert.ok(methodScore > relatedScore * 20)

  const { intent } = classifyEpistemicIntent({ title: 'On the Impossibility of Unbiased and Length-Invariant Policy Optimization' })
  assert.equal(intent, 'contradicts')
  assert.equal(classifyAftermathBucket({ intent, title: 'Impossibility of Length-Invariant Policy Optimization' }), 'refutations_and_caveats')
})

test('local SQLite graph supports PPR, co-citation neighbors, and component bridge paths', async () => {
  const tmpDb = path.join(os.tmpdir(), `lit-graph-${Date.now()}.db`)
  const db = openDb(tmpDb)

  upsertPaper(db, { id: 'arxiv:1707.06347', arxivId: '1707.06347', title: 'PPO', year: 2017, sourceFidelity: 'latex', methodCard: { pipelineStages: ['online_rl'], mechanisms: [] } })
  upsertPaper(db, { id: 'arxiv:2402.03300', arxivId: '2402.03300', title: 'DeepSeekMath GRPO', year: 2024, sourceFidelity: 'latex', methodCard: { pipelineStages: ['rlvr'], mechanisms: [] } })
  upsertPaper(db, { id: 'arxiv:2503.20783', arxivId: '2503.20783', title: 'Dr. GRPO', year: 2025, sourceFidelity: 'latex', methodCard: { pipelineStages: ['rlvr'], mechanisms: [] } })
  upsertPaper(db, { id: 'arxiv:2503.14476', arxivId: '2503.14476', title: 'DAPO', year: 2025, sourceFidelity: 'latex', methodCard: { pipelineStages: ['rlvr'], mechanisms: [] } })

  upsertCitation(db, { citingId: 'arxiv:2402.03300', citedId: 'arxiv:1707.06347', epistemicIntent: 'modifies_or_fixes', source: 'latex', loadBearingScore: 30 })
  upsertCitation(db, { citingId: 'arxiv:2503.20783', citedId: 'arxiv:2402.03300', epistemicIntent: 'contradicts', source: 'latex', loadBearingScore: 40 })
  upsertCitation(db, { citingId: 'arxiv:2503.14476', citedId: 'arxiv:2402.03300', epistemicIntent: 'modifies_or_fixes', source: 'latex', loadBearingScore: 38 })
  upsertCoCitation(db, { paperA: 'arxiv:2503.20783', paperB: 'arxiv:2503.14476', citingId: 'arxiv:2607.00152', contextType: 'same_table', sentence: 'We compare Dr. GRPO and DAPO.' })

  replaceComponents(db, 'arxiv:2503.20783', [{ component: 'length_norm_or_bias', category: 'rl_mechanism' }, { component: 'grpo_group_norm', category: 'rl_mechanism' }])
  replaceComponents(db, 'arxiv:2503.14476', [{ component: 'length_norm_or_bias', category: 'rl_mechanism' }, { component: 'asymmetric_clip', category: 'rl_mechanism' }])

  const nbrs = await findLateralNeighbors(db, 'arxiv:2503.20783', { mode: 'co_citation' })
  assert.equal(nbrs.coCitations[0].id, 'arxiv:2503.14476')

  const ppr = await findLateralNeighbors(db, 'arxiv:2503.20783', { mode: 'ppr' })
  assert.ok(ppr.personalizedPageRank.some(x => x.id === 'arxiv:2402.03300'))

  const bridge = await findBridgePaths(db, 'arxiv:1707.06347', 'arxiv:2503.14476', { maxHops: 3 })
  assert.equal(bridge.foundPath, true)
  assert.equal(bridge.path[0].node.id, 'arxiv:1707.06347')
  assert.equal(bridge.path[bridge.path.length - 1].node.id, 'arxiv:2503.14476')

  db.close()
  fs.rmSync(tmpDb, { force: true })
  fs.rmSync(tmpDb + '-wal', { force: true })
  fs.rmSync(tmpDb + '-shm', { force: true })
})

test('multi-facet query decomposition extracts compact core terms, acronyms, bigrams, and generic ML expansions', () => {
  const f = buildQueryFacets('DPO likelihood displacement preference alignment forgetting')
  assert.ok(f.acronyms.includes('dpo'))
  assert.ok(f.bigrams.includes('likelihood displacement'))
  assert.ok(f.core.split(' ').length <= 4)
  assert.ok(f.expanded && f.expanded.includes('direct preference optimization'))
})

test('PDF page-map builder locates sections, tables, figures, code URLs, main body window, and keyword hits', () => {
  const pages = [
    'EMA Policy Gradient\nAbstract\nWe introduce EMA-PG. Code: https://github.com/example/ema-pg.\n1 Introduction\nRLVR faces instability.',
    '2 Preliminaries\nGRPO baseline.\n3 Method\nFigure 1: Training dynamics of EMA-PG vs GRPO.\nEMA anchor update rule.',
    '4 Experiments\nTable 1: Main benchmark results on AIME24 and MATH-500.\n4.1 Ablations\nTop-k KL estimator.',
    'References\nSchulman et al. PPO 2017.',
    'A Appendix\nA.1 Hyperparameters\nTable A1: Detailed hyperparameters including learning rate 1e-6 and batch size 512.',
  ]
  const map = parsePdfPageMapFromPages(pages)
  assert.equal(map.pageCount, 5)
  assert.equal(map.referencesPage, 4)
  assert.equal(map.mainBodyEndPage, 3)
  assert.equal(map.appendixStartPage, 5)
  assert.equal(map.tables.length, 2)
  assert.equal(map.tables[0].page, 3)
  assert.equal(map.figures[0].page, 2)
  assert.equal(map.codeUrls[0].url, 'https://github.com/example/ema-pg')
  assert.deepEqual(map.recommendedReadWindows.mainBody, [{ startPage: 1, endPage: 3 }])

  const hits = searchPdfPages(pages, 'Table A1 hyperparameters')
  assert.equal(hits[0].page, 5)
})
