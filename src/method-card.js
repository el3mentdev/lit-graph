// Deterministic, span-grounded ML / RL / SFT Method Card & MethodComponent extractor.
// Every extracted tag carries an auditable (spanKey, excerpt) pointer so nothing is fabricated.

const COMPONENT_RULES = [
  // Pipeline stages
  { component: 'pretraining', category: 'pipeline_stage', re: /\b(pre-?train(?:ing|ed)\s+from\s+scratch|continued\s+pre-?training|next-token\s+pre-?training)\b/i },
  { component: 'mid_training', category: 'pipeline_stage', re: /\b(mid-?training|annealing\s+stage|decay\s+phase\s+training)\b/i },
  { component: 'sft', category: 'pipeline_stage', re: /\b(supervised\s+fine-?tuning|\bSFT\b|instruction\s+tuning|cold-?start\s+SFT|behavior\s+cloning)\b/ },
  { component: 'preference_optimization', category: 'pipeline_stage', re: /\b(direct\s+preference\s+optimization|\bDPO\b|\bIPO\b|\bSimPO\b|\bORPO\b|\bKTO\b|\bCPO\b|preference\s+optimization|pairwise\s+preference)\b/ },
  { component: 'online_rl', category: 'pipeline_stage', re: /\b(reinforcement\s+learning\s+from\s+human\s+feedback|\bRLHF\b|\bPPO\b|proximal\s+policy\s+optimization|online\s+RL|policy\s+gradient|actor-?critic|on-?policy\s+rollout)\b/i },
  { component: 'rlvr', category: 'pipeline_stage', re: /\b(\bRLVR\b|verifiable\s+reward|rule-?based\s+reward|outcome\s+reward|binary\s+verifier|reasoning\s+RL|GRPO|DAPO|GSPO|CISPO|REINFORCE\+\+)\b/i },
  { component: 'continual_learning', category: 'pipeline_stage', re: /\b(continual\s+(?:learning|alignment|fine-?tuning|post-?training|RL)|catastrophic\s+forgetting|sequential\s+tasks|plasticity-?stability)\b/i },
  { component: 'distillation', category: 'pipeline_stage', re: /\b(knowledge\s+distillation|on-?policy\s+distillation|self-?distillation|distill(?:ed|ing)\s+from|teacher-?student)\b/i },
  { component: 'inference_time_scaling', category: 'pipeline_stage', re: /\b(test-?time\s+(?:compute|scaling|search)|inference-?time\s+(?:compute|scaling)|best-?of-?[nN]|majority\s+voting|MCTS|tree\s+search|budget\s+forcing)\b/i },

  // RL / Policy optimization mechanisms
  { component: 'ppo_clip', category: 'rl_mechanism', re: /\b(clipped\s+surrogate|PPO\s+clip|clipping\s+ratio|\bclip\s*\(\s*r_|\\mathrm\{clip\}|\\operatorname\{clip\})\b/i },
  { component: 'asymmetric_clip', category: 'rl_mechanism', re: /\b(clip-?higher|asymmetric\s+clip|\\epsilon_\{?\s*high\}?|\\varepsilon_\{?\s*high\}?|decoupled\s+clip)\b/i },
  { component: 'grpo_group_norm', category: 'rl_mechanism', re: /\b(group\s+relative\s+policy\s+optimization|\bGRPO\b|group-?relative\s+advantage|intra-?group\s+normaliz)\b/i },
  { component: 'length_norm_or_bias', category: 'rl_mechanism', re: /\b(length\s+bias|response[- ]length\s+(?:bias|normaliz)|token-?level\s+(?:loss|policy\s+gradient)|overlong\s+reward|length[- ]invariant|1\s*\/\s*\|o_i\|)\b/i },
  { component: 'std_norm_removal', category: 'rl_mechanism', re: /\b(question-?level\s+difficulty\s+bias|removing?\s+(?:the\s+)?(?:std|standard\s+deviation)|without\s+(?:std|standard\s+deviation)\s+normaliz|Dr\.?\s*GRPO|group\s+standard\s+deviation)\b/i },
  { component: 'sequence_level_is', category: 'rl_mechanism', re: /\b(sequence-?level\s+importance|importance\s+sampling\s+ratio|GSPO|CISPO|trajectory-?level\s+importance|truncated\s+importance\s+sampling)\b/i },
  { component: 'off_policy_staleness', category: 'rl_mechanism', re: /\b(off-?policy\s+(?:RL|correction|staleness|rollout|replay)|asynchronous\s+RL|policy\s+lag|stale\s+policy|replay\s+buffer)\b/i },
  { component: 'kl_penalty', category: 'rl_mechanism', re: /\b(KL\s+(?:penalty|divergence|regulariz|constraint)|D_\{\\?(?:mathrm|text)?\{?KL\}?\}|\\mathbb\{D\}_\{?KL\}?)\b/i },
  { component: 'kl_free', category: 'rl_mechanism', re: /\b(KL-?free|without\s+(?:a\s+)?KL|remove\s+(?:the\s+)?KL|zero\s+KL|\\beta\s*=\s*0)\b/i },
  { component: 'kl_k3_estimator', category: 'rl_mechanism', re: /\b(k3\s+estimator|Schulman\s+(?:KL|approximat)|unbiased\s+KL\s+estimator|reverse\s+KL|forward\s+KL)\b/i },
  { component: 'entropy_regularization', category: 'rl_mechanism', re: /\b(entropy\s+(?:collapse|bonus|regulariz|loss|mechanism|preservation|clipping)|exploration\s+collapse)\b/i },
  { component: 'dynamic_sampling', category: 'rl_mechanism', re: /\b(dynamic\s+sampling|zero-?gradient\s+(?:prompt|group)|filtering\s+all-?(?:correct|wrong)|difficulty\s+curriculum|online\s+filtering)\b/i },
  { component: 'verifiable_reward', category: 'rl_mechanism', re: /\b(verifiable\s+reward|exact\s+match\s+reward|unit[- ]test\s+reward|symbolic\s+verifier|math\s+verifier|outcome\s+supervision)\b/i },
  { component: 'process_reward_model', category: 'rl_mechanism', re: /\b(process\s+reward\s+model|\bPRM\b|step-?level\s+reward|dense\s+process\s+reward|value\s+model|critic-?free)\b/ },
  { component: 'advantage_baseline', category: 'rl_mechanism', re: /\b(leave-?one-?out|\bRLOO\b|REINFORCE\+\+|GAE|generalized\s+advantage\s+estimation|baseline\s+subtraction)\b/i },

  // Preference / SFT mechanisms
  { component: 'dpo_family', category: 'pref_sft', re: /\b(direct\s+preference\s+optimization|\bDPO\b|Bradley-?Terry|implicit\s+reward|log-?ratio\s+margin)\b/ },
  { component: 'reference_free_pref', category: 'pref_sft', re: /\b(reference-?free|\bSimPO\b|\bORPO\b|odds\s+ratio\s+preference|average\s+log\s+probability)\b/i },
  { component: 'sft_warmstart', category: 'pref_sft', re: /\b(SFT\s+warm-?start|cold-?start\s+(?:data|SFT|phase)|SFT\s+before\s+RL|two-?stage\s+(?:SFT|training)|SFT\s+memoriz)\b/i },
  { component: 'zero_rl', category: 'pref_sft', re: /\b(zero-?RL|R1-?Zero|pure\s+RL\s+without\s+SFT|from\s+base\s+model\s+directly|without\s+cold-?start)\b/i },
  { component: 'rejection_sampling_sft', category: 'pref_sft', re: /\b(rejection\s+sampling\s+(?:fine-?tuning|SFT)|\bRFT\b|\bSTaR\b|ReST-?EM|filtered\s+SFT|self-?taught\s+reasoner)\b/ },

  // Optimization / Retention / Architecture
  { component: 'curvature_fisher_anchoring', category: 'optimization', re: /\b(Fisher\s+information|elastic\s+weight\s+consolidation|\bEWC\b|curvature-?weighted|Hessian|natural\s+gradient|K-?FAC|second-?order\s+anchoring)\b/i },
  { component: 'catastrophic_forgetting', category: 'optimization', re: /\b(catastrophic\s+forgetting|forgetting\s+on\s+prior|retention-?plasticity|capability\s+regression|alignment\s+tax)\b/i },
  { component: 'lora_adapter', category: 'optimization', re: /\b(\bLoRA\b|\bQLoRA\b|low-?rank\s+adapt|parameter-?efficient\s+fine-?tuning|\bPEFT\b)\b/ },
  { component: 'weight_merging', category: 'optimization', re: /\b(model\s+merging|weight\s+averaging|task\s+arithmetic|TIES-?Merging|DARE|EMA\s+reference|SWA)\b/i },
]

const BASE_MODEL_PATTERNS = [
  /Qwen\s*3(?:\.\d)?(?:-[A-Za-z0-9.]+)*/g,
  /Qwen\s*2\.5(?:-[A-Za-z0-9.]+)*/g,
  /Qwen\s*2(?:-[A-Za-z0-9.]+)*/g,
  /Llama[- ]?3(?:\.\d)?(?:-[A-Za-z0-9.]+)*/gi,
  /DeepSeek-(?:R1|V[23]|Math|Coder|LLM)(?:-[A-Za-z0-9.]+)*/gi,
  /Gemma[- ]?[23](?:-[A-Za-z0-9.]+)*/gi,
  /Mistral(?:-[A-Za-z0-9.]+)*/g,
  /OLMo[- ]?[23]?(?:-[A-Za-z0-9.]+)*/g,
  /Phi[- ]?[34](?:-[A-Za-z0-9.]+)*/g,
  /GPT-?(?:4o|4\.1|4\.5|5|o1|o3|o4)(?:-[A-Za-z0-9.]+)*/g,
]

const BENCHMARK_PATTERNS = [
  ['AIME24', /\bAIME\s*[-']?(?:20)?24\b/i],
  ['AIME25', /\bAIME\s*[-']?(?:20)?25\b/i],
  ['AIME26', /\bAIME\s*[-']?(?:20)?26\b/i],
  ['MATH-500', /\bMATH-?500\b/i],
  ['MATH', /\bHendrycks\s+MATH\b|\bMATH\s+benchmark\b/i],
  ['GSM8K', /\bGSM-?8K\b/i],
  ['AMC23', /\bAMC\s*[-']?(?:20)?23\b/i],
  ['OlympiadBench', /\bOlympiadBench\b/i],
  ['MinervaMath', /\bMinerva\s*Math\b/i],
  ['GPQA', /\bGPQA(?:\s+Diamond)?\b/i],
  ['LiveCodeBench', /\bLiveCodeBench\b/i],
  ['SWE-bench', /\bSWE-?bench(?:\s+Verified)?\b/i],
  ['HumanEval', /\bHumanEval\+?\b/i],
  ['MBPP', /\bMBPP\+?\b/i],
  ['IFEval', /\bIFEval\b/i],
  ['Arena-Hard', /\bArena-?Hard\b/i],
  ['AlpacaEval', /\bAlpacaEval(?:\s*2(?:\.0)?)?\b/i],
  ['MT-Bench', /\bMT-?Bench\b/i],
  ['MMLU-Pro', /\bMMLU-?Pro\b/i],
  ['MMLU', /\bMMLU\b/],
  ['BBH', /\bBBH\b|BIG-?Bench\s+Hard/i],
  ['Countdown', /\bCountdown\s+task\b/i],
]

function excerptAround(text, matchIndex, len = 180) {
  const start = Math.max(0, matchIndex - 60)
  const end = Math.min(text.length, matchIndex + len)
  return (start > 0 ? '…' : '') + text.slice(start, end).replace(/\s+/g, ' ').trim() + (end < text.length ? '…' : '')
}

function equationMlScore(latex) {
  let s = 0
  if (/\\pi_/.test(latex)) s += 4
  if (/\\mathcal\{?[JL]\}?|\\nabla/.test(latex)) s += 3
  if (/\\mathrm\{clip\}|\\operatorname\{clip\}|\bclip\b/i.test(latex)) s += 4
  if (/D_\{\\?(?:mathrm|text)?\{?KL\}?\}|\\mathbb\{D\}_\{?KL\}?|KL/.test(latex)) s += 4
  if (/\\hat\{A\}|\\widehat\{A\}|A_\{?[it]/.test(latex)) s += 4
  if (/\\mathbb\{E\}|\\sum_/.test(latex)) s += 2
  if (/\\log\s*\\frac|\\sigma\s*\(|\\beta/.test(latex)) s += 3
  if (/\\theta|\\phi/.test(latex)) s += 2
  return s
}

export function extractMethodCard(paper, spans = [], extraCodeUrls = []) {
  // Prioritize method/preliminaries/equation/ablation/limitation/abstract spans for evidence grounding
  const roleOrder = { method: 0, preliminaries: 1, equation: 2, ablation: 3, limitation: 4, experiments: 5, abstract: 6, intro: 7, table: 8, algorithm: 9, other: 10, appendix: 11, related_work: 12 }
  const orderedSpans = [...spans].sort((a, b) => (roleOrder[a.kind === 'equation' ? 'equation' : a.sectionRole] ?? 10) - (roleOrder[b.kind === 'equation' ? 'equation' : b.sectionRole] ?? 10))

  // Fallback synthetic span from title + abstract if paper is metadata-only
  const searchSpans = orderedSpans.length ? orderedSpans : [{
    spanKey: 'meta:abstract',
    kind: 'section',
    sectionRole: 'abstract',
    sectionTitle: 'Title & Abstract',
    text: `${paper.title || ''}\n${paper.abstract || ''}`,
  }]

  const detectedComponents = []
  const seenComp = new Set()
  for (const rule of COMPONENT_RULES) {
    for (const sp of searchSpans) {
      // Avoid attributing a component purely from a Related Work mention when full text is parsed
      if (orderedSpans.length > 3 && sp.sectionRole === 'related_work') continue
      const m = sp.text.match(rule.re)
      if (m) {
        if (!seenComp.has(rule.component)) {
          seenComp.add(rule.component)
          detectedComponents.push({
            component: rule.component,
            category: rule.category,
            evidenceSpanKey: sp.spanKey,
            evidenceSection: sp.sectionTitle || sp.sectionRole,
            evidenceExcerpt: excerptAround(sp.text, m.index),
            confidence: sp.sectionRole === 'method' || sp.kind === 'equation' || sp.sectionRole === 'abstract' ? 1.0 : 0.75,
          })
        }
        break
      }
    }
  }

  // Extract base models & benchmarks
  const fullCorpus = searchSpans
    .filter(sp => sp.sectionRole !== 'related_work')
    .map(sp => sp.text)
    .join('\n')

  const baseModels = new Set()
  for (const pat of BASE_MODEL_PATTERNS) {
    let m
    while ((m = pat.exec(fullCorpus)) !== null) {
      const cleaned = m[0].replace(/[-.\s]+$/, '')
      if (cleaned.length >= 4 && cleaned.length <= 36) baseModels.add(cleaned)
    }
  }

  const benchmarks = []
  for (const [name, pat] of BENCHMARK_PATTERNS) {
    if (pat.test(fullCorpus)) benchmarks.push(name)
  }

  // Top ML/RL equations
  const keyEquations = spans
    .filter(s => s.kind === 'equation')
    .map(s => ({
      spanKey: s.spanKey,
      label: s.label || null,
      sectionTitle: s.sectionTitle,
      sectionRole: s.sectionRole,
      lineStart: s.lineStart,
      latex: s.text.slice(0, 500),
      context: s.meta?.context || '',
      score: equationMlScore(s.text) + (s.sectionRole === 'method' || s.sectionRole === 'preliminaries' ? 3 : 0),
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 6)
    .map(({ score, ...rest }) => rest)

  // Key tables (especially experiments/ablations)
  const keyTables = spans
    .filter(s => s.kind === 'table')
    .map(s => ({
      spanKey: s.spanKey,
      label: s.label || null,
      sectionTitle: s.sectionTitle,
      caption: s.meta?.caption || '',
      rowCount: s.meta?.rowCount || 0,
      lineStart: s.lineStart,
    }))
    .slice(0, 8)

  // Limitations & failure mode excerpts
  const limitations = spans
    .filter(s => s.kind === 'limitation' || s.sectionRole === 'limitation' || /\b(limitation|caveat|failure mode|fails when|collapse|does not generalize)\b/i.test(s.text))
    .filter(s => s.kind !== 'equation' && s.sectionRole !== 'related_work')
    .slice(0, 5)
    .map(s => ({
      spanKey: s.spanKey,
      sectionTitle: s.sectionTitle,
      lineStart: s.lineStart,
      excerpt: s.text.slice(0, 420),
    }))

  // Ablations
  const ablations = spans
    .filter(s => s.kind === 'ablation' || s.sectionRole === 'ablation' || /\bablation\b/i.test(s.sectionTitle || ''))
    .slice(0, 5)
    .map(s => ({
      spanKey: s.spanKey,
      sectionTitle: s.sectionTitle,
      lineStart: s.lineStart,
      excerpt: s.text.slice(0, 360),
    }))

  // Protocol hints (hyperparameters, decoding, rollout counts)
  const protocolHints = {}
  const decMatch = fullCorpus.match(/\b(pass@\d+|avg@\d+|maj@\d+|cons@\d+|temperature\s*[=:of\s]*0?\.\d+)\b/gi)
  if (decMatch) protocolHints.evalDecoding = [...new Set(decMatch.map(x => x.trim()))].slice(0, 8)
  const groupMatch = fullCorpus.match(/\b(?:group\s+size|G\s*=|rollouts?\s+per\s+prompt)\s*[=:of\s]*(\d{1,3})\b/i)
  if (groupMatch) protocolHints.groupSize = groupMatch[0].trim()
  const klMatch = fullCorpus.match(/\b(?:\\beta|KL\s+coefficient|KL\s+penalty)\s*[=:]\s*([0-9.eE-]+)\b/i)
  if (klMatch) protocolHints.klCoeff = klMatch[0].trim()
  const ctxMatch = fullCorpus.match(/\b(\d{1,3}[kK]\s*(?:tokens?|context)|(?:4096|8192|16384|32768|65536)\s*tokens?)\b/i)
  if (ctxMatch) protocolHints.contextLength = ctxMatch[0].trim()

  const codeUrls = [...new Set([...(paper.codeUrls || []), ...extraCodeUrls])]

  // Build component rows for DB indexing (including models & benchmarks for graph bridging!)
  const dbComponents = [
    ...detectedComponents,
    ...[...baseModels].slice(0, 12).map(m => ({ component: `model:${m.toLowerCase()}`, category: 'base_model', evidenceSpanKey: null, evidenceExcerpt: m, confidence: 0.9 })),
    ...benchmarks.map(b => ({ component: `bench:${b.toLowerCase()}`, category: 'benchmark', evidenceSpanKey: null, evidenceExcerpt: b, confidence: 0.9 })),
  ]

  return {
    methodCard: {
      pipelineStages: detectedComponents.filter(c => c.category === 'pipeline_stage').map(c => c.component),
      mechanisms: detectedComponents.filter(c => c.category !== 'pipeline_stage').map(c => ({
        component: c.component,
        category: c.category,
        evidenceSpanKey: c.evidenceSpanKey,
        evidenceSection: c.evidenceSection,
        evidenceExcerpt: c.evidenceExcerpt,
      })),
      baseModels: [...baseModels].slice(0, 15),
      benchmarks,
      protocolHints,
      keyEquations,
      keyTables,
      ablations,
      limitations,
      codeUrls,
    },
    dbComponents,
  }
}
