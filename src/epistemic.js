// Deterministic section-role classifier, epistemic citation intent classifier,
// and IDF-dampened load-bearing score calculator.

export function classifySectionRole(title) {
  const t = String(title || '').toLowerCase().trim()
  if (!t) return 'other'
  if (/^abstract\b/.test(t)) return 'abstract'
  if (/\b(introduction|overview|motivation)\b/.test(t)) return 'intro'
  if (/\b(related work|literature review|prior work|previous work|background and related)\b/.test(t)) return 'related_work'
  if (/\b(preliminar|background|notation|problem setup|problem formulation|setup)\b/.test(t)) return 'preliminaries'
  if (/\b(ablation|sensitivity|analysis|diagnostic|failure|error analysis|why does|understanding)\b/.test(t)) return 'ablation'
  if (/\b(limitation|broader impact|ethic|caveat|discussion and limitation|threat|shortcoming)\b/.test(t)) return 'limitation'
  if (/\b(method|approach|algorithm|framework|formulation|methodology|architecture|training|objective|design|proposed|our )\b/.test(t)) return 'method'
  if (/\b(experiment|evaluation|result|benchmark|empirical|main result|comparison|setup and result)\b/.test(t)) return 'experiments'
  if (/\b(conclusion|future work|summary|discussion)\b/.test(t)) return 'conclusion'
  if (/\b(appendix|supplement|proof|additional|hyperparameter|implementation detail)\b/.test(t)) return 'appendix'
  return 'other'
}

const INTENT_RULES = [
  {
    intent: 'contradicts',
    patterns: [
      /\b(contradict|refute|disprove|falsif|rebut|debunk)\w*/i,
      /\b(fail(?:s|ed|ing)?\s+to\s+(?:replicate|reproduce|generalize|converge|hold|improve))\b/i,
      /\b(impossib(?:le|ility)|flaw(?:ed)?|broken|bug\s+in|erroneous|invalidat\w*|misleading)\b/i,
      /\b(suffer(?:s|ing)?\s+from\s+(?:a\s+)?(?:bias|length\s+bias|difficulty\s+bias|collapse|instability|drift|forgetting|overfitting|variance|reward\s+hacking))\b/i,
      /\b(introduces?\s+(?:a\s+)?(?:bias|length\s+bias|variance|instability|artifact))\b/i,
      /\b(collaps(?:es|ed|ing)|diverg(?:es|ed|ing)|degrad(?:es|ed|ing)\s+(?:significantly|sharply|under|when))\b/i,
      /\b(does\s+not\s+hold|counterexample|pitfall|overestimate|biased\s+estimator)\b/i,
    ],
  },
  {
    intent: 'qualifies',
    patterns: [
      /\b(however|although|caveat|nonetheless|nevertheless|whereas|in\s+contrast)\b/i,
      /\b(only\s+(?:holds|works|applies|succeeds)|sensitive\s+to|limited\s+to|restricted\s+to|relies\s+heavily\s+on)\b/i,
      /\b(underperform|trade-?off|bottleneck|shortcoming|drawback|limitation|constraint|narrow)\b/i,
      /\b(requires?\s+(?:expensive|large|verified|exact|online|sft))\b/i,
    ],
  },
  {
    intent: 'modifies_or_fixes',
    patterns: [
      /\b(mitigat\w*|eliminat\w*|remov\w*|fix(?:es|ed|ing)?|remed\w*|alleviat\w*|rectif\w*|correct\w*|stabiliz\w*)\b/i,
      /\b(improv\w*\s+(?:upon|over)|modif\w*|replac\w*|reformulat\w*|generaliz\w*|unif(?:y|ies|ying))\b/i,
      /\b(variant\s+of|extension\s+of|inspired\s+by|instead\s+of|unlike|departing\s+from|differ(?:s|ing)?\s+from)\b/i,
      /\b(clip-?higher|token-?level|sequence-?level|without\s+(?:std|standard\s+deviation|kl|critic|value\s+model))\b/i,
    ],
  },
  {
    intent: 'depends_on',
    patterns: [
      /\b(adopt\w*|follow(?:s|ed|ing)?|build(?:s|ing)?\s+(?:on|upon)|based\s+on|built\s+on)\b/i,
      /\b(use(?:s|d)?\s+the|employ(?:s|ed|ing)?|leverag\w*|utiliz\w*|incorporat\w*)\b/i,
      /\b(defined\s+in|proposed\s+(?:in|by)|introduced\s+(?:in|by)|formulated\s+(?:in|by)|estimator\s+(?:from|of|in))\b/i,
      /\b(as\s+in|following\s+the\s+(?:setup|protocol|formulation|objective|loss))\b/i,
    ],
  },
  {
    intent: 'baseline_comparison',
    patterns: [
      /\b(baseline|compar(?:e|ed|es|ing|ison)|outperform\w*|surpass\w*|beat(?:s|ing)?|benchmark(?:ed|ing)?)\b/i,
      /\b(competitive\s+with|on\s+par\s+with|stronger\s+than|versus|vs\.?)\b/i,
    ],
  },
  {
    intent: 'supports',
    patterns: [
      /\b(confirm\w*|consistent\s+with|corroborat\w*|align(?:s|ed)?\s+with|replicat\w*|reproduc\w*|validat\w*|echo(?:es|ing)?|in\s+line\s+with)\b/i,
    ],
  },
  {
    intent: 'extends_or_scales',
    patterns: [
      /\b(extend(?:s|ed|ing)?|scal(?:e|es|ed|ing)\s+(?:up|to)|adapt(?:s|ed|ing)?\s+to|appl(?:y|ies|ied)\s+to|transfer(?:s|red)?\s+to)\b/i,
    ],
  },
]

export function classifyEpistemicIntent({
  contexts = [],
  s2Intents = [],
  title = '',
  sectionRole = 'unknown',
  inTable = false,
  nearEquation = false,
  isAbstractFallback = false,
} = {}) {
  // When contexts are full paper abstracts (not targeted citation sentences), only inspect
  // the paper title + sentences explicitly naming the target so generic "However" doesn't misfire.
  const joined = isAbstractFallback
    ? [title, ...contexts].filter(Boolean).join(' \n ')
    : [title, ...contexts].filter(Boolean).join(' \n ')
  const cues = []
  const hits = new Map()

  for (const rule of INTENT_RULES) {
    if (isAbstractFallback && (rule.intent === 'qualifies' || rule.intent === 'depends_on')) continue
    for (const pat of rule.patterns) {
      if (isAbstractFallback && rule.intent === 'modifies_or_fixes' && /\bfix(?:es|ed|ing)?\b/i.test(pat.source)) {
        // Require explicit methodological modification/fix terms rather than "fixed hidden layers"
        if (!/\b(mitigat|eliminat|remov\w*\s+(?:the\s+)?(?:length|std|bias|kl)|improv\w*\s+(?:upon|over)|unif(?:y|ies|ying)|generaliz|unbiased|length-?invariant|clip-?higher)\b/i.test(joined)) {
          continue
        }
      }
      const m = joined.match(pat)
      if (m) {
        hits.set(rule.intent, (hits.get(rule.intent) || 0) + 1)
        cues.push(`${rule.intent}:${m[0].trim()}`)
      }
    }
  }

  // Incorporate Semantic Scholar intents when lexical evidence is light
  const s2Lower = s2Intents.map(x => String(x).toLowerCase())
  if (s2Lower.includes('methodology') && !hits.has('depends_on') && !hits.has('modifies_or_fixes')) {
    hits.set('depends_on', 1)
    cues.push('s2:methodology')
  }
  if (s2Lower.includes('result') && !hits.has('baseline_comparison') && !hits.has('contradicts')) {
    hits.set('baseline_comparison', 1)
    cues.push('s2:result')
  }
  if (inTable) {
    hits.set('baseline_comparison', (hits.get('baseline_comparison') || 0) + 2)
    cues.push('structural:in_table')
  }
  if (nearEquation && (sectionRole === 'method' || sectionRole === 'preliminaries')) {
    hits.set('depends_on', (hits.get('depends_on') || 0) + 1.5)
    cues.push('structural:near_equation')
  }

  // Priority order when multiple signals fire (epistemic tension / modification > baseline > depends > background)
  const priority = [
    'contradicts',
    'modifies_or_fixes',
    'qualifies',
    'depends_on',
    'baseline_comparison',
    'supports',
    'extends_or_scales',
  ]
  let best = 'background'
  let bestScore = 0
  for (const intent of priority) {
    const sc = hits.get(intent) || 0
    if (sc > bestScore || (sc > 0 && best === 'background')) {
      // Give strong preference to contradicts/modifies_or_fixes even on a tie
      if (sc >= bestScore || (intent === 'contradicts' && sc >= 1)) {
        best = intent
        bestScore = sc
      }
    }
  }

  // Title-level override for clear critique/fix papers in forward aftermath
  if (title) {
    if (/\b(impossibility|revisiting|bias|pitfall|myth|illusion|collapse|forgetting|does\s+not|why\s+.*\s+fail|against|critique|limits?\s+of|beyond\s+the\s+hype|re-?examining|demystifying)\b/i.test(title)) {
      if (best === 'background' || best === 'baseline_comparison' || best === 'depends_on') {
        best = /\b(impossibility|myth|illusion|does\s+not|fail|against|bias)\b/i.test(title) ? 'contradicts' : 'qualifies'
        cues.push('title_signal')
      }
    } else if (/\b(understanding|unifying|fixing|dr\.?\s*grpo|dapo|gspo|cispo|simpo|orpo|ipo|kto|stabiliz|mitigat|unbiased|length-?invariant)\b/i.test(title)) {
      if (best === 'background' || best === 'depends_on') {
        best = 'modifies_or_fixes'
        cues.push('title_fix_signal')
      }
    }
  }

  return { intent: best, cues: [...new Set(cues)].slice(0, 8) }
}

const SECTION_WEIGHTS = {
  method: 5.5,
  preliminaries: 4.8,
  ablation: 4.5,
  experiments: 3.6,
  limitation: 3.4,
  intro: 2.0,
  appendix: 1.8,
  conclusion: 1.5,
  related_work: 1.0,
  other: 1.2,
  unknown: 1.2,
}

const INTENT_WEIGHTS = {
  contradicts: 4.5,
  modifies_or_fixes: 4.2,
  depends_on: 3.8,
  qualifies: 3.2,
  baseline_comparison: 3.0,
  extends_or_scales: 2.5,
  supports: 2.2,
  background: 1.0,
}

export function computeLoadBearingScore({
  sectionRole = 'unknown',
  epistemicIntent = 'background',
  mentionCount = 1,
  inMethod = false,
  inTable = false,
  nearEquation = false,
  isInfluential = false,
  citedCitationCount = 0,
} = {}) {
  const secW = SECTION_WEIGHTS[sectionRole] ?? 1.2
  const intW = INTENT_WEIGHTS[epistemicIntent] ?? 1.0
  const freqW = 1 + Math.log(Math.max(1, mentionCount))
  const structBonus = (inMethod ? 1.5 : 1.0) * (inTable ? 1.45 : 1.0) * (nearEquation ? 1.55 : 1.0) * (isInfluential ? 1.5 : 1.0)
  // Gentle IDF dampening for mega-hubs (e.g. Transformer / AdamW / PyTorch with 50k+ citations)
  const idf = citedCitationCount > 0 ? 1 / Math.log(Math.E + citedCitationCount / 400) : 1.0
  return Number((secW * intW * freqW * structBonus * Math.max(0.18, idf)).toFixed(3))
}

export function classifyAftermathBucket({ intent, title = '', contexts = [] }) {
  const text = `${title} ${contexts.join(' ')}`.toLowerCase()
  if (
    intent === 'contradicts' ||
    intent === 'qualifies' ||
    /\b(impossibility|length\s+bias|difficulty\s+bias|fails?\s+to|collapse|forgetting|pitfall|myth|revisiting|critique|limitation|unbiased|flaw)\b/.test(text)
  ) {
    return 'refutations_and_caveats'
  }
  if (
    intent === 'modifies_or_fixes' ||
    /\b(fix|mitigat|stabiliz|unify|generaliz|improved|variant|replaces?|extension\s+of|dapo|dr\.?\s*grpo|gspo|cispo|simpo|orpo|kto|ipo)\b/.test(text)
  ) {
    return 'fixes_and_successors'
  }
  if (
    intent === 'baseline_comparison' ||
    intent === 'supports' ||
    intent === 'extends_or_scales'
  ) {
    return 'replications_and_comparisons'
  }
  return 'derivative_applications'
}
