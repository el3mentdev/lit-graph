import fs from 'node:fs'
import path from 'node:path'
import zlib from 'node:zlib'
import { execFileSync } from 'node:child_process'
import { downloadArxivHtml, downloadArxivSource } from './connectors/arxiv.js'
import { classifyEpistemicIntent, classifySectionRole, computeLoadBearingScore } from './epistemic.js'
import { extractArxivId, extractDoi, normalizeTitle } from './ids.js'

// Source-first parser for arXiv LaTeX (/e-print/), arXiv HTML (/html/), and PDF fallback.
// Produces verbatim line-numbered spans (sections, equations, tables, algorithms, paragraphs),
// parsed bibliography entries, inline citation contexts, co-citation pairs, and code URLs.

function isGzip(buf) {
  return buf.length >= 2 && buf[0] === 0x1f && buf[1] === 0x8b
}

function isPdf(buf) {
  return buf.length >= 5 && buf.subarray(0, 5).toString('ascii') === '%PDF-'
}

function isTarBuffer(buf) {
  // ustar magic at offset 257
  return buf.length > 265 && buf.subarray(257, 262).toString('ascii') === 'ustar'
}

function walkFiles(dir, out = []) {
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, ent.name)
    if (ent.isDirectory()) walkFiles(full, out)
    else if (ent.isFile()) out.push(full)
  }
  return out
}

function safeExtractTar(tarPath, destDir) {
  fs.mkdirSync(destDir, { recursive: true })
  // List entries first and guard against path traversal or symlinks
  const listOut = execFileSync('tar', ['-tf', tarPath], { encoding: 'utf8', maxBuffer: 20 * 1024 * 1024 })
  for (const entry of listOut.split('\n').filter(Boolean)) {
    const norm = path.normalize(entry)
    if (norm.startsWith('..') || path.isAbsolute(norm)) {
      throw new Error(`Unsafe tar entry rejected: ${entry}`)
    }
  }
  execFileSync('tar', ['-xf', tarPath, '-C', destDir], { stdio: 'ignore' })
}

function stripLatexComments(tex) {
  return tex
    .split('\n')
    .map(line => {
      // Remove unescaped % comments
      let out = ''
      for (let i = 0; i < line.length; i++) {
        if (line[i] === '%' && (i === 0 || line[i - 1] !== '\\')) break
        out += line[i]
      }
      return out
    })
    .join('\n')
}

function resolveMainTex(texFiles) {
  if (!texFiles.length) return null
  if (texFiles.length === 1) return texFiles[0]
  let best = null
  let bestScore = -1
  for (const f of texFiles) {
    const content = fs.readFileSync(f, 'utf8')
    let score = 0
    if (/\\documentclass\b/.test(content)) score += 100
    if (/\\begin\{document\}/.test(content)) score += 100
    if (/\\title\b/.test(content)) score += 30
    if (/\\section\b/.test(content)) score += 20
    if (/\\input\b|\\include\b/.test(content)) score += 15
    const base = path.basename(f).toLowerCase()
    if (/^(main|paper|ms|article|manuscript)\.tex$/.test(base)) score += 25
    score += Math.min(20, content.length / 5000)
    if (score > bestScore) {
      bestScore = score
      best = f
    }
  }
  return best
}

function expandInputs(texContent, baseDir, rootDir, visited = new Set(), depth = 0) {
  if (depth > 8) return texContent
  const resolvedRoot = fs.realpathSync(rootDir)
  return texContent.replace(/\\(?:input|include|subfile)\{([^}]+)\}/g, (match, rawTarget) => {
    const target = rawTarget.trim().replace(/^["']|["']$/g, '')
    const candidates = [
      path.resolve(baseDir, target),
      path.resolve(baseDir, `${target}.tex`),
      path.resolve(rootDir, target),
      path.resolve(rootDir, `${target}.tex`),
    ]
    for (const cand of candidates) {
      if (!fs.existsSync(cand) || !fs.statSync(cand).isFile()) continue
      const real = fs.realpathSync(cand)
      if (!real.startsWith(resolvedRoot + path.sep) && real !== resolvedRoot) continue
      if (visited.has(real)) return ''
      visited.add(real)
      const child = stripLatexComments(fs.readFileSync(real, 'utf8'))
      return `\n% --- INPUT: ${path.relative(resolvedRoot, real)} ---\n` + expandInputs(child, path.dirname(real), rootDir, visited, depth + 1)
    }
    return match
  })
}

function extractBalancedBraces(str, startIdx) {
  if (str[startIdx] !== '{') return null
  let depth = 0
  for (let i = startIdx; i < str.length; i++) {
    if (str[i] === '\\') { i++; continue }
    if (str[i] === '{') depth++
    else if (str[i] === '}') {
      depth--
      if (depth === 0) return { content: str.slice(startIdx + 1, i), endIdx: i }
    }
  }
  return null
}

function cleanLatexText(s) {
  let t = String(s || '')
  // Replace common formatting macros with their inner text
  for (let pass = 0; pass < 3; pass++) {
    t = t.replace(/\\(?:textbf|textit|emph|texttt|text|mathrm|mathbf|mathcal|underline|textsc|textrm|textsf|mbox|hbox)\{([^{}]*)\}/g, '$1')
  }
  t = t
    .replace(/\\href\{([^}]*)\}\{([^}]*)\}/g, '$2 ($1)')
    .replace(/\\url\{([^}]*)\}/g, '$1')
    .replace(/\\footnote\{([^{}]*)\}/g, ' [$1]')
    .replace(/\\label\{[^}]*\}/g, '')
    .replace(/\\(?:ref|eqref|autoref|cref|Cref)\{([^}]*)\}/g, '[$1]')
    .replace(/~/g, ' ')
    .replace(/\\,|\\;|\\:|\\!/g, ' ')
    .replace(/``|''/g, '"')
    .replace(/\\&/g, '&')
    .replace(/\\%/g, '%')
    .replace(/\\_/g, '_')
    .replace(/\s+/g, ' ')
    .trim()
  return t
}

// Parse .bib files and .bbl / \begin{thebibliography} blocks into bibkey -> metadata map
export function parseBibliography(files, fullTex) {
  const bibMap = new Map()

  const parseBibField = (entryBody, field) => {
    const re = new RegExp(`(?:^|[,\\s])${field}\\s*=\\s*`, 'i')
    const m = re.exec(entryBody)
    if (!m) return null
    let i = m.index + m[0].length
    while (i < entryBody.length && /\s/.test(entryBody[i])) i++
    if (entryBody[i] === '{') {
      const b = extractBalancedBraces(entryBody, i)
      return b ? cleanLatexText(b.content) : null
    }
    if (entryBody[i] === '"') {
      const end = entryBody.indexOf('"', i + 1)
      return end > i ? cleanLatexText(entryBody.slice(i + 1, end)) : null
    }
    const end = entryBody.slice(i).search(/[,\n}]/)
    return cleanLatexText(end >= 0 ? entryBody.slice(i, i + end) : entryBody.slice(i))
  }

  // 1. Parse .bib files
  for (const f of files.filter(p => /\.bib$/i.test(p))) {
    const raw = fs.readFileSync(f, 'utf8')
    const re = /@\w+\s*\{\s*([^,\s]+)\s*,/g
    let m
    while ((m = re.exec(raw)) !== null) {
      const key = m[1].trim()
      const braceStart = raw.indexOf('{', m.index)
      const block = extractBalancedBraces(raw, braceStart)
      if (!block) continue
      const body = block.content
      const title = parseBibField(body, 'title')
      const author = parseBibField(body, 'author')
      const yearStr = parseBibField(body, 'year')
      const eprint = parseBibField(body, 'eprint')
      const doiRaw = parseBibField(body, 'doi')
      const url = parseBibField(body, 'url')
      const journal = parseBibField(body, 'journal') || parseBibField(body, 'booktitle')
      const arxiv = extractArxivId(eprint) || extractArxivId(journal) || extractArxivId(url) || extractArxivId(body)
      const doi = extractDoi(doiRaw || url)
      bibMap.set(key, {
        bibkey: key,
        title: title || null,
        authors: author ? author.split(/\s+and\s+/i).map(s => s.trim()).filter(Boolean).slice(0, 12) : [],
        year: yearStr && /\d{4}/.test(yearStr) ? Number(yearStr.match(/\d{4}/)[0]) : null,
        arxivId: arxiv?.base || null,
        doi: doi || null,
        url: url || (arxiv ? `https://arxiv.org/abs/${arxiv.base}` : null),
        venue: journal || null,
      })
    }
  }

  // 2. Parse .bbl files and inline \begin{thebibliography}
  const bblTexts = files.filter(p => /\.bbl$/i.test(p)).map(p => fs.readFileSync(p, 'utf8'))
  const inlineBib = fullTex.match(/\\begin\{thebibliography\}[\s\S]*?\\end\{thebibliography\}/)
  if (inlineBib) bblTexts.push(inlineBib[0])

  for (const bbl of bblTexts) {
    const parts = bbl.split(/\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}/)
    for (let i = 1; i + 1 < parts.length; i += 2) {
      const key = parts[i].trim()
      const rawEntry = parts[i + 1].split(/\\end\{thebibliography\}/)[0]
      if (bibMap.has(key) && bibMap.get(key).title) continue

      const clean = cleanLatexText(rawEntry.replace(/\\newblock\b/g, ' | '))
      const arxiv = extractArxivId(rawEntry)
      const doi = extractDoi(rawEntry)
      const yearMatch = clean.match(/\b(19\d{2}|20\d{2})\b/)
      // Heuristic title extraction from bbl: typically between first period/newblock and next period/newblock
      let title = null
      const segments = clean.split(/\s*\|\s*|\.\s+/).map(s => s.trim()).filter(s => s.length > 8)
      if (segments.length >= 2) {
        // Segment 0 is usually authors; segment 1 is title unless segment 1 is just a year
        title = /^\(?\d{4}[a-z]?\)?$/.test(segments[1]) ? (segments[2] || segments[1]) : segments[1]
      } else if (segments.length === 1) {
        title = segments[0]
      }
      if (title) title = title.replace(/^["']|["']$/g, '').slice(0, 260)

      bibMap.set(key, {
        bibkey: key,
        title: title || null,
        authors: segments[0] ? segments[0].split(/,| and /i).map(s => s.trim()).filter(Boolean).slice(0, 8) : [],
        year: yearMatch ? Number(yearMatch[1]) : null,
        arxivId: arxiv?.base || null,
        doi: doi || null,
        url: arxiv ? `https://arxiv.org/abs/${arxiv.base}` : null,
        venue: null,
      })
    }
  }

  return bibMap
}

function parseTabular(block) {
  const capMatch = block.match(/\\caption(?:\[[^\]]*\])?\{/)
  let caption = ''
  if (capMatch) {
    const b = extractBalancedBraces(block, capMatch.index + capMatch[0].length - 1)
    if (b) caption = cleanLatexText(b.content)
  }
  const labelMatch = block.match(/\\label\{([^}]+)\}/)
  const label = labelMatch ? labelMatch[1].trim() : null

  const tabMatch = block.match(/\\begin\{tabular\*?\}(?:\{[^}]*\})?\{[^}]*\}([\s\S]*?)\\end\{tabular\*?\}/)
  const rows = []
  if (tabMatch) {
    const body = tabMatch[1]
      .replace(/\\(?:toprule|midrule|bottomrule|hline|cline\{[^}]*\}|cmidrule(?:\([^)]*\))?\{[^}]*\}|rowcolor(?:\[[^\]]*\])?\{[^}]*\})/g, '')
    const rawRows = body.split(/\\\\(?:\[[^\]]*\])?/)
    for (const rr of rawRows) {
      const cells = rr.split('&').map(c => cleanLatexText(c.replace(/\\multicolumn\{\d+\}\{[^}]*\}\{([^}]*)\}/g, '$1').replace(/\\multirow\{\d+\}\{[^}]*\}\{([^}]*)\}/g, '$1')))
      if (cells.some(c => c.length > 0)) rows.push(cells)
    }
  }
  return { caption, label, rows: rows.slice(0, 40) }
}

function extractUrls(text) {
  const urls = new Set()
  const re = /https?:\/\/[^\s}\])"'<>\\]+/g
  let m
  while ((m = re.exec(text)) !== null) {
    const u = m[0].replace(/[.,;:]+$/, '')
    if (/github\.com|huggingface\.co|gitlab\.com|wandb\.ai|openreview\.net/i.test(u)) {
      urls.add(u)
    }
  }
  return [...urls]
}

function lineNumberAt(text, idx) {
  let line = 1
  for (let i = 0; i < idx && i < text.length; i++) {
    if (text[i] === '\n') line++
  }
  return line
}

function extractSurroundingSentence(text, matchIndex, matchLen) {
  const windowStart = Math.max(0, matchIndex - 260)
  const windowEnd = Math.min(text.length, matchIndex + matchLen + 260)
  const slice = text.slice(windowStart, windowEnd)
  const rel = matchIndex - windowStart
  // Find sentence boundaries
  let sStart = 0
  for (let i = rel - 1; i >= 0; i--) {
    if ((slice[i] === '.' || slice[i] === '!' || slice[i] === '?' || slice[i] === '\n') && (i + 1 >= slice.length || /\s/.test(slice[i + 1]))) {
      // Avoid breaking on e.g. "et al." or "Fig." or "Eq."
      const prev = slice.slice(Math.max(0, i - 6), i + 1)
      if (!/(?:et al\.|Fig\.|Eq\.|Tab\.|Sec\.|vs\.|e\.g\.|i\.e\.|Dr\.)$/i.test(prev)) {
        sStart = i + 1
        break
      }
    }
  }
  let sEnd = slice.length
  for (let i = rel + matchLen; i < slice.length; i++) {
    if ((slice[i] === '.' || slice[i] === '!' || slice[i] === '?') && (i + 1 >= slice.length || /\s/.test(slice[i + 1]))) {
      const prev = slice.slice(Math.max(0, i - 6), i + 1)
      if (!/(?:et al\.|Fig\.|Eq\.|Tab\.|Sec\.|vs\.|e\.g\.|i\.e\.|Dr\.)$/i.test(prev)) {
        sEnd = i + 1
        break
      }
    }
  }
  return cleanLatexText(slice.slice(sStart, sEnd)).slice(0, 520)
}

export function parseLatexString(rawTex, files = []) {
  const bibMap = parseBibliography(files, rawTex)
  const codeUrls = extractUrls(rawTex)

  // Isolate document body if present
  const docStart = rawTex.indexOf('\\begin{document}')
  const docEnd = rawTex.indexOf('\\end{document}')
  const body = docStart >= 0
    ? rawTex.slice(docStart + '\\begin{document}'.length, docEnd > docStart ? docEnd : rawTex.length)
    : rawTex

  // Remove bibliography block from body so we don't double-index bib items as body prose
  const bibStart = body.indexOf('\\begin{thebibliography}')
  const mainBody = bibStart >= 0 ? body.slice(0, bibStart) : body

  // 1. Identify section boundaries
  const secRe = /\\(section|subsection|subsubsection|appendix)\*?\{/g
  const sectionMarks = []
  let inAppendix = false
  let sm
  while ((sm = secRe.exec(mainBody)) !== null) {
    if (sm[1] === 'appendix') {
      inAppendix = true
      continue
    }
    const brace = extractBalancedBraces(mainBody, sm.index + sm[0].length - 1)
    if (!brace) continue
    const title = cleanLatexText(brace.content)
    const role = inAppendix ? 'appendix' : classifySectionRole(title)
    sectionMarks.push({
      level: sm[1],
      title,
      role,
      startIdx: sm.index,
      bodyStartIdx: brace.endIdx + 1,
      lineStart: lineNumberAt(mainBody, sm.index),
    })
  }

  // Extract abstract span if present
  const spans = []
  const absMatch = mainBody.match(/\\begin\{abstract\}([\s\S]*?)\\end\{abstract\}/)
  if (absMatch) {
    const ls = lineNumberAt(mainBody, absMatch.index)
    const le = lineNumberAt(mainBody, absMatch.index + absMatch[0].length)
    spans.push({
      spanKey: 'sec:abstract',
      kind: 'section',
      sectionTitle: 'Abstract',
      sectionRole: 'abstract',
      label: 'abstract',
      lineStart: ls,
      lineEnd: le,
      text: cleanLatexText(absMatch[1]),
      meta: {},
    })
  }

  const sectionAt = idx => {
    let cur = { title: 'Preamble / Abstract', role: 'abstract' }
    for (const s of sectionMarks) {
      if (s.startIdx <= idx) cur = s
      else break
    }
    return cur
  }

  // 2. Build section & paragraph spans
  let paraCounter = 0
  for (let i = 0; i < sectionMarks.length; i++) {
    const s = sectionMarks[i]
    const nextIdx = i + 1 < sectionMarks.length ? sectionMarks[i + 1].startIdx : mainBody.length
    const secRaw = mainBody.slice(s.bodyStartIdx, nextIdx)
    const lineEnd = lineNumberAt(mainBody, nextIdx)
    const cleanedSec = cleanLatexText(
      secRaw
        .replace(/\\begin\{table\*?\}[\s\S]*?\\end\{table\*?\}/g, ' [TABLE] ')
        .replace(/\\begin\{figure\*?\}[\s\S]*?\\end\{figure\*?\}/g, ' [FIGURE] ')
    )
    const spanKey = `sec:${i + 1}`
    spans.push({
      spanKey,
      kind: s.role === 'limitation' ? 'limitation' : s.role === 'ablation' ? 'ablation' : 'section',
      sectionTitle: s.title,
      sectionRole: s.role,
      label: null,
      lineStart: s.lineStart,
      lineEnd,
      text: cleanedSec.slice(0, 6000),
      meta: { level: s.level, fullLength: cleanedSec.length },
    })

    // Chunk long sections into addressable paragraphs for surgical FTS5 retrieval
    const rawParas = secRaw.split(/\n\s*\n+/)
    let offset = s.bodyStartIdx
    for (const rp of rawParas) {
      const pIdx = mainBody.indexOf(rp, offset)
      if (pIdx >= 0) offset = pIdx + rp.length
      if (/\\begin\{(?:table|figure)\*?\}[\s\S]*\\end\{(?:table|figure)\*?\}/.test(rp)) continue
      const text = cleanLatexText(rp)
      if (text.length < 90) continue
      paraCounter++
      spans.push({
        spanKey: `p:${paraCounter}`,
        kind: 'paragraph',
        sectionTitle: s.title,
        sectionRole: s.role,
        label: null,
        lineStart: lineNumberAt(mainBody, Math.max(0, pIdx)),
        lineEnd: lineNumberAt(mainBody, Math.max(0, pIdx) + rp.length),
        text: text.slice(0, 2200),
        meta: {},
      })
    }
  }

  // 3. Extract verbatim equations
  const eqRanges = []
  const eqRe = /\\begin\{(equation|align|gather|multline|eqnarray)\*?\}([\s\S]*?)\\end\{\1\*?\}|\\\[([\s\S]*?)\\\]/g
  let eqCount = 0
  let em
  while ((em = eqRe.exec(mainBody)) !== null) {
    const latex = (em[2] ?? em[3] ?? '').trim()
    if (latex.length < 10) continue
    eqCount++
    const sec = sectionAt(em.index)
    const labelMatch = latex.match(/\\label\{([^}]+)\}/)
    const label = labelMatch ? labelMatch[1].trim() : null
    const ls = lineNumberAt(mainBody, em.index)
    const le = lineNumberAt(mainBody, em.index + em[0].length)
    eqRanges.push([em.index - 220, em.index + em[0].length + 220])
    const context = cleanLatexText(mainBody.slice(Math.max(0, em.index - 220), em.index)).slice(-240)
    spans.push({
      spanKey: `eq:${eqCount}`,
      kind: 'equation',
      sectionTitle: sec.title,
      sectionRole: sec.role,
      label,
      lineStart: ls,
      lineEnd: le,
      text: latex.replace(/\\label\{[^}]*\}/g, '').trim(),
      meta: { env: em[1] || 'displaymath', context },
    })
  }

  // 4. Extract verbatim tables & record table character ranges
  const tableRanges = []
  const tabRe = /\\begin\{table\*?\}([\s\S]*?)\\end\{table\*?\}/g
  let tabCount = 0
  let tm
  while ((tm = tabRe.exec(mainBody)) !== null) {
    tabCount++
    const sec = sectionAt(tm.index)
    const parsed = parseTabular(tm[0])
    const ls = lineNumberAt(mainBody, tm.index)
    const le = lineNumberAt(mainBody, tm.index + tm[0].length)
    tableRanges.push([tm.index, tm.index + tm[0].length])
    const rowPreview = parsed.rows.map(r => r.join(' | ')).join('\n')
    spans.push({
      spanKey: `tab:${tabCount}`,
      kind: 'table',
      sectionTitle: sec.title,
      sectionRole: sec.role,
      label: parsed.label,
      lineStart: ls,
      lineEnd: le,
      text: `${parsed.caption ? `Caption: ${parsed.caption}\n` : ''}${rowPreview}`.slice(0, 6000),
      meta: { caption: parsed.caption, rowCount: parsed.rows.length, headers: parsed.rows[0] || [] },
    })
  }

  // 5. Extract algorithms
  const algRe = /\\begin\{algorithm\*?\}([\s\S]*?)\\end\{algorithm\*?\}/g
  let algCount = 0
  let am
  while ((am = algRe.exec(mainBody)) !== null) {
    algCount++
    const sec = sectionAt(am.index)
    const capMatch = am[0].match(/\\caption\{([^}]+)\}/)
    const labelMatch = am[0].match(/\\label\{([^}]+)\}/)
    spans.push({
      spanKey: `alg:${algCount}`,
      kind: 'algorithm',
      sectionTitle: sec.title,
      sectionRole: sec.role,
      label: labelMatch ? labelMatch[1].trim() : null,
      lineStart: lineNumberAt(mainBody, am.index),
      lineEnd: lineNumberAt(mainBody, am.index + am[0].length),
      text: cleanLatexText(am[1]).slice(0, 4000),
      meta: { caption: capMatch ? cleanLatexText(capMatch[1]) : '' },
    })
  }

  // 6. Extract inline \cite{...} occurrences + co-citations!
  const citeRe = /\\(?:cite|citep|citet|citealp|citealt|citeauthor|citeyear|citenum|autocite|textcite|parencite|Citep|Citet)\*?(?:\[[^\]]*\]){0,2}\{([^}]+)\}/g
  const citeAgg = new Map() // bibkey -> aggregated citation edge data
  const coCitationPairs = [] // { keyA, keyB, contextType, sentence }
  let cm
  while ((cm = citeRe.exec(mainBody)) !== null) {
    const keys = cm[1].split(',').map(k => k.trim()).filter(Boolean)
    if (!keys.length) continue
    const sec = sectionAt(cm.index)
    const lineStart = lineNumberAt(mainBody, cm.index)
    const inTable = tableRanges.some(([a, b]) => cm.index >= a && cm.index <= b)
    const nearEquation = eqRanges.some(([a, b]) => cm.index >= a && cm.index <= b)
    const sentence = extractSurroundingSentence(mainBody, cm.index, cm[0].length)

    // Record same-cite-group / same-table co-citations
    if (keys.length >= 2 && keys.length <= 12) {
      for (let i = 0; i < keys.length; i++) {
        for (let j = i + 1; j < keys.length; j++) {
          coCitationPairs.push({
            keyA: keys[i],
            keyB: keys[j],
            contextType: inTable ? 'same_table' : 'same_cite_group',
            sentence,
          })
        }
      }
    }

    for (const key of keys) {
      if (!citeAgg.has(key)) {
        const bib = bibMap.get(key) || { bibkey: key, title: null, authors: [], year: null, arxivId: null, doi: null }
        citeAgg.set(key, {
          bibkey: key,
          bib,
          contexts: [],
          sectionRoles: new Set(),
          sectionTitles: new Set(),
          inMethod: false,
          inTable: false,
          nearEquation: false,
          mentionCount: 0,
        })
      }
      const agg = citeAgg.get(key)
      agg.mentionCount++
      agg.sectionRoles.add(sec.role)
      agg.sectionTitles.add(sec.title)
      if (sec.role === 'method' || sec.role === 'preliminaries' || sec.role === 'ablation') agg.inMethod = true
      if (inTable) agg.inTable = true
      if (nearEquation) agg.nearEquation = true
      if (agg.contexts.length < 8) {
        agg.contexts.push({
          sentence,
          sectionRole: sec.role,
          sectionTitle: sec.title,
          lineStart,
          inTable,
          nearEquation,
          coCitedKeys: keys.filter(k => k !== key),
        })
      }
    }
  }

  // Prioritize strongest section role per cited key and classify epistemic intent
  const rolePriority = ['method', 'preliminaries', 'ablation', 'experiments', 'limitation', 'intro', 'appendix', 'conclusion', 'related_work', 'other']
  const inlineCitations = []
  for (const agg of citeAgg.values()) {
    const primaryRole = rolePriority.find(r => agg.sectionRoles.has(r)) || 'other'
    const primaryTitle = [...agg.sectionTitles][0] || ''
    const { intent, cues } = classifyEpistemicIntent({
      contexts: agg.contexts.map(c => c.sentence),
      sectionRole: primaryRole,
      inTable: agg.inTable,
      nearEquation: agg.nearEquation,
    })
    const loadBearingScore = computeLoadBearingScore({
      sectionRole: primaryRole,
      epistemicIntent: intent,
      mentionCount: agg.mentionCount,
      inMethod: agg.inMethod,
      inTable: agg.inTable,
      nearEquation: agg.nearEquation,
    })
    inlineCitations.push({
      bibkey: agg.bibkey,
      bib: agg.bib,
      sectionRole: primaryRole,
      sectionTitle: primaryTitle,
      epistemicIntent: intent,
      intentCues: cues,
      contexts: agg.contexts,
      mentionCount: agg.mentionCount,
      inMethod: agg.inMethod,
      inTable: agg.inTable,
      nearEquation: agg.nearEquation,
      loadBearingScore,
    })
  }
  inlineCitations.sort((a, b) => b.loadBearingScore - a.loadBearingScore)

  return {
    sourceFidelity: 'latex',
    spans,
    bibMap,
    inlineCitations,
    coCitationPairs,
    codeUrls,
    stats: {
      sections: sectionMarks.length,
      equations: eqCount,
      tables: tabCount,
      algorithms: algCount,
      bibEntries: bibMap.size,
      inlineCitedKeys: inlineCitations.length,
    },
  }
}

export function parseArxivHtmlString(html) {
  const spans = []
  const codeUrls = extractUrls(html)
  const stripTags = s => String(s || '')
    .replace(/<math[^>]*alttext="([^"]+)"[^>]*>[\s\S]*?<\/math>/gi, ' $1 ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&').replace(/&quot;/g, '"').replace(/&#39;/g, "'")
    .replace(/\s+/g, ' ').trim()

  const secRe = /<section[^>]*class="[^"]*ltx_section[^"]*"[^>]*>([\s\S]*?)<\/section>/gi
  let m, idx = 0
  while ((m = secRe.exec(html)) !== null) {
    idx++
    const titleMatch = m[1].match(/<h[2-4][^>]*>([\s\S]*?)<\/h[2-4]>/i)
    const title = titleMatch ? stripTags(titleMatch[1]) : `Section ${idx}`
    const role = classifySectionRole(title)
    const text = stripTags(m[1])
    spans.push({
      spanKey: `sec:${idx}`,
      kind: role === 'limitation' ? 'limitation' : role === 'ablation' ? 'ablation' : 'section',
      sectionTitle: title,
      sectionRole: role,
      label: null,
      lineStart: idx,
      lineEnd: idx,
      text: text.slice(0, 6000),
      meta: {},
    })
  }

  // Extract equations from MathML alttext inside equation blocks
  const eqRe = /<table[^>]*class="[^"]*ltx_equation[^"]*"[^>]*>([\s\S]*?)<\/table>/gi
  let eqIdx = 0
  while ((m = eqRe.exec(html)) !== null) {
    const alt = [...m[1].matchAll(/alttext="([^"]+)"/gi)].map(x => x[1]).join(' ')
    if (alt.length < 8) continue
    eqIdx++
    spans.push({
      spanKey: `eq:${eqIdx}`,
      kind: 'equation',
      sectionTitle: 'HTML Equation',
      sectionRole: 'method',
      label: null,
      lineStart: eqIdx,
      lineEnd: eqIdx,
      text: alt,
      meta: {},
    })
  }

  return {
    sourceFidelity: 'arxiv_html',
    spans,
    bibMap: new Map(),
    inlineCitations: [],
    coCitationPairs: [],
    codeUrls,
    stats: { sections: idx, equations: eqIdx, tables: 0, algorithms: 0, bibEntries: 0, inlineCitedKeys: 0 },
  }
}

export async function parseArxivPaper(arxivId, version = null) {
  const ax = extractArxivId(arxivId)
  if (!ax) throw new Error(`Invalid arXiv ID: ${arxivId}`)

  // Tier 1: arXiv /e-print/ LaTeX source tarball
  try {
    const dl = await downloadArxivSource(ax.base, version)
    const buf = fs.readFileSync(dl.bundlePath)
    const extractDir = path.join(dl.dir, 'extracted')

    if (!isPdf(buf)) {
      if (!fs.existsSync(extractDir) || !fs.readdirSync(extractDir).length) {
        fs.mkdirSync(extractDir, { recursive: true })
        if (isGzip(buf)) {
          const gunzipped = zlib.gunzipSync(buf)
          if (isTarBuffer(gunzipped)) {
            safeExtractTar(dl.bundlePath, extractDir)
          } else if (isPdf(gunzipped)) {
            fs.writeFileSync(path.join(extractDir, 'paper.pdf'), gunzipped)
          } else {
            // Single gzipped .tex file
            fs.writeFileSync(path.join(extractDir, 'main.tex'), gunzipped.toString('utf8'))
          }
        } else if (isTarBuffer(buf)) {
          safeExtractTar(dl.bundlePath, extractDir)
        } else {
          fs.writeFileSync(path.join(extractDir, 'main.tex'), buf.toString('utf8'))
        }
      }

      const files = walkFiles(extractDir)
      const texFiles = files.filter(f => /\.tex$/i.test(f))
      const mainTex = resolveMainTex(texFiles)
      if (mainTex) {
        const rawMain = stripLatexComments(fs.readFileSync(mainTex, 'utf8'))
        const expanded = expandInputs(rawMain, path.dirname(mainTex), extractDir, new Set([fs.realpathSync(mainTex)]))
        return parseLatexString(expanded, files)
      }
    }

    // Tier 2: arXiv HTML fallback
    const html = await downloadArxivHtml(ax.base, version)
    if (html) {
      const parsedHtml = parseArxivHtmlString(html)
      if (parsedHtml.spans.length > 0) return parsedHtml
    }

    // Tier 3: PDF text fallback via pdftotext
    if (isPdf(buf)) {
      const pdfPath = path.join(dl.dir, 'paper.pdf')
      if (!fs.existsSync(pdfPath)) fs.writeFileSync(pdfPath, buf)
      try {
        const text = execFileSync('pdftotext', [pdfPath, '-'], { encoding: 'utf8', maxBuffer: 25 * 1024 * 1024 })
        const chunks = text.split(/\f+/).map((page, i) => ({
          spanKey: `page:${i + 1}`,
          kind: 'section',
          sectionTitle: `Page ${i + 1}`,
          sectionRole: i === 0 ? 'abstract' : 'other',
          label: null,
          lineStart: i + 1,
          lineEnd: i + 1,
          text: page.replace(/\s+/g, ' ').trim().slice(0, 6000),
          meta: {},
        })).filter(s => s.text.length > 40)
        return {
          sourceFidelity: 'pdf_text',
          spans: chunks,
          bibMap: new Map(),
          inlineCitations: [],
          coCitationPairs: [],
          codeUrls: extractUrls(text),
          stats: { sections: chunks.length, equations: 0, tables: 0, algorithms: 0, bibEntries: 0, inlineCitedKeys: 0 },
        }
      } catch {
        // fall through
      }
    }
  } catch {
    // Try HTML directly if e-print failed
    const html = await downloadArxivHtml(ax.base, version)
    if (html) {
      const parsedHtml = parseArxivHtmlString(html)
      if (parsedHtml.spans.length > 0) return parsedHtml
    }
  }

  return null
}

function splitDiffSentences(text) {
  return String(text || '')
    .replace(/\s+/g, ' ')
    .split(/(?<=[.!?])\s+/)
    .map(s => s.trim())
    .filter(s => s.length >= 20)
}

function extractTextChangesSample(parsedA, parsedB, maxItems = 6) {
  const normSent = s => s.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim()
  const collect = parsed => {
    const out = []
    for (const sp of parsed.spans) {
      if (!['section', 'paragraph', 'limitation', 'ablation'].includes(sp.kind)) continue
      for (const sent of splitDiffSentences(sp.text)) {
        const key = normSent(sent)
        if (key.length >= 16) out.push({ key, text: sent.slice(0, 260), section: sp.sectionTitle || sp.spanKey })
      }
    }
    return out
  }

  const sentsA = collect(parsedA)
  const sentsB = collect(parsedB)
  const keysA = new Set(sentsA.map(x => x.key))
  const keysB = new Set(sentsB.map(x => x.key))

  const added = []
  const seenAdded = new Set()
  for (const s of sentsB) {
    if (!keysA.has(s.key) && !seenAdded.has(s.key)) {
      seenAdded.add(s.key)
      added.push({ section: s.section, text: s.text })
      if (added.length >= maxItems) break
    }
  }
  const removed = []
  const seenRemoved = new Set()
  for (const s of sentsA) {
    if (!keysB.has(s.key) && !seenRemoved.has(s.key)) {
      seenRemoved.add(s.key)
      removed.push({ section: s.section, text: s.text })
      if (removed.length >= maxItems) break
    }
  }
  return { addedCountApprox: sentsB.filter(s => !keysA.has(s.key)).length, removedCountApprox: sentsA.filter(s => !keysB.has(s.key)).length, added, removed }
}

// Diff two parsed arXiv versions (e.g. v1 vs v2/v3) on sections, equations, tables, limitations, references, and micro-edits!
export function diffParsedVersions(parsedA, parsedB, labelA = 'v1', labelB = 'latest') {
  const secA = new Set(parsedA.spans.filter(s => ['section', 'ablation', 'limitation'].includes(s.kind)).map(s => normalizeTitle(s.sectionTitle)))
  const secB = new Set(parsedB.spans.filter(s => ['section', 'ablation', 'limitation'].includes(s.kind)).map(s => normalizeTitle(s.sectionTitle)))

  const sectionsAdded = parsedB.spans
    .filter(s => ['section', 'ablation', 'limitation'].includes(s.kind) && !secA.has(normalizeTitle(s.sectionTitle)))
    .map(s => ({ spanKey: s.spanKey, title: s.sectionTitle, role: s.sectionRole }))
  const sectionsRemoved = parsedA.spans
    .filter(s => ['section', 'ablation', 'limitation'].includes(s.kind) && !secB.has(normalizeTitle(s.sectionTitle)))
    .map(s => ({ spanKey: s.spanKey, title: s.sectionTitle, role: s.sectionRole }))

  const normEq = s => s.replace(/\s+/g, '')
  const eqsA = new Set(parsedA.spans.filter(s => s.kind === 'equation').map(s => normEq(s.text)))
  const eqsB = new Set(parsedB.spans.filter(s => s.kind === 'equation').map(s => normEq(s.text)))
  const equationsAddedOrModified = parsedB.spans
    .filter(s => s.kind === 'equation' && !eqsA.has(normEq(s.text)))
    .map(s => ({ spanKey: s.spanKey, section: s.sectionTitle, label: s.label, latex: s.text.slice(0, 400) }))
  const equationsRemovedOrReplaced = parsedA.spans
    .filter(s => s.kind === 'equation' && !eqsB.has(normEq(s.text)))
    .map(s => ({ spanKey: s.spanKey, section: s.sectionTitle, label: s.label, latex: s.text.slice(0, 400) }))

  const tableKey = s => normalizeTitle(s.label || s.meta?.caption || s.text.slice(0, 80))
  const tabsA = new Set(parsedA.spans.filter(s => s.kind === 'table').map(tableKey).filter(Boolean))
  const tabsB = new Set(parsedB.spans.filter(s => s.kind === 'table').map(tableKey).filter(Boolean))
  const tablesAdded = parsedB.spans
    .filter(s => s.kind === 'table' && tableKey(s) && !tabsA.has(tableKey(s)))
    .map(s => ({ spanKey: s.spanKey, label: s.label, section: s.sectionTitle, caption: (s.meta?.caption || '').slice(0, 140) }))
  const tablesRemoved = parsedA.spans
    .filter(s => s.kind === 'table' && tableKey(s) && !tabsB.has(tableKey(s)))
    .map(s => ({ spanKey: s.spanKey, label: s.label, section: s.sectionTitle, caption: (s.meta?.caption || '').slice(0, 140) }))

  const keysA = new Set(parsedA.inlineCitations.map(c => c.bibkey))
  const keysB = new Set(parsedB.inlineCitations.map(c => c.bibkey))
  const refsAdded = parsedB.inlineCitations
    .filter(c => !keysA.has(c.bibkey))
    .map(c => ({ bibkey: c.bibkey, title: c.bib?.title, year: c.bib?.year, arxivId: c.bib?.arxivId, sectionRole: c.sectionRole }))
  const refsRemoved = parsedA.inlineCitations
    .filter(c => !keysB.has(c.bibkey))
    .map(c => ({ bibkey: c.bibkey, title: c.bib?.title, year: c.bib?.year }))

  const absA = parsedA.spans.find(s => s.spanKey === 'sec:abstract')?.text || ''
  const absB = parsedB.spans.find(s => s.spanKey === 'sec:abstract')?.text || ''
  const abstractChanged = normalizeTitle(absA) !== normalizeTitle(absB)
  let abstractDiff = null
  if (abstractChanged) {
    const aSents = splitDiffSentences(absA)
    const bSents = splitDiffSentences(absB)
    const aSet = new Set(aSents)
    const bSet = new Set(bSents)
    abstractDiff = {
      removed: aSents.filter(s => !bSet.has(s)).slice(0, 4),
      added: bSents.filter(s => !aSet.has(s)).slice(0, 4),
    }
  }

  const textChangesSample = extractTextChangesSample(parsedA, parsedB, 6)
  const parts = []
  if (sectionsAdded.length) parts.push(`+${sectionsAdded.length} sec`)
  if (sectionsRemoved.length) parts.push(`-${sectionsRemoved.length} sec`)
  if (equationsAddedOrModified.length) parts.push(`+${equationsAddedOrModified.length} eq`)
  if (tablesAdded.length) parts.push(`+${tablesAdded.length} tab`)
  if (refsAdded.length) parts.push(`+${refsAdded.length} refs`)
  if (refsRemoved.length) parts.push(`-${refsRemoved.length} refs`)
  if (abstractChanged) parts.push('abstract edited')
  if (!parts.length && (textChangesSample.addedCountApprox || textChangesSample.removedCountApprox)) {
    parts.push(`micro-edit (+${textChangesSample.addedCountApprox}/-${textChangesSample.removedCountApprox} sentences)`)
  }
  const summary = parts.length ? parts.join(', ') : 'no LaTeX text delta detected'

  return {
    versionA: labelA,
    versionB: labelB,
    summary,
    abstractChanged,
    ...(abstractDiff ? { abstractDiff } : {}),
    sectionsAdded,
    sectionsRemoved,
    equationsAddedOrModifiedCount: equationsAddedOrModified.length,
    equationsRemovedOrReplacedCount: equationsRemovedOrReplaced.length,
    equationsAddedOrModified: equationsAddedOrModified.slice(0, 12),
    equationsRemovedOrReplaced: equationsRemovedOrReplaced.slice(0, 12),
    tablesAddedCount: tablesAdded.length,
    tablesRemovedCount: tablesRemoved.length,
    tablesAdded: tablesAdded.slice(0, 10),
    tablesRemoved: tablesRemoved.slice(0, 10),
    refsAddedCount: refsAdded.length,
    refsRemovedCount: refsRemoved.length,
    refsAdded: refsAdded.slice(0, 20),
    refsRemoved: refsRemoved.slice(0, 10),
    textChangesSample,
    statsDelta: {
      [labelA]: parsedA.stats,
      [labelB]: parsedB.stats,
    },
  }
}

// Compute both the overall first->last diff and pairwise adjacent transitions (v1->v2->...->vN).
export function diffVersionSequence(versionEntries) {
  const valid = (versionEntries || []).filter(v => v && v.parsed)
  if (valid.length < 2) return null
  const first = valid[0]
  const last = valid[valid.length - 1]
  const overallDiff = diffParsedVersions(first.parsed, last.parsed, first.version, last.version)
  const pairwiseDiffs = []
  for (let i = 0; i < valid.length - 1; i++) {
    const a = valid[i]
    const b = valid[i + 1]
    const d = diffParsedVersions(a.parsed, b.parsed, a.version, b.version)
    pairwiseDiffs.push({
      from: a.version,
      to: b.version,
      dateFrom: a.date || null,
      dateTo: b.date || null,
      sizeFrom: a.size || null,
      sizeTo: b.size || null,
      ...d,
    })
  }
  return { overallDiff, pairwiseDiffs }
}
