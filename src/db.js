import fs from 'node:fs'
import path from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { CACHE_DIR, DB_PATH } from './config.js'

let _db = null

export function openDb(dbPath = DB_PATH) {
  if (_db && dbPath === DB_PATH) return _db
  fs.mkdirSync(path.dirname(dbPath), { recursive: true })
  const db = new DatabaseSync(dbPath)
  db.exec(`
    PRAGMA busy_timeout = 10000;
    PRAGMA journal_mode = WAL;
    PRAGMA synchronous = NORMAL;
    PRAGMA foreign_keys = ON;
    PRAGMA temp_store = MEMORY;

    CREATE TABLE IF NOT EXISTS papers (
      id TEXT PRIMARY KEY,
      arxiv_id TEXT,
      arxiv_version TEXT,
      doi TEXT,
      openalex_id TEXT,
      s2_id TEXT,
      openreview_id TEXT,
      title TEXT NOT NULL,
      authors_json TEXT DEFAULT '[]',
      year INTEGER,
      published_date TEXT,
      venue TEXT,
      abstract TEXT,
      url TEXT,
      pdf_url TEXT,
      code_urls_json TEXT DEFAULT '[]',
      citation_count INTEGER DEFAULT 0,
      reference_count INTEGER DEFAULT 0,
      influential_citation_count INTEGER DEFAULT 0,
      source_fidelity TEXT DEFAULT 'metadata_only',
      method_card_json TEXT,
      specter2_blob BLOB,
      parsed_at TEXT,
      updated_at TEXT NOT NULL,
      raw_meta_json TEXT DEFAULT '{}'
    );

    CREATE INDEX IF NOT EXISTS idx_papers_arxiv ON papers(arxiv_id);
    CREATE INDEX IF NOT EXISTS idx_papers_oa ON papers(openalex_id);
    CREATE INDEX IF NOT EXISTS idx_papers_s2 ON papers(s2_id);
    CREATE INDEX IF NOT EXISTS idx_papers_doi ON papers(doi);
    CREATE INDEX IF NOT EXISTS idx_papers_year ON papers(year);

    CREATE TABLE IF NOT EXISTS spans (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
      span_key TEXT NOT NULL,
      kind TEXT NOT NULL,
      section_title TEXT DEFAULT '',
      section_role TEXT DEFAULT 'other',
      label TEXT,
      line_start INTEGER,
      line_end INTEGER,
      text TEXT NOT NULL,
      meta_json TEXT DEFAULT '{}',
      UNIQUE(paper_id, span_key)
    );

    CREATE INDEX IF NOT EXISTS idx_spans_paper ON spans(paper_id);
    CREATE INDEX IF NOT EXISTS idx_spans_kind ON spans(paper_id, kind);
    CREATE INDEX IF NOT EXISTS idx_spans_role ON spans(paper_id, section_role);

    CREATE VIRTUAL TABLE IF NOT EXISTS papers_fts USING fts5(
      paper_id UNINDEXED,
      title,
      abstract,
      authors,
      venue,
      components,
      tokenize='porter unicode61'
    );

    CREATE VIRTUAL TABLE IF NOT EXISTS spans_fts USING fts5(
      paper_id UNINDEXED,
      span_key UNINDEXED,
      kind UNINDEXED,
      section_role UNINDEXED,
      section_title,
      text,
      tokenize='porter unicode61'
    );

    CREATE TABLE IF NOT EXISTS citations (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      citing_id TEXT NOT NULL,
      cited_id TEXT NOT NULL,
      bibkey TEXT,
      cited_title TEXT,
      cited_year INTEGER,
      section_role TEXT DEFAULT 'unknown',
      section_title TEXT,
      epistemic_intent TEXT DEFAULT 'background',
      intent_cues_json TEXT DEFAULT '[]',
      contexts_json TEXT DEFAULT '[]',
      mention_count INTEGER DEFAULT 1,
      in_method INTEGER DEFAULT 0,
      in_table INTEGER DEFAULT 0,
      near_equation INTEGER DEFAULT 0,
      is_influential INTEGER DEFAULT 0,
      source TEXT NOT NULL,
      load_bearing_score REAL DEFAULT 0,
      UNIQUE(citing_id, cited_id, source)
    );

    CREATE INDEX IF NOT EXISTS idx_cit_citing ON citations(citing_id);
    CREATE INDEX IF NOT EXISTS idx_cit_cited ON citations(cited_id);
    CREATE INDEX IF NOT EXISTS idx_cit_intent ON citations(epistemic_intent);

    CREATE TABLE IF NOT EXISTS paper_components (
      paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
      component TEXT NOT NULL,
      category TEXT NOT NULL,
      evidence_span_key TEXT,
      evidence_excerpt TEXT,
      confidence REAL DEFAULT 1.0,
      PRIMARY KEY(paper_id, component)
    );

    CREATE INDEX IF NOT EXISTS idx_comp_component ON paper_components(component);

    CREATE TABLE IF NOT EXISTS co_citations (
      paper_a TEXT NOT NULL,
      paper_b TEXT NOT NULL,
      citing_id TEXT NOT NULL,
      context_type TEXT NOT NULL,
      sentence TEXT,
      PRIMARY KEY(paper_a, paper_b, citing_id, context_type)
    );

    CREATE INDEX IF NOT EXISTS idx_cocit_a ON co_citations(paper_a);
    CREATE INDEX IF NOT EXISTS idx_cocit_b ON co_citations(paper_b);

    CREATE TABLE IF NOT EXISTS dense_embeddings (
      paper_id TEXT PRIMARY KEY,
      model TEXT NOT NULL,
      vec_blob BLOB NOT NULL,
      updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS http_cache (
      cache_key TEXT PRIMARY KEY,
      provider TEXT NOT NULL,
      payload_json TEXT NOT NULL,
      fetched_at INTEGER NOT NULL,
      ttl_seconds INTEGER NOT NULL
    );
  `)
  if (dbPath === DB_PATH) _db = db
  return db
}

export function closeDb() {
  if (_db) {
    _db.close()
    _db = null
  }
}

export function encodeVector(vec) {
  if (!Array.isArray(vec) || !vec.length) return null
  const f32 = Float32Array.from(vec)
  return Buffer.from(f32.buffer)
}

export function decodeVector(blob) {
  if (!blob) return null
  const buf = Buffer.isBuffer(blob) ? blob : Buffer.from(blob)
  return new Float32Array(buf.buffer, buf.byteOffset, Math.floor(buf.byteLength / 4))
}

export function cosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length || a.length === 0) return 0
  let dot = 0, na = 0, nb = 0
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i]
    na += a[i] * a[i]
    nb += b[i] * b[i]
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb)
  return denom > 0 ? dot / denom : 0
}

const FIDELITY_RANK = { metadata_only: 0, pdf_text: 1, arxiv_html: 2, latex: 3 }

function jsonParse(str, fallback) {
  if (!str) return fallback
  try { return JSON.parse(str) } catch { return fallback }
}

export function hydratePaperRow(row) {
  if (!row) return null
  return {
    id: row.id,
    arxivId: row.arxiv_id || null,
    arxivVersion: row.arxiv_version || null,
    doi: row.doi || null,
    openAlexId: row.openalex_id || null,
    s2Id: row.s2_id || null,
    openReviewId: row.openreview_id || null,
    title: row.title,
    authors: jsonParse(row.authors_json, []),
    year: row.year || null,
    publishedDate: row.published_date || null,
    venue: row.venue || null,
    abstract: row.abstract || null,
    url: row.url || null,
    pdfUrl: row.pdf_url || null,
    codeUrls: jsonParse(row.code_urls_json, []),
    citationCount: row.citation_count || 0,
    referenceCount: row.reference_count || 0,
    influentialCitationCount: row.influential_citation_count || 0,
    sourceFidelity: row.source_fidelity || 'metadata_only',
    methodCard: jsonParse(row.method_card_json, null),
    hasSpecter2: Boolean(row.specter2_blob),
    parsedAt: row.parsed_at || null,
    updatedAt: row.updated_at,
    rawMeta: jsonParse(row.raw_meta_json, {}),
  }
}

export function getPaper(db, id) {
  const row = db.prepare('SELECT * FROM papers WHERE id = ?').get(id)
  return hydratePaperRow(row)
}

export function findPaperByAnyId(db, { id, arxivId, doi, openAlexId, s2Id }) {
  if (id) {
    const r = getPaper(db, id)
    if (r) return r
  }
  if (arxivId) {
    const r = db.prepare('SELECT * FROM papers WHERE arxiv_id = ?').get(arxivId)
    if (r) return hydratePaperRow(r)
  }
  if (openAlexId) {
    const r = db.prepare('SELECT * FROM papers WHERE openalex_id = ?').get(openAlexId)
    if (r) return hydratePaperRow(r)
  }
  if (s2Id) {
    const r = db.prepare('SELECT * FROM papers WHERE s2_id = ?').get(s2Id)
    if (r) return hydratePaperRow(r)
  }
  if (doi) {
    const r = db.prepare('SELECT * FROM papers WHERE lower(doi) = lower(?)').get(doi)
    if (r) return hydratePaperRow(r)
  }
  return null
}

export function upsertPaper(db, p) {
  const existing = findPaperByAnyId(db, p)
  const id = existing ? existing.id : p.id
  const now = new Date().toISOString()

  const mergedAuthors = (p.authors && p.authors.length) ? p.authors : (existing?.authors || [])
  const mergedCodeUrls = [...new Set([...(existing?.codeUrls || []), ...(p.codeUrls || [])])]
  const mergedMeta = { ...(existing?.rawMeta || {}), ...(p.rawMeta || {}) }

  const existingRank = FIDELITY_RANK[existing?.sourceFidelity || 'metadata_only'] ?? 0
  const incomingRank = FIDELITY_RANK[p.sourceFidelity || 'metadata_only'] ?? 0
  const fidelity = incomingRank >= existingRank ? (p.sourceFidelity || existing?.sourceFidelity || 'metadata_only') : existing.sourceFidelity

  const existingRow = existing ? db.prepare('SELECT specter2_blob FROM papers WHERE id = ?').get(id) : null
  const specter2Blob = p.specter2 ? encodeVector(p.specter2) : (existingRow?.specter2_blob || null)

  const record = {
    id,
    arxiv_id: p.arxivId || existing?.arxivId || null,
    arxiv_version: p.arxivVersion || existing?.arxivVersion || null,
    doi: p.doi || existing?.doi || null,
    openalex_id: p.openAlexId || existing?.openAlexId || null,
    s2_id: p.s2Id || existing?.s2Id || null,
    openreview_id: p.openReviewId || existing?.openReviewId || null,
    title: p.title || existing?.title || id,
    authors_json: JSON.stringify(mergedAuthors),
    year: p.year || existing?.year || null,
    published_date: p.publishedDate || existing?.publishedDate || null,
    venue: p.venue || existing?.venue || null,
    abstract: (p.abstract && p.abstract.length > (existing?.abstract?.length || 0)) ? p.abstract : (existing?.abstract || p.abstract || null),
    url: p.url || existing?.url || null,
    pdf_url: p.pdfUrl || existing?.pdfUrl || null,
    code_urls_json: JSON.stringify(mergedCodeUrls),
    citation_count: Math.max(p.citationCount || 0, existing?.citationCount || 0),
    reference_count: Math.max(p.referenceCount || 0, existing?.referenceCount || 0),
    influential_citation_count: Math.max(p.influentialCitationCount || 0, existing?.influentialCitationCount || 0),
    source_fidelity: fidelity,
    method_card_json: p.methodCard ? JSON.stringify(p.methodCard) : (existing?.methodCard ? JSON.stringify(existing.methodCard) : null),
    specter2_blob: specter2Blob,
    parsed_at: p.parsedAt || existing?.parsedAt || null,
    updated_at: now,
    raw_meta_json: JSON.stringify(mergedMeta),
  }

  db.prepare(`
    INSERT INTO papers (
      id, arxiv_id, arxiv_version, doi, openalex_id, s2_id, openreview_id,
      title, authors_json, year, published_date, venue, abstract, url, pdf_url,
      code_urls_json, citation_count, reference_count, influential_citation_count,
      source_fidelity, method_card_json, specter2_blob, parsed_at, updated_at, raw_meta_json
    ) VALUES (
      @id, @arxiv_id, @arxiv_version, @doi, @openalex_id, @s2_id, @openreview_id,
      @title, @authors_json, @year, @published_date, @venue, @abstract, @url, @pdf_url,
      @code_urls_json, @citation_count, @reference_count, @influential_citation_count,
      @source_fidelity, @method_card_json, @specter2_blob, @parsed_at, @updated_at, @raw_meta_json
    )
    ON CONFLICT(id) DO UPDATE SET
      arxiv_id=excluded.arxiv_id,
      arxiv_version=excluded.arxiv_version,
      doi=excluded.doi,
      openalex_id=excluded.openalex_id,
      s2_id=excluded.s2_id,
      openreview_id=excluded.openreview_id,
      title=excluded.title,
      authors_json=excluded.authors_json,
      year=excluded.year,
      published_date=excluded.published_date,
      venue=excluded.venue,
      abstract=excluded.abstract,
      url=excluded.url,
      pdf_url=excluded.pdf_url,
      code_urls_json=excluded.code_urls_json,
      citation_count=excluded.citation_count,
      reference_count=excluded.reference_count,
      influential_citation_count=excluded.influential_citation_count,
      source_fidelity=excluded.source_fidelity,
      method_card_json=excluded.method_card_json,
      specter2_blob=excluded.specter2_blob,
      parsed_at=excluded.parsed_at,
      updated_at=excluded.updated_at,
      raw_meta_json=excluded.raw_meta_json
  `).run(record)

  // Refresh FTS index row for paper
  const comps = db.prepare('SELECT component FROM paper_components WHERE paper_id = ?').all(id).map(r => r.component).join(' ')
  db.prepare('DELETE FROM papers_fts WHERE paper_id = ?').run(id)
  db.prepare('INSERT INTO papers_fts (paper_id, title, abstract, authors, venue, components) VALUES (?, ?, ?, ?, ?, ?)')
    .run(id, record.title || '', record.abstract || '', mergedAuthors.join(' '), record.venue || '', comps)

  return getPaper(db, id)
}

export function replaceSpans(db, paperId, spans) {
  db.exec('BEGIN')
  try {
    db.prepare('DELETE FROM spans WHERE paper_id = ?').run(paperId)
    db.prepare('DELETE FROM spans_fts WHERE paper_id = ?').run(paperId)
    const insSpan = db.prepare(`
      INSERT INTO spans (paper_id, span_key, kind, section_title, section_role, label, line_start, line_end, text, meta_json)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `)
    const insFts = db.prepare(`
      INSERT INTO spans_fts (paper_id, span_key, kind, section_role, section_title, text)
      VALUES (?, ?, ?, ?, ?, ?)
    `)
    for (const s of spans) {
      insSpan.run(
        paperId,
        s.spanKey,
        s.kind,
        s.sectionTitle || '',
        s.sectionRole || 'other',
        s.label || null,
        s.lineStart ?? null,
        s.lineEnd ?? null,
        s.text || '',
        JSON.stringify(s.meta || {})
      )
      insFts.run(paperId, s.spanKey, s.kind, s.sectionRole || 'other', s.sectionTitle || '', s.text || '')
    }
    db.exec('COMMIT')
  } catch (err) {
    db.exec('ROLLBACK')
    throw err
  }
}

export function replaceComponents(db, paperId, components) {
  db.exec('BEGIN')
  try {
    db.prepare('DELETE FROM paper_components WHERE paper_id = ?').run(paperId)
    const ins = db.prepare(`
      INSERT OR REPLACE INTO paper_components (paper_id, component, category, evidence_span_key, evidence_excerpt, confidence)
      VALUES (?, ?, ?, ?, ?, ?)
    `)
    for (const c of components) {
      ins.run(paperId, c.component, c.category, c.evidenceSpanKey || null, c.evidenceExcerpt || null, c.confidence ?? 1.0)
    }
    // Refresh papers_fts components column
    const p = getPaper(db, paperId)
    if (p) {
      const compText = components.map(c => c.component).join(' ')
      db.prepare('DELETE FROM papers_fts WHERE paper_id = ?').run(paperId)
      db.prepare('INSERT INTO papers_fts (paper_id, title, abstract, authors, venue, components) VALUES (?, ?, ?, ?, ?, ?)')
        .run(paperId, p.title || '', p.abstract || '', (p.authors || []).join(' '), p.venue || '', compText)
    }
    db.exec('COMMIT')
  } catch (err) {
    db.exec('ROLLBACK')
    throw err
  }
}

export function upsertCitation(db, c) {
  db.prepare(`
    INSERT INTO citations (
      citing_id, cited_id, bibkey, cited_title, cited_year,
      section_role, section_title, epistemic_intent, intent_cues_json,
      contexts_json, mention_count, in_method, in_table, near_equation,
      is_influential, source, load_bearing_score
    ) VALUES (
      @citing_id, @cited_id, @bibkey, @cited_title, @cited_year,
      @section_role, @section_title, @epistemic_intent, @intent_cues_json,
      @contexts_json, @mention_count, @in_method, @in_table, @near_equation,
      @is_influential, @source, @load_bearing_score
    )
    ON CONFLICT(citing_id, cited_id, source) DO UPDATE SET
      bibkey=COALESCE(excluded.bibkey, citations.bibkey),
      cited_title=COALESCE(excluded.cited_title, citations.cited_title),
      cited_year=COALESCE(excluded.cited_year, citations.cited_year),
      section_role=CASE WHEN excluded.section_role != 'unknown' THEN excluded.section_role ELSE citations.section_role END,
      section_title=COALESCE(excluded.section_title, citations.section_title),
      epistemic_intent=CASE WHEN excluded.epistemic_intent != 'background' THEN excluded.epistemic_intent ELSE citations.epistemic_intent END,
      intent_cues_json=excluded.intent_cues_json,
      contexts_json=CASE WHEN length(excluded.contexts_json) > length(citations.contexts_json) THEN excluded.contexts_json ELSE citations.contexts_json END,
      mention_count=MAX(excluded.mention_count, citations.mention_count),
      in_method=MAX(excluded.in_method, citations.in_method),
      in_table=MAX(excluded.in_table, citations.in_table),
      near_equation=MAX(excluded.near_equation, citations.near_equation),
      is_influential=MAX(excluded.is_influential, citations.is_influential),
      load_bearing_score=MAX(excluded.load_bearing_score, citations.load_bearing_score)
  `).run({
    citing_id: c.citingId,
    cited_id: c.citedId,
    bibkey: c.bibkey || null,
    cited_title: c.citedTitle || null,
    cited_year: c.citedYear || null,
    section_role: c.sectionRole || 'unknown',
    section_title: c.sectionTitle || null,
    epistemic_intent: c.epistemicIntent || 'background',
    intent_cues_json: JSON.stringify(c.intentCues || []),
    contexts_json: JSON.stringify(c.contexts || []),
    mention_count: c.mentionCount || 1,
    in_method: c.inMethod ? 1 : 0,
    in_table: c.inTable ? 1 : 0,
    near_equation: c.nearEquation ? 1 : 0,
    is_influential: c.isInfluential ? 1 : 0,
    source: c.source,
    load_bearing_score: c.loadBearingScore || 0,
  })
}

export function upsertCoCitation(db, { paperA, paperB, citingId, contextType, sentence }) {
  if (!paperA || !paperB || paperA === paperB) return
  const [a, b] = paperA < paperB ? [paperA, paperB] : [paperB, paperA]
  db.prepare(`
    INSERT OR IGNORE INTO co_citations (paper_a, paper_b, citing_id, context_type, sentence)
    VALUES (?, ?, ?, ?, ?)
  `).run(a, b, citingId, contextType, sentence || null)
}

export function cacheGet(db, key) {
  const row = db.prepare('SELECT payload_json, fetched_at, ttl_seconds FROM http_cache WHERE cache_key = ?').get(key)
  if (!row) return null
  const age = Math.floor(Date.now() / 1000) - row.fetched_at
  if (age > row.ttl_seconds) return null
  return jsonParse(row.payload_json, null)
}

export function cacheSet(db, key, provider, payload, ttlSeconds) {
  db.prepare(`
    INSERT OR REPLACE INTO http_cache (cache_key, provider, payload_json, fetched_at, ttl_seconds)
    VALUES (?, ?, ?, ?, ?)
  `).run(key, provider, JSON.stringify(payload), Math.floor(Date.now() / 1000), ttlSeconds)
}

export function getDbStats(db) {
  return {
    papers: db.prepare('SELECT COUNT(*) AS n FROM papers').get().n,
    parsedPapers: db.prepare("SELECT COUNT(*) AS n FROM papers WHERE source_fidelity != 'metadata_only'").get().n,
    spans: db.prepare('SELECT COUNT(*) AS n FROM spans').get().n,
    citations: db.prepare('SELECT COUNT(*) AS n FROM citations').get().n,
    components: db.prepare('SELECT COUNT(*) AS n FROM paper_components').get().n,
    coCitations: db.prepare('SELECT COUNT(*) AS n FROM co_citations').get().n,
    denseEmbeddings: db.prepare('SELECT COUNT(*) AS n FROM dense_embeddings').get().n,
    cacheEntries: db.prepare('SELECT COUNT(*) AS n FROM http_cache').get().n,
  }
}
