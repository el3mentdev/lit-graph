import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
export const LIT_GRAPH_ROOT = path.resolve(__dirname, '..')
export const CACHE_DIR = process.env.LIT_GRAPH_CACHE_DIR || path.join(LIT_GRAPH_ROOT, '.cache')
export const DB_PATH = process.env.LIT_GRAPH_DB_PATH || path.join(CACHE_DIR, 'lit-graph.db')
export const SOURCE_CACHE_DIR = path.join(CACHE_DIR, 'sources')
export const PDF_CACHE_DIR = path.join(CACHE_DIR, 'pdfs')
export const ATLAS_DIR = process.env.LIT_GRAPH_ATLAS_DIR || path.join(CACHE_DIR, 'atlas')

export const CONFIG = {
  searxngUrl: (process.env.SEARXNG_URL || 'http://127.0.0.1:8888').replace(/\/+$/, ''),
  ollamaUrl: (process.env.OLLAMA_URL || 'http://127.0.0.1:11434').replace(/\/+$/, ''),
  embedModel: process.env.LIT_GRAPH_EMBED_MODEL || 'nomic-embed-text',
  s2ApiKey: process.env.SEMANTIC_SCHOLAR_API_KEY || process.env.S2_API_KEY || '',
  openAlexApiKey: process.env.OPENALEX_API_KEY || '',
  openAlexMailto: process.env.OPENALEX_MAILTO || '',
  userAgent: 'lit-graph/1.0 (local ML/RL scientific literature research engine)',
  requestTimeoutMs: Number(process.env.LIT_GRAPH_TIMEOUT_MS || 15000),
  // Cache TTLs in seconds
  ttl: {
    searxng: 6 * 3600,
    openalex: 7 * 24 * 3600,
    s2: 7 * 24 * 3600,
    arxivApi: 6 * 3600,
    openreview: 7 * 24 * 3600,
  },
}
