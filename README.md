# Lit Graph

Follow a claim from a paper back to the work it cites. Lit Graph extracts citation contexts, equations and tables from arXiv sources, then builds a searchable citation graph in SQLite. Use it from the terminal, a local browser tab or an MCP client.

## Try it

Use **Node.js 22.13+** with built-in SQLite and `tar` on your path. The test suite runs offline. Install Poppler for `pdfinfo` and `pdftotext` if you want PDF page lookup.

```sh
git clone https://github.com/el3mentdev/lit-graph.git
cd lit-graph
npm ci
npm test
npm run ui
```

Open `http://127.0.0.1:4319` and enter `2402.03300` to explore DeepSeekMath. Select a node to follow a citation. The first lookup downloads paper metadata and available source material. Later lookups can reuse the cache.

## Trace a claim from the terminal

For example, where does the discussion of response length in *Dr. GRPO* come from? Start with the citing paper, work backward to DeepSeekMath, then check the passages against the original equations.

```sh
node cli.js search "GRPO length bias"
node cli.js lineage 2503.20783 --depth 1
node cli.js verify 2503.20783 2402.03300 --claim "length bias"
node cli.js inspect 2402.03300 --view equations
node cli.js compare 2402.03300 2503.20783
```

Commands return JSON. Run `node cli.js` for the complete list.

| Question | Command |
| --- | --- |
| What changed between versions? | `node cli.js inspect 2402.03300 --view version_diff` |
| Which page has the table? | `node cli.js pdf 2402.03300 --query "Table 2"` |
| What followed this paper? | `node cli.js aftermath 2402.03300` |
| Which papers share references or methods? | `node cli.js neighbors 2503.20783` |
| How are two papers connected? | `node cli.js bridge 2503.20783 2402.03300` |

Citation rankings use signals such as the section where a paper is mentioned, frequency and surrounding language. Extraction can miss custom LaTeX macros, and graph coverage depends on the indexed papers and available APIs. Treat `verify` as a reading aid. Check the cited passage before relying on a claim.

## Connect an MCP client

Add this entry to a client that supports stdio servers. Replace the example path with the absolute path to your checkout. The server exposes [13 tools](server.js) including `lit_status`, `lit_read_span` and `lit_verify_citation`.

```json
{
  "mcpServers": {
    "lit-graph": {
      "command": "node",
      "args": ["/path/to/lit-graph/server.js"]
    }
  }
}
```

## Data and optional services

The UI listens on loopback. Search and paper lookups can send queries, paper IDs and titles to arXiv, OpenAlex, Semantic Scholar, OpenReview and configured search services. `node cli.js status` checks service availability and reports cache counts. Rate limits or missing services can reduce coverage.

| Environment variable | Purpose |
| --- | --- |
| `LIT_GRAPH_CACHE_DIR` | SQLite, downloaded papers and parsed sources. Defaults to `.cache/` in the checkout. |
| `LIT_GRAPH_DB_PATH` | Override the SQLite file location. |
| `LIT_GRAPH_PORT` | Change the UI port from `4319`. |
| `SEARXNG_URL` | Optional search instance with JSON output enabled. Defaults to `http://127.0.0.1:8888`. |
| `OLLAMA_URL`, `LIT_GRAPH_EMBED_MODEL` | Optional local embeddings. Defaults to `http://127.0.0.1:11434` and `nomic-embed-text`. |
| `OPENALEX_API_KEY`, `OPENALEX_MAILTO`, `SEMANTIC_SCHOLAR_API_KEY` | Optional provider credentials and contact address. Supply these through the process environment. |
| `LIT_GRAPH_ATLAS_DIR` | Optional local notes directory containing `corpus.json`. Defaults to `atlas/` inside the cache. |

To match a paper against your own notes, save a file like this as `.cache/atlas/corpus.json` and run `node cli.js bridge 2402.03300 atlas`.

```json
{"items":[{"id":"note-1","title":"Group relative rewards","tags":["GRPO"],"links":["https://arxiv.org/abs/2402.03300"]}]}
```

Keep the cache and notes private. Tool responses can include matching notes, source excerpts and local PDF paths. An MCP client may send those results to its model provider.

[MIT license](LICENSE)
