<p align="center"><img src="assets/banner.svg" alt="vectormind-mcp" width="100%"></p>

# vectormind-mcp

**Local semantic memory + vector search MCP server for AI agents** — zero-dependency, 100% local-first, built for AI agents (Claude, Cursor, Codex and any MCP client).

![CI](https://github.com/abusamet/vectormind-mcp/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-C9A227.svg)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-0B1F3A.svg)

## Why this exists
Agents forget everything between sessions, and cloud vector DBs need keys, money and your private data leaving the machine. VectorMind gives any agent persistent semantic memory in one SQLite file: hybrid vector+BM25 search, RAG context packs, TTL, dedupe and namespaces — no API key, no cloud, no dependencies.

## Install
```bash
pip install git+https://github.com/abusamet/vectormind-mcp.git
vectormind-mcp demo
```

## MCP client config
```json
{"mcpServers": {"vectormind-mcp": {"command": "vectormind-mcp", "args": ["serve"]}}}
```

## Tools
| Tool | What it does |
|---|---|
| `memory_store` | Store text (auto-chunked + embedded) with tags/namespace/TTL |
| `memory_search` | Hybrid vector + BM25 semantic search |
| `memory_context` | RAG context pack within a token budget |
| `memory_list` / `memory_get` / `memory_delete` / `memory_update` | CRUD |
| `memory_stats` | Counts, namespaces, cache hit rate |
| `memory_dedupe` | Find & optionally remove near-duplicates |
| `memory_expire` | Purge TTL-expired memories |
| `memory_export` / `memory_import` | Portable JSON backup/restore |
| `embed_text` | Local hashing embedding (256-dim, no API key) |
| `chunk_text` | Smart overlapping chunking |
| `similarity` | Cosine + lexical similarity of two texts |


## CLI
```bash
vectormind-mcp tools
vectormind-mcp demo
vectormind-mcp call <tool> --args '{}'
```

## Development
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

MIT © 2026 Abu Samet Ibna Haque
