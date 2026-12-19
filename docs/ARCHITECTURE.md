# Architecture

Hashing embeddings (unigram+bigram, signed feature hashing, 256-dim) + BM25 hybrid ranking (0.65/0.35), SQLite persistence, LRU embedding cache, TTL expiry, near-duplicate detection, token-budgeted RAG context packs. Zero dependencies; swap `embed()` for a hosted model if you need transformer semantics.
