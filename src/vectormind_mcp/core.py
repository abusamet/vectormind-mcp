# SPDX-License-Identifier: MIT
"""VectorMind core: local embeddings, hybrid search, SQLite memory store."""
import hashlib, json, math, os, re, sqlite3, time, uuid
from collections import Counter, OrderedDict

DIM = 256
STOP = set("the a an and or of to in is are was were for on with as by at from this that it be".split())
_cache = OrderedDict(); _hits = 0; _misses = 0; CACHE_MAX = 512

def tokens(text):
    return [t for t in re.findall(r"[a-z0-9\u0980-\u09ff]+", (text or "").lower()) if t not in STOP and len(t) > 1]

def embed(text):
    """Deterministic feature-hashing embedding: unigrams + bigrams, sublinear TF."""
    global _hits, _misses
    key = hashlib.sha256((text or "").encode()).hexdigest()
    if key in _cache:
        _hits += 1; _cache.move_to_end(key); return list(_cache[key])
    _misses += 1
    toks = tokens(text); feats = toks + [a+"_"+b for a, b in zip(toks, toks[1:])]
    vec = [0.0]*DIM
    for f, c in Counter(feats).items():
        h = int(hashlib.md5(f.encode()).hexdigest(), 16)
        vec[h % DIM] += (1 if (h >> 8) % 2 else -1) * (1 + math.log(c))
    n = math.sqrt(sum(v*v for v in vec)) or 1.0
    vec = [round(v/n, 6) for v in vec]
    _cache[key] = vec
    if len(_cache) > CACHE_MAX: _cache.popitem(last=False)
    return list(vec)

def cache_stats():
    total = _hits + _misses
    return {"entries": len(_cache), "hits": _hits, "misses": _misses,
            "hit_rate": round(_hits/total, 4) if total else 0.0}

def cosine(a, b):
    return round(sum(x*y for x, y in zip(a, b)), 6)

def chunk_text(text, size=800, overlap=120):
    text = (text or "").strip()
    if not text: return []
    if len(text) <= size: return [text]
    chunks, i = [], 0
    while i < len(text):
        end = min(i+size, len(text))
        if end < len(text):
            cut = max(text.rfind(". ", i, end), text.rfind("\n", i, end), text.rfind(" ", i, end))
            if cut > i + size//2: end = cut + 1
        chunks.append(text[i:end].strip())
        if end >= len(text): break
        i = max(end - overlap, i + 1)
    return [c for c in chunks if c]

def db_path(arg=None):
    return arg or os.environ.get("VECTORMIND_DB") or os.path.expanduser("~/.vectormind.db")

def _db(path=None):
    con = sqlite3.connect(db_path(path)); con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS memories(
      id TEXT PRIMARY KEY, namespace TEXT, text TEXT, tags TEXT, meta TEXT,
      embedding TEXT, created REAL, expires REAL)""")
    con.execute("CREATE INDEX IF NOT EXISTS idx_ns ON memories(namespace)")
    return con

def store(text, namespace="default", tags=None, meta=None, ttl_days=None, db=None):
    if not (text or "").strip(): raise ValueError("text is required")
    con = _db(db); ids = []
    exp = time.time() + ttl_days*86400 if ttl_days else None
    for ch in chunk_text(text):
        mid = uuid.uuid4().hex[:16]
        con.execute("INSERT INTO memories VALUES (?,?,?,?,?,?,?,?)",
            (mid, namespace, ch, json.dumps(tags or []), json.dumps(meta or {}),
             json.dumps(embed(ch)), time.time(), exp))
        ids.append(mid)
    con.commit(); con.close()
    return {"stored": len(ids), "ids": ids, "namespace": namespace}

def _rows(namespace=None, db=None):
    con = _db(db)
    q = "SELECT * FROM memories WHERE (expires IS NULL OR expires > ?)"
    args = [time.time()]
    if namespace: q += " AND namespace=?"; args.append(namespace)
    rows = con.execute(q, args).fetchall(); con.close(); return rows

def search(query, namespace=None, top_k=5, min_score=0.0, db=None):
    rows = _rows(namespace, db)
    if not rows: return {"query": query, "results": []}
    qv = embed(query); qt = tokens(query)
    docs = [tokens(r["text"]) for r in rows]
    avg = sum(len(d) for d in docs)/len(docs) or 1
    df = Counter()
    for d in docs: df.update(set(d))
    out = []
    for r, d in zip(rows, docs):
        vec = cosine(qv, json.loads(r["embedding"]))
        tf = Counter(d); bm = 0.0
        for t in qt:
            if t not in tf: continue
            idf = math.log(1 + (len(rows)-df[t]+0.5)/(df[t]+0.5))
            bm += idf * tf[t]*2.2/(tf[t] + 1.2*(0.25 + 0.75*len(d)/avg))
        bm_norm = bm/(bm+1) if bm else 0.0
        score = round(0.65*max(vec, 0) + 0.35*bm_norm, 6)
        if score >= min_score:
            out.append({"id": r["id"], "namespace": r["namespace"], "text": r["text"],
                        "tags": json.loads(r["tags"]), "score": score,
                        "vector_score": vec, "bm25_score": round(bm_norm, 6)})
    out.sort(key=lambda x: -x["score"])
    return {"query": query, "results": out[:top_k]}

def context_pack(query, namespace=None, token_budget=1000, db=None):
    res = search(query, namespace, top_k=50, db=db)["results"]
    used, picked = 0, []
    for r in res:
        est = max(1, len(r["text"])//4)
        if used + est > token_budget and picked: continue
        picked.append(r); used += est
        if used >= token_budget: break
    return {"query": query, "token_budget": token_budget, "estimated_tokens": used,
            "context": "\n\n---\n\n".join(p["text"] for p in picked), "sources": [p["id"] for p in picked]}

def list_memories(namespace=None, limit=50, db=None):
    rows = _rows(namespace, db)[:limit]
    return {"count": len(rows), "memories": [
        {"id": r["id"], "namespace": r["namespace"], "text": r["text"][:200],
         "tags": json.loads(r["tags"]), "created": r["created"]} for r in rows]}

def get(mid, db=None):
    con = _db(db); r = con.execute("SELECT * FROM memories WHERE id=?", (mid,)).fetchone(); con.close()
    if not r: raise ValueError(f"memory not found: {mid}")
    return {"id": r["id"], "namespace": r["namespace"], "text": r["text"],
            "tags": json.loads(r["tags"]), "meta": json.loads(r["meta"]), "created": r["created"]}

def delete(mid, db=None):
    con = _db(db); cur = con.execute("DELETE FROM memories WHERE id=?", (mid,))
    con.commit(); con.close(); return {"deleted": cur.rowcount, "id": mid}

def update(mid, text, db=None):
    con = _db(db)
    cur = con.execute("UPDATE memories SET text=?, embedding=? WHERE id=?",
                      (text, json.dumps(embed(text)), mid))
    con.commit(); con.close()
    if not cur.rowcount: raise ValueError(f"memory not found: {mid}")
    return {"updated": mid}

def stats(db=None):
    rows = _rows(db=db)
    return {"total": len(rows), "namespaces": dict(Counter(r["namespace"] for r in rows)),
            "embedding_dim": DIM, "cache": cache_stats()}

def dedupe(threshold=0.92, remove=False, namespace=None, db=None):
    rows = _rows(namespace, db); pairs, drop = [], set()
    for i in range(len(rows)):
        if rows[i]["id"] in drop: continue
        for j in range(i+1, len(rows)):
            s = cosine(json.loads(rows[i]["embedding"]), json.loads(rows[j]["embedding"]))
            if s >= threshold:
                pairs.append({"a": rows[i]["id"], "b": rows[j]["id"], "similarity": s}); drop.add(rows[j]["id"])
    removed = 0
    if remove:
        for mid in drop: removed += delete(mid, db)["deleted"]
    return {"pairs": pairs, "duplicates": len(drop), "removed": removed}

def expire(db=None):
    con = _db(db)
    cur = con.execute("DELETE FROM memories WHERE expires IS NOT NULL AND expires <= ?", (time.time(),))
    con.commit(); con.close(); return {"purged": cur.rowcount}

def export_all(namespace=None, db=None):
    return {"memories": [{"namespace": r["namespace"], "text": r["text"],
            "tags": json.loads(r["tags"]), "meta": json.loads(r["meta"])}
            for r in _rows(namespace, db)]}

def import_all(memories, db=None):
    n = 0
    for m in memories or []:
        n += store(m["text"], m.get("namespace", "default"), m.get("tags"), m.get("meta"), db=db)["stored"]
    return {"imported": n}

def similarity(a, b):
    ta, tb = set(tokens(a)), set(tokens(b))
    jac = len(ta & tb)/len(ta | tb) if ta | tb else 0.0
    return {"cosine": cosine(embed(a), embed(b)), "jaccard": round(jac, 6)}
