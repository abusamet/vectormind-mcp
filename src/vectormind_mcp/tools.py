# SPDX-License-Identifier: MIT
from . import core
def _s(props, required=()):
    return {"type":"object","properties":props,"required":list(required)}
STR={"type":"string"}; NUM={"type":"number"}; INT={"type":"integer"}; BOOL={"type":"boolean"}
DB={"db_path":{"type":"string","description":"Optional SQLite path (default ~/.vectormind.db)"}}
TOOLS={
 "memory_store":("Store text as semantic memory (auto-chunk + embed)",_s({"text":STR,"namespace":STR,"tags":{"type":"array","items":STR},"meta":{"type":"object"},"ttl_days":NUM,**DB},["text"]),
   lambda a: core.store(a["text"],a.get("namespace","default"),a.get("tags"),a.get("meta"),a.get("ttl_days"),a.get("db_path"))),
 "memory_search":("Hybrid vector+BM25 semantic search",_s({"query":STR,"namespace":STR,"top_k":INT,"min_score":NUM,**DB},["query"]),
   lambda a: core.search(a["query"],a.get("namespace"),a.get("top_k",5),a.get("min_score",0.0),a.get("db_path"))),
 "memory_context":("Build a RAG context pack within a token budget",_s({"query":STR,"namespace":STR,"token_budget":INT,**DB},["query"]),
   lambda a: core.context_pack(a["query"],a.get("namespace"),a.get("token_budget",1000),a.get("db_path"))),
 "memory_list":("List memories",_s({"namespace":STR,"limit":INT,**DB}),
   lambda a: core.list_memories(a.get("namespace"),a.get("limit",50),a.get("db_path"))),
 "memory_get":("Get one memory by id",_s({"id":STR,**DB},["id"]),lambda a: core.get(a["id"],a.get("db_path"))),
 "memory_delete":("Delete a memory",_s({"id":STR,**DB},["id"]),lambda a: core.delete(a["id"],a.get("db_path"))),
 "memory_update":("Update memory text (re-embeds)",_s({"id":STR,"text":STR,**DB},["id","text"]),
   lambda a: core.update(a["id"],a["text"],a.get("db_path"))),
 "memory_stats":("Store + embedding cache statistics",_s({**DB}),lambda a: core.stats(a.get("db_path"))),
 "memory_dedupe":("Find/remove near-duplicate memories",_s({"threshold":NUM,"remove":BOOL,"namespace":STR,**DB}),
   lambda a: core.dedupe(a.get("threshold",0.92),a.get("remove",False),a.get("namespace"),a.get("db_path"))),
 "memory_expire":("Purge TTL-expired memories",_s({**DB}),lambda a: core.expire(a.get("db_path"))),
 "memory_export":("Export memories as portable JSON",_s({"namespace":STR,**DB}),
   lambda a: core.export_all(a.get("namespace"),a.get("db_path"))),
 "memory_import":("Import memories from JSON",_s({"memories":{"type":"array","items":{"type":"object"}},**DB},["memories"]),
   lambda a: core.import_all(a["memories"],a.get("db_path"))),
 "embed_text":("Local 256-dim hashing embedding, no API key",_s({"text":STR},["text"]),
   lambda a: {"dim":core.DIM,"embedding":core.embed(a["text"]),"cache":core.cache_stats()}),
 "chunk_text":("Smart overlapping text chunking",_s({"text":STR,"size":INT,"overlap":INT},["text"]),
   lambda a: {"chunks":core.chunk_text(a["text"],a.get("size",800),a.get("overlap",120))}),
 "similarity":("Cosine + Jaccard similarity of two texts",_s({"a":STR,"b":STR},["a","b"]),
   lambda a: core.similarity(a["a"],a["b"])),
}
def tool_schemas():
    return [{"name":n,"description":d,"inputSchema":s} for n,(d,s,_) in TOOLS.items()]
def call(name,args=None):
    if name not in TOOLS: raise ValueError(f"unknown tool: {name}")
    return TOOLS[name][2](args or {})
