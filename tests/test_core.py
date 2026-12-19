import os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from vectormind_mcp import core
from vectormind_mcp.tools import TOOLS, call
from vectormind_mcp.server import handle

class T(unittest.TestCase):
    def setUp(self):
        self.db = os.path.join(tempfile.mkdtemp(), "t.db")
    def test_embed_deterministic_normalized(self):
        a, b = core.embed("hello world"), core.embed("hello world")
        self.assertEqual(a, b); self.assertEqual(len(a), 256)
        self.assertAlmostEqual(sum(v*v for v in a), 1.0, places=3)
    def test_store_search_ranks_relevant_first(self):
        core.store("Purbachal plot booking one lakh taka installments", db=self.db)
        core.store("Netflix shared screen streaming subscription", db=self.db)
        r = core.search("plot booking installments", db=self.db)["results"]
        self.assertIn("Purbachal", r[0]["text"]); self.assertGreater(r[0]["score"], r[1]["score"])
    def test_namespace_isolation(self):
        core.store("alpha secret", namespace="a", db=self.db)
        self.assertEqual(core.search("alpha", namespace="b", db=self.db)["results"], [])
    def test_chunk_overlap(self):
        chunks = core.chunk_text("word. " * 400, size=200, overlap=40)
        self.assertGreater(len(chunks), 3); self.assertTrue(all(len(c) <= 220 for c in chunks))
    def test_crud_and_ttl(self):
        mid = core.store("temporary note", ttl_days=-1, db=self.db)["ids"][0]
        self.assertEqual(core.expire(self.db)["purged"], 1)
        mid = core.store("keep me", db=self.db)["ids"][0]
        core.update(mid, "kept and updated", db=self.db)
        self.assertIn("updated", core.get(mid, self.db)["text"])
        self.assertEqual(core.delete(mid, self.db)["deleted"], 1)
    def test_dedupe_export_import(self):
        core.store("same exact memory text here", db=self.db)
        core.store("same exact memory text here", db=self.db)
        d = core.dedupe(remove=True, db=self.db)
        self.assertEqual(d["removed"], 1)
        exp = core.export_all(db=self.db)
        db2 = os.path.join(tempfile.mkdtemp(), "t2.db")
        self.assertEqual(core.import_all(exp["memories"], db=db2)["imported"], 1)
    def test_context_budget(self):
        for i in range(5): core.store(f"topic fact number {i} " + "detail "*30, db=self.db)
        pack = core.context_pack("topic fact", token_budget=60, db=self.db)
        self.assertLessEqual(pack["estimated_tokens"], 120); self.assertTrue(pack["sources"])
    def test_similarity_and_cache(self):
        self.assertGreater(core.similarity("cat dog", "cat dog")["cosine"], 0.99)
        core.embed("cache me please"); core.embed("cache me please")
        self.assertGreaterEqual(core.cache_stats()["hits"], 1)
    def test_mcp_protocol(self):
        self.assertEqual(handle({"method":"initialize","id":1})["result"]["serverInfo"]["name"], "vectormind-mcp")
        self.assertEqual(len(handle({"method":"tools/list","id":2})["result"]["tools"]), len(TOOLS))
        out = handle({"method":"tools/call","id":3,"params":{"name":"similarity","arguments":{"a":"x y","b":"x y"}}})
        self.assertIn("cosine", out["result"]["structuredContent"])
    def test_unknown_tool(self):
        with self.assertRaises(ValueError): call("nope")
if __name__ == "__main__": unittest.main()
