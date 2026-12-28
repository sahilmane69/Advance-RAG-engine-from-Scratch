from rag.vector import VectorIndex
from rag.embeddings import Embedder
from rag.bm25 import BM25
from rag.hybrid import rrf


class RAGEngine:
    def __init__(self, index_path="index", device="cpu",
                 llm="Qwen/Qwen2.5-0.5B-Instruct"):
        self.index = VectorIndex.load(index_path)
        self.embedder = Embedder(self.index.model_name, device=device)
        self.bm25 = BM25([c.text for c in self.index.chunks])
        self.device, self.llm = device, llm
        self.reranker = None
        self.generator = None

    def retrieve(self, query, mode="rerank", k=4, candidates=20):
        if not query.strip():
            raise ValueError("Question cannot be empty")
        if mode not in {"dense", "bm25", "hybrid", "rerank"}:
            raise ValueError("Unknown retrieval mode")
        if k < 1 or candidates < k:
            raise ValueError("Require 1 <= k <= candidates")

        if mode == "bm25":
            return self.bm25.search(query, k=k)

        dense = self.index.search(self.embedder.encode([query])[0], k=candidates)
        if mode == "dense":
            return dense[:k]

        sparse = self.bm25.search(query, k=candidates)
        fused = rrf([dense, sparse], k=min(candidates, max(10, k)))
        if mode == "hybrid":
            return fused[:k]

        if self.reranker is None:
            from rag.rerank import Reranker
            self.reranker = Reranker(self.device)
        return self.reranker.search(query, fused, self.index.chunks, k=k)

    def ask(self, query, mode="rerank", k=4):
        hits = self.retrieve(query, mode, k=k)

        if self.generator is None:
            from rag.generate import LocalGenerator
            self.generator = LocalGenerator(self.llm, self.device)

        return self.generator.answer(query, hits, self.index.chunks)
