"""Retriever: turn a natural-language query into the top-k relevant chunks.

Decoupled from generation so it can be tested on its own (see __main__ block).
"""
from __future__ import annotations

from typing import Any

from .config import TOP_K
from .embeddings import Embedder
from .vectorstore import VectorStore


class Retriever:
    def __init__(self, embedder: Embedder | None = None,
                 store: VectorStore | None = None):
        self.embedder = embedder or Embedder()
        self.store = store or VectorStore.load()

    def retrieve(self, query: str, k: int = TOP_K) -> list[dict[str, Any]]:
        """Return a list of chunk dicts augmented with a 'score' field."""
        q_vec = self.embedder.embed_one(query)
        hits = self.store.search(q_vec, k=k)
        results = []
        for chunk, score in hits:
            enriched = dict(chunk)
            enriched["score"] = score
            results.append(enriched)
        return results


if __name__ == "__main__":
    # Retrieval sanity check (no LLM required).
    r = Retriever()
    for q in [
        "How do I opt out of arbitration?",
        "What is eBay's liability limited to?",
        "Can I use bots or scrapers on eBay?",
    ]:
        print(f"\n=== Query: {q}")
        for c in r.retrieve(q, k=3):
            print(f"  [score={c['score']:.3f}] ({c['section']}) {c['text'][:120]}...")
