"""RAG pipeline: ties retrieval and streaming generation together.

`stream()` returns the retrieved source chunks immediately (so the UI can show
them right away) plus a generator that streams the grounded answer.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from .config import GROQ_MODEL, TOP_K
from .generator import Generator
from .retriever import Retriever


class RAGPipeline:
    def __init__(self, retriever: Retriever | None = None,
                 generator: Generator | None = None):
        self.retriever = retriever or Retriever()
        self.generator = generator or Generator()

    @property
    def num_chunks(self) -> int:
        return self.retriever.store.size

    def retrieve(self, query: str, k: int = TOP_K) -> list[dict[str, Any]]:
        return self.retriever.retrieve(query, k=k)

    def stream(self, query: str, k: int = TOP_K, model: str = GROQ_MODEL
               ) -> tuple[list[dict[str, Any]], Iterator[str]]:
        """Return (source_chunks, answer_token_generator)."""
        sources = self.retrieve(query, k=k)
        token_gen = self.generator.stream(query, sources, model=model)
        return sources, token_gen
