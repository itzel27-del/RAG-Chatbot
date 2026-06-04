"""FAISS vector store: build, persist, load, and search.

Uses an inner-product index over L2-normalised vectors == cosine similarity.
Chunk metadata is stored alongside the index, aligned by vector id.
"""
from __future__ import annotations

import pickle
from typing import Any

import faiss
import numpy as np

from .config import INDEX_PATH, METADATA_PATH


class VectorStore:
    def __init__(self, index: faiss.Index | None = None,
                 metadata: list[dict[str, Any]] | None = None):
        self.index = index
        self.metadata = metadata or []

    # --- build / persist ---------------------------------------------------
    @classmethod
    def build(cls, embeddings: np.ndarray, metadata: list[dict[str, Any]]) -> "VectorStore":
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)  # cosine via normalised inner product
        index.add(embeddings)
        return cls(index=index, metadata=metadata)

    def save(self, index_path=INDEX_PATH, metadata_path=METADATA_PATH) -> None:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        with open(metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)

    @classmethod
    def load(cls, index_path=INDEX_PATH, metadata_path=METADATA_PATH) -> "VectorStore":
        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"Vector index not found at {index_path}. Run `python build_index.py` first."
            )
        index = faiss.read_index(str(index_path))
        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)
        return cls(index=index, metadata=metadata)

    # --- query -------------------------------------------------------------
    def search(self, query_vec: np.ndarray, k: int = 5) -> list[tuple[dict[str, Any], float]]:
        """Return up to k (chunk, score) pairs, most similar first."""
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)
        scores, indices = self.index.search(query_vec, k)
        results: list[tuple[dict[str, Any], float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if 0 <= idx < len(self.metadata):
                results.append((self.metadata[idx], float(score)))
        return results

    @property
    def size(self) -> int:
        return self.index.ntotal if self.index is not None else 0
