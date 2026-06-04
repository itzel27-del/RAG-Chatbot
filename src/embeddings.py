"""Embedding model wrapper around sentence-transformers.

Produces L2-normalised float32 vectors so that a FAISS inner-product index
behaves as cosine similarity.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import EMBED_MODEL


class Embedder:
    """Thin wrapper exposing a stable embed() API used across the pipeline."""

    def __init__(self, model_name: str = EMBED_MODEL):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Embed a list of strings -> (n, dim) float32 array, L2-normalised."""
        if isinstance(texts, str):
            texts = [texts]
        vecs = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )
        return vecs.astype(np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        """Embed a single string -> (1, dim) float32 array."""
        return self.embed([text])
