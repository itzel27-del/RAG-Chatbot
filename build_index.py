"""Offline build: preprocess the PDF, embed the chunks, and persist the FAISS index.

Usage:
    python build_index.py

Produces:
    chunks/chunks.jsonl
    vectordb/index.faiss
    vectordb/metadata.pkl
"""
from __future__ import annotations

import time

from src import preprocess
from src.config import CHUNKS_PATH, INDEX_PATH
from src.embeddings import Embedder
from src.vectorstore import VectorStore


def main() -> None:
    t0 = time.time()

    print("[1/3] Preprocessing & chunking the document...")
    chunks = preprocess.run()
    wc = [c["word_count"] for c in chunks]
    print(f"      -> {len(chunks)} chunks "
          f"(words: min={min(wc)} max={max(wc)} avg={sum(wc) / len(wc):.0f})")
    print(f"      -> saved {CHUNKS_PATH}")

    print("[2/3] Embedding chunks...")
    embedder = Embedder()
    # Embed section-heading-prefixed text so section-name/number queries match;
    # the clean 'text' is what gets shown to the user and the LLM.
    texts = [c.get("embed_text", c["text"]) for c in chunks]
    embeddings = embedder.embed(texts, show_progress=True)
    print(f"      -> embeddings shape {embeddings.shape} ({embedder.model_name})")

    print("[3/3] Building & saving FAISS index...")
    store = VectorStore.build(embeddings, chunks)
    store.save()
    print(f"      -> {store.size} vectors saved to {INDEX_PATH}")

    print(f"\nDone in {time.time() - t0:.1f}s. Run the app with: streamlit run app.py")


if __name__ == "__main__":
    main()
