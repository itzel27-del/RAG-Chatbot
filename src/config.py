"""Central configuration: paths, model names, and retrieval/chunking parameters.

All other modules import their settings from here so that tuning the pipeline
(chunk size, top_k, model choice) happens in exactly one place.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load variables from a local .env file (if present) into the environment.
load_dotenv()

# --- Paths -----------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CHUNKS_DIR = ROOT_DIR / "chunks"
VECTORDB_DIR = ROOT_DIR / "vectordb"

PDF_PATH = DATA_DIR / "ebay_user_agreement.pdf"
CHUNKS_PATH = CHUNKS_DIR / "chunks.jsonl"
INDEX_PATH = VECTORDB_DIR / "index.faiss"
METADATA_PATH = VECTORDB_DIR / "metadata.pkl"

# --- Models ----------------------------------------------------------------
# Embedding model: small, fast, 384-dim. First choice suggested by the spec.
EMBED_MODEL = "all-MiniLM-L6-v2"

# Generation: open-source models served by Groq with native streaming.
GROQ_MODEL = "llama-3.1-8b-instant"
# A larger alternative the user can pick in the UI for higher-quality answers.
GROQ_MODEL_LARGE = "llama-3.3-70b-versatile"
AVAILABLE_MODELS = [GROQ_MODEL, GROQ_MODEL_LARGE]

# --- Chunking --------------------------------------------------------------
# Sentence-aware chunking targets, per the assignment (100-300 words).
CHUNK_MIN_WORDS = 100
CHUNK_MAX_WORDS = 300
CHUNK_TARGET_WORDS = 220   # greedy packing target before starting a new chunk
CHUNK_OVERLAP_SENTENCES = 1  # sentences of overlap between adjacent chunks

# --- Retrieval / generation ------------------------------------------------
TOP_K = 5
TEMPERATURE = 0.1   # low temperature -> more grounded, less creative
MAX_TOKENS = 1024


def get_groq_api_key() -> str:
    """Return the Groq API key from the environment, or raise a helpful error."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key == "your_groq_api_key_here":
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key "
            "(get one free at https://console.groq.com/keys)."
        )
    return key
