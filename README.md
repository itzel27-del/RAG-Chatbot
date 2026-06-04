# eBay User Agreement — RAG Chatbot with Streaming Responses

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about the **eBay User
Agreement** (~10.5k words). It retrieves the most relevant passages from a FAISS vector index and
streams a grounded, source-cited answer token-by-token in a Streamlit chat UI.

Built for the Amlgo Labs Junior AI Engineer assignment.

**Repository:** https://github.com/itzel27-del/RAG-Chatbot

---

## Architecture & flow

```
                          OFFLINE (build_index.py)
  data/ebay_user_agreement.pdf
        │  PyMuPDF extract → clean → sentence-aware 100–300w chunks
        ▼
  chunks/chunks.jsonl ──► all-MiniLM-L6-v2 embeddings ──► FAISS (cosine) ──► vectordb/
        
                          ONLINE (app.py)
  user query
        │  embed query
        ▼
  FAISS top-k search ──► retrieved passages ──► RAG prompt template
        │                                              │
        │ (shown in UI as sources)                     ▼
        └────────────────────────────────►  Groq LLM (Llama-3, stream=True)
                                                       │  token-by-token
                                                       ▼
                                            Streamlit st.write_stream
```

| Layer | Choice | Why |
|------|--------|-----|
| Extraction | **PyMuPDF (`fitz`)** | Fast, reliable plain-text extraction. |
| Chunking | **Sentence-aware, 100–300 words**, 1-sentence overlap, section-tagged | Keeps clauses intact and labels each chunk with its eBay section for citations. |
| Embeddings | **all-MiniLM-L6-v2** (384-dim, normalised) | Small, fast, strong retrieval; runs on CPU. |
| Vector DB | **FAISS `IndexFlatIP`** (cosine) | File-based, no server, exact search for this corpus size. |
| LLM | **Groq API** — `llama-3.1-8b-instant` (default) / `llama-3.3-70b-versatile` | Open-source models with very fast native token streaming; no GPU needed locally. |
| Tuning | **Prompt tuning** (instruction-tuned model + grounding prompt) | Real fine-tuning needs a GPU; the spec allows the "instruction-optimized" path. |

---

## Project structure

```
data/        provided source document (PDF)
chunks/      chunks.jsonl — processed text segments
vectordb/    index.faiss + metadata.pkl — persisted FAISS index
notebooks/   01_preprocess_and_index.ipynb — build & evaluation walkthrough
src/         config, preprocess, embeddings, vectorstore, retriever, generator, pipeline
build_index.py   one-command offline build (preprocess → embed → index)
app.py           Streamlit chat UI with streaming
```

---

## Setup & run

```bash
# 1. Install dependencies (CPU-only; pulls torch via sentence-transformers)
pip install -r requirements.txt

# 2. Configure the Groq API key (free at https://console.groq.com/keys)
cp .env.example .env        # Windows: copy .env.example .env
#   then edit .env and set GROQ_API_KEY=...

# 3. Build the vector index (extract → chunk → embed → FAISS)
python build_index.py

# 4. Launch the chatbot with streaming responses
streamlit run app.py
```

> The index (`vectordb/`) and `chunks/` are committed, so step 3 is optional unless you change
> the document or chunking parameters.

---

## Features (Streamlit app)

- Natural-language query input (chat box).
- **Real-time token-by-token streaming** of the answer (`st.write_stream`).
- **Source passages** used for the answer, shown in an expander (section + similarity score + text).
- Sidebar showing the **current LLM, embedding model, vector DB, and number of indexed chunks**,
  plus a model selector (8B / 70B) and a `top_k` slider.
- **Clear chat / reset** button.

---

## Sample queries

| Query | Expected behaviour |
|-------|--------------------|
| *How do I opt out of arbitration?* | Section 19.B.9 — mail a signed Opt-Out Notice to Draper, UT within 30 days. |
| *What is eBay's liability limited to?* | Section 16 — the greatest of Money Back Guarantee amount, fees in dispute (≤ 12 months of fees), or $100. |
| *Can I use bots or scrapers on eBay?* | Section 3 — prohibited without eBay's prior express permission. |
| *Can a buyer cancel an order?* | Section 14 — request within the policy window; seller has 3 days to accept/decline. |
| *What is eBay's current stock price?* | **Refusal** — "I don't have enough information in the provided document." (out of scope). |

*(Replace this block with your own screenshots / demo GIF.)*

## Demo

- **GitHub repository:** https://github.com/itzel27-del/RAG-Chatbot
- **Demo video:** https://drive.google.com/file/d/12A7L5DJyMyZapxQnHMIvvlk0Pxe4oapj/view?usp=sharing

---

## Notes, limitations & known behaviour

- **Grounding:** the system prompt forces answers from retrieved context only and instructs an
  explicit refusal when the context is insufficient — reducing hallucination.
- **Hosted LLM dependency:** generation requires internet + a Groq API key. The retrieval layer
  works fully offline.
- **CPU latency:** the first run downloads the MiniLM model (~80 MB) and builds the index (~5–20 s);
  query-time embedding is fast on CPU. Generation latency is dominated by Groq (typically sub-second
  to first token).
- **Retrieval scope:** exact FAISS search over 50 chunks; very broad/ambiguous questions may pull a
  less specific section. Raising `top_k` in the sidebar can help.
