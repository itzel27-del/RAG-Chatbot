# RAG Chatbot — Technical Report

**Project:** Streaming RAG chatbot over the eBay User Agreement
**Stack:** PyMuPDF · sentence-transformers (all-MiniLM-L6-v2) · FAISS · Groq (Llama-3) · Streamlit

---

## 1. Document structure & chunking logic

The source document is the **eBay User Agreement** (~10.5k words), organised into 20 numbered
top-level sections (`1. Introduction` … `20. General`) with lettered/numbered sub-clauses and many
bulleted lists (e.g. the Section 3 prohibitions, Section 16 liability carve-outs).

**Pipeline (`src/preprocess.py`):**
1. **Extraction** — PyMuPDF (`fitz`) reads the PDF page-by-page as plain text.
2. **Cleaning** — standalone page-number lines are dropped, non-breaking / narrow-no-break spaces
   are normalised to regular spaces, hyphen-broken words across line breaks are rejoined, and
   excess blank lines collapsed.
3. **Section tagging** — a regex (`^\s*\d{1,2}\.\s+[A-Z]…`) detects top-level headings; every chunk
   carries the section it belongs to, which is later surfaced as a citation label.
4. **Sentence-aware chunking** — an abbreviation-aware splitter (handles `Inc.`, `U.S.`, `e.g.`,
   `§ 2-401`, etc.) yields sentences that are greedily packed to a **~220-word target**, never
   exceeding **300 words** and never below **100 words**, with a **1-sentence overlap** for context
   continuity. Sentences are never split mid-way.
5. **Fragment merging** — leftover sub-100-word "tails" at section boundaries are merged into an
   adjacent same-section chunk (soft cap 1.4× max).

**Result:** **50 chunks**, word counts **min 102 / max 318 / avg 226** — no tiny fragments, clauses
kept whole. Output: `chunks/chunks.jsonl` with `{id, text, word_count, section, source}`.

## 2. Embedding model & vector database

- **Embeddings:** `all-MiniLM-L6-v2` (384-dim), L2-normalised. Chosen for a strong
  speed/quality balance that runs comfortably on CPU — the spec's first suggestion.
- **Vector DB:** **FAISS `IndexFlatIP`**. With normalised vectors, inner product = cosine
  similarity. Exact (non-approximate) search is ideal at this corpus size (50 vectors) and needs no
  external server. Persisted as `vectordb/index.faiss` + `vectordb/metadata.pkl` (chunk metadata
  aligned by vector id).
- **Section-heading boost:** each chunk is embedded as *"Section &lt;heading&gt; + body"* (the
  `embed_text` field), while the clean body is what the UI and LLM see. This makes both
  section-*name* and section-*number* queries (e.g. "Section 16") retrievable — see Q6.

## 3. Prompt format & generation logic

Retrieval embeds the query and pulls the **top-k (default 5)** chunks. They are rendered into a
numbered, section-labelled context block:

```
[Passage 1 | 19. Legal Disputes]
<chunk text>

[Passage 2 | 16. Disclaimer of Warranties; Limitation of Liability]
<chunk text>
...
```

The **system prompt** enforces grounding: answer **only** from the passages; if the context is
insufficient, reply exactly *"I don't have enough information in the provided document to answer
that."*; be concise; cite the relevant section; never invent section numbers/figures/dates.

Generation uses the **Groq API** with `stream=True`; text deltas are yielded token-by-token
(`src/generator.py`) and rendered live via Streamlit's `st.write_stream`. Temperature is **0.1** to
favour faithful, low-variance answers. Default model `llama-3.1-8b-instant`; `llama-3.3-70b-versatile`
is selectable in the sidebar.

## 4. Example queries & responses

> _Responses below captured from the running pipeline (model: `llama-3.1-8b-instant`, top_k=5)._

**Q1 (success) — "How do I opt out of arbitration?"**
Retrieved: §9 Opt-Out Procedure, §7 Batch Arbitration, §4 Arbitration Procedures.
Response: *"To opt out of arbitration, you must mail a written Opt-Out Notice to eBay Inc., Attn:
Litigation Department, RE: Opt-Out Notice, 583 West eBay Way, Draper, UT 84020. The Opt-Out Notice
must be postmarked no later than the effective date of the amendment or 30 days from the date you
first accepted this User Agreement. You must sign the Opt-Out Notice for it to be effective. This
procedure is the only way you can opt out of this Agreement to Arbitrate (Section 9: Opt-Out
Procedure)."* ✅ Accurate, cited, grounded.

**Q2 (success) — "What is eBay's liability limited to?"**
Retrieved: §16 (×3), §3.
Response: *"…eBay's liability … is limited to the greatest of: (a) any amounts due under the eBay
Money Back Guarantee up to the price the item sold for plus its original shipping costs, (b) the
amount of fees in dispute, not to exceed the total fees you paid to us in the 12 months prior …, or
(c) $100."* ✅ Reproduces the §16 cap exactly.

**Q3 (success) — "Can I use bots or scrapers on eBay?"**
Retrieved: §3 Using eBay (×3), §2, §7.
Response: *"… you are not allowed to use any robot, spider, scraper, data mining tools, data
gathering and extraction tools, or other automated means to access our Services for any purpose,
except with the prior express permission of eBay."* ✅ Correct §3 prohibition.

**Q4 (success) — "Can a buyer cancel an order?"**
Retrieved: §14 Additional Terms (×2), §8, §15.
Response: *"Buyers generally do not have the right to cancel an order. However, buyers can request
to cancel … and the seller will have 3 days to accept or decline the request. (Section 14:
Additional Terms)."* ✅ Correct, including the 3-day window.

**Q5 (failure / out-of-scope) — "What is eBay's current stock price?"**
Retrieved: nearest-but-irrelevant passages (§2, §1, §10…).
Response: *"I don't have enough information in the provided document to answer that."* ✅ Correct
refusal — demonstrates the anti-hallucination guard working as designed.

**Q6 (section-comparison) — "What is the difference between Section 16 and Section 17?"**
Retrieved: §17 Release + §16 Limitation of Liability.
Response: correctly contrasts §16 (Disclaimer of Warranties; Limitation of Liability) with §17
(Release of claims arising from user disputes). ✅ Works because section headings are prepended to
the embedded text (the `embed_text` boost in §2). *Earlier, without that boost, a bare section-number
query retrieved §17 only and the model correctly refused rather than fabricating a comparison — a
good illustration of the grounding guard.*

## 5. Hallucinations, limitations & latency

- **Hallucination control:** strict grounding prompt + explicit refusal path + low temperature.
  Residual risk: if an irrelevant chunk is retrieved with high score, the model may still attempt an
  answer; the refusal instruction mitigates this.
- **Retrieval limits:** exact search over 50 chunks. Section-name/number queries are handled via
  the heading-boost above (Q6). The remaining weak spot is exact legal references buried mid-clause
  (e.g. "§ 70A-2-401"); a hybrid **BM25 + vector** retriever with a cross-encoder re-ranker would
  close that gap. Increasing `top_k` also helps recall at some cost to precision.
- **Hosted-LLM dependency:** generation needs internet + a Groq key; the retrieval layer is fully
  offline. No data leaves the machine except the query + retrieved passages sent to Groq.
- **Latency:** first run downloads MiniLM (~80 MB) and builds the index (~5–20 s, one-off).
  Query-time embedding is milliseconds on CPU. Groq streaming is often sub-second to first token
  (Q1 0.83 s, Q2 0.27 s in testing), but the **free tier rate-limits**, so some calls saw 7–25 s to
  first token. This is an external API characteristic, not a pipeline cost; a paid tier or the 70B
  model behaves more consistently. Once streaming starts, deltas arrive smoothly.
- **No real fine-tuning:** prompt tuning only (CPU-only environment); a LoRA fine-tune on a
  synthesised Q&A set would be the next step given a GPU.
