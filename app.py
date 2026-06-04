"""Streamlit chatbot UI with real-time streaming responses.

Features (per assignment 2.4):
  - Natural-language query input
  - Real-time, token-by-token streaming of the model's answer
  - Display of the source passages used to generate the answer
  - Sidebar showing the current model, embedding model, and #indexed chunks
  - Clear chat / reset button

Run:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from src.config import AVAILABLE_MODELS, EMBED_MODEL, GROQ_MODEL, TOP_K
from src.pipeline import RAGPipeline

st.set_page_config(page_title="eBay Agreement RAG Chatbot", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading retriever, embeddings, and index...")
def get_pipeline() -> RAGPipeline:
    """Load the pipeline once and reuse it across reruns."""
    return RAGPipeline()


def render_sources(sources: list[dict]) -> None:
    """Render retrieved chunks inside an expander."""
    with st.expander(f"📚 Source passages ({len(sources)})", expanded=False):
        for i, c in enumerate(sources, start=1):
            st.markdown(
                f"**Passage {i}** · _{c.get('section', '?')}_ · "
                f"similarity `{c.get('score', 0):.3f}`"
            )
            st.write(c["text"])
            if i < len(sources):
                st.divider()


# --- Session state ---------------------------------------------------------
if "messages" not in st.session_state:
    # Each message: {"role", "content", "sources"(optional)}
    st.session_state.messages = []

# --- Pipeline (cached) -----------------------------------------------------
try:
    pipeline = get_pipeline()
    pipeline_ready = True
    load_error = ""
except Exception as exc:  # index missing, etc.
    pipeline_ready = False
    load_error = str(exc)

# --- Sidebar ---------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")
    model = st.selectbox("Generation model (Groq)", AVAILABLE_MODELS,
                         index=AVAILABLE_MODELS.index(GROQ_MODEL))
    top_k = st.slider("Retrieved passages (top_k)", 1, 10, TOP_K)

    st.divider()
    st.subheader("Status")
    st.markdown(f"**LLM:** `{model}`")
    st.markdown(f"**Embeddings:** `{EMBED_MODEL}`")
    st.markdown(f"**Vector DB:** `FAISS (cosine)`")
    if pipeline_ready:
        st.markdown(f"**Indexed chunks:** `{pipeline.num_chunks}`")
    else:
        st.error("Index not loaded.")

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main area -------------------------------------------------------------
st.title("📄 eBay User Agreement — RAG Chatbot")
st.caption("Ask questions about the eBay User Agreement. Answers are grounded in retrieved passages.")

if not pipeline_ready:
    st.error(
        f"Could not load the vector index: {load_error}\n\n"
        "Run `python build_index.py` first, and make sure `GROQ_API_KEY` is set in `.env`."
    )
    st.stop()

# Replay prior conversation.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"])

# Handle new input.
if prompt := st.chat_input("Ask about the eBay User Agreement..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            sources, token_gen = pipeline.stream(prompt, k=top_k, model=model)
            render_sources(sources)
            # Real-time token-by-token streaming into the chat bubble.
            answer = st.write_stream(token_gen)
        except Exception as exc:
            answer = f"⚠️ Error generating response: {exc}"
            st.error(answer)
            sources = []

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
