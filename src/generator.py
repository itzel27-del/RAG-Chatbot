"""Generation via the Groq API with token-by-token streaming.

Holds the RAG prompt template (the "prompt tuning" deliverable) and a generator
that yields text deltas as they arrive from the model.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from groq import Groq

from .config import GROQ_MODEL, MAX_TOKENS, TEMPERATURE, get_groq_api_key

SYSTEM_PROMPT = (
    "You are a precise legal-document assistant for the eBay User Agreement. "
    "Answer the user's question using ONLY the numbered context passages provided. "
    "Follow these rules strictly:\n"
    "1. Ground every statement in the context. Do NOT use outside knowledge.\n"
    "2. If the context does not contain the answer, reply exactly: "
    "\"I don't have enough information in the provided document to answer that.\"\n"
    "3. Be concise and clear. Use short paragraphs or bullet points.\n"
    "4. When helpful, mention the relevant section name (e.g., \"Section 19: Legal Disputes\").\n"
    "5. Do not invent section numbers, figures, dates, or terms that are not in the context."
)

USER_TEMPLATE = (
    "Context passages:\n"
    "{context}\n\n"
    "Question: {question}\n\n"
    "Answer using only the context above:"
)


def build_context_block(chunks: list[dict[str, Any]]) -> str:
    """Render retrieved chunks into a numbered, section-labelled context block."""
    parts = []
    for i, c in enumerate(chunks, start=1):
        section = c.get("section", "?")
        parts.append(f"[Passage {i} | {section}]\n{c['text']}")
    return "\n\n".join(parts)


def build_messages(question: str, chunks: list[dict[str, Any]]) -> list[dict[str, str]]:
    context = build_context_block(chunks)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(context=context, question=question)},
    ]


class Generator:
    def __init__(self, model: str = GROQ_MODEL):
        self.model = model
        self.client = Groq(api_key=get_groq_api_key())

    def stream(self, question: str, chunks: list[dict[str, Any]],
               model: str | None = None) -> Iterator[str]:
        """Yield answer text deltas (token-by-token) from the Groq model."""
        messages = build_messages(question, chunks)
        completion = self.client.chat.completions.create(
            model=model or self.model,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=True,
        )
        for chunk in completion:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    def complete(self, question: str, chunks: list[dict[str, Any]],
                 model: str | None = None) -> str:
        """Non-streaming convenience helper (used in tests / notebook)."""
        return "".join(self.stream(question, chunks, model=model))
