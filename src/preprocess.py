"""Document preprocessing: PDF -> cleaned text -> sentence-aware chunks.

Pipeline:
  1. Extract text from the PDF with PyMuPDF (page by page).
  2. Clean the text (drop page numbers, fix hyphenation, collapse whitespace).
  3. Tag content with its section heading (the eBay doc uses "1. Introduction",
     "2. About eBay", ... numbered sections).
  4. Split into sentences (abbreviation-aware) and greedily pack them into
     100-300 word chunks with a small sentence overlap.
  5. Persist the chunks to chunks/chunks.jsonl.

Run directly:  python -m src.preprocess
"""
from __future__ import annotations

import json
import re
from typing import Any

import fitz  # PyMuPDF

from .config import (
    CHUNK_MAX_WORDS,
    CHUNK_MIN_WORDS,
    CHUNK_OVERLAP_SENTENCES,
    CHUNK_TARGET_WORDS,
    CHUNKS_PATH,
    PDF_PATH,
)

# Matches a numbered top-level section heading, e.g. "1. Introduction",
# "16. Disclaimer of Warranties; Limitation of Liability".
SECTION_RE = re.compile(r"^\s*(\d{1,2})\.\s+([A-Z][^\n]{2,80})$")

# Abbreviations that end in a period but do NOT end a sentence. Used to avoid
# over-splitting legal prose ("eBay Inc.", "U.S.", "e.g.", "§ 2-401").
_ABBREVIATIONS = {
    "inc", "ltd", "llc", "co", "corp", "gmbh", "no", "nos", "vs", "u.s",
    "e.g", "i.e", "etc", "mr", "mrs", "ms", "dr", "st", "ave", "cal", "civ",
    "code", "app", "art", "sec", "fig", "al", "ca", "ut", "tx", "az", "fl",
}


def extract_pdf_text(pdf_path) -> list[dict[str, Any]]:
    """Return a list of {"page": int, "text": str} dicts, one per PDF page."""
    doc = fitz.open(pdf_path)
    pages: list[dict[str, Any]] = []
    for i, page in enumerate(doc):
        pages.append({"page": i + 1, "text": page.get_text("text")})
    doc.close()
    return pages


def _clean_line(line: str) -> str:
    return line.replace(" ", " ").replace(" ", " ").strip()


def clean_pages(pages: list[dict[str, Any]]) -> str:
    """Join page texts into one cleaned string.

    Removes standalone page-number lines, fixes words broken across line breaks
    by hyphenation, and collapses excessive blank lines.
    """
    cleaned_lines: list[str] = []
    for p in pages:
        for raw in p["text"].split("\n"):
            line = _clean_line(raw)
            if not line:
                cleaned_lines.append("")  # preserve paragraph breaks
                continue
            # Drop lines that are just a page number.
            if re.fullmatch(r"\d{1,3}", line):
                continue
            cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    # Re-join words split by hyphenation at a line break: "infor-\nmation".
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse 3+ newlines into a paragraph break.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _looks_like_abbreviation(token: str) -> bool:
    word = token.rstrip(".").lower()
    return word in _ABBREVIATIONS or len(word) == 1  # single initial like "A."


def split_sentences(text: str) -> list[str]:
    """Abbreviation-aware sentence splitter.

    Splits on '.', '!' or '?' followed by whitespace and an uppercase / digit /
    quote, unless the token before the period is a known abbreviation. Good
    enough for chunk-boundary decisions on legal prose without a heavy
    NLP-model download.
    """
    # Normalise internal newlines within a paragraph to spaces so sentences
    # that wrap across lines are kept whole.
    flat = re.sub(r"\s*\n\s*", " ", text).strip()
    if not flat:
        return []

    sentences: list[str] = []
    start = 0
    for m in re.finditer(r"([.!?])(\s+)(?=[\"'(]?[A-Z0-9])", flat):
        end = m.end(1)
        candidate = flat[start:end].strip()
        last_token = candidate.split()[-1] if candidate.split() else ""
        if m.group(1) == "." and _looks_like_abbreviation(last_token):
            continue  # not a real sentence boundary
        sentences.append(candidate)
        start = m.end()
    tail = flat[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _word_count(text: str) -> int:
    return len(text.split())


def chunk_text(text: str) -> list[dict[str, Any]]:
    """Split cleaned text into sentence-aware 100-300 word chunks.

    Walks the document line by line, updating the "current section" whenever a
    numbered heading is seen, then packs sentences of each paragraph into chunks
    that target ~CHUNK_TARGET_WORDS words and never exceed CHUNK_MAX_WORDS.
    """
    chunks: list[dict[str, Any]] = []
    current_section = "Preamble"
    chunk_id = 0

    # Buffer of (sentence, section) we are currently packing.
    buffer: list[str] = []
    buffer_words = 0
    buffer_section = current_section

    def flush() -> None:
        nonlocal buffer, buffer_words, chunk_id, buffer_section
        if not buffer:
            return
        body = " ".join(buffer).strip()
        if body:
            chunks.append({
                "id": chunk_id,
                "text": body,
                "word_count": _word_count(body),
                "section": buffer_section,
                "source": PDF_PATH.name,
            })
            chunk_id += 1
        # Start the next buffer with a sentence overlap for context continuity.
        overlap = buffer[-CHUNK_OVERLAP_SENTENCES:] if CHUNK_OVERLAP_SENTENCES else []
        buffer = list(overlap)
        buffer_words = sum(_word_count(s) for s in buffer)

    # Split into paragraphs so headings and bullets stay coherent.
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue

        heading = SECTION_RE.match(para)
        if heading:
            # A new top-level section starts: flush whatever we were building.
            flush()
            buffer = []
            buffer_words = 0
            current_section = f"{heading.group(1)}. {heading.group(2).strip()}"
            buffer_section = current_section
            continue

        if not buffer:
            buffer_section = current_section

        for sentence in split_sentences(para):
            sw = _word_count(sentence)
            # If adding this sentence would exceed the max, flush first (unless
            # the buffer is still below the minimum, in which case keep packing).
            if buffer and buffer_words + sw > CHUNK_MAX_WORDS and buffer_words >= CHUNK_MIN_WORDS:
                flush()
                buffer_section = current_section
            buffer.append(sentence)
            buffer_words += sw
            # Reached the comfortable target -> close the chunk.
            if buffer_words >= CHUNK_TARGET_WORDS:
                flush()
                buffer_section = current_section

    flush()
    chunks = merge_small_chunks(chunks)
    chunks = add_embed_text(chunks)
    return chunks


def add_embed_text(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add an 'embed_text' field = section heading + body, used only for embedding.

    Prepending the heading makes section-number / section-name queries (e.g.
    "Section 16", "limitation of liability") retrievable, while the displayed
    'text' stays clean for the UI and the LLM context.
    """
    for c in chunks:
        section = c.get("section", "")
        if section and section != "Preamble":
            c["embed_text"] = f"Section {section}\n\n{c['text']}"
        else:
            c["embed_text"] = c["text"]
    return chunks


def merge_small_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold fragments below CHUNK_MIN_WORDS into an adjacent chunk.

    Prefers merging backward into the previous chunk of the same section; falls
    back to merging forward. Keeps merged size within a soft cap so we don't
    create giant chunks. Re-numbers ids afterwards.
    """
    hard_cap = int(CHUNK_MAX_WORDS * 1.4)
    merged: list[dict[str, Any]] = []
    for c in chunks:
        if (merged and c["word_count"] < CHUNK_MIN_WORDS
                and merged[-1]["section"] == c["section"]
                and merged[-1]["word_count"] + c["word_count"] <= hard_cap):
            prev = merged[-1]
            prev["text"] = f"{prev['text']} {c['text']}".strip()
            prev["word_count"] = _word_count(prev["text"])
        else:
            merged.append(dict(c))

    # Second pass: a leading/cross-section fragment merges forward.
    result: list[dict[str, Any]] = []
    i = 0
    while i < len(merged):
        c = merged[i]
        if (c["word_count"] < CHUNK_MIN_WORDS and i + 1 < len(merged)
                and merged[i + 1]["word_count"] + c["word_count"] <= hard_cap):
            nxt = merged[i + 1]
            nxt["text"] = f"{c['text']} {nxt['text']}".strip()
            nxt["word_count"] = _word_count(nxt["text"])
            i += 1
            continue
        result.append(c)
        i += 1

    for new_id, c in enumerate(result):
        c["id"] = new_id
    return result


def save_chunks(chunks: list[dict[str, Any]], path=CHUNKS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def load_chunks(path=CHUNKS_PATH) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(pdf_path=PDF_PATH) -> list[dict[str, Any]]:
    """Full preprocessing run: extract -> clean -> chunk -> save."""
    pages = extract_pdf_text(pdf_path)
    text = clean_pages(pages)
    chunks = chunk_text(text)
    save_chunks(chunks)
    return chunks


if __name__ == "__main__":
    result = run()
    wc = [c["word_count"] for c in result]
    print(f"Pages processed and chunked -> {len(result)} chunks")
    if wc:
        print(f"Word counts: min={min(wc)} max={max(wc)} avg={sum(wc) / len(wc):.0f}")
        print(f"Saved to {CHUNKS_PATH}")
        print("\nExample chunk:")
        print(json.dumps(result[0], indent=2)[:600])
