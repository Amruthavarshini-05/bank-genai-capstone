"""Text extraction and token-based chunking with overlap."""
from __future__ import annotations

import io
import os
from dataclasses import dataclass

import tiktoken

_ENC = None


def encoder():
    global _ENC
    if _ENC is None:
        _ENC = tiktoken.get_encoding("cl100k_base")  # tokenizer used by text-embedding-3-* models
    return _ENC


def count_tokens(text: str) -> int:
    return len(encoder().encode(text or ""))


def extract_pages(filename: str, data: bytes) -> list[tuple[int, str]]:
    """Return [(page_number, text)]. PDFs keep real page numbers; DOCX/TXT pages are split on form-feed
    or '=== Page N ===' markers when present, otherwise the whole file is page 1."""
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages) if (p.extract_text() or "").strip()]
    if ext == ".docx":
        import docx

        doc = docx.Document(io.BytesIO(data))
        text = "\n".join(p.text for p in doc.paragraphs)
    elif ext == ".txt":
        text = data.decode("utf-8", errors="replace")
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    import re

    parts = re.split(r"\f|^=== Page \d+ ===\s*$", text, flags=re.M)
    pages = [p.strip() for p in parts if p.strip()]
    return [(i + 1, p) for i, p in enumerate(pages)] or [(1, text.strip())]


@dataclass
class Chunk:
    page: int
    index: int
    text: str
    tokens: int


def chunk_pages(pages: list[tuple[int, str]], chunk_size: int, overlap: int) -> list[Chunk]:
    """Sliding token window per page (chunks never span pages, so page citations stay exact)."""
    if overlap >= chunk_size:
        raise ValueError("chunk overlap must be smaller than chunk size")
    enc = encoder()
    step = chunk_size - overlap
    chunks: list[Chunk] = []
    idx = 0
    for page, text in pages:
        toks = enc.encode(text)
        start = 0
        while start < len(toks):
            window = toks[start:start + chunk_size]
            chunks.append(Chunk(page=page, index=idx, text=enc.decode(window).strip(), tokens=len(window)))
            idx += 1
            if start + chunk_size >= len(toks):
                break
            start += step
    return chunks
