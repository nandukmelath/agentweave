"""Document chunking strategies (Unit 1: Document Loading and Chunking).

fixed      — fixed char window with overlap (classic)
recursive  — split on a hierarchy of separators, pack to size (LangChain-style)
sentence   — sentence-boundary packing, never splits mid-sentence
semantic   — embedding-similarity boundaries: start a new chunk when adjacent
             sentences drift apart in vector space (advanced)
"""
from __future__ import annotations
import re
import numpy as np
from ..llm.base import sentences


def fixed(text, size=800, overlap=120):
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += max(1, size - overlap)
    return [c for c in out if c.strip()]


def recursive(text, size=800, overlap=120, seps=("\n\n", "\n", ". ", " ")):
    def split(t, seps):
        if len(t) <= size or not seps:
            return [t]
        sep = seps[0]
        parts = t.split(sep)
        chunks, cur = [], ""
        for p in parts:
            piece = p + (sep if sep.strip() else sep)
            if len(cur) + len(piece) <= size:
                cur += piece
            else:
                if cur:
                    chunks.append(cur)
                if len(piece) > size:
                    chunks.extend(split(p, seps[1:]))
                    cur = ""
                else:
                    cur = piece
        if cur:
            chunks.append(cur)
        return chunks
    raw = split(text, list(seps))
    # add overlap
    out = []
    for i, c in enumerate(raw):
        pre = raw[i - 1][-overlap:] if i and overlap else ""
        out.append((pre + c).strip())
    return [c for c in out if c.strip()]


def sentence_chunks(text, size=800, overlap=1):
    sents = sentences(text)
    out, cur = [], []
    length = 0
    for s in sents:
        cur.append(s); length += len(s)
        if length >= size:
            out.append(" ".join(cur))
            cur = cur[-overlap:] if overlap else []
            length = sum(len(x) for x in cur)
    if cur:
        out.append(" ".join(cur))
    return out


def semantic(text, embedder, threshold=0.55, max_size=1200):
    sents = sentences(text)
    if len(sents) < 2:
        return sents
    vecs = embedder.embed(sents)
    out, cur, cur_len = [], [sents[0]], len(sents[0])
    for i in range(1, len(sents)):
        sim = float(vecs[i] @ vecs[i - 1])
        if sim < threshold or cur_len > max_size:
            out.append(" ".join(cur)); cur, cur_len = [], 0
        cur.append(sents[i]); cur_len += len(sents[i])
    if cur:
        out.append(" ".join(cur))
    return out


def chunk(text, strategy="recursive", size=800, overlap=120, embedder=None):
    strategy = (strategy or "recursive").lower()
    if strategy == "fixed":
        return fixed(text, size, overlap)
    if strategy == "sentence":
        return sentence_chunks(text, size, 1)
    if strategy == "semantic" and embedder is not None:
        return semantic(text, embedder, max_size=size)
    return recursive(text, size, overlap)
