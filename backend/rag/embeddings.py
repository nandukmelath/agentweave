"""Embeddings with a zero-dependency offline default and an optional real model.

* HashingEmbedder — deterministic feature-hashing over word + char-trigram
  features, L2-normalized. No download, no torch, works instantly on any box.
  Good enough to demonstrate semantic-ish similarity search in class.
* STEmbedder — sentence-transformers (all-MiniLM-L6-v2). Better quality; used
  when the user selects "minilm" and the model is available/cachable.

Default is 'auto' => hashing, so physical testing never blocks on a download.
"""
from __future__ import annotations
import hashlib
import numpy as np
from ..llm.base import tokens

_ST_CACHE = {}


def _h(s: str, mod: int) -> int:
    return int.from_bytes(hashlib.md5(s.encode()).digest()[:4], "little") % mod


class HashingEmbedder:
    name = "hashing-256"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _feat(self, text: str):
        vec = np.zeros(self.dim, dtype=np.float32)
        toks = tokens(text)
        for w in toks:
            vec[_h("w:" + w, self.dim)] += 1.0
            for i in range(len(w) - 2):          # char trigrams -> fuzzy match
                vec[_h("c:" + w[i:i + 3], self.dim)] += 0.5
        return vec

    def embed(self, texts):
        M = np.stack([self._feat(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (M / norms).astype(np.float32)


class STEmbedder:
    name = "minilm"

    def __init__(self, model="sentence-transformers/all-MiniLM-L6-v2"):
        if model not in _ST_CACHE:
            from sentence_transformers import SentenceTransformer
            _ST_CACHE[model] = SentenceTransformer(model)
        self.model = _ST_CACHE[model]
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts):
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def get_embedder(name: str = "auto"):
    name = (name or "auto").lower()
    if name in ("minilm", "st", "sentence-transformers"):
        try:
            return STEmbedder()
        except Exception:
            return HashingEmbedder()
    return HashingEmbedder()
