"""A from-scratch vector store (exact cosine kNN) with metadata filtering.

Built by hand rather than importing FAISS/Chroma so the internals — vectors,
normalization, cosine ranking, metadata pre-filtering — are visible and
teachable. Interface mirrors the common `similarity_search` API so swapping in
FAISS/Chroma later is trivial.
"""
from __future__ import annotations
import numpy as np


class Document:
    __slots__ = ("text", "metadata", "id")

    def __init__(self, text, metadata=None, id=None):
        self.text = text
        self.metadata = metadata or {}
        self.id = id

    def to_dict(self):
        return {"id": self.id, "text": self.text, "metadata": self.metadata}


class VectorStore:
    def __init__(self, embedder):
        self.embedder = embedder
        self.docs: list[Document] = []
        self.vectors = np.zeros((0, getattr(embedder, "dim", 256)), np.float32)

    def add(self, texts, metadatas=None):
        metadatas = metadatas or [{} for _ in texts]
        vecs = self.embedder.embed(texts)
        base = len(self.docs)
        for i, (t, m) in enumerate(zip(texts, metadatas)):
            self.docs.append(Document(t, m, id=base + i))
        self.vectors = np.vstack([self.vectors, vecs]) if len(self.vectors) else vecs
        return len(texts)

    def _match(self, meta, flt):
        return all(meta.get(k) == v for k, v in (flt or {}).items())

    def similarity_search(self, query, k=4, metadata_filter=None):
        if not self.docs:
            return []
        q = self.embedder.embed([query])[0]
        sims = self.vectors @ q                      # both L2-normalized => cosine
        idx = np.argsort(-sims)
        out = []
        for i in idx:
            d = self.docs[i]
            if metadata_filter and not self._match(d.metadata, metadata_filter):
                continue
            out.append((d, float(sims[i])))
            if len(out) >= k:
                break
        return out

    def __len__(self):
        return len(self.docs)
