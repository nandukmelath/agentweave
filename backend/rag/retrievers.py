"""Retriever zoo (Unit 2). Every retriever exposes .retrieve(query, k) ->
list[(Document, score)] so they compose: e.g. Compression(Rerank(Hybrid(...))).
"""
from __future__ import annotations
import numpy as np
from .vectorstore import Document
from ..llm.base import tokens, sentences


class DenseRetriever:
    kind = "dense"

    def __init__(self, store, metadata_filter=None):
        self.store = store
        self.metadata_filter = metadata_filter

    def retrieve(self, query, k=4):
        return self.store.similarity_search(query, k, self.metadata_filter)


class BM25Retriever:
    kind = "bm25"

    def __init__(self, bm25):
        self.bm25 = bm25

    def retrieve(self, query, k=4):
        res = self.bm25.search(query, k)
        return [(d if isinstance(d, Document) else Document(str(d)), s) for d, s in res]


def _key(doc):
    return doc.id if getattr(doc, "id", None) is not None else doc.text[:80]


class HybridRetriever:
    """Reciprocal Rank Fusion of dense + lexical rankings."""
    kind = "hybrid"

    def __init__(self, dense, lexical, rrf_k=60):
        self.dense, self.lexical, self.rrf_k = dense, lexical, rrf_k

    def retrieve(self, query, k=4):
        pool = max(k * 3, 10)
        d = self.dense.retrieve(query, pool)
        l = self.lexical.retrieve(query, pool)
        fused: dict = {}
        docs: dict = {}
        for ranking in (d, l):
            for rank, (doc, _s) in enumerate(ranking):
                key = _key(doc)
                docs[key] = doc
                fused[key] = fused.get(key, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        order = sorted(fused, key=lambda x: -fused[x])[:k]
        return [(docs[key], fused[key]) for key in order]


def mmr(query_vec, cand_vecs, k, lambda_=0.6):
    selected, remaining = [], list(range(len(cand_vecs)))
    sim_q = cand_vecs @ query_vec
    while remaining and len(selected) < k:
        best, best_score = None, -1e9
        for i in remaining:
            div = max((float(cand_vecs[i] @ cand_vecs[j]) for j in selected), default=0.0)
            score = lambda_ * float(sim_q[i]) - (1 - lambda_) * div
            if score > best_score:
                best, best_score = i, score
        selected.append(best); remaining.remove(best)
    return selected


class RerankRetriever:
    """MMR (diversity) or LLM-scored relevance reranking of a base retriever."""
    kind = "rerank"

    def __init__(self, base, embedder, method="mmr", llm=None, fetch_k=12):
        self.base, self.embedder, self.method, self.llm, self.fetch_k = base, embedder, method, llm, fetch_k

    def retrieve(self, query, k=4):
        cand = self.base.retrieve(query, self.fetch_k)
        if not cand:
            return []
        docs = [d for d, _ in cand]
        if self.method == "mmr":
            qv = self.embedder.embed([query])[0]
            cv = self.embedder.embed([d.text for d in docs])
            idx = mmr(qv, cv, k)
            return [(docs[i], 1.0 - r / max(1, len(idx))) for r, i in enumerate(idx)]
        if self.method == "llm" and self.llm is not None:
            scored = []
            for d in docs:
                out = self.llm.generate(f"Rate 0-10 how relevant this passage is to: {query}",
                                        context=d.text, task="critique", max_tokens=32)
                import re
                m = re.search(r"(\d+(\.\d+)?)", out)
                scored.append((d, float(m.group(1)) if m else 0.0))
            scored.sort(key=lambda x: -x[1])
            return scored[:k]
        # keyword overlap fallback
        qk = set(tokens(query))
        scored = [(d, len(qk & set(tokens(d.text))) / (1 + len(qk))) for d in docs]
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


class ContextualCompressionRetriever:
    """Shrink each retrieved doc to only the query-relevant sentences."""
    kind = "compression"

    def __init__(self, base, llm=None):
        self.base, self.llm = base, llm

    def retrieve(self, query, k=4):
        cand = self.base.retrieve(query, k)
        out = []
        qk = set(tokens(query))
        for d, s in cand:
            keep = [snt for snt in sentences(d.text)
                    if len(qk & set(tokens(snt))) > 0]
            compressed = " ".join(keep) if keep else d.text[:300]
            out.append((Document(compressed, {**d.metadata, "compressed": True}, d.id), s))
        return out


class ParentDocumentRetriever:
    """Search over small child chunks for precision, then return the larger
    parent chunk for context — best of both granularities."""
    kind = "parent"

    def __init__(self, child_store, parents: dict):
        self.child_store = child_store
        self.parents = parents            # parent_id -> parent text

    def retrieve(self, query, k=4):
        hits = self.child_store.similarity_search(query, k * 3)
        seen, out = set(), []
        for d, s in hits:
            pid = d.metadata.get("parent_id")
            if pid in seen:
                continue
            seen.add(pid)
            out.append((Document(self.parents.get(pid, d.text),
                                 {**d.metadata, "level": "parent"}, pid), s))
            if len(out) >= k:
                break
        return out
