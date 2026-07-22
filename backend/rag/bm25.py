"""Okapi BM25 lexical retriever, implemented from scratch.

Complements dense retrieval: BM25 nails exact-term / rare-keyword matches that
embeddings smear over. Fused with dense results (rag/hybrid.py) via Reciprocal
Rank Fusion for the hybrid retrieval the syllabus asks for.
"""
from __future__ import annotations
import math
from collections import Counter
from ..llm.base import tokens


class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.corpus_tokens: list[list[str]] = []
        self.docs: list = []             # parallel payloads (text or Document)
        self.df = Counter()
        self.idf = {}
        self.avgdl = 0.0

    def add(self, texts, payloads=None):
        payloads = payloads or texts
        for t, p in zip(texts, payloads):
            toks = tokens(t)
            self.corpus_tokens.append(toks)
            self.docs.append(p)
            for term in set(toks):
                self.df[term] += 1
        self._reindex()

    def _reindex(self):
        N = len(self.corpus_tokens)
        if not N:
            return
        self.avgdl = sum(len(d) for d in self.corpus_tokens) / N
        for term, df in self.df.items():
            self.idf[term] = math.log(1 + (N - df + 0.5) / (df + 0.5))

    def search(self, query, k=4):
        q = tokens(query)
        scores = []
        for i, doc in enumerate(self.corpus_tokens):
            if not doc:
                scores.append(0.0); continue
            tf = Counter(doc)
            dl = len(doc)
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                idf = self.idf.get(term, 0.0)
                num = tf[term] * (self.k1 + 1)
                den = tf[term] + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                s += idf * num / den
            scores.append(s)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.docs[i], scores[i]) for i in order if scores[i] > 0]
