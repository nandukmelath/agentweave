"""Agent memory (Unit 3: Agent Memory).

BufferMemory   — full recent turn history (window)
SummaryMemory  — rolling LLM summary of older turns + recent buffer
VectorMemory   — semantic recall: past turns embedded and retrieved by relevance
"""
from __future__ import annotations


class BufferMemory:
    def __init__(self, window=8):
        self.turns, self.window = [], window

    def add(self, role, text):
        self.turns.append((role, text))

    def context(self, query=None):
        return "\n".join(f"{r}: {t}" for r, t in self.turns[-self.window:])


class SummaryMemory:
    def __init__(self, llm, keep=4):
        self.llm, self.keep = llm, keep
        self.summary, self.recent = "", []

    def add(self, role, text):
        self.recent.append((role, text))
        if len(self.recent) > self.keep:
            old = self.recent.pop(0)
            block = self.summary + f"\n{old[0]}: {old[1]}"
            self.summary = self.llm.generate("Summarize the conversation so far.",
                                             context=block, task="summarize", max_tokens=200)

    def context(self, query=None):
        rec = "\n".join(f"{r}: {t}" for r, t in self.recent)
        return (f"Summary of earlier conversation:\n{self.summary}\n\nRecent:\n{rec}"
                if self.summary else rec)


class VectorMemory:
    def __init__(self, embedder, k=3):
        from ..rag.vectorstore import VectorStore
        self.store = VectorStore(embedder)
        self.k = k

    def add(self, role, text):
        self.store.add([f"{role}: {text}"])

    def context(self, query=None):
        if query is None or len(self.store) == 0:
            return ""
        hits = self.store.similarity_search(query, self.k)
        return "\n".join(d.text for d, _ in hits)
