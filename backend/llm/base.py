"""LLM interface. Every provider implements `generate` and `embed_hint`.

`generate(prompt, system, task, context)` — the `task` tag lets the offline
MockLLM branch into grounded behaviours (rag / summarize / plan / critique /
route); real providers ignore it and just answer the prompt. This is what lets
the exact same graph run offline *and* against Groq/OpenAI/Ollama unchanged.
"""
from __future__ import annotations
import re


class BaseLLM:
    name = "base"
    online = False

    def generate(self, prompt: str, system: str | None = None,
                 task: str | None = None, context: str | None = None,
                 temperature: float = 0.2, max_tokens: int = 512) -> str:
        raise NotImplementedError


_WORD = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return _WORD.findall((text or "").lower())


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [p.strip() for p in parts if len(p.strip()) > 2]
