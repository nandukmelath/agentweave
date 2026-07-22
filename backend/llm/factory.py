"""Resolve an LLM handle from run params / environment, with graceful fallback
to the offline grounded model so a run never hard-fails on a missing key."""
from __future__ import annotations
import os
from .mock import MockLLM


def make_llm(params: dict | None = None):
    params = params or {}
    provider = (params.get("provider") or os.getenv("AGENTWEAVE_PROVIDER") or "offline").lower()
    try:
        if provider == "offline":
            return MockLLM()
        if provider in ("openai", "groq"):
            from .providers import OpenAICompatLLM, SafeLLM
            if provider == "groq":
                key = params.get("api_key") or os.getenv("GROQ_API_KEY")
                base = "https://api.groq.com/openai/v1"
                model = params.get("model") or "llama-3.3-70b-versatile"
            else:
                key = params.get("api_key") or os.getenv("OPENAI_API_KEY")
                base = params.get("base_url")
                model = params.get("model") or "gpt-4o-mini"
            if not key:
                return MockLLM()   # no key -> stay offline, never error
            return SafeLLM(OpenAICompatLLM(key, model, base, name=provider), MockLLM())
        if provider == "ollama":
            from .providers import OllamaLLM, SafeLLM
            return SafeLLM(OllamaLLM(params.get("model") or "llama3.1",
                                     params.get("base_url") or "http://localhost:11434"),
                           MockLLM())
    except Exception:
        return MockLLM()
    return MockLLM()
