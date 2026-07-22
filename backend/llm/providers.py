"""Real provider adapters — OpenAI-compatible (OpenAI, Groq, together, local
vLLM, LM Studio...) and Ollama. All optional; the studio runs without them.

Env / params resolved by factory.make_llm:
  provider = offline | openai | groq | ollama
  For openai/groq: api_key, base_url, model
  For ollama:      base_url (default http://localhost:11434), model
"""
from __future__ import annotations
from .base import BaseLLM


class SafeLLM(BaseLLM):
    """Wraps a real provider so any runtime failure (unreachable Ollama, bad key,
    timeout, rate-limit) transparently falls back to the offline grounded model.
    A misconfigured provider therefore degrades gracefully instead of erroring
    every LLM node in the graph."""

    def __init__(self, primary, fallback):
        self.primary, self.fallback = primary, fallback
        self.name = primary.name
        self.online = primary.online
        self.degraded = False

    def generate(self, *args, **kwargs):
        try:
            return self.primary.generate(*args, **kwargs)
        except Exception:
            self.degraded = True
            return self.fallback.generate(*args, **kwargs)


def _compose(prompt, system, context):
    msgs = []
    sysmsg = system or ("You are AgentWeave, a precise assistant. Answer only from the "
                        "provided context when it is given, and cite it. If the context "
                        "does not contain the answer, say so.")
    msgs.append({"role": "system", "content": sysmsg})
    user = prompt
    if context:
        user = f"Context:\n{context}\n\nQuestion/Task:\n{prompt}"
    msgs.append({"role": "user", "content": user})
    return msgs


class OpenAICompatLLM(BaseLLM):
    online = True

    def __init__(self, api_key, model, base_url=None, name="openai"):
        from openai import OpenAI
        self.model = model
        self.name = name
        self.client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)

    def generate(self, prompt, system=None, task=None, context=None,
                 temperature=0.2, max_tokens=512):
        r = self.client.chat.completions.create(
            model=self.model, temperature=temperature, max_tokens=max_tokens,
            messages=_compose(prompt, system, context))
        return r.choices[0].message.content


class OllamaLLM(BaseLLM):
    online = True

    def __init__(self, model="llama3.1", base_url="http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.name = f"ollama:{model}"

    def generate(self, prompt, system=None, task=None, context=None,
                 temperature=0.2, max_tokens=512):
        import httpx
        r = httpx.post(f"{self.base_url}/api/chat", timeout=120, json={
            "model": self.model, "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
            "messages": _compose(prompt, system, context)})
        r.raise_for_status()
        return r.json()["message"]["content"]
