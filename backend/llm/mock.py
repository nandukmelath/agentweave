"""Offline grounded LLM.

Not a random text generator — it is a small deterministic reasoning engine that
produces *grounded, useful* output from the retrieved context, so the whole
studio demonstrates real RAG/agent behaviour with zero API keys or downloads.
Set a provider key (Groq/OpenAI) or run Ollama for full free-form reasoning; the
graphs are identical either way.
"""
from __future__ import annotations

import re
from collections import Counter
from .base import BaseLLM, tokens, sentences

STOP = set("the a an of to in on for and or is are was were be been being with as at by "
           "this that these those it its from what which who how why when where does do "
           "can will would should could into about your you we they he she them his her".split())


def _kw(text: str) -> set:
    return {t for t in tokens(text) if t not in STOP and len(t) > 2}


def _score(sent: str, keys: set) -> float:
    st = _kw(sent)
    if not st:
        return 0.0
    return len(st & keys) / (0.5 + len(st) ** 0.4)


class MockLLM(BaseLLM):
    name = "offline-grounded"
    online = False

    def generate(self, prompt, system=None, task=None, context=None,
                 temperature=0.2, max_tokens=512):
        task = task or self._sniff(prompt)
        if task == "rag":
            return self._rag(prompt, context)
        if task == "summarize":
            return self._summarize(context or prompt)
        if task == "plan":
            return self._plan(prompt)
        if task == "critique":
            return self._critique(prompt, context)
        if task == "compress":
            return self._compress(prompt, context)
        if task == "route":
            return prompt  # router handled by caller heuristic
        return self._rag(prompt, context) if context else self._freeform(prompt)

    # -- heuristics -----------------------------------------------------
    def _sniff(self, prompt):
        p = prompt.lower()
        if "summar" in p:
            return "summarize"
        if "plan" in p or "steps" in p:
            return "plan"
        if "critique" in p or "grade" in p or "faithful" in p:
            return "critique"
        return "rag"

    def _rag(self, question, context):
        if not context:
            return ("I don't have grounded context for that. Wire a Retriever into "
                    "the LLM/answer node so I can cite sources.")
        keys = _kw(question)
        ranked = sorted(sentences(context), key=lambda s: _score(s, keys), reverse=True)
        picked = [s for s in ranked if _score(s, keys) > 0][:4]
        if not picked:
            picked = ranked[:2]
        body = " ".join(picked)
        return (f"Based on the retrieved context: {body}\n\n"
                f"(Answer grounded in {len(picked)} passage(s) from your knowledge base.)")

    def _summarize(self, text):
        sents = sentences(text)
        if not sents:
            return "Nothing to summarize."
        freq = Counter(t for s in sents for t in _kw(s))
        ranked = sorted(sents, key=lambda s: sum(freq[t] for t in _kw(s)), reverse=True)
        keep = ranked[:max(2, min(5, len(sents) // 4))]
        keep.sort(key=lambda s: sents.index(s))
        return "Summary:\n- " + "\n- ".join(keep)

    def _plan(self, task):
        keys = [k for k in _kw(task)][:5] or ["the objective"]
        return ("Plan:\n"
                "1. Clarify the goal and constraints.\n"
                f"2. Retrieve context about: {', '.join(keys)}.\n"
                "3. Reason step by step and call the needed tools.\n"
                "4. Draft the answer grounded in evidence.\n"
                "5. Self-check for faithfulness, then finalize.")

    def _critique(self, answer, context):
        akeys = _kw(answer)
        ckeys = _kw(context or "")
        overlap = len(akeys & ckeys) / (1 + len(akeys))
        grounded = overlap > 0.25
        verdict = "PASS" if grounded else "REVISE"
        note = ("Claims are well supported by the retrieved context."
                if grounded else
                "Several claims are not clearly supported by the context — retrieve more "
                "evidence or hedge unsupported statements.")
        return (f"Groundedness: {overlap:.0%}  Verdict: {verdict}\n{note}")

    def _compress(self, query, context):
        keys = _kw(query)
        keep = [s for s in sentences(context or "") if _score(s, keys) > 0]
        return " ".join(keep[:6]) or (context or "")[:400]

    def _freeform(self, prompt):
        return ("[offline mode] I can reason over retrieved context and drive tools. "
                "For open-ended generation, connect a provider (Groq/OpenAI/Ollama). "
                f"Your prompt was: {prompt[:200]}")
