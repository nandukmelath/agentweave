"""ReAct agent (Unit 3: ReAct Framework, Tool Calling, Structured Output).

Runs the Reason->Act->Observe loop and streams every Thought / Action /
Observation onto the execution trace so the reasoning is *visible* on the canvas.

* Online (real LLM): the model emits the ReAct text protocol, which we parse.
* Offline (MockLLM): a transparent heuristic policy chooses tools by matching the
  query against tool descriptions — the same loop, same trace, no API key.
"""
from __future__ import annotations
import re
import json


class ReActAgent:
    def __init__(self, llm, tools: list, max_steps=5, ctx=None, node_id="agent"):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.max_steps = max_steps
        self.ctx = ctx
        self.node_id = node_id

    def _emit(self, kind, title, detail="", data=None):
        if self.ctx:
            self.ctx.emit(self.node_id, "react_agent", kind, title, detail, data or {})

    # ---- policy -------------------------------------------------------
    def _candidates(self, query):
        """Ordered list of (tool, input) the offline policy will try, one per
        distinct tool, so the ReAct loop shows real multi-tool behaviour."""
        q = query.lower()
        cands = []
        m = re.search(r"(sqrt\([^)]*\)|[0-9][0-9+\-*/^(). ]*[0-9)])", query)
        if m and "calculator" in self.tools:
            cands.append(("calculator", m.group(1).strip()))
        if ("select" in q or "revenue" in q or "region" in q or "sql" in q or
                "sales" in q) and "sql" in self.tools:
            cands.append(("sql", "SELECT region, SUM(revenue) FROM sales GROUP BY region"))
        mu = re.search(r"https?://\S+", query)
        if mu and "http_get" in self.tools:
            cands.append(("http_get", mu.group(0)))
        if "datetime" in self.tools and ("date" in q or "time" in q or "today" in q):
            cands.append(("datetime", ""))
        if "knowledge_base" in self.tools:
            cands.append(("knowledge_base", query))
        if not cands:
            name = next(iter(self.tools))
            cands.append((name, query))
        return cands

    def run(self, query: str) -> dict:
        if self.llm.online:
            return self._run_online(query)
        return self._run_offline(query)

    def _run_offline(self, query):
        observations = []
        used = []
        for step, (name, tool_input) in enumerate(self._candidates(query)[:self.max_steps], 1):
            self._emit("thought", f"Thought {step}",
                       f"The '{name}' tool looks useful here; calling it.")
            self._emit("action", f"Action: {name}", tool_input or "(no input)")
            obs = self.tools[name].run(tool_input)
            if self.ctx:
                self.ctx.note_tool()
            self._emit("observation", "Observation", obs[:400])
            observations.append(f"{name}: {obs}")
            used.append(name)
        context = "\n".join(observations)
        answer = self.llm.generate(query, context=context, task="rag")
        self._emit("output", "Final Answer", answer[:400])
        return {"answer": answer, "steps": observations, "tools_used": used}

    def _run_online(self, query):
        tool_desc = "\n".join(f"- {t.name}: {t.description}" for t in self.tools.values())
        transcript = ""
        observations = []
        for step in range(1, self.max_steps + 1):
            prompt = (
                f"You are a ReAct agent. Available tools:\n{tool_desc}\n\n"
                f"Use this exact format:\nThought: <reasoning>\nAction: <tool name>\n"
                f"Action Input: <input>\n(Observation is provided by the system.)\n"
                f"When done: Thought: <reasoning>\nFinal Answer: <answer>\n\n"
                f"Question: {query}\n{transcript}")
            out = self.llm.generate(prompt, max_tokens=400, temperature=0.1)
            if "Final Answer:" in out:
                thought = out.split("Final Answer:")[0].strip()
                answer = out.split("Final Answer:")[1].strip()
                self._emit("thought", f"Thought {step}", thought[:300])
                self._emit("output", "Final Answer", answer[:400])
                return {"answer": answer, "steps": observations,
                        "tools_used": list({o.split(':')[0] for o in observations})}
            m_act = re.search(r"Action:\s*(.+)", out)
            m_in = re.search(r"Action Input:\s*(.+)", out)
            thought = out.split("Action:")[0].replace("Thought:", "").strip()
            self._emit("thought", f"Thought {step}", thought[:300])
            if not m_act:
                transcript += out + "\n"
                continue
            name = m_act.group(1).strip()
            tool_input = m_in.group(1).strip() if m_in else ""
            self._emit("action", f"Action: {name}", tool_input)
            tool = self.tools.get(name)
            obs = tool.run(tool_input) if tool else f"unknown tool {name}"
            if self.ctx:
                self.ctx.note_tool()
            self._emit("observation", "Observation", obs[:400])
            observations.append(f"{name}: {obs}")
            transcript += (f"Thought: {thought}\nAction: {name}\nAction Input: {tool_input}\n"
                           f"Observation: {obs}\n")
        answer = self.llm.generate(query, context="\n".join(observations), task="rag")
        self._emit("output", "Final Answer", answer[:400])
        return {"answer": answer, "steps": observations, "tools_used": []}


def structured_output(text: str, schema: dict) -> dict:
    """Coerce free text into a JSON object with the schema's keys (Unit 3:
    Structured Output Generation). Tries JSON first, then key:value heuristics."""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    out = {}
    for key in schema.get("fields", []):
        mm = re.search(rf"{key}\s*[:=]\s*(.+)", text, re.I)
        out[key] = mm.group(1).strip() if mm else ""
    # if nothing was extracted, put the full text in the most answer-like field
    if not any(out.values()):
        fields = schema.get("fields", []) or ["answer"]
        ans_field = next((f for f in fields if "ans" in f.lower()), fields[0])
        out[ans_field] = text.strip()
        for f in fields:
            if f != ans_field and not out.get(f):
                out[f] = "high" if "conf" in f.lower() else ""
    return out
