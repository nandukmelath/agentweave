"""Reflection / Reflexion agent (Unit 4) built on the StateGraph engine.

Loop:  generate -> reflect(grade) -> [PASS? end : revise -> reflect ...]
bounded by max_iters. Each pass improves groundedness of the answer. This is the
cyclic, self-correcting agentic-RAG behaviour the syllabus calls out.
"""
from __future__ import annotations
from .stategraph import StateGraph, END
from ..rag.evaluation import rag_metrics


def reflexion(llm, question, context, max_iters=2, threshold=0.3, ctx=None, node_id="reflexion"):
    g = StateGraph(ctx, node_id)

    def generate(state):
        ans = llm.generate(question, context=context, task="rag")
        if ctx: ctx.note_llm(len(context) // 4)
        return {"answer": ans, "iter": state.get("iter", 0)}

    def reflect(state):
        m = rag_metrics(question, state["answer"], context)
        crit = llm.generate(f"Critique this answer to '{question}' for faithfulness.",
                            context=context + "\n\nANSWER:\n" + state["answer"], task="critique")
        if ctx: ctx.note_llm(200)
        if ctx:
            ctx.emit(node_id, "reflect", f"Reflect (groundedness {m['groundedness']:.0%})", crit[:300])
        return {"metrics": m, "critique": crit}

    def revise(state):
        it = state.get("iter", 0) + 1
        better = llm.generate(
            f"Revise the answer to be more faithful to the context. Question: {question}",
            context=context + "\n\nPREVIOUS ANSWER:\n" + state["answer"] +
            "\n\nCRITIQUE:\n" + state.get("critique", ""), task="rag")
        if ctx: ctx.note_llm(len(context) // 4)
        return {"answer": better, "iter": it}

    def route(state):
        m = state["metrics"]
        if m["groundedness"] >= threshold or state.get("iter", 0) >= max_iters:
            return END
        return "revise"

    (g.add_node("generate", generate).add_node("reflect", reflect).add_node("revise", revise)
      .set_entry("generate").add_edge("generate", "reflect")
      .add_conditional_edges("reflect", route).add_edge("revise", "reflect"))

    final = g.run({"iter": 0})
    return {"answer": final["answer"], "metrics": final.get("metrics", {}),
            "iterations": final.get("iter", 0) + 1, "path": final.get("_path", [])}
