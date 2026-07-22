"""End-to-end smoke test: build graphs programmatically and run them through the
real engine, exercising every unit's nodes. Run: python tests/smoke.py"""
import os, sys, json, uuid
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from backend.engine.context import RunContext
from backend.engine.graph import run_graph
from backend.llm.factory import make_llm
from backend.nodes import library  # noqa

DOC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "agentic_ai.md")


def N(id, type, data=None, x=0, y=0):
    return {"id": id, "type": type, "data": data or {}, "position": {"x": x, "y": y}}


def E(s, t, sh="out", th="in"):
    return {"source": s, "target": t, "sourceHandle": sh, "targetHandle": th}


def run(name, graph):
    ctx = RunContext(make_llm({}), uuid.uuid4().hex[:8])
    res = run_graph(graph, ctx)
    final = ctx.artifacts.get("final")
    status = "FAIL" if res["failed"] else "ok"
    print(f"\n=== {name}: {status} (events={len(res['events'])}, failed={res['failed']}) ===")
    if isinstance(final, str):
        print("FINAL:", final[:300])
    else:
        print("FINAL:", json.dumps(final, default=str)[:300])
    assert not res["failed"], f"{name} had failed nodes: {res['failed']}"
    return ctx


# 1) Hybrid RAG: docs -> chunk -> (vs + bm25) -> dense+bm25 -> hybrid -> answer -> guard -> output
g1 = {"nodes": [
    N("q", "input.query", {"text": "What is hybrid retrieval and how does it reduce hallucination?"}),
    N("d", "input.docs", {"source": DOC}),
    N("ch", "rag.chunker", {"strategy": "recursive", "size": 500, "overlap": 80}),
    N("vs", "rag.vectorstore"), N("bm", "rag.bm25"),
    N("rd", "retriever.dense", {"k": 4}), N("rb", "retriever.bm25"),
    N("hy", "retriever.hybrid"), N("rr", "retriever.rerank", {"method": "mmr"}),
    N("ans", "rag.answer", {"k": 4}), N("grd", "util.responsible"),
    N("ev", "eval.rag"), N("out", "output.answer")],
 "edges": [
    E("d", "ch", "out", "docs"), E("ch", "vs", "out", "chunks"), E("ch", "bm", "out", "chunks"),
    E("vs", "rd", "out", "vectorstore"), E("bm", "rb", "out", "bm25"),
    E("rd", "hy", "out", "dense"), E("rb", "hy", "out", "lexical"),
    E("hy", "rr", "out", "retriever"),
    E("q", "ans", "out", "query"), E("rr", "ans", "out", "retriever"),
    E("ans", "grd", "answer", "text"), E("grd", "out", "out", "in"),
    E("q", "ev", "out", "query"), E("ans", "ev", "answer", "answer"), E("ans", "ev", "context", "context")]}
run("U1/U2 Hybrid RAG + rerank + eval + guard", g1)

# 2) ReAct agent with tools + KB
g2 = {"nodes": [
    N("q", "input.query", {"text": "Compute sqrt(144) then explain what a ReAct agent is."}),
    N("d", "input.docs", {"source": DOC}), N("ch", "rag.chunker"),
    N("vs", "rag.vectorstore"), N("rd", "retriever.dense"),
    N("calc", "agent.tool", {"tool": "calculator"}),
    N("re", "agent.react", {"max_steps": 4}), N("out", "output.answer")],
 "edges": [
    E("d", "ch", "out", "docs"), E("ch", "vs", "out", "chunks"), E("vs", "rd", "out", "vectorstore"),
    E("q", "re", "out", "query"), E("calc", "re", "out", "tools"), E("rd", "re", "out", "retriever"),
    E("re", "out", "answer", "in")]}
run("U3 ReAct + tools + KB", g2)

# 3) Reflexion (LangGraph)
g3 = {"nodes": [
    N("q", "input.query", {"text": "Explain reflexion agents and why they improve faithfulness."}),
    N("d", "input.docs", {"source": DOC}), N("ch", "rag.chunker"),
    N("vs", "rag.vectorstore"), N("rd", "retriever.dense"),
    N("rf", "flow.reflexion", {"max_iters": 2}), N("out", "output.answer")],
 "edges": [E("d", "ch", "out", "docs"), E("ch", "vs", "out", "chunks"),
           E("vs", "rd", "out", "vectorstore"), E("q", "rf", "out", "query"),
           E("rd", "rf", "out", "retriever"), E("rf", "out", "answer", "in")]}
run("U4 Reflexion StateGraph", g3)

# 4) Agentic RAG
g4 = {"nodes": [
    N("q", "input.query", {"text": "What advanced retrievers exist and what do they do?"}),
    N("d", "input.docs", {"source": DOC}), N("ch", "rag.chunker"),
    N("vs", "rag.vectorstore"), N("rd", "retriever.dense"),
    N("ar", "flow.agentic_rag"), N("out", "output.answer")],
 "edges": [E("d", "ch", "out", "docs"), E("ch", "vs", "out", "chunks"),
           E("vs", "rd", "out", "vectorstore"), E("q", "ar", "out", "query"),
           E("rd", "ar", "out", "retriever"), E("ar", "out", "answer", "in")]}
run("U4 Agentic RAG", g4)

# 5) Multi-agent crew (evaluator-optimizer)
g5 = {"nodes": [
    N("q", "input.query", {"text": "Write a short grounded explanation of multi-agent systems."}),
    N("d", "input.docs", {"source": DOC}), N("ch", "rag.chunker"),
    N("vs", "rag.vectorstore"), N("rd", "retriever.dense"),
    N("cr", "crew.multiagent", {"process": "evaluator_optimizer"}), N("out", "output.answer")],
 "edges": [E("d", "ch", "out", "docs"), E("ch", "vs", "out", "chunks"),
           E("vs", "rd", "out", "vectorstore"), E("q", "cr", "out", "query"),
           E("rd", "cr", "out", "retriever"), E("cr", "out", "answer", "in")]}
run("U5 Multi-agent crew", g5)

# 6) Parent-document + compression
g6 = {"nodes": [
    N("q", "input.query", {"text": "What is the parent document retriever?"}),
    N("d", "input.docs", {"source": DOC}),
    N("pd", "retriever.parentdoc"), N("cmp", "retriever.compression"),
    N("ans", "rag.answer"), N("out", "output.answer")],
 "edges": [E("d", "pd", "out", "docs"), E("pd", "cmp", "out", "retriever"),
           E("q", "ans", "out", "query"), E("cmp", "ans", "out", "retriever"),
           E("ans", "out", "answer", "in")]}
run("U2 Parent-doc + compression", g6)

print("\nALL SMOKE TESTS PASSED ✅")
