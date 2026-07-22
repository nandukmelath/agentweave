"""Generate prebuilt template graphs with laid-out positions."""
import os, json
TDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "templates")
os.makedirs(TDIR, exist_ok=True)
DOC = "data/agentic_ai.md"


def P(col, row): return {"x": 40 + col * 250, "y": 40 + row * 140}
def N(id, type, data, col, row): return {"id": id, "type": type, "data": data or {}, "position": P(col, row)}
def E(s, t, sh="out", th="in"): return {"source": s, "target": t, "sourceHandle": sh, "targetHandle": th}
def save(fn, g):
    json.dump(g, open(os.path.join(TDIR, fn), "w", encoding="utf-8"), indent=2)
    print("wrote", fn, len(g["nodes"]), "nodes")


# 1) Hybrid RAG
save("1_hybrid_rag.json", {
 "name": "① Hybrid RAG (dense + BM25 + rerank)",
 "description": "Loader → chunk → vector store + BM25 → RRF hybrid → MMR rerank → grounded answer → eval",
 "nodes": [
   N("q", "input.query", {"text": "What is hybrid retrieval and how does it reduce hallucination?"}, 0, 0),
   N("d", "input.docs", {"source": DOC}, 0, 2),
   N("ch", "rag.chunker", {"strategy": "recursive", "size": 500, "overlap": 80}, 1, 2),
   N("vs", "rag.vectorstore", {}, 2, 1), N("bm", "rag.bm25", {}, 2, 3),
   N("rd", "retriever.dense", {"k": 5}, 3, 1), N("rb", "retriever.bm25", {}, 3, 3),
   N("hy", "retriever.hybrid", {}, 4, 2), N("rr", "retriever.rerank", {"method": "mmr"}, 5, 2),
   N("ans", "rag.answer", {"k": 4}, 6, 1), N("ev", "eval.rag", {}, 6, 3),
   N("out", "output.answer", {}, 7, 1)],
 "edges": [
   E("d", "ch", "out", "docs"), E("ch", "vs", "out", "chunks"), E("ch", "bm", "out", "chunks"),
   E("vs", "rd", "out", "vectorstore"), E("bm", "rb", "out", "bm25"),
   E("rd", "hy", "out", "dense"), E("rb", "hy", "out", "lexical"), E("hy", "rr", "out", "retriever"),
   E("q", "ans", "out", "query"), E("rr", "ans", "out", "retriever"), E("ans", "out", "answer", "in"),
   E("q", "ev", "out", "query"), E("ans", "ev", "answer", "answer"), E("ans", "ev", "context", "context")]})

# 2) ReAct agent
save("2_react_agent.json", {
 "name": "② ReAct Agent (tools + knowledge base)",
 "description": "ReAct reasoning loop calling calculator + SQL + knowledge-base tools",
 "nodes": [
   N("q", "input.query", {"text": "Compute sqrt(144), then explain what a ReAct agent is using the docs."}, 0, 1),
   N("d", "input.docs", {"source": DOC}, 0, 3),
   N("ch", "rag.chunker", {}, 1, 3), N("vs", "rag.vectorstore", {}, 2, 3),
   N("rd", "retriever.dense", {}, 3, 3),
   N("calc", "agent.tool", {"tool": "calculator"}, 2, 0), N("sql", "agent.tool", {"tool": "sql"}, 2, 1),
   N("re", "agent.react", {"max_steps": 5}, 4, 1), N("out", "output.answer", {}, 5, 1)],
 "edges": [
   E("d", "ch", "out", "docs"), E("ch", "vs", "out", "chunks"), E("vs", "rd", "out", "vectorstore"),
   E("q", "re", "out", "query"), E("calc", "re", "out", "tools"), E("sql", "re", "out", "tools"),
   E("rd", "re", "out", "retriever"), E("re", "out", "answer", "in")]})

# 3) Reflexion (LangGraph)
save("3_reflexion_langgraph.json", {
 "name": "③ Reflexion (LangGraph state machine)",
 "description": "Stateful generate → reflect → revise loop until the answer is faithful",
 "nodes": [
   N("q", "input.query", {"text": "Explain reflexion agents and why they improve faithfulness."}, 0, 0),
   N("d", "input.docs", {"source": DOC}, 0, 2), N("ch", "rag.chunker", {}, 1, 2),
   N("vs", "rag.vectorstore", {}, 2, 2), N("rd", "retriever.dense", {}, 3, 2),
   N("rf", "flow.reflexion", {"max_iters": 2}, 4, 1), N("out", "output.answer", {}, 5, 1)],
 "edges": [E("d", "ch", "out", "docs"), E("ch", "vs", "out", "chunks"), E("vs", "rd", "out", "vectorstore"),
           E("q", "rf", "out", "query"), E("rd", "rf", "out", "retriever"), E("rf", "out", "answer", "in")]})

# 4) Multi-agent crew
save("4_multi_agent_crew.json", {
 "name": "④ Multi-Agent Crew (evaluator-optimizer)",
 "description": "Planner → Researcher → Writer → Critic collaborate; Critic drives revisions",
 "nodes": [
   N("q", "input.query", {"text": "Write a grounded explanation of multi-agent systems and their patterns."}, 0, 0),
   N("d", "input.docs", {"source": DOC}, 0, 2), N("ch", "rag.chunker", {}, 1, 2),
   N("vs", "rag.vectorstore", {}, 2, 2), N("rd", "retriever.dense", {}, 3, 2),
   N("cr", "crew.multiagent", {"process": "evaluator_optimizer"}, 4, 1),
   N("g", "util.responsible", {}, 5, 1), N("out", "output.answer", {}, 6, 1)],
 "edges": [E("d", "ch", "out", "docs"), E("ch", "vs", "out", "chunks"), E("vs", "rd", "out", "vectorstore"),
           E("q", "cr", "out", "query"), E("rd", "cr", "out", "retriever"),
           E("cr", "g", "answer", "text"), E("g", "out", "out", "in")]})

# 5) Multimodal
save("5_multimodal.json", {
 "name": "⑤ Multimodal Agent (caption · VQA · inspect)",
 "description": "Upload an image, then caption it, answer a visual question, and inspect it",
 "nodes": [
   N("img", "mm.image", {"path": ""}, 0, 1),
   N("q", "input.query", {"text": "What is the dominant colour?"}, 0, 3),
   N("cap", "mm.caption", {}, 1, 0), N("vqa", "mm.vqa", {}, 1, 2), N("insp", "mm.docinspect", {}, 1, 4),
   N("out", "output.answer", {}, 2, 0)],
 "edges": [E("img", "cap", "out", "image"), E("img", "vqa", "out", "image"),
           E("q", "vqa", "out", "query"), E("img", "insp", "out", "image"), E("cap", "out", "out", "in")]})

# 6) Grand flagship
save("6_grand_pipeline.json", {
 "name": "⑥ Grand Agentic-RAG Pipeline (everything)",
 "description": "Parent-doc + hybrid + compression retrieval → Agentic RAG (self-correcting) → multi-agent crew → responsible-AI guard → eval",
 "nodes": [
   N("q", "input.query", {"text": "Summarize how advanced retrievers, agentic RAG, and multi-agent systems fit together."}, 0, 0),
   N("d", "input.docs", {"source": DOC}, 0, 3),
   N("ch", "rag.chunker", {"strategy": "recursive", "size": 500}, 1, 3),
   N("vs", "rag.vectorstore", {}, 2, 2), N("bm", "rag.bm25", {}, 2, 4),
   N("rd", "retriever.dense", {"k": 6}, 3, 2), N("rb", "retriever.bm25", {}, 3, 4),
   N("hy", "retriever.hybrid", {}, 4, 3), N("cmp", "retriever.compression", {}, 5, 3),
   N("ar", "flow.agentic_rag", {"k": 4, "max_iters": 2}, 6, 1),
   N("cr", "crew.multiagent", {"process": "sequential"}, 6, 3),
   N("g", "util.responsible", {}, 7, 2), N("out", "output.answer", {}, 8, 2)],
 "edges": [
   E("d", "ch", "out", "docs"), E("ch", "vs", "out", "chunks"), E("ch", "bm", "out", "chunks"),
   E("vs", "rd", "out", "vectorstore"), E("bm", "rb", "out", "bm25"),
   E("rd", "hy", "out", "dense"), E("rb", "hy", "out", "lexical"), E("hy", "cmp", "out", "retriever"),
   E("q", "ar", "out", "query"), E("cmp", "ar", "out", "retriever"),
   E("q", "cr", "out", "query"), E("cmp", "cr", "out", "retriever"),
   E("ar", "g", "answer", "text"), E("g", "out", "out", "in")]})

print("templates done")
