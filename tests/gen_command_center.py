"""Build the flagship 'Agentic-AI Command Center' graph — uses ALL 29 node types
in one coherent system — then validate it through the real engine and save it as
a template. Run: python tests/gen_command_center.py
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

from PIL import Image, ImageDraw
from backend.engine.context import RunContext
from backend.engine.graph import run_graph
from backend.llm.factory import make_llm
from backend.nodes import library  # noqa
from backend.engine.registry import REGISTRY

# --- a document-like sample image so doc-inspection has something real ---
imgp = os.path.join(ROOT, "data", "sample_scan.png")
im = Image.new("RGB", (620, 400), (245, 245, 240)); d = ImageDraw.Draw(im)
for y in range(40, 360, 26):
    d.rectangle([40, y, 40 + (y * 3 % 500) + 60, y + 12], fill=(30, 30, 35))
im.save(imgp)

X, Y = 250, 135
def P(c, r): return {"x": 30 + c * X, "y": 30 + r * Y}
def N(i, t, data, c, r): return {"id": i, "type": t, "data": data or {}, "position": P(c, r)}
def E(s, t, sh="out", th="in"): return {"source": s, "target": t, "sourceHandle": sh, "targetHandle": th}

DOC = "data/agentic_ai.md"
nodes = [
    # inputs / config
    N("q", "input.query", {"text": "Executive brief: how do advanced retrievers, agentic RAG and multi-agent systems work together? Also compute 15% of 240 and check the sales data."}, 0, 0),
    N("q2", "input.query", {"text": "What is the dominant colour and is it a document?"}, 0, 1),
    N("docs", "input.docs", {"source": DOC}, 0, 3),
    N("img", "mm.image", {"path": "data/sample_scan.png"}, 0, 6),
    N("emb", "rag.embedder", {"model": "auto"}, 0, 8),
    N("llm", "llm.config", {"provider": "offline"}, 0, 9),
    # indexing
    N("ch", "rag.chunker", {"strategy": "recursive", "size": 500, "overlap": 80}, 1, 3),
    N("vs", "rag.vectorstore", {}, 2, 2), N("bm", "rag.bm25", {}, 2, 4),
    N("pd", "retriever.parentdoc", {}, 2, 6),
    # retrieval mesh
    N("rd", "retriever.dense", {"k": 6}, 3, 2), N("rb", "retriever.bm25", {}, 3, 4),
    N("hy", "retriever.hybrid", {}, 4, 3), N("rr", "retriever.rerank", {"method": "mmr"}, 5, 3),
    N("cmp", "retriever.compression", {}, 6, 3),
    # tools + memory + agent
    N("calc", "agent.tool", {"tool": "calculator"}, 3, 6),
    N("sql", "agent.tool", {"tool": "sql"}, 3, 7),
    N("py", "agent.tool", {"tool": "python"}, 3, 8),
    N("mem", "agent.memory", {"type": "vector"}, 4, 7),
    N("react", "agent.react", {"max_steps": 5}, 5, 6),
    N("struct", "agent.structured", {"fields": "answer,confidence"}, 6, 6),
    # generate + workflows + crew
    N("ans", "rag.answer", {"k": 4}, 7, 2),
    N("ar", "flow.agentic_rag", {"k": 4, "max_iters": 2}, 7, 3),
    N("crew", "crew.multiagent", {"process": "evaluator_optimizer"}, 7, 4),
    N("rf", "flow.reflexion", {"max_iters": 2}, 7, 5),
    # multimodal
    N("cap", "mm.caption", {}, 1, 5), N("vqa", "mm.vqa", {}, 1, 6), N("insp", "mm.docinspect", {}, 1, 7),
    # evaluation + responsible + outputs
    N("ev", "eval.rag", {}, 8, 2), N("evr", "eval.retrieval", {"k": 4}, 8, 3),
    N("guard", "util.responsible", {}, 8, 4),
    N("out_main", "output.answer", {"label": "★ Final Brief"}, 9, 4),
    N("out_agent", "output.answer", {"label": "Agent JSON"}, 7, 6),
    N("out_mm", "output.answer", {"label": "Vision Caption"}, 2, 5),
]
edges = [
    E("docs", "ch", "out", "docs"), E("ch", "vs", "out", "chunks"), E("ch", "bm", "out", "chunks"),
    E("emb", "vs", "out", "embedder"), E("docs", "pd", "out", "docs"), E("emb", "pd", "out", "embedder"),
    E("vs", "rd", "out", "vectorstore"), E("bm", "rb", "out", "bm25"),
    E("rd", "hy", "out", "dense"), E("rb", "hy", "out", "lexical"),
    E("hy", "rr", "out", "retriever"), E("emb", "rr", "out", "embedder"), E("llm", "rr", "out", "llm"),
    E("rr", "cmp", "out", "retriever"), E("llm", "cmp", "out", "llm"),
    # tools -> react
    E("calc", "react", "out", "tools"), E("sql", "react", "out", "tools"), E("py", "react", "out", "tools"),
    E("mem", "react", "out", "memory"), E("cmp", "react", "out", "retriever"),
    E("q", "react", "out", "query"), E("llm", "react", "out", "llm"),
    E("react", "struct", "answer", "text"), E("struct", "out_agent", "out", "in"),
    # rag answer + eval
    E("q", "ans", "out", "query"), E("cmp", "ans", "out", "retriever"), E("llm", "ans", "out", "llm"),
    E("q", "ev", "out", "query"), E("ans", "ev", "answer", "answer"), E("ans", "ev", "context", "context"),
    E("cmp", "evr", "out", "retriever"), E("q", "evr", "out", "query"),
    # agentic rag + crew + reflexion
    E("q", "ar", "out", "query"), E("cmp", "ar", "out", "retriever"), E("llm", "ar", "out", "llm"),
    E("q", "crew", "out", "query"), E("cmp", "crew", "out", "retriever"), E("llm", "crew", "out", "llm"),
    E("q", "rf", "out", "query"), E("pd", "rf", "out", "retriever"), E("llm", "rf", "out", "llm"),
    # multimodal
    E("img", "cap", "out", "image"), E("img", "vqa", "out", "image"), E("q2", "vqa", "out", "query"),
    E("img", "insp", "out", "image"), E("cap", "out_mm", "out", "in"),
    # responsible + final
    E("ar", "guard", "answer", "text"), E("guard", "out_main", "out", "in"),
]

graph = {"name": "⑦ Agentic-AI Command Center (ALL modules)",
         "description": "Flagship demo: every module wired into one system — parent-doc + hybrid + rerank + compression retrieval feeding a ReAct tool agent, RAG answerer, self-correcting Agentic-RAG, Reflexion, and a multi-agent crew, plus multimodal vision, dual evaluation, and a responsible-AI guard.",
         "nodes": nodes, "edges": edges}

# --- validate: every registered type used + engine run ---
used = {n["type"] for n in nodes}
missing = set(REGISTRY) - used
print("node types used:", len(used), "/", len(REGISTRY), "| missing:", sorted(missing) or "NONE")

ctx = RunContext(make_llm({}), "cc")
res = run_graph(graph, ctx)
print("failed nodes:", res["failed"] or "NONE", "| events:", len(res["events"]), "| llm_calls:", ctx.metrics["llm_calls"])
outs = [e for e in res["events"] if e["kind"] == "done"]
for e in outs:
    print("  OUTPUT", e["title"], "->", e["detail"][:80].replace("\n", " "))
assert not res["failed"], res["failed"]
assert not missing, f"unused node types: {missing}"

path = os.path.join(ROOT, "templates", "7_command_center.json")
json.dump(graph, open(path, "w", encoding="utf-8"), indent=2)
print("SAVED", path, "|", len(nodes), "nodes,", len(edges), "edges")
