"""Generate the project presentation deck (PPTX)."""
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "AgentWeave_Presentation.pptx")
BG = RGBColor(0x0B, 0x10, 0x20); PANEL = RGBColor(0x14, 0x1D, 0x33)
INK = RGBColor(0xE6, 0xEC, 0xFF); DIM = RGBColor(0x9F, 0xB0, 0xD6)
GOLD = RGBColor(0xF5, 0xC5, 0x42); CYAN = RGBColor(0x22, 0xD3, 0xEE); ACC = RGBColor(0x7C, 0x8B, 0xFF)
W, H = Inches(13.333), Inches(7.5)

prs = Presentation(); prs.slide_width = W; prs.slide_height = H
blank = prs.slide_layouts[6]


def slide(bg=BG):
    s = prs.slides.add_slide(blank)
    r = s.shapes.add_shape(1, 0, 0, W, H); r.fill.solid(); r.fill.fore_color.rgb = bg
    r.line.fill.background(); r.shadow.inherit = False
    s.shapes._spTree.remove(r._element); s.shapes._spTree.insert(2, r._element)
    return s


def box(s, x, y, w, h, fill=None, line=None):
    sh = s.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill: sh.fill.solid(); sh.fill.fore_color.rgb = fill
    else: sh.fill.background()
    if line: sh.line.color.rgb = line; sh.line.width = Pt(1)
    else: sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def text(s, x, y, w, h, runs, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT, sp=4):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame
    tf.word_wrap = True
    items = runs if isinstance(runs, list) else [runs]
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(sp)
        if isinstance(it, tuple): t, c, b, sz = it
        else: t, c, b, sz = it, color, bold, size
        r = p.add_run(); r.text = t; f = r.font
        f.size = Pt(sz); f.bold = b; f.color.rgb = c; f.name = "Segoe UI"
    return tb


def title_slide():
    s = slide()
    box(s, 0, 2.7, 13.333, 0.06, fill=GOLD)
    text(s, 0.9, 1.7, 11.5, 1.2, [("AgentWeave", INK, True, 60)], align=PP_ALIGN.LEFT)
    text(s, 0.95, 2.85, 11.5, 0.8, [("Visual Agentic-AI Studio — drag-drop, run, and watch agentic-RAG systems", CYAN, False, 22)])
    text(s, 0.95, 3.7, 11.5, 1.6, [
        ("End-to-end RAG · Vector Databases · Intelligent Agents · Multi-Agent Workflows · Multimodal", DIM, False, 16),
        ("Built from scratch · Runs with zero API keys · 100% syllabus coverage", GOLD, True, 16)])
    text(s, 0.95, 6.4, 11.5, 0.6, [("24DSC009 — RAG and Agentic AI Systems  ·  M.Tech, Data Science", DIM, False, 14)])


def header(s, kicker, ttl):
    text(s, 0.7, 0.45, 12, 0.5, [(kicker, GOLD, True, 14)])
    text(s, 0.7, 0.85, 12, 0.8, [(ttl, INK, True, 30)])
    box(s, 0.72, 1.55, 2.2, 0.05, fill=CYAN)


def bullets(s, x, y, w, items, size=17, gap=10):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(5)); tf = tb.text_frame; tf.word_wrap = True
    for i, (t, c) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.space_after = Pt(gap)
        r = p.add_run(); r.text = "▸ " + t; r.font.size = Pt(size); r.font.color.rgb = c; r.font.name = "Segoe UI"


def card(s, x, y, w, h, title, body, tc=CYAN):
    box(s, x, y, w, h, fill=PANEL, line=RGBColor(0x24, 0x30, 0x49))
    text(s, x + 0.25, y + 0.18, w - 0.5, 0.5, [(title, tc, True, 16)])
    text(s, x + 0.25, y + 0.72, w - 0.5, h - 0.9, [(body, DIM, False, 13)])


# 1 title
title_slide()

# 2 problem
s = slide(); header(s, "THE PROBLEM", "Agentic-RAG is powerful but opaque")
bullets(s, 0.8, 1.9, 11.6, [
    ("Real agentic systems glue together 10+ parts: loaders, chunkers, embedders, vector stores, hybrid retrievers, rerankers, tool-calling agents, state machines, multi-agent crews.", INK),
    ("Frameworks hide the internals — great for shipping, poor for learning and debugging.", DIM),
    ("Assembling a new pipeline is slow, code-heavy, and hard to observe while it runs.", DIM)])
card(s, 0.8, 4.7, 5.7, 2.1, "What students need", "To SEE how retrieval, reasoning and agent hand-offs actually work — live, on real data.", GOLD)
card(s, 6.9, 4.7, 5.6, 2.1, "What builders need", "To assemble and test an agentic-RAG pipeline in minutes, then run it on their own documents.", CYAN)

# 3 solution
s = slide(); header(s, "THE SOLUTION", "One canvas. Every concept. Live.")
bullets(s, 0.8, 1.9, 11.6, [
    ("Drag nodes from a palette, wire their ports, press Run — nodes light up as they execute.", INK),
    ("A live trace streams every Thought → Action → Observation, each retrieval with similarity scores, every agent turn.", INK),
    ("The engine — vector store, BM25, RRF, MMR, ReAct, LangGraph-style StateGraph, crews, multimodal — is written FROM SCRATCH and readable.", GOLD),
    ("Offline grounded model + zero-download embedder → runs on any laptop with no keys. Groq/OpenAI/Ollama drop in unchanged.", CYAN)])

# 4 architecture
s = slide(); header(s, "ARCHITECTURE", "Dataflow engine + streaming trace")
row = ["Browser\ndrag-drop canvas", "FastAPI\n/api/run · SSE", "Graph runtime\ntopological dataflow", "Node executors\n28 node types"]
for i, t in enumerate(row):
    card(s, 0.8 + i*3.05, 2.0, 2.8, 1.3, t.split("\n")[0], t.split("\n")[1], CYAN)
low = ["RAG core\nchunk·embed·vecstore·BM25·hybrid·rerank·compress·parent", "Agents\nReAct·tools·memory",
       "StateGraph\nreflexion·agentic-RAG", "Multi-agent\ncrew·evaluator-optimizer", "Multimodal\ncaption·VQA·inspect"]
for i, t in enumerate(low):
    card(s, 0.8 + i*2.45, 3.7, 2.25, 1.7, t.split("\n")[0], t.split("\n")[1], GOLD)
text(s, 0.8, 5.7, 11.8, 1.2, [
    ("One wiring rule: single edge → scalar, many edges → list (an Agent wired to 3 Tools gets a list of tools).", DIM, False, 14),
    ("Cyclic reasoning lives inside nodes; the top-level graph is a terminating DAG with per-node fault isolation.", DIM, False, 14)])

# 5 coverage
s = slide(); header(s, "SYLLABUS COVERAGE", "All five units → draggable nodes")
units = [
    ("Unit 1 · Foundations & RAG", "loaders · chunker (4 strategies) · embedder · vector store · rag.answer · eval"),
    ("Unit 2 · Vector DBs & Retrievers", "BM25 · dense · hybrid (RRF) · rerank (MMR/LLM) · compression · parent-document"),
    ("Unit 3 · Agents & Tool Calling", "ReAct agent · tools (calc/python/sql/http/KB) · memory · structured output"),
    ("Unit 4 · LangGraph & Agentic RAG", "StateGraph · reflexion · agentic-RAG (retrieve→grade→expand→answer)"),
    ("Unit 5 · Multi-Agent & Multimodal", "crew (evaluator-optimizer) · caption · VQA · doc inspection · responsible-AI"),
]
for i, (t, b) in enumerate(units):
    y = 1.9 + i*1.02
    card(s, 0.8, y, 11.7, 0.92, t, b, CYAN if i % 2 == 0 else GOLD)

# 6 from scratch
s = slide(); header(s, "WHY IT IMPRESSES", "Built from scratch — internals visible")
bullets(s, 0.8, 1.9, 11.6, [
    ("Cosine-kNN vector store & Okapi BM25 — hand-written, not imported.", INK),
    ("Reciprocal Rank Fusion for hybrid retrieval; Maximal Marginal Relevance for rerank diversity.", INK),
    ("A real ReAct loop and a cyclic StateGraph (conditional edges + bounded cycles) — the LangGraph pattern, from first principles.", GOLD),
    ("Evaluator-optimizer multi-agent crew; PIL-based multimodal analysis; responsible-AI guardrails.", CYAN),
    ("No LangChain/LangGraph/CrewAI runtime dependency → version-proof and fully inspectable.", DIM)])

# 7 results
s = slide(); header(s, "EVALUATION", "It runs — and we measured it")
cards = [
    ("6 / 6 pipelines", "All prebuilt graphs execute with 0 failed nodes (HTTP 200).", GOLD),
    ("29 live events", "Flagship 13-node pipeline streamed 29 trace events; every node green.", CYAN),
    ("Grounded answers", "RAG-eval reports groundedness + PASS/REVIEW faithfulness per answer.", ACC),
    ("Retrieval quality", "Hybrid RRF ranks the correct passage #1; MMR diversifies results.", GOLD),
    ("Multimodal ✓", "Caption + VQA (‘dominant colour = blue’) + inspection all correct.", CYAN),
    ("Responsible AI ✓", "Redacts email/card/ID, flags unsafe terms, adds provenance note.", ACC),
]
for i, (t, b, c) in enumerate(cards):
    card(s, 0.8 + (i % 3)*3.95, 2.0 + (i//3)*2.35, 3.7, 2.1, t, b, c)

# 8 real world + run
s = slide(); header(s, "REAL-WORLD USE & HOW TO RUN", "A product, not just a demo")
bullets(s, 0.8, 1.9, 7.4, [
    ("Point it at your PDFs → enterprise document assistant, research copilot, policy/compliance Q&A, support KB.", INK),
    ("Upload images → multimodal inspection.", DIM),
    ("Future: FAISS/pgvector backends, token streaming, eval dashboards, human-in-the-loop, deploy-graph-as-API.", DIM)])
card(s, 8.5, 1.9, 4.0, 2.6, "Run it in 30 seconds",
     "pip install -r requirements.txt\npython -m uvicorn backend.app:app --port 8017\n→ open http://localhost:8017\n→ Templates ▸ ⑥ Grand Pipeline ▸ Run", GOLD)
text(s, 0.8, 6.4, 11.8, 0.6, [("Deliverables: source (GitHub-ready) · README · this report · six runnable templates · smoke tests", CYAN, True, 15)])

prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides._sldIdLst))
