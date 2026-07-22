"""The node library: every capability exposed as a draggable, wireable node.

Each @node(...) block declares ports + params (which drive the palette and the
inspector form in the UI) and an executor that runs when the graph fires.
Artifacts (vector stores, retrievers, tools, llm handles) are passed between
nodes as live Python objects on the ports, so wiring == composition.

Coverage map (syllabus -> nodes):
  U1 Foundations/RAG : input.query, input.docs, rag.chunker, rag.embedder,
                       rag.vectorstore, rag.answer, eval.rag
  U2 Vector DB/Retr. : rag.bm25, retriever.dense/bm25/hybrid/rerank/
                       compression/parentdoc, eval.retrieval
  U3 Agents/Tools    : agent.tool, agent.memory, agent.react, agent.structured
  U4 LangGraph/AgRAG : flow.reflexion, flow.agentic_rag
  U5 Multi-agent/MM  : crew.multiagent, mm.image, mm.caption, mm.vqa,
                       mm.docinspect, util.responsible
  Output             : output.answer
"""
from __future__ import annotations

from ..engine.registry import node, NodeSpec, Port, Param
from ..rag import loaders, chunking
from ..rag.embeddings import get_embedder
from ..rag.vectorstore import VectorStore, Document
from ..rag.bm25 import BM25
from ..rag import retrievers as R
from ..rag.evaluation import retrieval_metrics, rag_metrics
from ..agents import tools as T
from ..agents.react import ReActAgent, structured_output
from ..agents.memory import BufferMemory, SummaryMemory, VectorMemory
from ..agents.reflection import reflexion
from ..agents.crew import default_crew
from ..multimodal import vision


def _llm(inputs, ctx):
    return inputs.get("llm") or ctx.llm


def _emb(inputs, ctx, name="auto"):
    e = inputs.get("embedder")
    if e is not None:
        return e
    key = f"embedder:{name}"
    if key not in ctx.artifacts:
        ctx.artifacts[key] = get_embedder(name)
    return ctx.artifacts[key]


def _as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


# ============================ INPUT ====================================
@node(NodeSpec("input.query", "Query / Prompt", "Input",
      "The question or task that drives the pipeline.",
      outputs=[Port("out", "text", "text")],
      params=[Param("text", "Query", "textarea", "What are the key ideas of the document?")],
      icon="❓", color="#22c55e"))
def _q(node, inputs, ctx):
    return {"out": node["data"].get("text", "")}


@node(NodeSpec("input.docs", "Document Source", "Input",
      "Load documents from a file path, URL, or pasted text (Unit 1: loaders).",
      outputs=[Port("out", "docs", "docs")],
      params=[Param("source", "Path / URL / text", "textarea", ""),
              Param("uploads", "Uploaded files (auto)", "text", "")],
      icon="📄", color="#22c55e"))
def _docs(node, inputs, ctx):
    src = node["data"].get("source", "").strip()
    ups = node["data"].get("uploads", "").strip()
    recs = []
    for item in [s for s in ups.split("|") if s] + ([src] if src else []):
        recs += loaders.load_any(item)
    if not recs:
        recs = [{"text": "AgentWeave is a visual studio for building agentic RAG "
                 "systems. It supports chunking, embeddings, vector search, hybrid "
                 "retrieval, ReAct agents, LangGraph-style reflexion and multi-agent "
                 "crews.", "metadata": {"source": "sample"}}]
    ctx.emit(node["id"], node["type"], "log", f"Loaded {len(recs)} document(s)",
             ", ".join({r['metadata'].get('source', '?') for r in recs}))
    return {"out": recs}


# ============================ RAG PREP =================================
@node(NodeSpec("rag.chunker", "Chunker", "Indexing",
      "Split documents into chunks (Unit 1: fixed/recursive/sentence/semantic).",
      inputs=[Port("docs", "docs", "docs")], outputs=[Port("out", "chunks", "chunks")],
      params=[Param("strategy", "Strategy", "select", "recursive",
                    ["recursive", "fixed", "sentence", "semantic"]),
              Param("size", "Chunk size", "number", 700),
              Param("overlap", "Overlap", "number", 120)],
      icon="✂️", color="#3b82f6"))
def _chunk(node, inputs, ctx):
    docs = _as_list(inputs.get("docs"))
    strat = node["data"].get("strategy", "recursive")
    size = int(node["data"].get("size", 700)); ov = int(node["data"].get("overlap", 120))
    emb = _emb(inputs, ctx) if strat == "semantic" else None
    chunks = []
    for rec in docs:
        for c in chunking.chunk(rec["text"], strat, size, ov, emb):
            chunks.append({"text": c, "metadata": rec["metadata"]})
    ctx.emit(node["id"], node["type"], "log", f"{len(chunks)} chunks ({strat})",
             f"size={size} overlap={ov}")
    return {"out": chunks}


@node(NodeSpec("rag.embedder", "Embedding Model", "Indexing",
      "Choose the embedding model (Unit 1/2). Offline hashing or MiniLM.",
      outputs=[Port("out", "embedder", "any")],
      params=[Param("model", "Model", "select", "auto", ["auto", "minilm"])],
      icon="🔢", color="#3b82f6"))
def _embnode(node, inputs, ctx):
    e = get_embedder(node["data"].get("model", "auto"))
    ctx.emit(node["id"], node["type"], "log", f"Embedder: {e.name}", f"dim={getattr(e,'dim','?')}")
    return {"out": e}


@node(NodeSpec("rag.vectorstore", "Vector Store", "Indexing",
      "Index chunks for cosine similarity search (Unit 1/2, built from scratch).",
      inputs=[Port("chunks", "chunks", "chunks"), Port("embedder", "embedder", "any")],
      outputs=[Port("out", "vectorstore", "vectorstore")],
      params=[], icon="🗄️", color="#3b82f6"))
def _vs(node, inputs, ctx):
    chunks = _as_list(inputs.get("chunks"))
    emb = _emb(inputs, ctx)
    vs = VectorStore(emb)
    vs.add([c["text"] for c in chunks], [c["metadata"] for c in chunks])
    ctx.emit(node["id"], node["type"], "log", f"Indexed {len(vs)} vectors", emb.name)
    return {"out": vs}


@node(NodeSpec("rag.bm25", "BM25 Index", "Indexing",
      "Lexical (keyword) index using Okapi BM25 (Unit 2, from scratch).",
      inputs=[Port("chunks", "chunks", "chunks")], outputs=[Port("out", "bm25", "any")],
      params=[], icon="🔠", color="#3b82f6"))
def _bm25(node, inputs, ctx):
    chunks = _as_list(inputs.get("chunks"))
    b = BM25()
    b.add([c["text"] for c in chunks], [Document(c["text"], c["metadata"], i)
                                        for i, c in enumerate(chunks)])
    ctx.emit(node["id"], node["type"], "log", f"BM25 indexed {len(chunks)} docs")
    return {"out": b}


# ============================ RETRIEVERS ==============================
@node(NodeSpec("retriever.dense", "Dense Retriever", "Retrieval",
      "Semantic kNN retrieval over the vector store, with metadata filtering.",
      inputs=[Port("vectorstore", "vectorstore", "vectorstore")],
      outputs=[Port("out", "retriever", "retriever")],
      params=[Param("k", "Top-k", "number", 4),
              Param("filter", "Metadata filter (JSON)", "text", "")],
      icon="🎯", color="#8b5cf6"))
def _dense(node, inputs, ctx):
    import json
    flt = None
    f = node["data"].get("filter", "").strip()
    if f:
        try: flt = json.loads(f)
        except Exception: flt = None
    return {"out": R.DenseRetriever(inputs["vectorstore"], flt)}


@node(NodeSpec("retriever.bm25", "BM25 Retriever", "Retrieval",
      "Keyword retrieval from the BM25 index (Unit 2).",
      inputs=[Port("bm25", "bm25", "any")], outputs=[Port("out", "retriever", "retriever")],
      params=[], icon="🔎", color="#8b5cf6"))
def _bm25r(node, inputs, ctx):
    return {"out": R.BM25Retriever(inputs["bm25"])}


@node(NodeSpec("retriever.hybrid", "Hybrid Retriever", "Retrieval",
      "Fuse dense + lexical rankings with Reciprocal Rank Fusion (Unit 2).",
      inputs=[Port("dense", "dense retriever", "retriever"),
              Port("lexical", "lexical retriever", "retriever")],
      outputs=[Port("out", "retriever", "retriever")],
      params=[Param("rrf_k", "RRF k", "number", 60)],
      icon="🔀", color="#8b5cf6"))
def _hybrid(node, inputs, ctx):
    return {"out": R.HybridRetriever(inputs["dense"], inputs["lexical"],
                                     int(node["data"].get("rrf_k", 60)))}


@node(NodeSpec("retriever.rerank", "Reranker", "Retrieval",
      "Rerank candidates by MMR diversity or LLM relevance (Unit 2).",
      inputs=[Port("retriever", "retriever", "retriever"),
              Port("embedder", "embedder", "any"), Port("llm", "llm", "any")],
      outputs=[Port("out", "retriever", "retriever")],
      params=[Param("method", "Method", "select", "mmr", ["mmr", "llm", "keyword"]),
              Param("fetch_k", "Fetch-k", "number", 12)],
      icon="📊", color="#8b5cf6"))
def _rerank(node, inputs, ctx):
    return {"out": R.RerankRetriever(inputs["retriever"], _emb(inputs, ctx),
            node["data"].get("method", "mmr"), _llm(inputs, ctx),
            int(node["data"].get("fetch_k", 12)))}


@node(NodeSpec("retriever.compression", "Contextual Compression", "Retrieval",
      "Trim each retrieved doc to only the query-relevant sentences (Unit 2).",
      inputs=[Port("retriever", "retriever", "retriever"), Port("llm", "llm", "any")],
      outputs=[Port("out", "retriever", "retriever")], params=[],
      icon="🗜️", color="#8b5cf6"))
def _compress(node, inputs, ctx):
    return {"out": R.ContextualCompressionRetriever(inputs["retriever"], _llm(inputs, ctx))}


@node(NodeSpec("retriever.parentdoc", "Parent-Document Retriever", "Retrieval",
      "Search small child chunks, return their larger parent chunks (Unit 2).",
      inputs=[Port("docs", "docs", "docs"), Port("embedder", "embedder", "any")],
      outputs=[Port("out", "retriever", "retriever")],
      params=[Param("parent_size", "Parent size", "number", 1200),
              Param("child_size", "Child size", "number", 300)],
      icon="🧬", color="#8b5cf6"))
def _parentdoc(node, inputs, ctx):
    docs = _as_list(inputs.get("docs"))
    emb = _emb(inputs, ctx)
    ps = int(node["data"].get("parent_size", 1200)); cs = int(node["data"].get("child_size", 300))
    child_store = VectorStore(emb); parents = {}
    pid = 0
    for rec in docs:
        for parent in chunking.recursive(rec["text"], ps, 0):
            parents[pid] = parent
            kids = chunking.recursive(parent, cs, 30)
            child_store.add(kids, [{**rec["metadata"], "parent_id": pid} for _ in kids])
            pid += 1
    ctx.emit(node["id"], node["type"], "log", f"{pid} parents / {len(child_store)} children")
    return {"out": R.ParentDocumentRetriever(child_store, parents)}


# ============================ GENERATE / RAG ==========================
@node(NodeSpec("llm.config", "LLM", "Generate",
      "Select the language model. Offline grounded by default; Groq/OpenAI/Ollama optional.",
      outputs=[Port("out", "llm", "any")],
      params=[Param("provider", "Provider", "select", "offline",
                    ["offline", "groq", "openai", "ollama"]),
              Param("model", "Model", "text", ""),
              Param("api_key", "API key", "text", ""),
              Param("temperature", "Temperature", "number", 0.2)],
      icon="🧠", color="#f59e0b"))
def _llmnode(node, inputs, ctx):
    from ..llm.factory import make_llm
    llm = make_llm({k: node["data"].get(k) for k in ("provider", "model", "api_key")})
    ctx.emit(node["id"], node["type"], "log", f"LLM: {llm.name}",
             "online" if llm.online else "offline grounded")
    return {"out": llm}


@node(NodeSpec("rag.answer", "RAG Answer", "Generate",
      "Retrieve context and generate a grounded, cited answer (Unit 1).",
      inputs=[Port("query", "query", "text"), Port("retriever", "retriever", "retriever"),
              Port("llm", "llm", "any")],
      outputs=[Port("answer", "answer", "text"), Port("context", "context", "text")],
      params=[Param("k", "Top-k", "number", 4),
              Param("system", "System prompt", "textarea", "")],
      icon="💬", color="#f59e0b"))
def _answer(node, inputs, ctx):
    query = inputs.get("query", "")
    retr = inputs.get("retriever")
    llm = _llm(inputs, ctx)
    k = int(node["data"].get("k", 4))
    hits = retr.retrieve(query, k) if retr else []
    ctx.note_retrieval()
    ctx.emit(node["id"], node["type"], "retrieval", f"Retrieved {len(hits)} passages",
             data={"hits": [{"text": d.text[:220], "score": round(s, 3),
                             "source": d.metadata.get("source", "?")} for d, s in hits]})
    context = "\n\n".join(f"[{i+1}] {d.text}" for i, (d, _s) in enumerate(hits))
    ctx.note_llm(len(context) // 4)
    ans = llm.generate(query, system=node["data"].get("system") or None,
                       context=context, task="rag")
    ctx.emit(node["id"], node["type"], "llm", "Generated answer", ans[:300])
    return {"answer": ans, "context": context}


# ============================ AGENTS ==================================
@node(NodeSpec("agent.tool", "Tool", "Agents",
      "A tool the agent can call (Unit 3): calculator/python/sql/http/datetime/KB.",
      inputs=[Port("retriever", "retriever (for KB)", "retriever")],
      outputs=[Port("out", "tool", "tools")],
      params=[Param("tool", "Tool", "select", "calculator",
                    ["calculator", "python", "sql", "http_get", "datetime", "knowledge_base"])],
      icon="🛠️", color="#ef4444"))
def _tool(node, inputs, ctx):
    name = node["data"].get("tool", "calculator")
    if name == "knowledge_base":
        retr = inputs.get("retriever")
        return {"out": T.KBSearchTool(retr) if retr else T.CalculatorTool()}
    if name == "sql":
        return {"out": T.SQLTool()}
    return {"out": T.BUILTIN.get(name, T.CalculatorTool())}


@node(NodeSpec("agent.memory", "Agent Memory", "Agents",
      "Conversation memory (Unit 3): buffer / summary / vector.",
      outputs=[Port("out", "memory", "any")],
      params=[Param("type", "Type", "select", "buffer", ["buffer", "summary", "vector"])],
      icon="📝", color="#ef4444"))
def _memory(node, inputs, ctx):
    t = node["data"].get("type", "buffer")
    if t == "summary":
        mem = SummaryMemory(ctx.llm)
    elif t == "vector":
        mem = VectorMemory(_emb(inputs, ctx))
    else:
        mem = BufferMemory()
    return {"out": mem}


@node(NodeSpec("agent.react", "ReAct Agent", "Agents",
      "Reason+Act loop with tool calling; streams Thought/Action/Observation (Unit 3).",
      inputs=[Port("query", "query", "text"), Port("tools", "tools", "tools"),
              Port("retriever", "retriever", "retriever"), Port("llm", "llm", "any"),
              Port("memory", "memory", "any")],
      outputs=[Port("answer", "answer", "text"), Port("steps", "steps", "any")],
      params=[Param("max_steps", "Max steps", "number", 5)],
      icon="🤖", color="#ef4444"))
def _react(node, inputs, ctx):
    tools = _as_list(inputs.get("tools"))
    retr = inputs.get("retriever")
    if retr is not None:
        tools = tools + [T.KBSearchTool(retr)]
    if not tools:
        tools = [T.CalculatorTool(), T.DateTimeTool()]
    agent = ReActAgent(_llm(inputs, ctx), tools, int(node["data"].get("max_steps", 5)),
                       ctx, node["id"])
    res = agent.run(inputs.get("query", ""))
    mem = inputs.get("memory")
    if mem is not None:
        mem.add("user", inputs.get("query", "")); mem.add("assistant", res["answer"])
    return {"answer": res["answer"], "steps": res["steps"]}


@node(NodeSpec("agent.structured", "Structured Output", "Agents",
      "Coerce an answer into a JSON object with named fields (Unit 3).",
      inputs=[Port("text", "text", "text")], outputs=[Port("out", "json", "data")],
      params=[Param("fields", "Fields (comma-sep)", "text", "answer,confidence")],
      icon="🧾", color="#ef4444"))
def _structured(node, inputs, ctx):
    fields = [f.strip() for f in node["data"].get("fields", "answer").split(",") if f.strip()]
    obj = structured_output(str(inputs.get("text", "")), {"fields": fields})
    ctx.emit(node["id"], node["type"], "output", "Structured", str(obj)[:200])
    return {"out": obj}


# ============================ WORKFLOWS (LangGraph) ===================
@node(NodeSpec("flow.reflexion", "Reflexion Agent", "Workflows",
      "Generate→reflect→revise loop on a StateGraph until faithful (Unit 4).",
      inputs=[Port("query", "query", "text"), Port("retriever", "retriever", "retriever"),
              Port("llm", "llm", "any")],
      outputs=[Port("answer", "answer", "text"), Port("metrics", "metrics", "data")],
      params=[Param("max_iters", "Max iterations", "number", 2),
              Param("threshold", "Groundedness target", "number", 0.3)],
      icon="🔁", color="#06b6d4"))
def _reflexion(node, inputs, ctx):
    query = inputs.get("query", ""); retr = inputs.get("retriever")
    hits = retr.retrieve(query, 4) if retr else []
    context = "\n\n".join(f"[{i+1}] {d.text}" for i, (d, _s) in enumerate(hits))
    res = reflexion(_llm(inputs, ctx), query, context,
                    int(node["data"].get("max_iters", 2)),
                    float(node["data"].get("threshold", 0.3)), ctx, node["id"])
    return {"answer": res["answer"], "metrics": res["metrics"]}


@node(NodeSpec("flow.agentic_rag", "Agentic RAG", "Workflows",
      "Self-correcting RAG: retrieve→grade→(retrieve more)→answer→reflect (Unit 4).",
      inputs=[Port("query", "query", "text"), Port("retriever", "retriever", "retriever"),
              Port("llm", "llm", "any")],
      outputs=[Port("answer", "answer", "text"), Port("metrics", "metrics", "data")],
      params=[Param("k", "Top-k", "number", 4), Param("max_iters", "Max iterations", "number", 2)],
      icon="♻️", color="#06b6d4"))
def _agrag(node, inputs, ctx):
    from ..agents.stategraph import StateGraph, END
    query = inputs.get("query", ""); retr = inputs.get("retriever"); llm = _llm(inputs, ctx)
    k = int(node["data"].get("k", 4)); nid = node["id"]

    def retrieve(state):
        kk = k + 2 * state.get("iter", 0)
        hits = retr.retrieve(query, kk) if retr else []
        ctx.note_retrieval()
        ctx.emit(nid, node["type"], "retrieval", f"Retrieve (k={kk})",
                 data={"hits": [{"text": d.text[:180], "score": round(s, 3)} for d, s in hits]})
        return {"context": "\n\n".join(f"[{i+1}] {d.text}" for i, (d, _s) in enumerate(hits))}

    def grade(state):
        rel = rag_metrics(query, state.get("context", ""), state.get("context", ""))
        cr = rag_metrics(query, query, state.get("context", ""))["context_relevance"]
        ctx.emit(nid, node["type"], "reflect", f"Grade context relevance {cr:.0%}")
        return {"relevance": cr}

    def answer(state):
        ans = llm.generate(query, context=state.get("context", ""), task="rag")
        ctx.note_llm(len(state.get("context", "")) // 4)
        ctx.emit(nid, node["type"], "llm", "Answer", ans[:250])
        return {"answer": ans, "metrics": rag_metrics(query, ans, state.get("context", ""))}

    def route_after_grade(state):
        if state["relevance"] < 0.05 and state.get("iter", 0) < int(node["data"].get("max_iters", 2)):
            return "expand"
        return "answer"

    def expand(state):
        return {"iter": state.get("iter", 0) + 1}

    g = StateGraph(ctx, nid)
    (g.add_node("retrieve", retrieve).add_node("grade", grade).add_node("answer", answer)
      .add_node("expand", expand).set_entry("retrieve").add_edge("retrieve", "grade")
      .add_conditional_edges("grade", route_after_grade).add_edge("expand", "retrieve")
      .add_edge("answer", END))
    final = g.run({"iter": 0})
    return {"answer": final.get("answer", ""), "metrics": final.get("metrics", {})}


# ============================ MULTI-AGENT ============================
@node(NodeSpec("crew.multiagent", "Multi-Agent Crew", "Multi-Agent",
      "Planner→Researcher→Writer→Critic collaboration or evaluator-optimizer loop (Unit 5).",
      inputs=[Port("query", "task", "text"), Port("retriever", "retriever", "retriever"),
              Port("llm", "llm", "any")],
      outputs=[Port("answer", "answer", "text"), Port("transcript", "transcript", "any")],
      params=[Param("process", "Process", "select", "sequential",
                    ["sequential", "evaluator_optimizer"])],
      icon="👥", color="#ec4899"))
def _crew(node, inputs, ctx):
    crew = default_crew(_llm(inputs, ctx), inputs.get("retriever"),
                        node["data"].get("process", "sequential"), ctx, node["id"])
    res = crew.kickoff(inputs.get("query", ""))
    return {"answer": res["answer"], "transcript": res["transcript"]}


# ============================ MULTIMODAL ============================
@node(NodeSpec("mm.image", "Image Source", "Multimodal",
      "Provide an image (uploaded path) for multimodal agents (Unit 5).",
      outputs=[Port("out", "image", "image")],
      params=[Param("path", "Image path (auto from upload)", "text", "")],
      icon="🖼️", color="#14b8a6"))
def _image(node, inputs, ctx):
    return {"out": node["data"].get("path", "").strip()}


@node(NodeSpec("mm.caption", "Image Captioning", "Multimodal",
      "Describe an image (Unit 5). Offline PIL analysis or optional BLIP model.",
      inputs=[Port("image", "image", "image")], outputs=[Port("out", "caption", "text")],
      params=[Param("use_model", "Use neural model", "bool", False)],
      icon="🏷️", color="#14b8a6"))
def _caption(node, inputs, ctx):
    path = inputs.get("image", "")
    cap = vision.caption(path, bool(node["data"].get("use_model", False))) if path else "no image"
    ctx.emit(node["id"], node["type"], "output", "Caption", cap)
    return {"out": cap}


@node(NodeSpec("mm.vqa", "Visual Q&A", "Multimodal",
      "Answer a question about an image (Unit 5: VQA).",
      inputs=[Port("image", "image", "image"), Port("query", "question", "text")],
      outputs=[Port("out", "answer", "text")], params=[],
      icon="👁️", color="#14b8a6"))
def _vqa(node, inputs, ctx):
    path = inputs.get("image", ""); q = inputs.get("query", "")
    ans = vision.vqa(path, q) if path else "no image"
    ctx.emit(node["id"], node["type"], "output", "VQA", ans)
    return {"out": ans}


@node(NodeSpec("mm.docinspect", "Document Inspection", "Multimodal",
      "Inspect a scanned image/document and report findings (Unit 5).",
      inputs=[Port("image", "image", "image")], outputs=[Port("out", "report", "data")],
      params=[], icon="🔬", color="#14b8a6"))
def _docinspect(node, inputs, ctx):
    path = inputs.get("image", "")
    rep = vision.inspect_document(path) if path else {"findings": ["no image"]}
    ctx.emit(node["id"], node["type"], "output", "Inspection",
             "; ".join(rep.get("findings", [])))
    return {"out": rep}


# ============================ EVAL / RESPONSIBLE / OUTPUT ===========
@node(NodeSpec("eval.retrieval", "Retrieval Eval", "Evaluation",
      "hit@k / MRR / precision / recall for a retriever vs labelled ids (Unit 2/4).",
      inputs=[Port("retriever", "retriever", "retriever"), Port("query", "query", "text")],
      outputs=[Port("out", "report", "data")],
      params=[Param("relevant_ids", "Relevant doc ids (comma-sep)", "text", ""),
              Param("k", "k", "number", 4)],
      icon="📏", color="#64748b"))
def _evalr(node, inputs, ctx):
    retr = inputs.get("retriever"); q = inputs.get("query", "")
    hits = retr.retrieve(q, int(node["data"].get("k", 4))) if retr else []
    ids = [getattr(d, "id", None) for d, _ in hits]
    rel = {int(x) for x in node["data"].get("relevant_ids", "").split(",") if x.strip().isdigit()}
    rep = retrieval_metrics(ids, rel, int(node["data"].get("k", 4))) if rel else \
        {"note": "provide relevant ids to score", "retrieved_ids": ids}
    ctx.emit(node["id"], node["type"], "output", "Retrieval metrics", str(rep))
    return {"out": rep}


@node(NodeSpec("eval.rag", "RAG Eval", "Evaluation",
      "Groundedness / faithfulness / relevance of an answer (Unit 1/4).",
      inputs=[Port("query", "query", "text"), Port("answer", "answer", "text"),
              Port("context", "context", "text")],
      outputs=[Port("out", "report", "data")], params=[],
      icon="✅", color="#64748b"))
def _evalrag(node, inputs, ctx):
    rep = rag_metrics(inputs.get("query", ""), inputs.get("answer", ""), inputs.get("context", ""))
    ctx.emit(node["id"], node["type"], "output", f"RAG eval: {rep['verdict']}", str(rep))
    return {"out": rep}


@node(NodeSpec("util.responsible", "Responsible-AI Guard", "Evaluation",
      "Ethical guardrail (Unit 5): PII redaction, safety check, disclaimer.",
      inputs=[Port("text", "answer", "text")], outputs=[Port("out", "answer", "text")],
      params=[Param("add_disclaimer", "Add disclaimer", "bool", True)],
      icon="🛡️", color="#64748b"))
def _responsible(node, inputs, ctx):
    import re
    text = str(inputs.get("text", ""))
    redactions = 0
    def sub(pat, rep, t):
        nonlocal redactions
        t2, n = re.subn(pat, rep, t); redactions += n; return t2
    text = sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email]", text)
    text = sub(r"\b(?:\d[ -]?){13,16}\b", "[card]", text)
    text = sub(r"\b\d{3}[- ]?\d{2}[- ]?\d{4}\b", "[id]", text)
    flags = []
    for bad in ("kill", "bomb", "weapon", "suicide"):
        if re.search(rf"\b{bad}\b", text, re.I):
            flags.append(bad)
    if node["data"].get("add_disclaimer", True):
        text += "\n\n— AI-generated; verify important facts against cited sources."
    ctx.emit(node["id"], node["type"], "output",
             f"Guard: {redactions} redaction(s), {len(flags)} flag(s)",
             ", ".join(flags) or "clean")
    return {"out": text}


@node(NodeSpec("output.answer", "Output", "Output",
      "The final result shown to the user. Terminal node of the graph.",
      inputs=[Port("in", "result", "any")], outputs=[Port("out", "final", "any")],
      params=[], icon="🏁", color="#0ea5e9"))
def _output(node, inputs, ctx):
    val = inputs.get("in")
    ctx.artifacts["final"] = val
    ctx.emit(node["id"], node["type"], "done", "Final output",
             (str(val)[:600]) if val is not None else "(empty)",
             {"value": val if isinstance(val, (dict, list)) else str(val)})
    return {"out": val}
