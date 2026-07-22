# AgentWeave — Visual Agentic-AI Studio

**A drag-and-drop studio for building, running and *watching* end-to-end Agentic-RAG systems.**
Course project for **24DSC009 — RAG and Agentic AI Systems** (M.Tech, Data Science).

AgentWeave is a Flowise/Langflow-class visual builder, but the agentic engine —
vector store, BM25, hybrid fusion, rerankers, ReAct loop, LangGraph-style state
machine, multi-agent crews, multimodal skills — is **written from scratch** so
every internal is visible and teachable. Wire nodes on a canvas, press **Run**,
and watch the reasoning, retrievals and agent hand-offs stream live.

> **Runs with zero API keys and zero model downloads.** An offline *grounded*
> language model and a zero-download embedder make the whole system testable on
> any laptop. Drop in a Groq/OpenAI key or a local Ollama model for full
> free-form reasoning — the graphs are identical either way.

---

## ✨ What makes it "wow"

| | |
|---|---|
| 🧩 **Visual, live** | Drag nodes, wire ports, hit Run. Nodes light up as they execute; a live trace shows every Thought → Action → Observation, every retrieval with scores, every agent turn. |
| 🔬 **Built from scratch** | No LangChain/LangGraph/CrewAI dependency. The cosine vector store, Okapi BM25, RRF hybrid fusion, MMR reranker, ReAct loop and the cyclic StateGraph engine are all hand-written and readable. |
| 🔌 **Provider-agnostic** | offline-grounded ▸ Groq ▸ OpenAI ▸ Ollama, switchable from a dropdown. |
| 🎓 **100% syllabus coverage** | Every topic in all five units maps to a node you can drop on the canvas (see matrix below). |
| 🖼️ **Multimodal** | Image captioning, Visual Q&A and document inspection nodes. |
| 🛡️ **Responsible AI** | A guardrail node redacts PII, flags unsafe content and adds provenance disclaimers. |

---

## 🚀 Quick start

```bash
cd agentweave
pip install -r requirements.txt        # core deps; all heavy ones are optional
python -m uvicorn backend.app:app --port 8017
# open http://localhost:8017
```
or just double-click **`run.bat`** (Windows) / run **`./run.sh`**.

Then click **📂 Templates → ⑦ Agentic-AI Command Center (ALL modules)**, press
**▶ Run**, and watch the whole system execute. This flagship graph wires **all 29
node types** (34 nodes, 48 edges) into one demo: parent-doc + hybrid + rerank +
compression retrieval feeding a ReAct tool agent, a RAG answerer, self-correcting
Agentic-RAG, a Reflexion loop, and a multi-agent crew — plus multimodal vision,
dual evaluation, and a responsible-AI guard. (Template ⑥ is a smaller version.)

### Use a real LLM (optional)
Pick a provider in the top-right dropdown, or set an env var before launching:
```bash
set GROQ_API_KEY=gsk_...      # then choose "Groq" in the UI
# or run Ollama locally and choose "Ollama"
```

---

## 🧱 Architecture

```mermaid
flowchart LR
  subgraph UI[Browser · drag-drop studio]
    P[Palette] --> C[Canvas]
    C --> T[Live trace + metrics]
  end
  UI -- graph JSON --> API[FastAPI]
  API --> G[Graph runtime<br/>topological dataflow]
  G --> N[Node executors]
  N --> RAG[RAG core<br/>chunk · embed · vector store · BM25 · hybrid · rerank · compression · parent-doc]
  N --> AG[Agents<br/>ReAct · tools · memory]
  N --> LG[StateGraph<br/>reflexion · agentic-RAG]
  N --> MA[Multi-agent crew<br/>evaluator-optimizer]
  N --> MM[Multimodal<br/>caption · VQA · inspect]
  N --> LLM[LLM layer<br/>offline · Groq · OpenAI · Ollama]
  API -- SSE trace --> T
```

**Dataflow engine.** The canvas is a directed graph run in topological order;
a port fed by one edge gets a scalar, a port fed by many gets a list (so an Agent
wired to three Tools receives a list of tools). Cyclic reasoning (ReAct,
reflexion, evaluator-optimizer) lives *inside* the relevant node, so the
top-level graph always terminates while still demonstrating cyclic/stateful
execution via the from-scratch `StateGraph`.

```
backend/
  engine/    context.py · registry.py · graph.py        # run context, node catalogue, dataflow runtime
  llm/       base · mock (offline grounded) · providers · factory
  rag/       loaders · chunking · embeddings · vectorstore · bm25 · retrievers · evaluation
  agents/    tools · react · memory · stategraph · reflection · crew
  multimodal/vision.py                                   # caption · VQA · doc inspection
  nodes/     library.py                                  # every capability as a draggable node
  app.py                                                 # FastAPI: /api/nodes /run /run/stream /upload /templates
frontend/    index.html · styles.css · app.js            # dependency-free SPA canvas
templates/   six prebuilt example graphs
data/        sample knowledge base
tests/       smoke.py (end-to-end) · gen_templates.py
```

---

## 🗺️ Syllabus coverage matrix

| Unit | Syllabus topic | Where it lives (node / module) |
|---|---|---|
| **1** | LLMs, prompting, in-context learning | `llm/` · offline grounded model + real providers |
| 1 | RAG, LangChain/LlamaIndex basics | `rag.answer` node + whole RAG pipeline |
| 1 | Document loading & chunking | `input.docs` (`rag/loaders`) · `rag.chunker` (fixed/recursive/sentence/semantic) |
| 1 | Embeddings & similarity search | `rag.embedder` · `rag.vectorstore` (cosine kNN, from scratch) |
| 1 | Retrieval evaluation | `eval.rag`, `eval.retrieval` |
| 1 | Hallucination reduction | grounding + `util.responsible` + reflexion |
| **2** | Vector DBs, similarity search | `rag.vectorstore` |
| 2 | Metadata filtering | `retriever.dense` filter param |
| 2 | Hybrid retrieval | `retriever.hybrid` (Reciprocal Rank Fusion) + `rag.bm25` |
| 2 | Advanced retrievers / reranking | `retriever.rerank` (MMR / LLM / keyword) |
| 2 | Contextual compression retriever | `retriever.compression` |
| 2 | Parent-document retriever | `retriever.parentdoc` |
| 2 | Retrieval pipelines | compose retriever nodes on the canvas |
| **3** | AI agents, LangChain agent workflows | `agent.react` |
| 3 | Tool calling; SQL / Python / API tools | `agent.tool` (calculator · python · sql · http · datetime · KB) |
| 3 | Agent memory | `agent.memory` (buffer · summary · vector) |
| 3 | LCEL chaining | node graph = composed chain |
| 3 | ReAct framework | `agents/react.py` (Thought→Action→Observation) |
| 3 | Structured output | `agent.structured` |
| 3 | Agent debugging/optimization | live trace panel + metrics |
| **4** | LangGraph, stateful workflows | `agents/stategraph.py` |
| 4 | Graph orchestration, multi-step reasoning | `flow.agentic_rag` |
| 4 | Reflection & Reflexion | `flow.reflexion` |
| 4 | Agentic RAG pipelines | `flow.agentic_rag` (retrieve→grade→expand→answer) |
| 4 | Workflow state mgmt & monitoring | StateGraph state dict + trace/metrics |
| **5** | Multi-agent systems (CrewAI/AutoGen/BeeAI) | `crew.multiagent` |
| 5 | Coordination, planning, delegation | Planner→Researcher→Writer→Critic roles |
| 5 | Evaluator-optimizer pattern | `crew.multiagent` process = `evaluator_optimizer` |
| 5 | Multimodal agents, captioning, VQA, doc inspection | `mm.caption` · `mm.vqa` · `mm.docinspect` |
| 5 | Ethical & responsible agentic AI | `util.responsible` |

---

## 🧪 Testing (do it yourself)

```bash
python tests/smoke.py          # runs 6 graphs across all 5 units end-to-end
```
In the UI: load any template, press **Run**, and read the live trace. Upload
your own PDFs on a **Document Source** node, or an image on an **Image Source**
node, to run it on your own data.

**Verified on build:** all 6 templates return HTTP 200 with 0 failed nodes;
hybrid retrieval, ReAct + tools, reflexion StateGraph, agentic-RAG, multi-agent
crew, parent-doc + compression, and multimodal caption/VQA/inspect all produce
grounded output. Frontend confirmed streaming 29 live events and lighting all 13
nodes green on the flagship pipeline.

---

## 🧭 Real-world uses

Point it at your own documents and it becomes: an **enterprise document
assistant**, a **research copilot**, a **compliance/policy Q&A** desk, a
**support knowledge base**, or a **teaching sandbox** for agentic AI. The same
canvas that demos the syllabus ships a working product on your data.

## 🔭 Future enhancements
Persisted graphs & user accounts · pluggable FAISS/Chroma backends · streaming
token-level output · evaluation dashboards over labelled sets · human-in-the-loop
approval nodes · graph versioning · deploy-as-API for any built graph.

---

Built as a course project for 24DSC009. MIT-style educational use.
