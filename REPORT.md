# Final Report — AgentWeave: A Visual Agentic-AI Studio
**Course:** 24DSC009 — RAG and Agentic AI Systems (M.Tech, Data Science)
**Deliverable:** End-to-end Agentic-AI application (project component, 60 hrs)

---

## 1. Problem statement
Building agentic-RAG systems today means gluing together many moving parts —
loaders, chunkers, embedders, vector stores, hybrid retrievers, rerankers, tool-
calling agents, stateful workflows and multi-agent crews. For learners the parts
are hidden behind framework abstractions, and for practitioners assembling a new
pipeline is slow and opaque. **AgentWeave** solves both: a drag-and-drop studio
where every component is a node you wire on a canvas and run, with the reasoning,
retrievals and agent hand-offs streamed live — and where the engine is written
from scratch so the internals are inspectable rather than magical.

## 2. Objectives (mapped to course outcomes)
- **CO1** Foundational GenAI/RAG app — visual RAG pipeline with grounding & eval.
- **CO2** RAG with vector DBs and advanced retrievers — dense, BM25, hybrid RRF, MMR rerank, contextual compression, parent-document.
- **CO3** Agentic systems — ReAct tool-calling agents, memory, structured output.
- **CO4** Stateful multi-agent/RAG workflows — from-scratch LangGraph-style StateGraph powering reflexion and agentic-RAG.
- **CO5** Multimodal reasoning and end-to-end justified design — captioning/VQA/inspection plus responsible-AI guardrails, all composable on one canvas.

## 3. Methodology
1. **Decompose the syllabus** into atomic capabilities (chunking, embedding,
   retrieval variants, agent loop, state machine, crew, multimodal, evaluation).
2. **Design a dataflow engine** where each capability is a *node* with typed
   input/output ports and a params schema; a graph of nodes is executed in
   topological order, with cyclic reasoning encapsulated inside nodes.
3. **Implement every capability from scratch** (no LangChain/LangGraph/CrewAI
   runtime dependency) to keep internals transparent and version-proof.
4. **Offline-first**: a deterministic *grounded* language model and a zero-
   download embedder guarantee the system runs and is testable with no keys;
   real providers (Groq/OpenAI/Ollama) drop in unchanged.
5. **Make it observable**: stream a structured trace (thoughts, actions,
   observations, retrievals with scores, reflections, agent turns) over
   Server-Sent Events to a live UI.
6. **Verify end-to-end** with programmatic smoke tests and physical runs in the
   browser.

## 4. Tools & frameworks
- **Backend:** Python 3.14, FastAPI + Uvicorn, NumPy, pypdf, Pillow. Optional:
  sentence-transformers (MiniLM), the OpenAI client (also serves Groq), Ollama.
- **Frontend:** dependency-free HTML/CSS/vanilla-JS single-page canvas (custom
  drag-drop, port wiring, pan/zoom, SSE trace renderer). No build step.
- **From-scratch algorithms:** cosine kNN vector store, Okapi BM25, Reciprocal
  Rank Fusion, Maximal Marginal Relevance, ReAct loop, cyclic StateGraph,
  reflexion, evaluator-optimizer crew, PIL-based image analysis.

## 5. System design
- **Engine** (`engine/`): `RunContext` (shared state + event bus + metrics),
  `registry` (node catalogue driving the UI), `graph` (topological dataflow
  runtime with per-node fault isolation).
- **RAG** (`rag/`): loaders (PDF/txt/md/HTML/URL) → chunking (fixed / recursive /
  sentence / semantic) → embeddings (hashing / MiniLM) → vector store + BM25 →
  retrievers (dense, BM25, hybrid-RRF, MMR/LLM rerank, contextual compression,
  parent-document) → evaluation (hit@k, MRR, precision/recall; groundedness,
  context/answer relevance, faithfulness verdict).
- **Agents** (`agents/`): tools (calculator, sandboxed Python, SQL, HTTP,
  datetime, KB), ReAct agent (online text-protocol or offline heuristic policy —
  same visible loop), memory (buffer/summary/vector), `StateGraph`, reflexion,
  and a multi-agent `Crew` with sequential and evaluator-optimizer processes.
- **Multimodal** (`multimodal/`): captioning, VQA, document inspection from image
  statistics (offline) with an optional BLIP path.
- **LLM layer** (`llm/`): a common interface with an offline grounded model and
  OpenAI-compatible + Ollama adapters, resolved by a factory with graceful
  fallback.
- **Nodes** (`nodes/library.py`): 28 node types wrapping the above; the frontend
  builds its palette dynamically from `/api/nodes`.

## 6. Implementation highlights
- **One wiring rule** (single-edge → scalar, multi-edge → list) makes composition
  intuitive: an Agent wired to N Tools simply receives a list of tools.
- **Cyclic-inside-acyclic**: the top-level graph is a terminating DAG, while
  ReAct/reflexion/evaluator-optimizer demonstrate genuine loops inside nodes via
  the `StateGraph` (conditional edges + bounded cycles).
- **Live trace** colour-codes every event kind (thought, action, observation,
  retrieval, reflect, agent, llm, error) and renders retrieved passages with
  similarity scores.
- **Fault isolation**: a failing node is reported on the trace and its dependents
  are skipped; the rest of the graph still runs.

## 7. Evaluation results
- **Functional:** all six prebuilt pipelines execute with **0 failed nodes**
  (HTTP 200) — hybrid RAG, ReAct + tools, reflexion StateGraph, agentic-RAG,
  multi-agent crew, and parent-doc + compression. The flagship 13-node pipeline
  streamed **29 live trace events** and completed with every node green.
- **Retrieval quality:** hybrid RRF surfaces the correct passage (e.g. the
  "Reciprocal Rank Fusion" sentence) at rank 1 for the hybrid-retrieval query;
  MMR reranking diversifies results.
- **RAG quality:** answers are grounded — the RAG-eval node reports groundedness
  and a PASS/REVIEW faithfulness verdict per answer.
- **Multimodal:** on a generated blue image, captioning, VQA ("dominant colour =
  blue"), and document-inspection all return correct, grounded descriptions.
- **Responsible AI:** the guard redacts emails/cards/IDs, flags unsafe terms, and
  appends an AI-provenance disclaimer.

## 8. Limitations
The offline model is a grounded extractive engine, not a free-form generator
(intentionally, for zero-setup testing); connect a provider for open-ended
reasoning. Vector search is exact (brute-force cosine) — excellent for teaching,
swap in FAISS/HNSW for very large corpora. Offline captioning uses image
statistics rather than a neural captioner unless the BLIP path is enabled.

## 9. Future enhancements
Persisted graphs and accounts; pluggable FAISS/Chroma/pgvector backends;
token-level streaming; evaluation dashboards over labelled sets; human-in-the-
loop approval nodes; graph versioning; and one-click "deploy any built graph as
an API".

## 10. Conclusion
AgentWeave delivers the syllabus's required end-to-end agentic-AI application —
RAG, vector databases, intelligent agents, and multi-agent workflows — as a
single, coherent, *runnable* product. By exposing hand-built internals through a
live visual interface, it doubles as a teaching instrument and a practical tool
for building agentic-RAG systems on real documents.
