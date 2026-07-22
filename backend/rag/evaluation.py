"""Retrieval + RAG evaluation (Units 1,2,4 — 'Retrieval Evaluation',
'Workflow Monitoring and Evaluation').

Retrieval metrics (need labelled relevant doc ids):  hit@k, MRR, precision@k, recall@k
RAG answer metrics (reference-free, LLM-as-judge style):
  groundedness      — fraction of answer terms supported by retrieved context
  context_relevance — how on-topic the retrieved context is to the question
  answer_relevance  — how well the answer addresses the question
"""
from __future__ import annotations
from ..llm.base import tokens


def _overlap(a, b):
    A, B = set(tokens(a)), set(tokens(b))
    return len(A & B) / (1 + len(A))


def retrieval_metrics(results_ids: list, relevant_ids: set, k=4):
    topk = results_ids[:k]
    hit = 1.0 if any(r in relevant_ids for r in topk) else 0.0
    mrr = 0.0
    for i, r in enumerate(topk):
        if r in relevant_ids:
            mrr = 1.0 / (i + 1); break
    prec = sum(1 for r in topk if r in relevant_ids) / max(1, len(topk))
    rec = sum(1 for r in topk if r in relevant_ids) / max(1, len(relevant_ids))
    return {"hit@k": hit, "mrr": round(mrr, 3), "precision@k": round(prec, 3),
            "recall@k": round(rec, 3), "k": k}


def rag_metrics(question: str, answer: str, context: str):
    g = _overlap(answer, context)
    cr = _overlap(context, question)
    ar = _overlap(answer, question)
    faithful = g > 0.25
    return {
        "groundedness": round(g, 3),
        "context_relevance": round(cr, 3),
        "answer_relevance": round(ar, 3),
        "faithful": faithful,
        "verdict": "PASS" if faithful and ar > 0.1 else "REVIEW",
    }
