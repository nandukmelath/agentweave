"""RunContext + event bus shared by every node executor.

The context is the single object threaded through a graph run. It holds:
  - the LLM handle (provider-agnostic, offline by default)
  - the shared artifact store (vector stores, loaded documents, dataframes...)
  - per-node outputs (so downstream nodes read upstream results)
  - a structured event stream (the live execution trace the UI renders)

Keeping all cross-node state here — instead of in globals — is what makes the
engine re-entrant: many graphs can run concurrently, each with its own context.
"""
from __future__ import annotations

import time
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class TraceEvent:
    seq: int
    ts: float
    node_id: str
    node_type: str
    kind: str          # start | log | llm | retrieval | tool | thought | action | observation | reflect | agent | output | error | done
    title: str
    detail: str = ""
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "seq": self.seq, "ts": round(self.ts, 3), "node_id": self.node_id,
            "node_type": self.node_type, "kind": self.kind, "title": self.title,
            "detail": self.detail, "data": self.data,
        }


class RunContext:
    def __init__(self, llm, run_id: str, params: Optional[dict] = None,
                 on_event: Optional[Callable[[TraceEvent], None]] = None):
        self.llm = llm
        self.run_id = run_id
        self.params = params or {}
        self.outputs: dict[str, dict] = {}      # node_id -> {port: value}
        self.artifacts: dict[str, Any] = {}     # named shared objects (vector stores etc.)
        self.events: list[TraceEvent] = []
        self._seq = 0
        self._lock = threading.Lock()
        self._on_event = on_event
        self.metrics: dict[str, Any] = {"llm_calls": 0, "tokens_est": 0, "tool_calls": 0,
                                        "retrievals": 0, "start": time.time()}

    # ---- event stream -------------------------------------------------
    def emit(self, node_id: str, node_type: str, kind: str, title: str,
             detail: str = "", data: Optional[dict] = None) -> TraceEvent:
        with self._lock:
            self._seq += 1
            ev = TraceEvent(self._seq, time.time() - self.metrics["start"], node_id,
                            node_type, kind, title, detail, data or {})
            self.events.append(ev)
        if self._on_event:
            try:
                self._on_event(ev)
            except Exception:
                pass
        return ev

    # ---- convenience --------------------------------------------------
    def set_output(self, node_id: str, port: str, value: Any):
        self.outputs.setdefault(node_id, {})[port] = value

    def get_output(self, node_id: str, port: str, default=None):
        return self.outputs.get(node_id, {}).get(port, default)

    def note_llm(self, tokens: int = 0):
        self.metrics["llm_calls"] += 1
        self.metrics["tokens_est"] += tokens

    def note_tool(self):
        self.metrics["tool_calls"] += 1

    def note_retrieval(self):
        self.metrics["retrievals"] += 1
