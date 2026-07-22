"""A minimal LangGraph-style StateGraph engine, built from scratch (Unit 4:
Stateful Agent Workflows, Graph-based Orchestration).

* State is a plain dict; each node returns a partial update that is merged in.
* Edges can be static (a -> b) or conditional (a -> router(state) -> next).
* Cycles are allowed and bounded by max_steps, which is exactly what powers
  reflection/reflexion and evaluator-optimizer loops.
"""
from __future__ import annotations

END = "__end__"


class StateGraph:
    def __init__(self, ctx=None, node_id="stategraph"):
        self.nodes = {}
        self.edges = {}          # name -> name  (static)
        self.cond = {}           # name -> router(state)->name
        self.entry = None
        self.ctx = ctx
        self.node_id = node_id

    def add_node(self, name, fn):
        self.nodes[name] = fn
        return self

    def add_edge(self, a, b):
        self.edges[a] = b
        return self

    def add_conditional_edges(self, a, router):
        self.cond[a] = router
        return self

    def set_entry(self, name):
        self.entry = name
        return self

    def _emit(self, kind, title, detail=""):
        if self.ctx:
            self.ctx.emit(self.node_id, "stategraph", kind, title, detail)

    def run(self, state: dict, max_steps=12) -> dict:
        cur = self.entry
        steps = 0
        path = []
        while cur and cur != END and steps < max_steps:
            steps += 1
            path.append(cur)
            self._emit("agent", f"→ node: {cur}", f"step {steps}")
            update = self.nodes[cur](state) or {}
            state.update(update)
            if cur in self.cond:
                cur = self.cond[cur](state)
            else:
                cur = self.edges.get(cur, END)
        state["_path"] = path
        state["_steps"] = steps
        return state
