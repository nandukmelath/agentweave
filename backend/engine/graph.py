"""Graph runtime — executes a canvas (nodes + edges) as a dataflow program.

Design notes
------------
* The canvas is a directed graph. We run it in topological order (Kahn's
  algorithm) so every node fires only once all of its inputs are ready.
* An input port fed by a single edge receives a scalar; a port fed by several
  edges receives a list (e.g. an Agent node wired to three Tool nodes gets a
  list of tools). This one rule keeps executors simple.
* Cyclic reasoning (ReAct loops, reflexion, evaluator-optimizer) lives *inside*
  the relevant node so the top-level graph always terminates. A dedicated
  StateGraph engine (agents/reflection.py, agents/crew.py) demonstrates the
  LangGraph-style stateful/cyclic execution required by the syllabus.
* Every node is sandboxed in try/except: one failing node is reported on the
  trace and its dependents are skipped, the rest of the graph still runs.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Optional

from .registry import REGISTRY
from .context import RunContext


class GraphError(Exception):
    pass


def _topo_order(node_ids: list[str], edges: list[dict]) -> list[str]:
    indeg = {n: 0 for n in node_ids}
    adj = defaultdict(list)
    seen = set()
    for e in edges:
        s, t = e["source"], e["target"]
        if s not in indeg or t not in indeg:
            continue
        key = (s, t)
        if key in seen:            # collapse parallel edges for ordering
            continue
        seen.add(key)
        adj[s].append(t)
        indeg[t] += 1
    q = deque([n for n in node_ids if indeg[n] == 0])
    order = []
    while q:
        n = q.popleft()
        order.append(n)
        for m in adj[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                q.append(m)
    if len(order) != len(node_ids):
        raise GraphError("Graph has a cycle at the top level — put loops inside "
                         "a ReAct / Reflexion / Crew node instead.")
    return order


def _resolve_inputs(node_id: str, edges: list[dict], ctx: RunContext) -> dict:
    """Collect upstream values by target port. Multi-edge port -> list."""
    buckets: dict[str, list] = defaultdict(list)
    for e in edges:
        if e["target"] != node_id:
            continue
        port = e.get("targetHandle") or "in"
        src_port = e.get("sourceHandle") or "out"
        val = ctx.get_output(e["source"], src_port, None)
        if val is not None:
            buckets[port].append(val)
    inputs = {}
    for port, vals in buckets.items():
        inputs[port] = vals if len(vals) > 1 else vals[0]
    return inputs


def run_graph(graph: dict, ctx: RunContext) -> dict:
    nodes = {n["id"]: n for n in graph.get("nodes", [])}
    edges = graph.get("edges", [])
    if not nodes:
        raise GraphError("Empty graph — drop some nodes on the canvas first.")

    order = _topo_order(list(nodes), edges)

    # dependents map so we can skip children of a failed node
    children = defaultdict(list)
    for e in edges:
        children[e["source"]].append(e["target"])
    failed: set[str] = set()

    def mark_failed(nid):
        stack = [nid]
        while stack:
            cur = stack.pop()
            for c in children.get(cur, []):
                if c not in failed:
                    failed.add(c)
                    stack.append(c)

    for nid in order:
        node = nodes[nid]
        ntype = node.get("type", "?")
        if nid in failed:
            ctx.emit(nid, ntype, "log", "Skipped", "upstream node failed")
            continue
        spec = REGISTRY.get(ntype)
        if spec is None:
            ctx.emit(nid, ntype, "error", "Unknown node type", ntype)
            failed.add(nid); mark_failed(nid)
            continue
        inputs = _resolve_inputs(nid, edges, ctx)
        label = node.get("data", {}).get("label", spec.label)
        ctx.emit(nid, ntype, "start", label, spec.description)
        try:
            out = spec.executor(node, inputs, ctx) or {}
            for port, val in out.items():
                ctx.set_output(nid, port, val)
        except Exception as exc:  # noqa: BLE001 - surface any node failure on the trace
            import traceback
            ctx.emit(nid, ntype, "error", f"{type(exc).__name__}", str(exc),
                     {"trace": traceback.format_exc()[-1200:]})
            failed.add(nid); mark_failed(nid)

    ctx.metrics["elapsed"] = round(ctx.events[-1].ts, 3) if ctx.events else 0
    # NB: ctx.outputs holds live objects (vector stores, retrievers, Documents)
    # and is intentionally NOT returned — the response must stay JSON-serialisable.
    return {
        "run_id": ctx.run_id,
        "events": [e.to_dict() for e in ctx.events],
        "metrics": ctx.metrics,
        "failed": sorted(failed),
    }
