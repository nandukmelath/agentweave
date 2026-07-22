"""Node registry — the catalogue of everything you can drop on the canvas.

Every node type declares:
  - category / label / description (drives the palette UI)
  - input ports and output ports (drive the wiring rules)
  - a params schema (drives the inspector form: drag-drop *and* configure)
  - an executor callable(node, inputs, ctx) -> {port: value}

Node executors are registered with the @node decorator so adding a capability is
a single self-contained block. The frontend fetches this catalogue from /api/nodes
and builds the drag-and-drop palette dynamically — no hard-coded UI.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Port:
    id: str
    label: str
    kind: str = "any"     # any | docs | chunks | vectorstore | retriever | text | agent | tools | image | data


@dataclass
class Param:
    id: str
    label: str
    type: str = "text"    # text | textarea | number | select | bool
    default: object = None
    options: list = field(default_factory=list)
    help: str = ""


@dataclass
class NodeSpec:
    type: str
    label: str
    category: str
    description: str
    inputs: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    params: list = field(default_factory=list)
    icon: str = "●"
    color: str = "#6b7bff"
    executor: Callable = None

    def to_dict(self) -> dict:
        return {
            "type": self.type, "label": self.label, "category": self.category,
            "description": self.description, "icon": self.icon, "color": self.color,
            "inputs": [p.__dict__ for p in self.inputs],
            "outputs": [p.__dict__ for p in self.outputs],
            "params": [p.__dict__ for p in self.params],
        }


REGISTRY: dict[str, NodeSpec] = {}


def node(spec: NodeSpec):
    def wrap(fn):
        spec.executor = fn
        REGISTRY[spec.type] = spec
        return fn
    return wrap


def catalogue() -> list[dict]:
    return [s.to_dict() for s in REGISTRY.values()]
