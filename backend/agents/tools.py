"""Tools an agent can call (Unit 3: Tool Calling, SQL/Python/API tools).

Each Tool has a name, a natural-language description (used for tool selection),
and run(query)->str. Kept dependency-light and safe: the Python/Calculator tools
use a restricted evaluation namespace, SQL runs on in-memory sqlite.
"""
from __future__ import annotations
import ast
import io
import math
import contextlib
import operator as op


class Tool:
    name = "tool"
    description = "a tool"

    def run(self, query: str) -> str:
        raise NotImplementedError

    def spec(self):
        return {"name": self.name, "description": self.description}


# ---- safe arithmetic ---------------------------------------------------
_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.Mod: op.mod, ast.USub: op.neg, ast.FloorDiv: op.floordiv}


def _safe_eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = getattr(math, node.func.id, None)
        if fn:
            return fn(*[_safe_eval(a) for a in node.args])
    raise ValueError("unsupported expression")


class CalculatorTool(Tool):
    name = "calculator"
    description = "Evaluate an arithmetic expression, e.g. '3*(4+2)/6' or 'sqrt(144)'."

    def run(self, query):
        try:
            return str(_safe_eval(ast.parse(query.strip(), mode="eval").body))
        except Exception as e:
            return f"calculator error: {e}"


class PythonTool(Tool):
    name = "python"
    description = "Run a short Python snippet (no imports/IO). Use print() to output."

    def run(self, query):
        safe = {"__builtins__": {"print": print, "range": range, "len": len, "sum": sum,
                                 "min": min, "max": max, "abs": abs, "round": round,
                                 "sorted": sorted, "map": map, "list": list, "int": int,
                                 "float": float, "str": str, "enumerate": enumerate}}
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(query, safe, {})       # noqa: S102 - restricted namespace
            return buf.getvalue().strip() or "(no output)"
        except Exception as e:
            return f"python error: {e}"


class DateTimeTool(Tool):
    name = "datetime"
    description = "Return the current UTC date and time."

    def run(self, query):
        import datetime
        return datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")


class KBSearchTool(Tool):
    name = "knowledge_base"
    description = "Search the connected knowledge base / documents for a query."

    def __init__(self, retriever, k=4):
        self.retriever, self.k = retriever, k

    def run(self, query):
        hits = self.retriever.retrieve(query, self.k)
        if not hits:
            return "no results"
        return "\n".join(f"[{i+1}] {d.text[:280]}" for i, (d, _s) in enumerate(hits))


class SQLTool(Tool):
    name = "sql"
    description = "Run a read-only SQL query against the sample sqlite database."

    def __init__(self, db_builder=None):
        import sqlite3
        self.conn = sqlite3.connect(":memory:")
        (db_builder or self._demo)(self.conn)

    def _demo(self, conn):
        c = conn.cursor()
        c.execute("CREATE TABLE sales(region TEXT, product TEXT, revenue INT, quarter TEXT)")
        rows = [("North", "Widget", 12000, "Q1"), ("North", "Gadget", 8000, "Q1"),
                ("South", "Widget", 15000, "Q1"), ("South", "Gadget", 9500, "Q2"),
                ("East", "Widget", 11000, "Q2"), ("West", "Gadget", 13500, "Q2")]
        c.executemany("INSERT INTO sales VALUES(?,?,?,?)", rows)
        conn.commit()

    def run(self, query):
        q = query.strip().rstrip(";")
        if not q.lower().startswith("select"):
            return "only SELECT queries are allowed"
        try:
            cur = self.conn.execute(q)
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()[:50]
            return " | ".join(cols) + "\n" + "\n".join(" | ".join(map(str, r)) for r in rows)
        except Exception as e:
            return f"sql error: {e}"


class HTTPTool(Tool):
    name = "http_get"
    description = "Fetch the text at a URL (https). Returns the first ~800 chars."

    def run(self, query):
        import httpx
        from ..rag.loaders import _strip_html
        try:
            r = httpx.get(query.strip(), timeout=20, follow_redirects=True,
                          headers={"User-Agent": "AgentWeave/1.0"})
            return _strip_html(r.text)[:800]
        except Exception as e:
            return f"http error: {e}"


BUILTIN = {t.name: t for t in [CalculatorTool(), PythonTool(), DateTimeTool(), HTTPTool()]}
