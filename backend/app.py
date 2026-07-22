"""AgentWeave server — serves the drag-and-drop studio and runs graphs.

Endpoints
  GET  /                      the studio UI
  GET  /api/nodes            node catalogue (drives the palette)
  GET  /api/templates        prebuilt example graphs
  POST /api/upload           upload docs/images -> returns saved paths
  POST /api/run              run a graph, return full result (trace + outputs)
  POST /api/run/stream       run a graph, stream trace events live (SSE)
"""
from __future__ import annotations
import os
import json
import uuid
import queue
import threading

from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .engine.registry import catalogue
from .engine.context import RunContext
from .engine.graph import run_graph
from .llm.factory import make_llm
from . import nodes  # noqa: F401
from .nodes import library  # noqa: F401  (registers all node types)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND = os.path.join(ROOT, "frontend")
UPLOADS = os.path.join(ROOT, "data", "uploads")
TEMPLATES = os.path.join(ROOT, "templates")
os.makedirs(UPLOADS, exist_ok=True)
os.chdir(ROOT)  # so relative data/ paths in templates resolve regardless of launcher

app = FastAPI(title="AgentWeave")


@app.middleware("http")
async def _no_cache(request: Request, call_next):
    resp = await call_next(request)
    if request.url.path.startswith("/static") or request.url.path == "/":
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp


@app.get("/api/health")
def health():
    return {"ok": True, "nodes": len(catalogue())}


@app.get("/api/nodes")
def nodes_catalogue():
    return catalogue()


@app.get("/api/templates")
def templates():
    out = []
    if os.path.isdir(TEMPLATES):
        for fn in sorted(os.listdir(TEMPLATES)):
            if fn.endswith(".json"):
                with open(os.path.join(TEMPLATES, fn), encoding="utf-8") as f:
                    g = json.load(f)
                out.append({"id": fn[:-5], "name": g.get("name", fn),
                            "description": g.get("description", ""), "graph": g})
    return out


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    saved = []
    for f in files:
        dest = os.path.join(UPLOADS, f"{uuid.uuid4().hex[:8]}_{f.filename}")
        with open(dest, "wb") as out:
            out.write(await f.read())
        saved.append({"name": f.filename, "path": dest})
    return {"files": saved}


def _make_ctx(payload, on_event=None):
    llm = make_llm(payload.get("llm") or {})
    return RunContext(llm, uuid.uuid4().hex[:12], payload.get("params") or {}, on_event)


@app.post("/api/run")
async def run(req: Request):
    payload = await req.json()
    ctx = _make_ctx(payload)
    try:
        result = run_graph(payload.get("graph", {}), ctx)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": str(e), "events": [e.to_dict() for e in ctx.events]},
                            status_code=200)
    result["final"] = _jsonable(ctx.artifacts.get("final"))
    return result


@app.post("/api/run/stream")
async def run_stream(req: Request):
    payload = await req.json()
    q: queue.Queue = queue.Queue()

    def on_event(ev):
        q.put(ev.to_dict())

    ctx = _make_ctx(payload, on_event)

    def worker():
        try:
            res = run_graph(payload.get("graph", {}), ctx)
            res["final"] = _jsonable(ctx.artifacts.get("final"))
            q.put({"_final": res})
        except Exception as e:  # noqa: BLE001
            q.put({"_error": str(e)})
        q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def gen():
        while True:
            item = q.get()
            if item is None:
                break
            yield f"data: {json.dumps(item, default=str)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


def _jsonable(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    return str(v)


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND, "index.html"))


if os.path.isdir(FRONTEND):
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8017"))
    uvicorn.run(app, host="0.0.0.0", port=port)
