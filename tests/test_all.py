"""Audit every template + every module against the LIVE server (port 8017).
Reports per-template pass/fail, per-node-type execution + errors, and checks all
29 registered node types actually run. Run: python tests/test_all.py"""
import os, sys, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
import httpx
from backend.nodes import library  # noqa: F401  (populates REGISTRY)
from backend.engine.registry import REGISTRY

BASE = "http://127.0.0.1:8017"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TDIR = os.path.join(ROOT, "templates")

executed, errored = set(), {}
rows = []

for fn in sorted(glob.glob(os.path.join(TDIR, "*.json"))):
    g = json.load(open(fn, encoding="utf-8"))
    # give the multimodal template a real image so it exercises vision fully
    for n in g["nodes"]:
        if n["type"] == "mm.image" and not n["data"].get("path"):
            n["data"]["path"] = "data/sample_scan.png"
    r = httpx.post(BASE + "/api/run", json={"graph": g, "llm": {"provider": "offline"}}, timeout=180)
    d = r.json()
    types = {n["type"] for n in g["nodes"]}
    for e in d.get("events", []):
        if e["kind"] == "start":
            executed.add(e["node_type"])
        if e["kind"] == "error":
            errored.setdefault(e["node_type"], []).append(e["title"] + ": " + e["detail"][:60])
    name = os.path.basename(fn)
    status = "PASS" if r.status_code == 200 and not d.get("failed") else "FAIL"
    rows.append((name, status, r.status_code, len(types), len(d.get("events", [])), d.get("failed")))

print("=" * 78)
print(f"{'TEMPLATE':<30}{'STATUS':<7}{'HTTP':<6}{'types':<7}{'events':<8}failed")
print("-" * 78)
for name, status, code, nt, ev, failed in rows:
    print(f"{name:<30}{status:<7}{code:<6}{nt:<7}{ev:<8}{failed or ''}")
print("=" * 78)

allt = set(REGISTRY)
never = allt - executed
print(f"\nNode-type coverage: {len(executed)}/{len(allt)} types executed across all templates")
if never:
    print("  NEVER EXECUTED:", sorted(never))
else:
    print("  ✅ every registered node type executed at least once")
if errored:
    print("\n  ⚠ node types that errored:")
    for t, errs in errored.items():
        print("   ", t, "->", errs[0])
else:
    print("  ✅ zero node errors across all templates")

ok = all(s == "PASS" for _, s, *_ in rows) and not never and not errored
print("\nRESULT:", "ALL GREEN ✅" if ok else "ISSUES ❌")
sys.exit(0 if ok else 1)
