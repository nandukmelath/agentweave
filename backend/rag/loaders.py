"""Document loaders: PDF, text/markdown, HTML, and web URLs.
Returns a list of {"text", "metadata"} records (one per page/section)."""
from __future__ import annotations
import os
import re


def _clean(t):
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", t or "")).strip()


def load_text(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [{"text": _clean(f.read()), "metadata": {"source": os.path.basename(path)}}]


def load_pdf(path):
    from pypdf import PdfReader
    reader = PdfReader(path)
    out = []
    for i, page in enumerate(reader.pages):
        txt = _clean(page.extract_text() or "")
        if txt:
            out.append({"text": txt, "metadata": {"source": os.path.basename(path), "page": i + 1}})
    return out or [{"text": "", "metadata": {"source": os.path.basename(path)}}]


def _strip_html(html):
    html = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"&[a-z]+;", " ", text)
    return _clean(text)


def load_html(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [{"text": _strip_html(f.read()), "metadata": {"source": os.path.basename(path)}}]


def load_url(url):
    import httpx
    r = httpx.get(url, timeout=30, follow_redirects=True,
                  headers={"User-Agent": "AgentWeave/1.0"})
    r.raise_for_status()
    return [{"text": _strip_html(r.text), "metadata": {"source": url}}]


def load_path(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext in (".html", ".htm"):
        return load_html(path)
    return load_text(path)


def load_any(spec: str):
    """spec is a URL, a file path, or raw inline text."""
    s = (spec or "").strip()
    if s.startswith("http://") or s.startswith("https://"):
        return load_url(s)
    if os.path.exists(s):
        return load_path(s)
    return [{"text": _clean(s), "metadata": {"source": "inline"}}]
