"""Multimodal agent skills (Unit 5: Image Captioning, Document Inspection, VQA).

Offline analysis uses PIL + numpy image statistics (colour, brightness,
edge/text density, aspect) to produce grounded captions and answer visual
questions — no model download, so it always runs in the lab. If `transformers`
with a BLIP/ViT captioner is installed, set use_model=True for neural captions.
"""
from __future__ import annotations
import numpy as np
from PIL import Image

_COLORS = {
    "red": (220, 40, 40), "orange": (240, 150, 30), "yellow": (240, 220, 60),
    "green": (60, 180, 75), "blue": (50, 90, 220), "purple": (150, 60, 200),
    "pink": (240, 130, 180), "brown": (140, 90, 50), "black": (20, 20, 20),
    "white": (240, 240, 240), "gray": (128, 128, 128),
}


def _name_color(rgb):
    return min(_COLORS, key=lambda c: sum((a - b) ** 2 for a, b in zip(rgb, _COLORS[c])))


def analyze(path) -> dict:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    arr = np.asarray(img.resize((min(w, 256), min(h, 256)))).astype(np.float32)
    mean = arr.reshape(-1, 3).mean(0)
    brightness = float(mean.mean()) / 255
    colorfulness = float(arr.std())
    gray = arr.mean(2)
    edges = float(np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean())
    aspect = "portrait" if h > w * 1.2 else "landscape" if w > h * 1.2 else "square"
    # saturation = how far from grayscale each pixel is; documents/scans are near-gray
    px = arr.reshape(-1, 3)
    saturation = float((px.max(1) - px.min(1)).mean())
    is_doc = saturation < 28 and edges > 6 and brightness > 0.55
    return {"w": w, "h": h, "aspect": aspect, "brightness": round(brightness, 2),
            "colorfulness": round(colorfulness, 1), "edge_density": round(edges, 1),
            "saturation": round(saturation, 1),
            "dominant_color": _name_color(mean), "is_document": is_doc,
            "mean_rgb": [int(x) for x in mean]}


def caption(path, use_model=False) -> str:
    if use_model:
        try:
            return _neural_caption(path)
        except Exception:
            pass
    a = analyze(path)
    tone = "bright" if a["brightness"] > 0.6 else "dark" if a["brightness"] < 0.35 else "mid-toned"
    kind = ("a scanned document or text-heavy page" if a["is_document"]
            else "a colourful photo" if a["colorfulness"] > 60 else "a simple graphic")
    return (f"A {a['aspect']} {tone} image ({a['w']}x{a['h']}), predominantly "
            f"{a['dominant_color']}, appears to be {kind}.")


def vqa(path, question) -> str:
    a = analyze(path)
    q = question.lower()
    if "color" in q or "colour" in q:
        return f"The dominant colour is {a['dominant_color']} (mean RGB {a['mean_rgb']})."
    if "bright" in q or "dark" in q or "light" in q:
        lvl = "bright" if a["brightness"] > 0.6 else "dark" if a["brightness"] < 0.35 else "medium"
        return f"The image is {lvl} (brightness {a['brightness']})."
    if "portrait" in q or "landscape" in q or "orient" in q or "shape" in q:
        return f"The image is {a['aspect']} ({a['w']}x{a['h']})."
    if "document" in q or "text" in q or "scan" in q:
        return ("Yes, it looks like a text document/scan." if a["is_document"]
                else "No, it does not look like a text document.")
    if "size" in q or "resolution" in q or "big" in q:
        return f"Resolution is {a['w']}x{a['h']} pixels."
    return caption(path)


def inspect_document(path) -> dict:
    a = analyze(path)
    findings = []
    if a["is_document"]:
        findings.append("Detected a text-dominant document/scan.")
    else:
        findings.append("Image is not primarily textual — likely a photo or diagram.")
    if a["brightness"] < 0.4:
        findings.append("Low brightness — may be under-exposed or a dark scan.")
    if a["edge_density"] > 15:
        findings.append("High edge density — dense text or fine detail present.")
    return {"analysis": a, "findings": findings,
            "caption": caption(path)}


def _neural_caption(path):
    from transformers import BlipProcessor, BlipForConditionalGeneration
    proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    img = Image.open(path).convert("RGB")
    out = model.generate(**proc(img, return_tensors="pt"), max_new_tokens=30)
    return proc.decode(out[0], skip_special_tokens=True)
