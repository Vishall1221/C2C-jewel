"""
piece_embed.py — one picture and ONE embedding per jewellery piece, taken from its best frame.

For every kept piece (jewellery_only.py), the candidate frames are the body-part crops in which
Gemini saw it (`seen_in`, same body part).  On each candidate:
  1. OWLv2 locates the piece inside the crop (verify.JewelleryVerifier.locate);
  2. quality = detector score x piece size in source pixels x sharpness x not cut off at the edge;
The best candidate is cut tightly around the piece (square, 25 % margin), saved as
pieces/<piece_id>.png and embedded with Marqo-FashionSigLIP (Apache-2.0, fashion product photos,
768 numbers, unit length; the same model embeds text, so a catalogue can be searched by image or
by words).  The catalogue must be embedded with the same model.

Output: jewellery_embeddings.json {model, dims, normalized, pieces: [{piece_id, character_id,
time, frame, image, box, quality, vector}], candidates: {piece_id: [...]}} — the candidate list
lets tools/jewellery_embed_check.py test how close the same piece's frames are.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

EMBED_MODEL = "marqo-fashionSigLIP"
PAD = 0.25              # margin around the located piece (each side, fraction of its long side)
FULL_SIZE_PX = 80       # piece size (source pixels, sqrt of area) at which size stops mattering
EDGE = 0.02             # a box this close to the crop edge is probably cut off


def _family(slot: str) -> str:
    return slot.split("_")[0]


def candidates(piece: dict, looks_by_id: dict) -> list[dict]:
    """Crops (not whole frames) in which Gemini saw this piece, one per crop file."""
    out, seen = [], set()
    for app in piece["appearances"]:
        lk = looks_by_id.get(app["look"])
        if lk is None:
            continue
        by_n = {im["n"]: im for im in lk.get("images", [])}
        for n in app.get("seen_in", []):
            crop = (by_n.get(n) or {}).get("crop")
            if not crop or _family(crop["slot"]) != _family(app["slot"]) or crop["path"] in seen:
                continue
            seen.add(crop["path"])
            out.append({"look": lk["id"], "crop": crop, "kind": piece["item"]["type"]})
    return out


def quality(png: np.ndarray, crop: dict, box: list | None, score: float) -> float:
    """0-1: how good this crop is as THE picture of the piece."""
    h, w = png.shape[:2]
    scale = (crop["box"][2] - crop["box"][0]) / max(1, w)          # crops were upscaled for Gemini
    if box:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        region = png[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
        size = min(1.0, float(np.sqrt(max(1.0, (x2 - x1) * (y2 - y1)))) * scale / FULL_SIZE_PX)
        cut = min(x1, y1, w - x2, h - y2) < EDGE * max(h, w)
    else:
        region, size, cut = png, 0.3, False
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if region.size else np.zeros((2, 2), np.uint8)
    sharp = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 100.0)
    q = (0.3 + 0.7 * min(1.0, score / 0.3)) * (0.3 + 0.7 * size) * (0.4 + 0.6 * sharp)
    return round(q * (0.6 if cut else 1.0) * (1.0 if box else 0.4), 4)


def tight_crop(png: np.ndarray, box: list | None) -> np.ndarray:
    """Square cut around the piece with a margin (whole crop when it was not located)."""
    if not box:
        return png
    h, w = png.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(32.0, max(x2 - x1, y2 - y1) * (1 + 2 * PAD))
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    return png[b:d, a:c]


def score_candidates(cands: list[dict], root: Path, locator) -> list[dict]:
    """Locate the piece in every candidate crop and score it (adds box, locate_score, quality)."""
    out = []
    for c in cands:
        png = cv2.imread(str(root / c["crop"]["path"]))
        if png is None:
            continue
        box, s = (locator(cv2.cvtColor(png, cv2.COLOR_BGR2RGB), c["crop"]["slot"], c.get("kind"))
                  if locator else (None, 0.0))
        out.append({**c, "box": [round(v, 1) for v in box] if box else None, "locate_score": round(s, 3),
                    "quality": quality(png, c["crop"], box, s)})
    return sorted(out, key=lambda x: -x["quality"])


def embed_pieces(pieces: list[dict], looks: list[dict], root: Path, out_dir: Path, times_ms: list[int],
                 *, locator, encoder) -> dict:
    """pieces: [{"piece_id", "character_id", "piece"}] -> jewellery_embeddings.json content.
    Also sets "image" / "best_time" on each piece's output dict (piece["out"])."""
    from .storage import timestamp
    looks_by_id = {lk["id"]: lk for lk in looks}
    pdir = out_dir / "pieces"
    pdir.mkdir(parents=True, exist_ok=True)
    rows, all_cands, images = [], {}, []
    for p in pieces:
        scored = score_candidates(candidates(p["piece"], looks_by_id), root, locator)
        all_cands[p["piece_id"]] = [{"crop": c["crop"]["path"], "frame": c["crop"]["frame"], "box": c["box"],
                                     "locate_score": c["locate_score"], "quality": c["quality"]} for c in scored]
        if not scored:
            continue
        best = scored[0]
        img = tight_crop(cv2.imread(str(root / best["crop"]["path"])), best["box"])
        dest = pdir / f"{p['piece_id']}.png"
        cv2.imwrite(str(dest), img)
        frame = best["crop"]["frame"]
        t = timestamp(times_ms[frame])[:8] if frame < len(times_ms) else str(frame)
        rows.append({"piece_id": p["piece_id"], "character_id": p["character_id"], "time": t, "frame": frame,
                     "image": dest.relative_to(out_dir).as_posix(), "source_crop": best["crop"]["path"],
                     "box": best["box"], "quality": best["quality"]})
        images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        p["out"]["image"] = rows[-1]["image"]
        p["out"]["best_time"] = t
    vectors = encoder(images) if images else np.zeros((0, 0), np.float32)
    for r, v in zip(rows, vectors):
        r["vector"] = [round(float(x), 5) for x in v]
    return {"model": EMBED_MODEL, "dims": int(vectors.shape[1]) if len(rows) else 0, "normalized": True,
            "pieces": rows, "candidates": all_cands}
