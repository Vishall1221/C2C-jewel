"""
verify.py — open-vocabulary second check on jewellery crops (OWLv2, Apache-2.0).

Gemini names the jewellery; this model only answers "is there an earring-like object in this
ear crop?".  Its score is stored per crop and used by the keep rule in jewellery.py: an item
seen in a single image is kept only when the verifier also fires on that slot.

Prompts are plain English (the detector was not trained on Indian terms); decoy prompts
(embroidery, sequins, hair ...) soak up the false hits that zari borders and hair produce.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import MODELS_DIR, UserError

VERIFIERS = {"owlv2-base": "google/owlv2-base-patch16-ensemble"}

SLOT_PROMPTS = {
    "ear": ["earring", "dangling earring", "jhumka earring", "stud earring", "hoop earring"],
    "nose": ["nose ring", "nose stud", "nose pin"],
    "forehead": ["forehead jewelry pendant", "maang tikka", "head chain jewelry"],
    "neck": ["necklace", "gold chain", "choker necklace", "pendant", "long gold necklace", "bead necklace"],
    "hand": ["bangle", "bracelet", "finger ring", "wrist watch", "gold kada"],
    "waist": ["waist belt jewelry", "waist chain", "metal belt"],
    "ankle": ["anklet", "toe ring", "ankle chain"],
}
# Locating ONE known piece (piece_embed.py): prompts for its type, so a ring is not boxed on the
# embellished sleeve next to it.
_EAR = ["earring", "dangling earring", "jhumka earring"]
TYPE_PROMPTS = {
    "jhumka": ["jhumka earring", "bell shaped earring"], "chandbali": ["crescent earring", "earring"],
    "stud_earring": ["stud earring", "small earring"], "hoop_earring": ["hoop earring", "ring earring"],
    "drop_earring": _EAR, "ear_cuff": ["ear cuff", "earring"],
    "nath": ["nose ring"], "nose_stud": ["nose stud", "nose pin"],
    "maang_tikka": ["maang tikka", "forehead pendant jewelry"], "matha_patti": ["head chain jewelry", "forehead jewelry"],
    "choker": ["choker necklace", "necklace"], "haram": ["long necklace", "necklace"],
    "kasu_mala": ["coin necklace", "necklace"], "mangalsutra": ["black bead necklace", "necklace"],
    "chain": ["neck chain", "gold chain"], "pendant_necklace": ["pendant necklace", "necklace"],
    "beaded_necklace": ["bead necklace", "pearl necklace"], "necklace_other": ["necklace"],
    "rudraksha_mala": ["bead necklace"],
    "bangle": ["bangle", "bangles on the wrist", "bracelet"], "kada": ["thick bangle", "kada bracelet", "bangle"],
    "bracelet": ["bracelet", "bangle"], "ring": ["finger ring", "ring on a finger"], "hand_harness": ["hand chain jewelry"],
    "oddiyanam": ["waist belt jewelry"], "waist_chain": ["waist chain"],
    "anklet": ["anklet", "ankle chain"], "toe_ring": ["toe ring"],
}
DECOYS = ["embroidery", "sequins", "fabric border", "hair", "skin", "button", "lanyard", "strap"]
VERIFY_TAU = 0.20      # starting value, tune on gt (scores are stored, so replay can re-cut)


def slot_family(slot: str) -> str:
    return slot.split("_")[0]


def ensure_verifier(name: str = "owlv2-base") -> Path:
    """Download the verifier into models/<name> once (python -m c2c setup)."""
    local = MODELS_DIR / name
    if not (local / "config.json").is_file():
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        print(f"  Downloading verifier {name} …", flush=True)
        try:
            Owlv2Processor.from_pretrained(VERIFIERS[name]).save_pretrained(str(local))
            Owlv2ForObjectDetection.from_pretrained(VERIFIERS[name]).save_pretrained(str(local))
        except Exception as exc:  # noqa: BLE001
            raise UserError(f"Could not download verifier {name}: {exc}") from exc
    return local


class JewelleryVerifier:
    def __init__(self, name: str = "owlv2-base", device: str = "cpu"):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        repo = VERIFIERS[name]
        local = MODELS_DIR / name
        try:
            if not (local / "config.json").is_file():
                print(f"  Downloading verifier {name} …", flush=True)
                Owlv2Processor.from_pretrained(repo).save_pretrained(str(local))
                Owlv2ForObjectDetection.from_pretrained(repo).save_pretrained(str(local))
            self.processor = Owlv2Processor.from_pretrained(str(local), local_files_only=True)
            self.model = Owlv2ForObjectDetection.from_pretrained(str(local), local_files_only=True)
        except Exception as exc:  # noqa: BLE001
            raise UserError(f"Could not load verifier {name}: {exc}") from exc
        self.torch = torch
        self.device = device if device in ("cuda", "mps") else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = self.model.eval().to(self.device, self.dtype)
        self.name = name

    def __call__(self, rgb: np.ndarray, slot: str) -> tuple[str | None, float, float, list | None]:
        """-> (best positive prompt, its score, best decoy score overlapping that box, that box in
        crop pixels)."""
        torch = self.torch
        positives = SLOT_PROMPTS[slot_family(slot)]
        texts = positives + DECOYS
        inputs = self.processor(text=[texts], images=rgb, return_tensors="pt")
        inputs = {k: (v.to(self.device, self.dtype) if v.dtype.is_floating_point else v.to(self.device))
                  for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = self.model(**inputs)
        # OWLv2 pads to a square: boxes are relative to the padded square
        side = max(rgb.shape[:2])
        res = self.processor.post_process_grounded_object_detection(
            outputs, threshold=0.05, target_sizes=torch.tensor([[side, side]]))[0]
        scores = res["scores"].float().cpu().numpy()
        labels = res["labels"].cpu().numpy()
        boxes = res["boxes"].float().cpu().numpy()
        if len(scores) == 0:
            return None, 0.0, 0.0, None
        pos = [i for i, lab in enumerate(labels) if lab < len(positives)]
        if not pos:
            return None, 0.0, float(scores.max()), None
        best = max(pos, key=lambda i: scores[i])
        decoy = 0.0
        for i, lab in enumerate(labels):
            if lab >= len(positives) and _iou(boxes[i], boxes[best]) > 0.5:
                decoy = max(decoy, float(scores[i]))
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = (float(v) for v in boxes[best])
        box = [round(max(0.0, x1), 1), round(max(0.0, y1), 1), round(min(float(w), x2), 1), round(min(float(h), y2), 1)]
        return positives[labels[best]], float(scores[best]), decoy, box

    def locate(self, rgb: np.ndarray, slot: str, kind: str | None = None) -> tuple[list[float] | None, float]:
        """Box of the jewellery piece inside a body-part crop: (x1, y1, x2, y2) in crop pixels and
        its score, or (None, 0) when nothing jewellery-like (and not a decoy) is found.
        kind: the piece's type (e.g. "ring") to search for that piece only."""
        torch = self.torch
        positives = TYPE_PROMPTS.get(kind or "", SLOT_PROMPTS[slot_family(slot)])
        texts = positives + DECOYS
        inputs = self.processor(text=[texts], images=rgb, return_tensors="pt")
        inputs = {k: (v.to(self.device, self.dtype) if v.dtype.is_floating_point else v.to(self.device))
                  for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = self.model(**inputs)
        side = max(rgb.shape[:2])
        res = self.processor.post_process_grounded_object_detection(
            outputs, threshold=0.03, target_sizes=torch.tensor([[side, side]]))[0]
        scores = res["scores"].float().cpu().numpy()
        labels = res["labels"].cpu().numpy()
        boxes = res["boxes"].float().cpu().numpy()
        h, w = rgb.shape[:2]
        best, best_s = None, 0.0
        for i, lab in enumerate(labels):
            if lab >= len(positives) or scores[i] <= best_s:
                continue
            decoy = max((float(scores[j]) for j, lj in enumerate(labels)
                         if lj >= len(positives) and _iou(boxes[j], boxes[i]) > 0.5), default=0.0)
            if scores[i] > decoy:
                x1, y1, x2, y2 = boxes[i]
                best = [max(0.0, float(x1)), max(0.0, float(y1)), min(float(w), float(x2)), min(float(h), float(y2))]
                best_s = float(scores[i])
        return best, best_s


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def confirmed(score: float, decoy: float, tau: float = VERIFY_TAU) -> bool:
    return score >= tau and score > decoy


# ── keep rule v2: is the verifier's box where this kind of jewellery is worn? ────────────────
GARMENT_MAX = 0.6        # hand / ear boxes lying mostly on clothing (sleeve cuff, dupatta) are vetoed
ANCHOR_REACH = {"finger": 0.5, "wrist": 1.0, "ear": 1.0, "nose": 0.5}   # x box diagonal


def anchor_kind(label: str | None, slot: str) -> str | None:
    """Which keypoints a verifier hit must sit near: a finger ring near the finger joints, a
    bangle near the wrist, an earring near the ear, a nose ring near the nose."""
    fam = slot_family(slot)
    lab = (label or "").lower()
    if fam == "hand":
        return "finger" if "ring" in lab and "ear" not in lab else "wrist"
    return {"ear": "ear", "nose": "nose"}.get(fam)


def anchored(crop: dict) -> bool | None:
    """True / False when the crop has the keypoints to judge, None when it cannot be judged."""
    box = crop.get("verifier_box")
    kind = anchor_kind(crop.get("verifier_label"), crop["slot"])
    pts = (crop.get("anchors") or {}).get(kind or "", [])
    if not box or not kind or not pts:
        return None
    x1, y1, x2, y2 = box
    reach = ANCHOR_REACH[kind] * float(np.hypot(x2 - x1, y2 - y1))
    for px, py in pts:
        dx = max(x1 - px, 0.0, px - x2)
        dy = max(y1 - py, 0.0, py - y2)
        if np.hypot(dx, dy) <= reach:
            return True
    return False


def on_garment(crop: dict) -> bool:
    """Hand / ear verifier boxes that lie mostly on clothing are not jewellery evidence."""
    share = crop.get("clothes_share")
    return share is not None and slot_family(crop["slot"]) in ("hand", "ear") and share >= GARMENT_MAX


def confirmed_v2(crop: dict, tau: float = VERIFY_TAU) -> bool:
    """Verifier hit that beats the decoys, sits near the right keypoints and not on clothing."""
    if not confirmed(crop.get("verifier_score", 0.0), crop.get("verifier_decoy", 0.0), tau):
        return False
    return anchored(crop) is not False and not on_garment(crop)


def load(path: Path):   # pragma: no cover - convenience for notebooks
    import cv2
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
