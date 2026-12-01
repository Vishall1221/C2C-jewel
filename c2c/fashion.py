"""
fashion.py — V2 Phase 4: garment-aware masks + a fashion-trained embedding per outfit view.

  * SegFormer-B2 "clothes" (ATR labels) paints each garment separately:
      4 upper-clothes, 5 skirt, 6 pants, 7 dress, 8 belt, 17 scarf (+ face/arms/legs/bag/shoes)
  * Marqo-FashionSigLIP (Apache-2.0, trained on fashion product photos) turns the garments,
    cut out on a white background like a shop photo, into a 768-d "fashion fingerprint".

Three fingerprints per view: the whole outfit, the upper body (top / dress / scarf) and the
lower body (pants / skirt / dress).  Saved next to the other wardrobe features as
`fashion.npz`, so grouping can use them and `c2c replay` can test them in seconds.

Models live in models/marqo-fashionSigLIP and models/segformer_b2_clothes (local only).
LICENCE NOTE: the SegFormer clothes weights have an unclear licence (base model is NVIDIA
research-only) — fine for V2 experiments, needs a legal check before product use.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .config import MODELS_DIR

FASHION_DIR = MODELS_DIR / "marqo-fashionSigLIP"
SEGFORMER_DIR = MODELS_DIR / "segformer_b2_clothes"
OUTFIT = (4, 5, 6, 7, 8, 17)
UPPER = (4, 7, 17)
LOWER = (5, 6, 7)
WHITE = 255


FASHION_REPO = "Marqo/marqo-fashionSigLIP"     # Apache-2.0


def ensure_fashion_model(model_dir: Path = FASHION_DIR) -> Path:
    """Download Marqo-FashionSigLIP (open_clip files) into models/ once."""
    files = ("open_clip_config.json", "open_clip_model.safetensors")
    if all((model_dir / f).is_file() for f in files):
        return model_dir
    from huggingface_hub import hf_hub_download
    from .config import UserError
    print("  Downloading Marqo-FashionSigLIP …", flush=True)
    try:
        for f in files:
            hf_hub_download(FASHION_REPO, f, local_dir=str(model_dir))
    except Exception as exc:  # noqa: BLE001
        raise UserError(f"Could not download {FASHION_REPO}: {exc}") from exc
    return model_dir


class GarmentParser:
    """SegFormer-B2 clothes: per-pixel garment labels for a person crop."""

    def __init__(self, model_dir: Path = SEGFORMER_DIR, device: str = "cpu"):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        self.torch = torch
        self.device = device
        self.proc = SegformerImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            str(model_dir), local_files_only=True).to(device).eval()

    def __call__(self, crops_rgb: list[np.ndarray]) -> list[np.ndarray]:
        torch = self.torch
        inputs = self.proc(images=crops_rgb, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        out = []
        for k, crop in enumerate(crops_rgb):
            up = torch.nn.functional.interpolate(logits[k:k + 1], size=crop.shape[:2],
                                                 mode="bilinear", align_corners=False)
            out.append(up.argmax(1)[0].cpu().numpy().astype(np.uint8))
        return out


class FashionEncoder:
    """Marqo-FashionSigLIP image tower via open_clip, loaded from the local model folder."""

    def __init__(self, model_dir: Path = FASHION_DIR, device: str = "cpu"):
        import open_clip
        import torch
        ensure_fashion_model(model_dir)
        self.torch = torch
        self.device = device
        cfg = json.loads((model_dir / "open_clip_config.json").read_text(encoding="utf-8"))
        name = "marqo-fashionSigLIP"
        open_clip.factory._MODEL_CONFIGS[name] = cfg["model_cfg"]
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            name, pretrained=str(model_dir / "open_clip_model.safetensors"),
            **{k: v for k, v in cfg.get("preprocess_cfg", {}).items()
               if k in ("image_mean", "image_std", "image_interpolation", "image_resize_mode")})
        self.model = self.model.to(device).eval()

    def __call__(self, images_rgb: list[np.ndarray]) -> np.ndarray:
        from PIL import Image
        torch = self.torch
        batch = torch.stack([self.preprocess(Image.fromarray(im)) for im in images_rgb]).to(self.device)
        with torch.inference_mode():
            v = self.model.encode_image(batch, normalize=True)
        return v.float().cpu().numpy()


def _cutout(crop: np.ndarray, labels: np.ndarray, keep: tuple) -> tuple[np.ndarray | None, float]:
    """Garment pixels on white, cropped to the garment and padded square (a shop-style photo)."""
    mask = np.isin(labels, keep)
    frac = float(mask.mean())
    if mask.sum() < 400:
        return None, frac
    ys, xs = np.nonzero(mask)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    img = np.full_like(crop, WHITE)
    img[mask] = crop[mask]
    img = img[y1:y2, x1:x2]
    h, w = img.shape[:2]
    side = max(h, w)
    sq = np.full((side, side, 3), WHITE, np.uint8)
    sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = img
    return sq, frac


def compute_fashion(frames_dir: Path, rows: list[dict], *, device: str = "cpu",
                    batch: int = 8, progress=None) -> dict[str, np.ndarray]:
    """Fashion fingerprints for every view row (needs row['frame'] and row['box'])."""
    from .video import frame_path
    parser = GarmentParser(device=device)
    encoder = FashionEncoder(device=device)
    n = len(rows)
    dim = None
    out = {"all": None, "upper": None, "lower": None,
           "upper_frac": np.zeros(n, np.float32), "lower_frac": np.zeros(n, np.float32),
           "has": np.zeros((n, 3), bool)}
    cache: dict[int, np.ndarray] = {}
    for start in range(0, n, batch):
        part = rows[start:start + batch]
        crops = []
        for r in part:
            if r["frame"] not in cache:
                cache.clear()
                cache[r["frame"]] = cv2.cvtColor(cv2.imread(str(frame_path(frames_dir, r["frame"]))),
                                                 cv2.COLOR_BGR2RGB)
            img = cache[r["frame"]]
            x1, y1, x2, y2 = (int(round(v)) for v in r["box"])
            x1, y1 = max(0, x1), max(0, y1)
            crops.append(img[y1:y2, x1:x2].copy())
        labels = parser(crops)
        jobs = []   # (row index, slot, image)
        for k, (crop, lab) in enumerate(zip(crops, labels)):
            i = start + k
            for slot, keep in enumerate((OUTFIT, UPPER, LOWER)):
                im, frac = _cutout(crop, lab, keep)
                if slot == 1:
                    out["upper_frac"][i] = frac
                if slot == 2:
                    out["lower_frac"][i] = frac
                if im is not None:
                    jobs.append((i, slot, im))
        if jobs:
            vecs = encoder([im for _, _, im in jobs])
            if dim is None:
                dim = vecs.shape[1]
                for key in ("all", "upper", "lower"):
                    out[key] = np.zeros((n, dim), np.float32)
            for (i, slot, _), v in zip(jobs, vecs):
                out[("all", "upper", "lower")[slot]][i] = v
                out["has"][i, slot] = True
        if progress:
            progress(min(n, start + batch), n)
    for key in ("all", "upper", "lower"):
        if out[key] is None:
            out[key] = np.zeros((n, 768), np.float32)
    return out


def save_fashion(path_dir: Path, ids: list[str], feats: dict) -> None:
    np.savez_compressed(path_dir / "fashion.npz", ids=np.array(ids, dtype=str), **feats)


def load_fashion(path_dir: Path, ids: list[str]) -> dict | None:
    p = path_dir / "fashion.npz"
    if not p.is_file():
        return None
    with np.load(p) as z:
        pos = {v: k for k, v in enumerate(z["ids"].tolist())}
        if any(i not in pos for i in ids):
            return None
        sel = np.array([pos[i] for i in ids], dtype=int)
        return {k: z[k][sel] for k in ("all", "upper", "lower", "upper_frac", "lower_frac", "has")}
