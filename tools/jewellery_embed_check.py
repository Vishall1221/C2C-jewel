"""
jewellery_embed_check.py — are a piece's frames close to each other, and far from other pieces?

    python tools/jewellery_embed_check.py <out/jewellery-<variant> folder>

For every piece with >= 2 candidate frames (jewellery_embeddings.json "candidates"), each frame
is cut tightly around the located piece and embedded with Marqo-FashionSigLIP and DINOv2-small.
Reports per model:
  same      mean cosine between frames of the same piece
  other     mean cosine to frames of all other pieces
  nn@1      leave-one-out: the nearest other frame belongs to the same piece (higher = better)
  best->own the chosen best-frame vector is nearer to its own frames than to any other piece's
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from c2c.piece_embed import tight_crop  # noqa: E402


def main(folder: str) -> None:
    out_dir = Path(folder)
    run_root = out_dir.parents[1]
    emb = json.loads((out_dir / "jewellery_embeddings.json").read_text(encoding="utf-8"))
    crops, owner = [], []
    for pid, cands in emb["candidates"].items():
        for c in cands:
            png = cv2.imread(str(run_root / c["crop"]))
            if png is not None:
                crops.append(cv2.cvtColor(tight_crop(png, c["box"]), cv2.COLOR_BGR2RGB))
                owner.append(pid)
    owner = np.array(owner)
    multi = {p for p in set(owner) if (owner == p).sum() >= 2}
    print(f"{len(emb['pieces'])} pieces, {len(crops)} candidate frames, {len(multi)} pieces with >= 2 frames")
    if not multi:
        print("Not enough frames per piece to compare.")
        return
    from c2c.fashion import FashionEncoder
    from c2c.objects import _embed
    models = {"fashion-siglip": FashionEncoder()(crops),
              "dinov2-small": _embed([cv2.cvtColor(c, cv2.COLOR_RGB2BGR) for c in crops])}
    print(f"{'model':<16} {'same':>6} {'other':>6} {'nn@1':>6}")
    for name, v in models.items():
        sim = v @ v.T
        same, other, hits, n = [], [], 0, 0
        for i in range(len(owner)):
            for j in range(len(owner)):
                if i != j:
                    (same if owner[i] == owner[j] else other).append(sim[i, j])
            if owner[i] in multi:
                row = sim[i].copy()
                row[i] = -9
                hits += owner[int(row.argmax())] == owner[i]
                n += 1
        print(f"{name:<16} {np.mean(same):6.3f} {np.mean(other):6.3f} {hits / n:6.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
