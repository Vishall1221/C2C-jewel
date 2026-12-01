"""Synthetic test video with known cuts (no external assets)."""
from pathlib import Path

import cv2
import numpy as np

# (frames, hue 0-179, brightness) — 24 fps
SCENES = [(60, 10, 200), (48, 70, 90), (20, 120, 220), (72, 30, 60), (36, 150, 180)]
FPS = 24


def make_video(path: Path, w: int = 640, h: int = 360, seed: int = 1) -> list[int]:
    """Write the clip, return the true cut frame indices (start of scenes 2..n)."""
    rng = np.random.default_rng(seed)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    cuts, idx = [], 0
    for n, (frames, hue, val) in enumerate(SCENES):
        if n:
            cuts.append(idx)
        base = np.full((h, w, 3), (hue, 200, val), np.uint8)
        base = cv2.cvtColor(base, cv2.COLOR_HSV2BGR)
        yy, xx = np.mgrid[0:h, 0:w]
        for f in range(frames):
            img = base.astype(np.int16)
            img += ((xx * (n + 1) // 8 + f) % 24 - 12)[..., None].astype(np.int16)   # slowly moving texture
            img += rng.integers(-3, 4, img.shape, dtype=np.int16)
            writer.write(np.clip(img, 0, 255).astype(np.uint8))
            idx += 1
    writer.release()
    return cuts
