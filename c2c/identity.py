"""
identity.py — V2 per-frame face check for outfit views.

Face clustering works on whole TRACKS.  When the person tracker switches people inside one
track (a missed camera cut in a crowded room, people crossing), every frame of that track
inherits the track's identity, so another person's clothes can end up in a character's
outfits.  Here each kept outfit view is checked on its own face:

    own   = average SFace similarity of the view's face to the tracks of its character
    other = the best such average over every other face cluster with >= 3 face tracks

The view is rejected only when the face does NOT look like the character (own < own_max) AND
clearly looks like someone else (other >= other_min).  SFace's usual same-person cut-off is
0.363, so 0.34 / 0.45 sit on either side of it.  A side profile that matches nobody well is
kept (its identity comes from the track, as before).
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

REASON = "Face in this frame is another person"


class ViewIdentity:
    def __init__(self, recognition_model: Path, found: list, candidates: list, *,
                 own_max: float, other_min: float, min_tracks: int = 3):
        self.model = str(recognition_model)
        self.own_max, self.other_min = own_max, other_min
        vec = {t["id"]: v for t, v, _ in found if v is not None}
        self.own: dict[str, np.ndarray] = {}        # every cluster with a face track
        self.clusters: dict[str, np.ndarray] = {}   # "someone else" candidates: >= min_tracks
        for c in candidates:
            cid = c.id if hasattr(c, "id") else c["id"]
            tids = c.track_ids if hasattr(c, "track_ids") else c["track_ids"]
            vs = [vec[str(t)] for t in tids if str(t) in vec]
            if vs:
                self.own[cid] = np.stack(vs).astype(np.float32)
                if len(vs) >= min_tracks:
                    self.clusters[cid] = self.own[cid]
        # One shared SFace behind a lock: OpenCV already uses every core inside one call
        # (15 ms/face); several mask threads calling it at once fight for the CPU (3x slower).
        self._lock = threading.Lock()
        self._rec = None

    def _embed(self, image, row) -> np.ndarray:
        with self._lock:
            if self._rec is None:
                self._rec = cv2.FaceRecognizerSF.create(self.model, "")
            return self._rec.feature(self._rec.alignCrop(image, row)).flatten().astype(np.float32)

    def scores(self, image: np.ndarray, face_box, landmarks, cast: str) -> tuple[float, float] | None:
        """(own, other) similarities, or None when there is nothing to compare."""
        own_mat = self.own.get(cast)
        if own_mat is None or not face_box or not landmarks:
            return None
        x1, y1, x2, y2 = face_box
        row = np.array([x1, y1, x2 - x1, y2 - y1, *np.ravel(landmarks), 1.0], np.float32)
        v = self._embed(image, row)
        v /= max(float(np.linalg.norm(v)), 1e-9)
        own = float((own_mat @ v).mean())
        other = max((float((m @ v).mean()) for cid, m in self.clusters.items() if cid != cast), default=-1.0)
        return own, other

    def is_other_person(self, image, face_box, landmarks, cast) -> tuple[bool, float | None, float | None]:
        s = self.scores(image, face_box, landmarks, cast)
        if s is None:
            return False, None, None
        own, other = s
        return (own < self.own_max and other >= self.other_min), own, other
