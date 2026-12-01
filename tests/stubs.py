"""Numpy-only stand-ins for RF-DETR / ByteTrack / YuNet+SFace."""
import numpy as np

from c2c.vision import Face


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


class StubDetector:
    def __init__(self):
        self.calls = 0

    def __call__(self, bgr):
        self.calls += 1
        h, w = bgr.shape[:2]
        return (np.array([[w * 0.3, h * 0.1, w * 0.7, h * 0.95]], np.float32), np.array([0.9], np.float32))


class FragmentingTracker:
    """One person; the id changes every `period` updates (simulates ByteTrack id switches)."""
    def __init__(self, period=2):
        self.n, self.period = 0, period

    def update(self, xyxy, conf, ms):
        tid = self.n // self.period
        self.n += 1
        return xyxy, np.full(len(xyxy), tid, int)


class SteadyTracker:
    def update(self, xyxy, conf, ms):
        return xyxy, np.zeros(len(xyxy), int)


class StubFaces:
    """Identity chosen by shot number: person_of(shot) -> vector."""
    def __init__(self, person_of, shot_of_ms):
        self.person_of, self.shot_of_ms = person_of, shot_of_ms

    def rows(self, image):
        return [np.array([0, 0, 80, 80])]

    def assign(self, image, boxes, rows, ms):
        vec = self.person_of(self.shot_of_ms(ms))
        return {i: Face(vec, b"\xff\xd8stub", 0.9, ms, (10, 10, 90, 90), None) for i in range(len(boxes))}
