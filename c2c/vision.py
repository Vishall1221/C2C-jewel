"""
vision.py — streaming scan: persons + faces per sampled frame, tracks per shot,
face clusters across shots, ranked cast.

Streaming: frames arrive from `video.FrameStream` (bounded queue), are processed
shot by shot, and are dropped.  Only boxes, face vectors and small JPEG
portraits are kept.  Model calls sit behind tiny adapters (numpy in/out) so the
pipeline logic is testable without torch.

Per sampled frame:
  YuNet faces  -> (cheap, always)
  RF-DETR      -> skipped when the frame is ~identical to the last detected one
  ByteTrack    -> fresh tracker for every shot (identity across shots is by face)
Per shot end:
  tracklets with the same face that never share a frame are merged (union-find)
After the stream:
  constrained average-link clustering of tracks by face -> screen-time ranking
"""
from __future__ import annotations

import math
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .clustering import constrained_hac, merge_tracklets, repair_clusters
from .errors import UserError
from .timing import NULL, Recorder
from .video import FrameStream, SampledFrame, Timeline, _fast_small, probe_duration_s

TRACKLET_COS = 0.55          # within-shot tracklet merge threshold
STATIC_MAD = 2.0             # mean abs diff (0-255) on a 64x36 thumbnail
MIN_FACE_H = 40              # face-first gate: face must be at least this tall
# V2 identity-switch split: a track whose faces turn into another person (tracker id switch,
# missed camera cut) is cut in two.  Two faces in a row must both match the track's identity so
# far below SWITCH_OUT and match each other at >= SWITCH_AGREE (two bad side profiles do not
# agree with each other; a real new person does).  SFace same-person cut-off is ~0.36.
SWITCH_OUT = 0.25
SWITCH_AGREE = 0.35


# ── Image helpers ─────────────────────────────────────────────────────────────

def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-8)


def _resize_cap(image: np.ndarray, pixels: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(1.0, pixels / max(h, w))
    if scale == 1.0:
        return image
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def _encode_jpeg(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", _resize_cap(image, 1600), [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise UserError("Could not encode frame as JPEG.")
    return buf.tobytes()


def _image_quality(image: np.ndarray) -> float:
    gray = cv2.cvtColor(_resize_cap(image, 400), cv2.COLOR_BGR2GRAY)
    focus = min(1.0, math.log1p(cv2.Laplacian(gray, cv2.CV_32F).var()) / 6)
    exposure = float(np.mean((gray > 24) & (gray < 246)))
    size_score = min(1.0, min(image.shape[:2]) / 320)
    return float(0.50 * focus + 0.25 * exposure + 0.25 * size_score)


def _thumb(image: np.ndarray) -> np.ndarray:
    """64x36 grey thumbnail for the static-frame test (cheap anti-aliased)."""
    small = _fast_small(image, 128, 72)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


# ── Faces ─────────────────────────────────────────────────────────────────────

FACE_WORKERS = 2          # parallel YuNet calls (3 was no faster on 14 cores)
FACE_LOOKAHEAD = 2        # samples whose face detection starts before they are processed
EMBED_WORKERS = 2         # parallel SFace workers (embed_wait was 14.5 s of a 56 s GPU scan)


@dataclass
class Face:
    vector: np.ndarray
    portrait: bytes
    quality: float
    time_ms: int
    box: tuple[int, int, int, int]
    landmarks: list | None = None


def _face_proposals(image: np.ndarray, detector) -> list:
    reduced = _resize_cap(image, 1280)
    h, w = reduced.shape[:2]
    detector.setInputSize((w, h))
    _, dets = detector.detect(reduced)
    if dets is None:
        return []
    dets[:, :14] *= np.tile([image.shape[1] / w, image.shape[0] / h], 7)
    return [row for row in dets if min(row[2:4]) >= 27]


def _described_face(image, row, recognizer, ms, *, portrait=True) -> Face | None:
    cropped = recognizer.alignCrop(image, row)
    quality = 0.68 * _image_quality(cropped) + 0.32 * min(1.0, row[2] / 120)
    if quality < 0.37:
        return None
    vector = _unit(recognizer.feature(cropped).flatten())
    x, y, w, h = (round(float(v)) for v in row[:4])
    return Face(
        vector=vector,
        portrait=_encode_jpeg(cropped) if portrait else b"",
        quality=float(quality),
        time_ms=ms,
        box=(x, y, x + w, y + h),
        landmarks=row[4:14].reshape(5, 2).round(2).tolist(),
    )


def _face_assignments(image, boxes, detector, recognizer, ms, face_rows=None) -> dict[int, Face]:
    if not len(boxes):
        return {}
    if face_rows is None:
        face_rows = _face_proposals(image, detector)
    proposals: dict[int, list] = defaultdict(list)
    for row in face_rows:
        x, y, w, h = row[:4]
        cx, cy = x + w / 2, y + h / 2
        scores = []
        for idx, (x1, y1, x2, y2) in enumerate(boxes):
            if x1 <= cx <= x2 and y1 <= cy <= y1 + 0.55 * (y2 - y1):
                nx = (cx - x1) / (x2 - x1)
                ny = (cy - y1) / (y2 - y1)
                scores.append((abs(nx - 0.5) + 1.3 * abs(ny - 0.15), idx))
        scores.sort()
        if not scores or (len(scores) > 1 and scores[1][0] - scores[0][0] < 0.09):
            continue
        proposals[scores[0][1]].append(row)
    faces = {}
    for idx, rows in proposals.items():
        if len(rows) != 1:
            continue
        face = _described_face(image, rows[0], recognizer, ms)
        if face is not None:
            faces[idx] = face
    return faces


# ── Model adapters (numpy in / numpy out) ─────────────────────────────────────

class RFDetrPersons:
    """RF-DETR Small -> (xyxy float32 [n,4], confidence float32 [n]).

    Uses RF-DETR's optimized predictor (TorchScript on CPU, CUDA graphs + fp16 on
    GPU) — up to ~2x faster than the plain `predict`.  Each optimization is
    checked with one warm-up call; anything that fails falls back to plain mode.
    """

    def __init__(self, weights: Path, device: str):
        import warnings
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"torch\..*")
        from rfdetr import RFDETRSmall
        self.device = device
        self.model = RFDETRSmall(pretrain_weights=str(weights), device=device)
        self.predictor = self.model
        self.mode = "plain"
        self._optimize()

    def _optimize(self) -> None:
        try:
            import torch
        except ImportError:
            return
        dtypes = [torch.float16, torch.float32] if self.device == "cuda" else [torch.float32]
        probe = np.zeros((360, 640, 3), np.uint8)
        failures = []
        for dtype in dtypes:
            name = str(dtype).replace("torch.", "")
            if callable(getattr(self.model, "inference", None)):           # rfdetr >= 1.5
                try:
                    pred = self.model.inference(compile=True, batch_size=1, dtype=dtype)
                    pred.predict(probe, threshold=0.5)
                    self.predictor, self.mode = pred, f"inference/{name}"
                    return
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"inference/{name}: {type(exc).__name__}")
            if callable(getattr(self.model, "optimize_for_inference", None)):  # older rfdetr
                try:
                    self.model.optimize_for_inference(compile=True, batch_size=1, dtype=dtype)
                    self.model.predict(probe, threshold=0.5)
                    self.predictor, self.mode = self.model, f"optimize_for_inference/{name}"
                    return
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"optimize_for_inference/{name}: {type(exc).__name__}")
                    if callable(getattr(self.model, "remove_optimized_model", None)):
                        self.model.remove_optimized_model()
        self.predictor, self.mode = self.model, "plain (" + "; ".join(failures) + ")" if failures else "plain"

    def __call__(self, bgr: np.ndarray):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        detected = self.predictor.predict(rgb, threshold=0.15)
        det = detected[detected.class_id == 1] if hasattr(detected, "class_id") else detected
        boxes = det.xyxy.round().astype(int)
        valid = (boxes[:, 2] - boxes[:, 0] >= 22) & (boxes[:, 3] - boxes[:, 1] >= 30)
        det = det[valid].with_nms(0.65)
        conf = det.confidence if det.confidence is not None else np.zeros(len(det))
        return det.xyxy.astype(np.float32), np.asarray(conf, np.float32)


class ByteTrack:
    """roboflow ByteTrack behind a numpy interface. One instance per shot."""

    def __init__(self, fps: float):
        import supervision as sv
        from trackers import ByteTrackTracker
        self._sv = sv
        self._tracker = ByteTrackTracker(
            frame_rate=fps, lost_track_buffer=60, track_activation_threshold=0.40,
            high_conf_det_threshold=0.40, minimum_consecutive_frames=1)

    def update(self, xyxy: np.ndarray, conf: np.ndarray, ms: int):
        det = self._sv.Detections(xyxy=xyxy, confidence=conf, class_id=np.ones(len(xyxy), int))
        tracked = self._tracker.update(det, timestamp=ms / 1000)
        if len(tracked):
            tracked = tracked[tracked.tracker_id >= 0]
        if not len(tracked):
            return np.zeros((0, 4), np.float32), np.zeros(0, int)
        return tracked.xyxy, np.asarray(tracked.tracker_id, int)


class CvFaces:
    """YuNet + SFace."""

    def __init__(self, face_model: Path, recognition_model: Path):
        self._face_model = str(face_model)
        self._recognition_model = str(recognition_model)
        self.detector = self._new_detector()
        self.recognizer = cv2.FaceRecognizerSF.create(self._recognition_model, "")
        self._local = threading.local()      # one YuNet / SFace per worker thread (cv2 nets are not shared)

    def _new_detector(self):
        return cv2.FaceDetectorYN.create(self._face_model, "", (320, 320), 0.85, 0.3, 500)

    def rows(self, image: np.ndarray) -> list:
        det = getattr(self._local, "detector", None)
        if det is None:
            det = self._local.detector = self._new_detector()
        return _face_proposals(image, det)

    def assign(self, image, boxes, rows, ms) -> dict[int, Face]:
        rec = getattr(self._local, "recognizer", None)
        if rec is None:
            rec = self._local.recognizer = cv2.FaceRecognizerSF.create(self._recognition_model, "")
        return _face_assignments(image, boxes, self.detector, rec, ms, rows)


def pick_device(device: str) -> str:
    """auto -> cuda (NVIDIA) -> mps (Apple silicon GPU) -> cpu."""
    if device != "auto":
        return device
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _yolo_weights(name: str) -> str:
    """models/<name>.pt, downloaded by ultralytics on first use."""
    from .config import MODELS_DIR
    path = MODELS_DIR / f"{name}.pt"
    if not path.is_file():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        try:
            from ultralytics.utils.downloads import attempt_download_asset
            attempt_download_asset(str(path))
        except Exception:  # noqa: BLE001 - fall back to ultralytics' own resolution by name
            pass
    return str(path) if path.is_file() else f"{name}.pt"


class YoloPersons:
    """Ultralytics YOLO11 persons -> (xyxy float32 [n,4], confidence float32 [n]).

    Same contract and size filter as RFDetrPersons. ~5-20x cheaper than RF-DETR Small
    on CPU; runs on CUDA (fp16) or Apple MPS when available.
    """

    def __init__(self, name: str, device: str):
        from ultralytics import YOLO
        self.device = device
        self.half = device == "cuda"
        self.model = YOLO(_yolo_weights(name))
        self.mode = f"{name} on {device}{' fp16' if self.half else ''}"
        self(np.zeros((360, 640, 3), np.uint8))          # warm-up (first call builds the graph)

    def __call__(self, bgr: np.ndarray):
        result = self.model.predict(bgr, classes=[0], conf=0.15, iou=0.65, imgsz=640,
                                    device=self.device, half=self.half, verbose=False)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
        conf = boxes.conf.cpu().numpy().astype(np.float32)
        wh = np.rint(xyxy[:, 2:] - xyxy[:, :2])
        keep = (wh[:, 0] >= 22) & (wh[:, 1] >= 30)
        return xyxy[keep], conf[keep]


# ── Track builder ─────────────────────────────────────────────────────────────

@dataclass
class _TrackBuilder:
    id: str
    shot_id: str
    start_ms: int
    end_ms: int
    visible_ms: int = 0
    area_sum: float = 0.0
    count: int = 0
    frames: set = field(default_factory=set)
    faces: list = field(default_factory=list)
    id_sum: np.ndarray | None = None      # quality-weighted sum of every face vector so far
    suspect: tuple | None = None          # (face, frame_track dict) disagreeing with id_sum

    def identity(self) -> np.ndarray | None:
        return None if self.id_sum is None else _unit(self.id_sum)

    def note_face(self, face: Face) -> None:
        v = face.vector * face.quality
        self.id_sum = v.copy() if self.id_sum is None else self.id_sum + v

    def add(self, ms: int, area: float, visible_ms: int, face: Face | None, frame: int):
        self.end_ms = ms
        self.visible_ms += visible_ms
        self.area_sum += area
        self.count += 1
        self.frames.add(frame)
        if face:
            near = next((f for f in self.faces if f.time_ms // 650 == ms // 650), None)
            if near is None or face.quality > near.quality:
                if near is not None:
                    self.faces = [f for f in self.faces if f is not near]
                self.faces.append(face)
                self.faces.sort(key=lambda f: f.quality, reverse=True)
                self.faces = self.faces[:10]

    def mean_vector(self) -> tuple[np.ndarray | None, list[str]]:
        flags: list[str] = []
        if not self.faces:
            return None, ["No clear face in this track."]
        vecs = np.stack([f.vector for f in self.faces])
        if len(vecs) >= 2 and np.min(vecs @ vecs.T) < 0.18:
            return None, ["Face matches disagree in this track."]
        return _unit(np.average(vecs, axis=0, weights=[f.quality for f in self.faces])), flags

    def absorb(self, other: "_TrackBuilder") -> None:
        self.start_ms = min(self.start_ms, other.start_ms)
        self.end_ms = max(self.end_ms, other.end_ms)
        self.visible_ms += other.visible_ms
        self.area_sum += other.area_sum
        self.count += other.count
        self.frames |= other.frames
        self.faces = sorted(self.faces + other.faces, key=lambda f: f.quality, reverse=True)[:10]

    def finish(self) -> tuple[dict, np.ndarray | None, list[Face]]:
        vector, flags = self.mean_vector()
        track = {"id": self.id, "shot_id": self.shot_id, "start_ms": self.start_ms,
                 "end_ms": self.end_ms, "visible_ms": self.visible_ms,
                 "prominence": self.area_sum / max(self.count, 1), "flags": flags}
        return track, vector, list(self.faces)   # all kept faces (<= 10), best first


# ── Per-shot state ────────────────────────────────────────────────────────────

@dataclass
class _ShotState:
    number: int
    shot_id: str
    tracker: object | None = None
    builders: dict = field(default_factory=dict)
    splits: dict = field(default_factory=dict)   # tracker id -> number of identity splits
    rows: list = field(default_factory=list)
    seen: int = 0
    pending: tuple | None = None          # first sample, held until we know the shot has a 2nd
    prev_ms: int | None = None
    det_thumb: np.ndarray | None = None   # thumbnail of the last frame the detector actually ran on
    det_last: tuple | None = None         # (xyxy, conf) from that frame


@dataclass
class ScanResult:
    candidates: list[dict]
    tracks: list[dict]
    tracking_rows: list[dict]
    timeline: Timeline
    sampled_frames: int
    stats: dict
    found: list = field(default_factory=list)   # (track, face vector, faces) for the face store


class Scanner:
    def __init__(self, *, fps, detector, tracker_factory, faces, static_skip=True,
                 face_first=False, split_tracks=False, rec: Recorder = NULL):
        self.fps = fps
        self.detector = detector
        self.tracker_factory = tracker_factory
        self.faces = faces
        self.static_skip = static_skip
        self.face_first = face_first
        self.split_tracks = split_tracks
        self.rec = rec
        self.step_ms = 1000.0 / fps
        self.found: list = []              # (track dict, vector, faces)
        self.rows: list = []
        self.state: _ShotState | None = None
        self.samples = 0
        # Face detection (OpenCV, releases the GIL) runs beside the person detector and starts
        # FACE_LOOKAHEAD samples early on FACE_WORKERS threads. On GPU the person detector takes
        # ~40 ms/sample and YuNet ~94 ms, so one face worker set the pace (cold-gpu-1: 56 s of
        # a 75 s scan). Two workers: 76 -> 35 ms/frame on 120 frames, identical detections.
        self._pool = None if face_first else ThreadPoolExecutor(max_workers=FACE_WORKERS, thread_name_prefix="faces")
        self._ahead: deque = deque()         # (sample, future face rows) not yet processed
        # face embedding of sample N overlaps person detection of sample N+1; results are
        # consumed in sample order (_drain), so EMBED_WORKERS only changes the timing
        self._embed_pool = None if face_first else ThreadPoolExecutor(max_workers=EMBED_WORKERS, thread_name_prefix="embed")
        self._inflight: deque = deque()

    def _face_rows(self, image):
        t = perf_counter()
        rows = self.faces.rows(image)
        self.rec.count("t_face_detect_s", perf_counter() - t)
        return rows

    # ── detection with skipping ──────────────────────────────────────────────
    def _detect(self, st: _ShotState, sample: SampledFrame, face_rows: list):
        empty = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
        if self.face_first and st.seen > 0 and not any(r[3] >= MIN_FACE_H for r in face_rows):
            self.rec.count("detector_skipped_no_face")
            return empty
        if self.static_skip:
            thumb = _thumb(sample.image)
            if (st.det_thumb is not None and st.det_last is not None
                    and float(np.mean(np.abs(thumb - st.det_thumb))) < STATIC_MAD):
                self.rec.count("detector_skipped_static")
                return st.det_last[0].copy(), st.det_last[1].copy()
            st.det_thumb = thumb
        self.rec.count("detector_calls")
        t = perf_counter()
        out = self.detector(sample.image)
        self.rec.count("t_person_detector_s", perf_counter() - t)
        st.det_last = (out[0].copy(), out[1].copy())
        return out

    # ── one sample through tracker + faces ───────────────────────────────────
    # Three steps so face embedding (SFace, ~25-45 ms per face on CPU) runs on a worker
    # thread while the person detector handles the NEXT sample:
    #   _track    (main thread, in order)  tracker update -> boxes
    #   _assign   (embed worker)           faces matched to boxes + SFace vectors
    #   _finalize (main thread, in order)  track builders + tracking row
    # Results are identical to running them back to back; only the timing overlaps.
    def _assign(self, image, boxes, face_rows, ms):
        t = perf_counter()
        matched = self.faces.assign(image, boxes, face_rows, ms) if len(boxes) else {}
        self.rec.count("t_face_embed_s", perf_counter() - t)
        return matched

    def _process(self, st: _ShotState, sample: SampledFrame, xyxy, conf, face_rows, single: bool):
        ms = sample.ms
        if single:
            keep = conf >= 0.40 if len(conf) else np.zeros(0, bool)
            boxes_f, ids = xyxy[keep], np.arange(int(keep.sum()))
        else:
            t = perf_counter()
            boxes_f, ids = st.tracker.update(xyxy, conf, ms)
            self.rec.count("t_tracker_s", perf_counter() - t)
        boxes = np.rint(boxes_f).astype(int).reshape(-1, 4)
        if self._embed_pool is None:
            self._finalize(st, sample, boxes, ids, self._assign(sample.image, boxes, face_rows, ms))
        else:
            fut = self._embed_pool.submit(self._assign, sample.image, boxes, face_rows, ms)
            self._inflight.append((st, sample, boxes, ids, fut))

    def _drain(self, keep: int = 0) -> None:
        """Finalize embedded samples in order, leaving at most `keep` still in flight."""
        while len(self._inflight) > keep:
            st, sample, boxes, ids, fut = self._inflight.popleft()
            t = perf_counter()
            matched = fut.result()
            self.rec.count("t_embed_wait_s", perf_counter() - t)
            self._finalize(st, sample, boxes, ids, matched)

    def _finalize(self, st: _ShotState, sample: SampledFrame, boxes, ids, matched: dict) -> None:
        ms = sample.ms
        h, w = sample.image.shape[:2]
        if st.prev_ms is None:
            st.prev_ms = ms
        visible_ms = max(1, round(min(max(250, self.step_ms), max(ms - st.prev_ms, sample.dt_ms))))
        st.prev_ms = ms
        frame_tracks = []
        for pos, (box, tid) in enumerate(zip(boxes, ids)):
            x1, y1, x2, y2 = (int(v) for v in box)
            tid = int(tid)
            area = float((x2 - x1) * (y2 - y1) / (w * h))
            b = st.builders.get(tid)
            if b is None:
                b = st.builders[tid] = _TrackBuilder(f"{st.shot_id}-p{tid:03}", st.shot_id, ms, ms)
            face = matched.get(pos)
            entry = {"track": b.id, "box": [x1, y1, x2, y2],
                     "face_box": list(face.box) if face else None,
                     "face_landmarks": face.landmarks if face else None}
            if face is not None and self.split_tracks:
                b = self._check_switch(st, tid, b, face, entry, ms)
            b.add(ms, area, visible_ms, face, sample.idx)
            if face is not None:
                b.note_face(face)
            entry["track"] = b.id
            frame_tracks.append(entry)
        st.rows.append({"shot": st.shot_id, "frame": sample.idx, "timestamp_ms": ms,
                        "visible_ms": visible_ms, "tracks": frame_tracks})

    def _check_switch(self, st: _ShotState, tid: int, b: _TrackBuilder, face: Face,
                      entry: dict, ms: int) -> _TrackBuilder:
        """Identity-switch split (V2).  Returns the builder this face belongs to."""
        ident = b.identity()
        if ident is None or len(b.faces) < 2:
            return b
        if float(face.vector @ ident) >= SWITCH_OUT:
            b.suspect = None
            return b
        if b.suspect is None:
            b.suspect = (face, entry)
            return b
        first, first_entry = b.suspect
        b.suspect = None
        if float(face.vector @ first.vector) < SWITCH_AGREE:
            return b                         # two different bad faces: no new person
        # confirmed: retire the old builder under a spare key, start a new one at the suspect
        k = st.splits.get(tid, 0) + 1
        st.splits[tid] = k
        st.builders[-(tid + 1) * 1000 - k] = b
        nb = _TrackBuilder(f"{st.shot_id}-p{tid:03}s{k}", st.shot_id, first.time_ms, first.time_ms)
        nb.note_face(first)
        st.builders[tid] = nb
        first_entry["track"] = nb.id         # the suspect frame moves to the new person
        self.rec.count("tracks_split_identity")
        return nb

    # ── shot lifecycle ───────────────────────────────────────────────────────
    def _close_shot(self, st: "_ShotState | None" = None):
        st = st if st is not None else self.state
        if st is None:
            return
        if st.pending is not None:
            sample, xyxy, conf, face_rows = st.pending
            self._process(st, sample, xyxy, conf, face_rows, single=True)
            st.pending = None
        self._drain()
        tids = sorted(st.builders)
        vecs = [st.builders[t].mean_vector()[0] for t in tids]
        roots = merge_tracklets(vecs, [st.builders[t].frames for t in tids], TRACKLET_COS)
        rename: dict[str, str] = {}
        for pos, tid in enumerate(tids):
            root = roots[pos]
            if root != pos:
                keeper = st.builders[tids[root]]
                keeper.absorb(st.builders[tid])
                rename[st.builders[tid].id] = keeper.id
                self.rec.count("tracklets_merged")
        if rename:
            for row in st.rows:
                for t in row["tracks"]:
                    t["track"] = rename.get(t["track"], t["track"])
        for pos, tid in enumerate(tids):
            if roots[pos] == pos:
                self.found.append(st.builders[tid].finish())
        self.rows.extend(st.rows)
        if self.state is st:
            self.state = None

    def feed(self, sample: SampledFrame) -> None:
        self.samples += 1
        if self._pool is None:
            return self._feed(sample, None)
        self._ahead.append((sample, self._pool.submit(self._face_rows, sample.image)))
        if len(self._ahead) > FACE_LOOKAHEAD:
            self._feed(*self._ahead.popleft())

    def _feed(self, sample: SampledFrame, pending_faces) -> None:
        closing = None
        if self.state is None or self.state.number != sample.shot:
            closing = self.state                   # closed after this sample's detection,
            self.state = _ShotState(sample.shot, sample.shot_id, tracker=self.tracker_factory())
        st = self.state                            # so its last faces embed meanwhile
        if self._pool is None:                     # face-first needs faces before detecting
            if closing is not None:
                self._close_shot(closing)
            face_rows = self._face_rows(sample.image)
            xyxy, conf = self._detect(st, sample, face_rows)
        else:
            xyxy, conf = self._detect(st, sample, [])
            t = perf_counter()
            face_rows = pending_faces.result()
            self.rec.count("t_face_wait_s", perf_counter() - t)
            if closing is not None:
                self._close_shot(closing)
        self._drain(keep=EMBED_WORKERS)            # older samples' faces, in order
        st.seen += 1
        if st.seen == 1:
            st.pending = (sample, xyxy, conf, face_rows)
            return
        if st.pending is not None:
            p_sample, p_xyxy, p_conf, p_rows = st.pending
            st.pending = None
            self._process(st, p_sample, p_xyxy, p_conf, p_rows, single=False)
        self._process(st, sample, xyxy, conf, face_rows, single=False)

    def finish(self) -> None:
        while self._ahead:
            self._feed(*self._ahead.popleft())
        self._close_shot()
        self._drain()
        for pool in (self._pool, self._embed_pool):
            if pool is not None:
                pool.shutdown(wait=True)
        self._pool = self._embed_pool = None


# ── Cast clustering and ranking ───────────────────────────────────────────────

def cluster_tracks(found: list, tau: float, repair: dict | None = None,
                   double_out: set | None = None) -> list[list[int]]:
    """Cluster tracks (with a face vector) by face; cannot-link = same shot, overlapping frames.
    repair (V2): {"merge_tau", "double_tau", "outlier_tau"} -> clustering.repair_clusters.
    double_out: filled with the found-indices of clusters suspected to be a double role."""
    items = [i for i, (_, vec, _) in enumerate(found) if vec is not None]
    if not items:
        return []
    mat = np.stack([found[i][1] for i in items]).astype(np.float32)
    sim = mat @ mat.T
    n = len(items)
    cannot = np.zeros((n, n), dtype=bool)
    by_shot: dict[str, list[int]] = defaultdict(list)
    for k, i in enumerate(items):
        by_shot[found[i][0]["shot_id"]].append(k)
    for ks in by_shot.values():
        for a in ks:
            ta = found[items[a]][0]
            for b in ks:
                if a < b:
                    tb = found[items[b]][0]
                    if min(ta["end_ms"], tb["end_ms"]) >= max(ta["start_ms"], tb["start_ms"]):
                        cannot[a, b] = cannot[b, a] = True
    labels = constrained_hac(sim, cannot, tau)
    groups: dict[int, list[int]] = defaultdict(list)
    for k, lab in enumerate(labels):
        groups[int(lab)].append(k)
    clusters = list(groups.values())
    if repair:
        weights = np.array([max((f.quality for f in found[i][2]), default=0.5)
                            * min(len(found[i][2]), 5) for i in items], np.float32)
        clusters, double = repair_clusters(
            clusters, mat, cannot, np.maximum(weights, 1e-3),
            outlier_tau=repair.get("outlier_tau", -2.0), merge_tau=repair.get("merge_tau", 2.0),
            double_tau=repair.get("double_tau", 2.0), mean_link=bool(repair.get("mean_link", 0)))
        if double_out is not None:
            double_out.update(items[clusters[n][0]] for n in double)
    return [[items[k] for k in c] for c in clusters]


def group_cast(found: list, root: Path | None, *, tau: float,
               repair: dict | None = None) -> tuple[list[dict], list[dict]]:
    """root=None: cluster only, write no portrait files (used by `c2c replay`)."""
    double: set = set()
    clusters = cluster_tracks(found, tau, repair, double)

    def rank(members):
        tracks = [found[i][0] for i in members]
        return (-sum(t["visible_ms"] for t in tracks),
                -len({t["shot_id"] for t in tracks}),
                min(t["start_ms"] for t in tracks))

    clusters.sort(key=rank)
    candidates = []
    for n, members in enumerate(clusters, 1):
        cid = f"cast-{n:03}"
        tracks = [found[i][0] for i in members]
        options = sorted((f for i in members for f in found[i][2][:2]), key=lambda f: (-f.quality, f.time_ms))
        used: set[int] = set()
        portraits: list[str] = []
        for face in options:
            if face.time_ms // 1000 in used:
                continue
            used.add(face.time_ms // 1000)
            rel = Path("characters") / cid / f"photo-{len(portraits) + 1}.jpg"
            if root is not None:
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(face.portrait)
            portraits.append(rel.as_posix())
            if len(portraits) == 3:
                break
        candidates.append({
            "id": cid, "track_ids": sorted(t["id"] for t in tracks),
            "shots": len({t["shot_id"] for t in tracks}),
            "visible_ms": sum(t["visible_ms"] for t in tracks), "portraits": portraits,
            "flags": ["double role suspected"] if members[0] in double or any(m in double for m in members) else [],
        })
    return candidates, [t for t, _, _ in found]


# ── Entry point ───────────────────────────────────────────────────────────────

def scan_video(source: Path, config, model_paths: dict, root: Path, rec: Recorder = NULL,
               *, detector=None, tracker_factory=None, faces=None, backend: str = "auto",
               cluster: bool = True) -> ScanResult:
    """
    Single decode pass + streaming person/face scan.  Adapters can be injected
    (tests); otherwise the real models are loaded from `model_paths`.
    """
    from . import threads
    threads.apply_runtime()
    fps = config.video.sample_fps
    if detector is None:
        device = pick_device(config.pipeline.device)
        threads.for_device(device)
        name = config.pipeline.person_detector
        rec.event("scan", f"Loading person detector {name} on {device}")
        if name == "rfdetr-small":
            detector = RFDetrPersons(model_paths["person"], device)
        else:
            detector = YoloPersons(name, device)
        rec.note("device", device)
        rec.note("person_detector", detector.mode)
        rec.event("scan", f"Person detector mode: {detector.mode}")
    if faces is None:
        faces = CvFaces(model_paths["face"], model_paths["recognition"])
    if tracker_factory is None:
        tracker_factory = lambda: ByteTrack(fps)  # noqa: E731

    scanner = Scanner(fps=fps, detector=detector, tracker_factory=tracker_factory, faces=faces,
                      static_skip=config.pipeline.static_skip, face_first=config.pipeline.face_first,
                      split_tracks=getattr(config.pipeline, "track_split", False), rec=rec)
    v = config.video
    stream = FrameStream(
        source, fps=fps, threshold=v.cut_threshold, min_content=v.cut_min_content,
        window=v.cut_window, min_len=v.cut_min_len, queue_size=config.pipeline.queue_size,
        frames_dir=root / "frames", backend=backend)
    expected = max(1, round(probe_duration_s(source) * fps))
    waited = perf_counter()
    for sample in stream:
        rec.count("t_decode_wait_s", perf_counter() - waited)
        scanner.feed(sample)
        waited = perf_counter()
        if scanner.samples % 25 == 0:
            n = scanner.samples
            rec.event("scan", f"Scanned {n} of ~{expected} sampled frames (shot {sample.shot + 1})",
                      min(n, expected), expected)
    scanner.finish()
    rec.count("max_queue_depth", stream.max_queue_depth)

    if cluster:
        rec.event("scan", "Grouping people by face")
        candidates, tracks = group_cast(scanner.found, root, tau=config.pipeline.face_tau)
    else:   # V2: the cast stage clusters later from the saved face store
        candidates, tracks = [], [t for t, _, _ in scanner.found]
    return ScanResult(candidates, tracks, scanner.rows, stream.timeline, scanner.samples,
                      {"shots": len(stream.timeline.shots), "tracks": len(tracks)}, scanner.found)
