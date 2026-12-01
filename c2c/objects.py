"""
objects.py — foreground objects of the cast (stage `objects`): car, motorcycle, bicycle,
handbag, cell phone.

Own stage, own detector pass, so the person scan and its tracks never change:
  1. every cached sample that shows a cast member -> YOLO11 (OBJECT_DETECTOR, default yolo11m)
     at OBJECT_IMGSZ (default 1280: phones and handbags are small) for the object classes;
  2. ByteTrack per shot and per class -> object tracks;
  3. person <-> object rules per sample (riding, in the car, holding, posing with) against the
     cast's person boxes; an object track belongs to the cast member it is linked with most,
     and needs >= MIN_SAMPLES linked samples (one-frame coincidences are dropped);
  4. tracks of one character and class are merged across shots when they look alike
     (DINOv2 CLS cosine + HSV histogram) -> one entry per physical object;
  5. prominence = linked screen time x size x interaction weight;
  6. best crops re-decoded from the source (no JPEG recompression) for the Gemini make/model call.
Licence plates are never read (privacy).
"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .clustering import UnionFind
from .timing import NULL, Recorder

OBJECT_VERSION = 2       # 2: one ridden vehicle per person per frame, riders not "with" parked bikes
COCO_CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle", 7: "car", 26: "handbag", 67: "cell phone"}  # truck -> car (SUVs, jeeps)
CONF = {"bicycle": 0.30, "car": 0.30, "motorcycle": 0.30, "handbag": 0.25, "cell phone": 0.25}
MIN_SAMPLES = 2
WEIGHT = {"riding": 1.0, "in car": 1.0, "holding": 0.8, "with": 0.5}
HINT = {
    "riding": "{cls} ridden by the character",
    "in car": "{cls} the character is sitting in or driving",
    "holding": "{cls} held or carried by the character",
    "with": "{cls} the character is posing with or standing next to",
}
CROPS_PER_OBJECT = 3
MERGE_COS = 0.75
MERGE_HIST = 0.60


# ── geometry rules ────────────────────────────────────────────────────────────

def _inter(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _area(b) -> float:
    return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


def interaction(cls: str, obj, person) -> str | None:
    """Rule-based person-object link for one sample; None = not linked."""
    ox1, oy1, ox2, oy2 = obj
    px1, py1, px2, py2 = person
    ow, oh = ox2 - ox1, oy2 - oy1
    pw, ph = px2 - px1, py2 - py1
    inter = _inter(obj, person)
    pcx = (px1 + px2) / 2
    if cls in ("motorcycle", "bicycle"):
        x_overlap = max(0.0, min(ox2, px2) - max(ox1, px1)) / max(1.0, min(ow, pw))
        if (x_overlap >= 0.5 and ox1 - 0.1 * ow <= pcx <= ox2 + 0.1 * ow
                and py1 < oy1 and py2 >= oy1 + 0.3 * oh and inter / _area(person) >= 0.15):
            return "riding"
        gap = max(0.0, max(ox1, px1) - min(ox2, px2))
        if (inter > 0 or gap < 0.15 * ow) and abs(py2 - oy2) < 0.35 * max(ph, oh):
            return "with"
        return None
    if cls == "car":
        if inter / _area(person) >= 0.6 and ph < 0.9 * oh + 0.5 * ph:
            return "in car"
        gap = max(0.0, max(ox1, px1) - min(ox2, px2))
        v_overlap = max(0.0, min(oy2, py2) - max(oy1, py1)) / max(1.0, min(oh, ph))
        if (inter / _area(person) >= 0.1 or gap < 0.1 * ow) and v_overlap >= 0.4:
            return "with"
        return None
    # handbag / cell phone: on the person
    if inter / _area(obj) < 0.6:
        return None
    ocy = (oy1 + oy2) / 2
    if cls == "cell phone" and ocy > py1 + 0.8 * ph:
        return None
    return "holding"


def best_link(cls: str, obj, people: list[tuple[str, list]]) -> tuple[str, str] | None:
    """Among the cast people in a frame: (cast_id, interaction) with the strongest rule."""
    found = []
    for cast_id, box in people:
        how = interaction(cls, obj, box)
        if how:
            found.append((WEIGHT[how], _inter(obj, box) / _area(obj), cast_id, how))
    if not found:
        return None
    found.sort(reverse=True)
    if len(found) > 1 and found[0][:2] == found[1][:2]:
        return None                                  # two cast members tie: ambiguous
    return found[0][2], found[0][3]


VEHICLES = ("car", "motorcycle", "bicycle")


def exclusive_links(frame_links: list, person_box: dict) -> list:
    """One frame: a person rides / sits in at most one vehicle (the one overlapping them most);
    a person who rides or sits in a vehicle is not also "with" the other vehicles around them
    (parked bikes next to a rider)."""
    out, best = [], {}
    for item in frame_links:
        _, cls, box, (cast, how) = item
        if how in ("riding", "in car"):
            share = _inter(box, person_box[cast]) / _area(person_box[cast])
            if cast not in best or share > best[cast][0]:
                best[cast] = (share, item)
    for item in frame_links:
        _, cls, box, (cast, how) = item
        if cls in VEHICLES and cast in best:
            if item is best[cast][1]:
                out.append(item)
            continue
        out.append(item)
    return out


# ── detector ──────────────────────────────────────────────────────────────────

class YoloObjects:
    def __init__(self, name: str, device: str, imgsz: int):
        from ultralytics import YOLO
        from .vision import _yolo_weights
        self.device, self.imgsz = device, imgsz
        self.half = device == "cuda"
        self.model = YOLO(_yolo_weights(name))
        self.mode = f"{name}@{imgsz} on {device}"

    def __call__(self, bgr):
        r = self.model.predict(bgr, classes=sorted(COCO_CLASSES), conf=0.2, iou=0.6, imgsz=self.imgsz,
                               device=self.device, half=self.half, verbose=False)[0]
        out = []
        if r.boxes is None:
            return out
        for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                          r.boxes.cls.cpu().numpy().astype(int)):
            cls = COCO_CLASSES[int(k)]
            if c >= CONF[cls]:
                out.append((cls, [float(x1), float(y1), float(x2), float(y2)], float(c)))
        return out


# ── stage ─────────────────────────────────────────────────────────────────────

def _hsv_hist(bgr) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).ravel()
    return np.sqrt(h / max(1.0, h.sum())).astype(np.float32)


def _pad(box, w, h, frac):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return (max(0, int(x1 - frac * bw)), max(0, int(y1 - frac * bh)),
            min(w, int(x2 + frac * bw)), min(h, int(y2 + frac * bh)))


def build_objects(source: Path, frames_dir: Path, tracking_frames: list, timeline: dict, candidates: list,
                  selection, config, *, device: str, out_dir: Path, root: Path, rec: Recorder = NULL,
                  detector=None, embed=None) -> list[dict]:
    from .video import frame_path, read_frames
    from .vision import ByteTrack
    cast_of = {}
    for c in candidates:
        if c.id in selection.candidate_ids:
            for t in c.track_ids:
                cast_of[t] = c.id
    rows = [fr for fr in tracking_frames if any(t["track"] in cast_of for t in fr["tracks"])]
    if not rows:
        return []
    if detector is None:
        detector = YoloObjects(config.object_detector, device, config.object_imgsz)
        rec.note("object_detector", detector.mode)

    # 1-3: detect, track per shot and class, link to cast
    trackers: dict[tuple[str, str], ByteTrack] = {}
    links: dict[str, list[dict]] = defaultdict(list)       # object track -> linked samples
    t_det = 0.0
    for n, fr in enumerate(rows):
        img = cv2.imread(str(frame_path(frames_dir, fr["frame"])))
        if img is None:
            continue
        h, w = img.shape[:2]
        t = perf_counter()
        dets = detector(img)
        t_det += perf_counter() - t
        people = [(cast_of[t["track"]], t["box"]) for t in fr["tracks"] if t["track"] in cast_of]
        by_cls = defaultdict(list)
        for cls, box, conf in dets:
            by_cls[cls].append((box, conf))
        frame_links = []
        for cls, items in by_cls.items():
            key = (fr["shot"], cls)
            if key not in trackers:
                trackers[key] = ByteTrack(1.0)
            boxes, tids = trackers[key].update(np.array([b for b, _ in items], np.float32),
                                               np.array([c for _, c in items], np.float32), fr["timestamp_ms"])
            for box, tid in zip(boxes, tids):
                link = best_link(cls, box, people)
                if link is not None:
                    frame_links.append((f"{fr['shot']}-{cls.replace(' ', '')}-{int(tid):03d}", cls, box, link))
        for tkey, cls, box, (cast, how) in exclusive_links(frame_links, dict(people)):
            cx = ((box[0] + box[2]) / 2) / w
            links[tkey].append({
                "cls": cls, "cast": cast, "how": how, "frame": fr["frame"],
                "ms": fr["timestamp_ms"], "box": [round(float(v)) for v in box],
                "area": _area(box) / (w * h), "centre": 1 - abs(cx - 0.5) * 2,
                "visible_ms": fr.get("visible_ms", 1000)})
        if n % 25 == 0:
            rec.progress(f"Objects: frame {n + 1}/{len(rows)}", 0.05 + 0.55 * n / len(rows))
    rec.count("t_object_detector_s", t_det)
    rec.count("object_frames", len(rows))

    tracks = []
    for tid, samples in links.items():
        votes = defaultdict(float)
        for s in samples:
            votes[s["cast"]] += WEIGHT[s["how"]]
        owner = max(votes, key=votes.get)
        own = [s for s in samples if s["cast"] == owner]
        if len(own) < MIN_SAMPLES:
            continue
        hows = defaultdict(float)
        for s in own:
            hows[s["how"]] += 1
        tracks.append({"track": tid, "cls": own[0]["cls"], "cast": owner, "samples": own,
                       "how": max(hows, key=lambda h: (hows[h] * WEIGHT[h], WEIGHT[h]))})
    rec.count("object_tracks_linked", len(tracks))
    if not tracks:
        return []

    # 4: merge tracks of one character + class across shots (appearance)
    best_sample = []
    for tr in tracks:
        best_sample.append(max(tr["samples"], key=lambda s: s["area"]))
    feats = []
    for tr, s in zip(tracks, best_sample):
        img = cv2.imread(str(frame_path(frames_dir, s["frame"])))
        x1, y1, x2, y2 = _pad(s["box"], img.shape[1], img.shape[0], 0.02)
        crop = img[y1:y2, x1:x2]
        feats.append((crop, _hsv_hist(crop)))
    vecs = _embed([f[0] for f in feats], embed)
    uf = UnionFind(len(tracks))
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            a, b = tracks[i], tracks[j]
            if a["cast"] != b["cast"] or a["cls"] != b["cls"]:
                continue
            if {s["frame"] for s in a["samples"]} & {s["frame"] for s in b["samples"]}:
                continue                              # seen together = two objects
            cos = float(vecs[i] @ vecs[j])
            hist = float(feats[i][1] @ feats[j][1])
            if cos >= MERGE_COS and hist >= MERGE_HIST:
                uf.union(i, j)
    merged: dict[int, list[int]] = defaultdict(list)
    for i in range(len(tracks)):
        merged[uf.find(i)].append(i)

    # 5: objects + prominence
    objects = []
    for members in merged.values():
        samples = [s for i in members for s in tracks[i]["samples"]]
        cls, cast = tracks[members[0]]["cls"], tracks[members[0]]["cast"]
        hows = defaultdict(float)
        for s in samples:
            hows[s["how"]] += 1
        how = max(hows, key=lambda h: (hows[h] * WEIGHT[h], WEIGHT[h]))
        visible = sum(s["visible_ms"] for s in samples)
        size = float(np.mean([np.sqrt(s["area"]) for s in samples]))
        centre = float(np.mean([s["centre"] for s in samples]))
        prominence = (visible / 1000) * size * (0.5 + 0.5 * centre) * WEIGHT[how]
        oid = sha256(f"{cast}|{cls}|{sorted(tracks[i]['track'] for i in members)}".encode()).hexdigest()[:12]
        objects.append({"id": oid, "cast_id": cast, "class": cls, "interaction": how,
                        "hint": HINT[how].format(cls=cls), "first_ms": min(s["ms"] for s in samples),
                        "visible_ms": visible, "prominence": round(prominence, 3), "samples": len(samples),
                        "tracks": [tracks[i]["track"] for i in members], "_samples": samples})

    # 6: crops from the source (largest, spread over time)
    want: dict[int, list[tuple[dict, dict]]] = defaultdict(list)
    for ob in objects:
        picked = []
        for s in sorted(ob["_samples"], key=lambda s: -s["area"]):
            if all(abs(s["ms"] - p["ms"]) >= 2000 for p in picked):
                picked.append(s)
            if len(picked) >= CROPS_PER_OBJECT:
                break
        for s in picked:
            want[s["frame"]].append((ob, s))
        ob["crops"] = []
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    t = perf_counter()
    for idx, img in read_frames(source, list(want), timeline["times_ms"]):
        h, w = img.shape[:2]
        for ob, s in want[idx]:
            frac = 0.25 if ob["class"] in ("handbag", "cell phone") else 0.08
            x1, y1, x2, y2 = _pad(s["box"], w, h, frac)
            crop = img[y1:y2, x1:x2]
            side = min(crop.shape[:2])
            if side < 384:
                crop = cv2.resize(crop, None, fx=384 / max(1, side), fy=384 / max(1, side),
                                  interpolation=cv2.INTER_CUBIC)
            ok, buf = cv2.imencode(".png", crop)
            if not ok:
                continue
            data = buf.tobytes()
            dest = crops_dir / f"{ob['id']}-f{idx:07d}.png"
            dest.write_bytes(data)
            ob["crops"].append({"path": dest.relative_to(root).as_posix(), "sha256": sha256(data).hexdigest(),
                                "frame": idx, "ms": s["ms"], "box": s["box"]})
    rec.count("t_object_crops_s", perf_counter() - t)
    for ob in objects:
        ob["crops"].sort(key=lambda c: c["ms"])
        ob.pop("_samples")
    objects = [ob for ob in objects if ob["crops"]]
    objects.sort(key=lambda o: (o["cast_id"], -o["prominence"]))
    rec.count("objects_kept", len(objects))
    return objects


def _embed(crops: list[np.ndarray], embed=None) -> np.ndarray:
    """DINOv2-small CLS vectors (unit length). `embed` can be injected (tests)."""
    if embed is not None:
        return embed(crops)
    import torch
    from transformers import Dinov2Model
    from .config import MODELS_DIR
    model = Dinov2Model.from_pretrained(str(MODELS_DIR / "dinov2-small"), local_files_only=True).eval()
    out = []
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    with torch.inference_mode():
        for c in crops:
            x = cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
            x = ((x.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)[None]
            v = model(pixel_values=torch.from_numpy(x)).last_hidden_state[0, 0].numpy()
            out.append(v / max(1e-6, np.linalg.norm(v)))
    return np.array(out, np.float32)
