"""
pose.py — body-part regions for jewellery: where are the ears, nose, forehead, neck, hands,
waist and ankles of one person in one frame?

Pose model (POSE_MODEL):
  rtmw-x      RTMW-x whole-body, 133 keypoints incl. 21 per hand and the feet (default; most
              accurate). Trained on COCO-WholeBody: those dataset terms are NON-COMMERCIAL.
  rtmpose-m   RTMPose-m body, 17 COCO keypoints (Apache-2.0 weights, commercial-safe). Hands are
              estimated from the elbow -> wrist line.
  off         no pose model: ears / nose / forehead / neck from the YuNet face only.

Both models run top-down on the person box the scan already has (rtmlib + ONNX Runtime;
CPU on Windows, CoreML on Apple Silicon when available).

`region_boxes()` is pure geometry (unit-tested with synthetic keypoints): every slot box is
sized from the person's own scale (face width, shoulder width, forearm, shin) so the same rule
works for a close-up and a wide shot.
"""
from __future__ import annotations

import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import MODELS_DIR, UserError

SLOTS = ("ear_l", "ear_r", "nose", "forehead", "neck", "hand_l", "hand_r", "waist", "ankle_l", "ankle_r")
SLOT_NAMES = {
    "ear_l": "the person's left ear (earrings)", "ear_r": "the person's right ear (earrings)",
    "nose": "the nose (nose ring / stud)", "forehead": "the forehead and hair parting (maang tikka)",
    "neck": "the neck and chest (necklaces, chains)", "hand_l": "the person's left wrist and hand (bangles, rings, watch)",
    "hand_r": "the person's right wrist and hand (bangles, rings, watch)", "waist": "the waist (waist belt)",
    "ankle_l": "the person's left ankle and foot (anklet, toe ring)", "ankle_r": "the person's right ankle and foot (anklet, toe ring)",
}

POSE_MODELS = {
    "rtmw-x": {
        "file": "rtmw/rtmw-x-l_384x288.onnx",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/"
               "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip",
        "input": (288, 384), "keypoints": 133,
    },
    "rtmpose-m": {
        "file": "rtmpose/rtmpose-m_body7_256x192.onnx",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
               "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
        "input": (192, 256), "keypoints": 17,
    },
}

KP_TAU = 3.0          # SimCC keypoint score below this = not seen. Measured on clip 1 (RTMW-x):
                      # visible joints 3-7, joints outside the frame / hidden 0.5-2.5
MIN_SIDE = 24         # crops smaller than this (px) cannot show jewellery
# COCO-17 indices (also the first 17 of COCO-WholeBody)
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = range(17)
L_FOOT, R_FOOT = (17, 18, 19), (20, 21, 22)          # big toe, small toe, heel
L_HAND, R_HAND = range(91, 112), range(112, 133)


# ── model ─────────────────────────────────────────────────────────────────────

def ensure_pose_model(name: str) -> Path:
    info = POSE_MODELS.get(name)
    if info is None:
        raise UserError(f"Unknown POSE_MODEL={name}. Use one of {sorted(POSE_MODELS)} or off.")
    dest = MODELS_DIR / info["file"]
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".zip")
    print(f"  Downloading pose model {name} …", flush=True)
    try:
        urllib.request.urlretrieve(info["url"], str(tmp))
        with zipfile.ZipFile(tmp) as z:
            member = next(n for n in z.namelist() if n.endswith(".onnx"))
            dest.write_bytes(z.read(member))
    except Exception as exc:  # noqa: BLE001
        raise UserError(f"Could not download pose model {name}: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)
    return dest


class PoseEstimator:
    """Top-down pose on given person boxes -> (keypoints [K,2] float32, scores [K] float32)."""

    def __init__(self, name: str = "rtmw-x", device: str = "cpu"):
        import onnxruntime
        from rtmlib import RTMPose
        onnxruntime.set_default_logger_severity(3)        # hide "Removing initializer" warnings
        info = POSE_MODELS[name]
        path = ensure_pose_model(name)
        ort_device = "mps" if device == "mps" else "cpu"   # onnxruntime-gpu is not installed (CPU ORT)
        self.name = name
        self.keypoints = info["keypoints"]
        self.model = RTMPose(str(path), model_input_size=info["input"], backend="onnxruntime", device=ort_device)

    def __call__(self, bgr: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
        k, s = self.model(bgr, bboxes=[list(box)])
        return k[0].astype(np.float32), s[0].astype(np.float32)


# ── geometry ──────────────────────────────────────────────────────────────────

@dataclass
class Region:
    slot: str
    box: tuple[int, int, int, int]     # x1, y1, x2, y2 in frame pixels
    confidence: float                  # keypoint support 0-1 (1 = all anchor keypoints seen)


def _seen(scores, i, tau=KP_TAU) -> bool:
    return scores is not None and i < len(scores) and scores[i] >= tau


def _box(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _clip(box, width, height, min_inside=0.5):
    x1, y1, x2, y2 = box
    area = max(1.0, (x2 - x1) * (y2 - y1))
    cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    if (cx2 - cx1) * (cy2 - cy1) / area < min_inside:
        return None
    out = tuple(int(round(v)) for v in (cx1, cy1, cx2, cy2))
    if min(out[2] - out[0], out[3] - out[1]) < MIN_SIDE:
        return None
    return out


def _face_geometry(face_box, landmarks):
    """YuNet: landmarks = [right eye, left eye, nose, right mouth, left mouth] (image-left first)."""
    if face_box is None:
        return None
    fx1, fy1, fx2, fy2 = face_box
    fw = max(1.0, fx2 - fx1)
    if landmarks is not None and len(landmarks) >= 3:
        eyes = np.asarray(landmarks[:2], np.float32)
        nose = np.asarray(landmarks[2], np.float32)
        eye_mid = eyes.mean(axis=0)
        eye_dist = float(np.linalg.norm(eyes[0] - eyes[1]))
    else:
        eye_mid = np.array([(fx1 + fx2) / 2, fy1 + 0.4 * (fy2 - fy1)], np.float32)
        nose = np.array([(fx1 + fx2) / 2, fy1 + 0.6 * (fy2 - fy1)], np.float32)
        eye_dist = 0.4 * fw
    return {"box": face_box, "fw": fw, "eye_mid": eye_mid, "nose": nose, "eye_dist": max(eye_dist, 0.25 * fw)}


def region_boxes(kpts, scores, face_box, face_landmarks, width: int, height: int,
                 person_box=None) -> dict[str, Region]:
    """Slot -> Region for one person. `kpts`/`scores` may be None (face-only fallback)."""
    k = None if kpts is None else np.asarray(kpts, np.float32)
    s = None if scores is None else np.asarray(scores, np.float32)
    face = _face_geometry(face_box, face_landmarks)
    out: dict[str, Region] = {}

    def put(slot, box, conf):
        # neck / waist boxes are big and often run off the bottom of a close-up: a third inside is enough
        clipped = _clip(box, width, height, 0.3 if slot in ("neck", "waist") else 0.5)
        if clipped is not None:
            out[slot] = Region(slot, clipped, round(float(min(1.0, conf)), 3))

    edge = 0.01 * max(width, height)

    def kp(i):
        if k is None or not _seen(s, i):
            return None
        x, y = k[i]
        if x < edge or y < edge or x > width - edge or y > height - edge:
            return None                       # clamped to the border = predicted outside the frame
        return k[i]

    # scale of the head: face width from YuNet, else from eye/ear keypoints
    fw = face["fw"] if face else None
    if fw is None and kp(L_EYE) is not None and kp(R_EYE) is not None:
        fw = 2.5 * float(np.linalg.norm(kp(L_EYE) - kp(R_EYE)))
    if fw is None and kp(L_EAR) is not None and kp(R_EAR) is not None:
        fw = 1.1 * float(np.linalg.norm(kp(L_EAR) - kp(R_EAR)))

    # ears: earrings hang from the lobe down to the jaw / neck
    if fw:
        for slot, ear_i, sign in (("ear_l", L_EAR, +1), ("ear_r", R_EAR, -1)):
            p, conf = kp(ear_i), 1.0
            if p is None and face is not None:
                # person's left ear is on the image right (+x) for a frontal face
                fx1, fy1, fx2, fy2 = face["box"]
                p = np.array([fx2 if sign > 0 else fx1, face["eye_mid"][1] + 0.25 * fw], np.float32)
                conf = 0.5
            if p is not None:
                put(slot, (p[0] - 0.35 * fw, p[1] - 0.25 * fw, p[0] + 0.35 * fw, p[1] + 0.95 * fw), conf)

    # nose and forehead
    nose = kp(NOSE)
    nose_conf = 1.0
    if nose is None and face is not None:
        nose, nose_conf = face["nose"], 0.6
    if nose is not None and fw:
        put("nose", _box(nose[0], nose[1] - 0.08 * fw, 0.55 * fw, 0.40 * fw), nose_conf)   # tip + nostrils, not the mouth
    eye_mid = None
    if kp(L_EYE) is not None and kp(R_EYE) is not None:
        eye_mid = (kp(L_EYE) + kp(R_EYE)) / 2
    elif face is not None:
        eye_mid = face["eye_mid"]
    if eye_mid is not None and fw:
        put("forehead", _box(eye_mid[0], eye_mid[1] - 0.55 * fw, 0.75 * fw, 0.65 * fw),
            1.0 if kp(L_EYE) is not None else 0.6)

    # neck / chest: chin to below the breastbone (long haram reaches the waist: neck box grows
    # down to the hips when they are seen)
    ls, rs = kp(L_SHO), kp(R_SHO)
    if ls is not None and rs is not None:
        sw = float(np.linalg.norm(ls - rs))
        top = (face["box"][3] - 0.15 * face["fw"]) if face else min(ls[1], rs[1]) - 0.45 * sw
        hips = [p for p in (kp(L_HIP), kp(R_HIP)) if p is not None]
        bottom = float(np.mean([p[1] for p in hips])) - 0.1 * sw if hips else max(ls[1], rs[1]) + 0.9 * sw
        bottom = min(bottom, max(ls[1], rs[1]) + 1.4 * sw)
        cx = float((ls[0] + rs[0]) / 2)
        put("neck", (cx - 0.65 * sw, top, cx + 0.65 * sw, bottom), 1.0)
    elif face is not None:
        f = face["fw"]
        cx = (face["box"][0] + face["box"][2]) / 2
        put("neck", (cx - 1.0 * f, face["box"][3] - 0.15 * f, cx + 1.0 * f, face["box"][3] + 1.4 * f), 0.5)

    # hands: wrist + all hand keypoints (whole-body), else wrist pushed along the forearm
    for slot, wri, elb, hand in (("hand_l", L_WRI, L_ELB, L_HAND), ("hand_r", R_WRI, R_ELB, R_HAND)):
        w, e = kp(wri), kp(elb)
        if w is None:
            continue
        fore = float(np.linalg.norm(w - e)) if e is not None else (0.9 * fw if fw else 0)
        if fore <= 0:
            continue
        pts = [w]
        if e is not None:
            pts.append(w + 0.3 * (e - w))                     # bangles sit up the forearm
        hand_pts = [k[i] for i in hand if k is not None and len(k) > max(hand) and kp(i) is not None]
        if len(hand_pts) >= 5:
            pts.extend(hand_pts)
            conf = 1.0
        else:
            direction = (w - e) / max(fore, 1) if e is not None else np.array([0, 1], np.float32)
            pts.append(w + 0.55 * fore * direction)            # estimated hand centre
            conf = 0.6
        pts = np.asarray(pts)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        pad = 0.18 * fore
        put(slot, (x1 - pad, y1 - pad, x2 + pad, y2 + pad), conf)

    # waist: around the hip line, wide for saree folds / oddiyanam
    lh, rh = kp(L_HIP), kp(R_HIP)
    if lh is not None and rh is not None and ls is not None and rs is not None             and min(lh[1], rh[1]) > max(ls[1], rs[1]):            # hips below the shoulders
        hw = max(float(np.linalg.norm(lh - rh)), 1.0)
        cx, cy = float((lh[0] + rh[0]) / 2), float((lh[1] + rh[1]) / 2)
        torso = float(np.linalg.norm(((ls + rs) / 2) - ((lh + rh) / 2))) if ls is not None and rs is not None else 2 * hw
        put("waist", (cx - 1.3 * hw, cy - 0.45 * torso, cx + 1.3 * hw, cy + 0.15 * torso), 1.0)

    # ankles (+ feet for toe rings)
    for slot, ank, knee, foot in (("ankle_l", L_ANK, L_KNE, L_FOOT), ("ankle_r", R_ANK, R_KNE, R_FOOT)):
        a, kn = kp(ank), kp(knee)
        hip = kp(L_HIP if slot == "ankle_l" else R_HIP)
        if a is None or kn is None or hip is None:
            continue
        thigh = float(kn[1] - hip[1])
        shin = float(np.linalg.norm(a - kn))
        if thigh <= 0 or a[1] - kn[1] < 0.4 * thigh:            # hip above knee above ankle
            continue
        pts = [a] + [k[i] for i in foot if k is not None and len(k) > max(foot) and kp(i) is not None]
        pts = np.asarray(pts)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        pad = 0.3 * shin
        put(slot, (x1 - pad, y1 - pad, x2 + pad, y2 + 0.5 * pad), 1.0 if len(pts) > 1 else 0.7)

    if person_box is not None:                                   # never far outside the person
        px1, py1, px2, py2 = person_box
        pw, ph = px2 - px1, py2 - py1
        for slot in list(out):
            x1, y1, x2, y2 = out[slot].box
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if not (px1 - 0.15 * pw <= cx <= px2 + 0.15 * pw and py1 - 0.15 * ph <= cy <= py2 + 0.15 * ph):
                del out[slot]
    return out


def region_quality(bgr: np.ndarray, region: Region) -> float:
    """0-1: sharpness x size x keypoint support (ranks crops of one slot across views)."""
    import cv2
    x1, y1, x2, y2 = region.box
    crop = bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    focus = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    side = min(x2 - x1, y2 - y1)
    sharp = min(1.0, focus / 150.0)
    size = min(1.0, side / 128.0)
    bright = 1.0 if 25 <= float(gray.mean()) <= 235 else 0.4
    return round(sharp * (0.35 + 0.65 * size) * (0.5 + 0.5 * region.confidence) * bright, 4)
