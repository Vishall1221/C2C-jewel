"""
accessories.py — jewellery crops per outfit (stage `accessories`) and the keep / grouping rules
applied to Gemini's jewellery answers.

Per outfit group (from the wardrobe stage):
  1. rank the outfit's views for jewellery: clothing quality x face size x frontal;
  2. take up to VIEWS_PER_OUTFIT views (spread over tracks / time);
  3. re-decode the source around each view (+-WINDOW frames, same shot) and keep the sharpest
     frame for the head region — no JPEG recompression, full frame rate (video.read_frames);
  4. whole-body pose on that frame (pose.py) -> body-part regions -> crops;
  5. keep the best CROPS_PER_SLOT crops per slot (different views first), upscale small ones
     (bicubic only: super-resolution would invent stones), save PNG;
  6. optional open-vocabulary verifier score per crop (verify.py).

Writes accessories-<key>/slots.json + crops/<group>/*.png.  Accuracy first: this is the
slowest stage per view (pose ~0.8 s/person on CPU), but runs only on the chosen views.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .pose import KP_TAU, L_EAR, L_HAND, L_WRI, NOSE, R_EAR, R_HAND, R_WRI, SLOTS, region_boxes, region_quality
from .timing import NULL, Recorder

ACCESSORY_VERSION = 3     # 3: shot, keypoint anchors, verifier box + clothes share per crop (keep rule v2)
VIEWS_PER_OUTFIT = 6
WINDOW = 6                 # frames each side of the sampled frame (~0.25 s at 24 fps)
SWITCH_GAIN = 1.15         # a neighbour frame replaces the sample only when this much sharper
MIN_GAP_MS = 1500          # chosen views of one outfit at least this far apart (same track)
CROPS_PER_SLOT = 2
MAX_IMAGES = 14            # per Gemini request: context + crops
UPSCALE_MIN_SIDE = 384


@dataclass
class Crop:
    group_id: str
    slot: str
    view_id: str
    frame: int
    ms: int
    box: list
    quality: float
    path: str = ""
    sha256: str = ""
    verifier_label: str | None = None
    verifier_score: float = 0.0
    verifier_decoy: float = 0.0
    shot: str = ""
    anchors: dict = field(default_factory=dict)      # keypoints in crop pixels: finger / wrist / ear / nose
    verifier_box: list | None = None                 # verifier's best jewellery box, crop pixels
    clothes_share: float | None = None               # share of that box on clothing (selfie segmenter)
    image: np.ndarray | None = field(default=None, repr=False)

    def to_json(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "image"}


def _member_rows(views: dict) -> dict[str, dict]:
    rows = {r["id"]: r for r in views["rows"]}
    for dups in views.get("duplicates", {}).values():
        for r in dups:
            rows.setdefault(r["id"], r)
    return rows


def _face_index(tracking_frames: list) -> dict[tuple[int, str], dict]:
    return {(fr["frame"], t["track"]): t for fr in tracking_frames for t in fr["tracks"]}


def _view_score(row: dict, face: dict | None, frame_h: int) -> float:
    if not face or not face.get("face_box"):
        return 0.0
    fb = face["face_box"]
    face_size = min(1.0, (fb[3] - fb[1]) / max(1.0, 0.18 * frame_h))
    return row.get("quality", 0.5) * (0.3 + 0.7 * face_size) * (0.6 + 0.4 * row.get("frontal_hint", 0.0))


def choose_views(member_ids: list[str], rows: dict, faces: dict, frame_h: int,
                 k: int = VIEWS_PER_OUTFIT, min_face_px: int = 0) -> list[dict]:
    """Best k views for jewellery; views whose face is shorter than min_face_px are never used
    (an extra's 30 px face cannot show an earring)."""
    scored = []
    for vid in member_ids:
        r = rows.get(vid)
        if r is None:
            continue
        f = faces.get((r["frame"], r["track"]))
        if min_face_px and (not f or not f.get("face_box") or f["face_box"][3] - f["face_box"][1] < min_face_px):
            continue
        s = _view_score(r, f, frame_h)
        if s > 0:
            scored.append((s, r))
    scored.sort(key=lambda x: (-x[0], x[1]["frame"]))
    picked: list[dict] = []
    for _, r in scored:
        if any(p["track"] == r["track"] and abs(p["ms"] - r["ms"]) < MIN_GAP_MS for p in picked):
            continue
        picked.append(r)
        if len(picked) >= k:
            break
    return picked


def _shot_bounds(timeline: dict) -> dict[str, tuple[int, int]]:
    return {sid: (start, end) for sid, start, end in timeline["shots"]}


def _head_box(face: dict, w: int, h: int):
    x1, y1, x2, y2 = face["face_box"]
    fw, fh = x2 - x1, y2 - y1
    return (max(0, int(x1 - 0.6 * fw)), max(0, int(y1 - 0.3 * fh)),
            min(w, int(x2 + 0.6 * fw)), min(h, int(y2 + 1.2 * fh)))


def _focus(bgr, box) -> float:
    x1, y1, x2, y2 = box
    crop = bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    return float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


ANCHOR_POINTS = {   # slot -> {kind: keypoint indices}  (COCO-WholeBody, person's left = L_*)
    "hand_l": {"finger": list(L_HAND)[1:], "wrist": [L_WRI, L_HAND[0]]},
    "hand_r": {"finger": list(R_HAND)[1:], "wrist": [R_WRI, R_HAND[0]]},
    "ear_l": {"ear": [L_EAR]}, "ear_r": {"ear": [R_EAR]}, "nose": {"nose": [NOSE]},
}


def crop_anchors(kpts, scores, slot: str, box, scale: float, side: tuple[int, int]) -> dict:
    """Seen keypoints of this body part, in the saved crop's pixels (crops may be upscaled)."""
    if kpts is None or scores is None or slot not in ANCHOR_POINTS:
        return {}
    h, w = side
    out = {}
    for kind, idx in ANCHOR_POINTS[slot].items():
        pts = []
        for i in idx:
            if i < len(scores) and scores[i] >= KP_TAU:
                x, y = (kpts[i][0] - box[0]) * scale, (kpts[i][1] - box[1]) * scale
                if -0.1 * w <= x <= 1.1 * w and -0.1 * h <= y <= 1.1 * h:
                    pts.append([round(float(x), 1), round(float(y), 1)])
        if pts:
            out[kind] = pts
    return out


def clothes_share(mask_info, crop_box, scale: float, vbox) -> float | None:
    """Share of the verifier box (crop pixels) that the person-level clothes mask marks as clothing."""
    if mask_info is None or not vbox:
        return None
    (px1, py1, px2, py2), mask = mask_info
    mh, mw = mask.shape
    sx, sy = mw / max(1.0, px2 - px1), mh / max(1.0, py2 - py1)
    fx1, fy1 = crop_box[0] + vbox[0] / scale, crop_box[1] + vbox[1] / scale
    fx2, fy2 = crop_box[0] + vbox[2] / scale, crop_box[1] + vbox[3] / scale
    x1, x2 = int(np.clip((fx1 - px1) * sx, 0, mw)), int(np.clip((fx2 - px1) * sx, 0, mw))
    y1, y2 = int(np.clip((fy1 - py1) * sy, 0, mh)), int(np.clip((fy2 - py1) * sy, 0, mh))
    if x2 <= x1 or y2 <= y1:
        return None
    return round(float(mask[y1:y2, x1:x2].mean()), 3)


def _crop_image(bgr, box) -> np.ndarray:
    x1, y1, x2, y2 = box
    crop = bgr[y1:y2, x1:x2]
    side = min(crop.shape[:2])
    if side < UPSCALE_MIN_SIDE:
        f = UPSCALE_MIN_SIDE / max(1, side)
        crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    return crop


def build_accessories(
    source: Path, groups: list, views: dict, tracking_frames: list, timeline: dict,
    *, pose, verifier=None, out_dir: Path, root: Path, frame_h: int, rec: Recorder = NULL,
    views_per_outfit: int = VIEWS_PER_OUTFIT, frames_dir: Path | None = None, min_face_px: int = 0,
    reserve_per_slot: int = 0, clothing=None,
) -> dict[str, dict]:
    """-> {group_id: {"views": [...], "crops": [Crop json ...], "reserve": [...]}} (slots.json).

    frames_dir: use the cached 1 FPS JPEG samples instead of re-decoding the source (test variant).
    reserve_per_slot: extra crops per slot from other views, saved but not sent in the first
    request (used by the second-look check and shown in the label tool).
    """
    from .video import frame_path, read_frames
    rows = _member_rows(views)
    faces = _face_index(tracking_frames)
    shots = _shot_bounds(timeline)
    times_ms = timeline["times_ms"]

    plan: list[tuple[str, dict, dict, range]] = []          # (group, row, face, window)
    chosen: dict[str, list[dict]] = {}
    for g in groups:
        picked = choose_views(g.member_ids, rows, faces, frame_h, views_per_outfit, min_face_px)
        chosen[g.id] = picked
        for r in picked:
            lo, hi = shots.get(r["shot"], (r["frame"], r["frame"] + 1))
            win = (range(r["frame"], r["frame"] + 1) if frames_dir is not None
                   else range(max(lo, r["frame"] - WINDOW), min(hi, r["frame"] + WINDOW + 1)))
            plan.append((g.id, r, faces[(r["frame"], r["track"])], win))
    rec.count("jewellery_views", len(plan))
    if not plan:
        return {}

    # ── pass 1: sharpest frame per view (frames arrive in index order) ──────────
    wanted = sorted({i for *_, win in plan for i in win})
    by_frame: dict[int, list[int]] = defaultdict(list)
    for n, (*_, win) in enumerate(plan):
        for i in win:
            by_frame[i].append(n)
    best: dict[int, tuple[float, int, np.ndarray]] = {}
    sample: dict[int, tuple[float, int, np.ndarray]] = {}
    end_of = {n: win[-1] for n, (*_, win) in enumerate(plan)}
    crops: dict[str, list[Crop]] = defaultdict(list)
    masks: dict[tuple[str, int], tuple] = {}             # (view id, frame) -> (person box, clothes mask)
    t_decode = perf_counter()
    t_pose = 0.0
    done = 0

    def finish(n: int):
        nonlocal t_pose, done
        gid, r, face, _ = plan[n]
        focus, idx, img = best.pop(n)
        t = perf_counter()
        kpts, scores = pose(img, r["box"]) if pose is not None else (None, None)
        t_pose += perf_counter() - t
        regions = region_boxes(kpts, scores, face["face_box"], face.get("face_landmarks"),
                               img.shape[1], img.shape[0], r["box"])
        if clothing is not None:
            ih, iw = img.shape[:2]
            bx1, by1 = max(0, int(r["box"][0])), max(0, int(r["box"][1]))
            bx2, by2 = min(iw, int(r["box"][2])), min(ih, int(r["box"][3]))
            if bx2 - bx1 > 8 and by2 - by1 > 8:
                person = cv2.resize(img[by1:by2, bx1:bx2], (256, 256), interpolation=cv2.INTER_AREA)
                masks[(r["id"], idx)] = ((bx1, by1, bx2, by2), clothing(cv2.cvtColor(person, cv2.COLOR_BGR2RGB)))
        for reg in regions.values():
            q = region_quality(img, reg)
            if q <= 0.02:
                continue
            image = _crop_image(img, reg.box)
            scale = image.shape[1] / max(1.0, reg.box[2] - reg.box[0])
            crops[gid].append(Crop(gid, reg.slot, r["id"], idx, int(times_ms[idx]), list(reg.box), q,
                                   shot=r.get("shot", ""), image=image,
                                   anchors=crop_anchors(kpts, scores, reg.slot, reg.box, scale, image.shape[:2])))
        done += 1
        if done % 10 == 0:
            rec.progress(f"Jewellery crops {done}/{len(plan)} views", 0.1 + 0.6 * done / len(plan))

    pending = sorted(range(len(plan)), key=lambda n: end_of[n])

    def cached_frames():
        for i in wanted:
            im = cv2.imread(str(frame_path(frames_dir, i)))
            if im is not None:
                yield i, im

    frames = cached_frames() if frames_dir is not None else read_frames(source, wanted, times_ms)
    for idx, img in frames:
        h, w = img.shape[:2]
        for n in by_frame.get(idx, []):
            _, r, face, _ = plan[n]
            f = _focus(img, _head_box(face, w, h))
            if idx == r["frame"]:
                sample[n] = (f, idx, img)
            cur = best.get(n)
            if cur is None or f > cur[0]:
                best[n] = (f, idx, img)
        while pending and end_of[pending[0]] <= idx:
            n = pending.pop(0)
            if n in best:
                # stay on the sampled frame unless a neighbour is clearly sharper
                if n in sample and best[n][0] < SWITCH_GAIN * sample[n][0]:
                    best[n] = sample[n]
                sample.pop(n, None)
                finish(n)
    for n in pending:
        if n in best:
            if n in sample and best[n][0] < SWITCH_GAIN * sample[n][0]:
                best[n] = sample[n]
            finish(n)
    rec.count("t_redecode_s", perf_counter() - t_decode - t_pose)
    rec.count("t_pose_s", t_pose)

    # ── pass 2: best crops per slot, verifier, save ─────────────────────────────
    crops_dir = out_dir / "crops"
    result: dict[str, dict] = {}
    t_verify = 0.0
    for g in groups:
        keep: list[Crop] = []
        by_slot: dict[str, list[Crop]] = defaultdict(list)
        for c in crops.get(g.id, []):
            by_slot[c.slot].append(c)
        reserve: list[Crop] = []
        for slot in SLOTS:
            cands = sorted(by_slot.get(slot, []), key=lambda c: -c.quality)
            got: list[Crop] = []
            for c in cands:                                  # different views first
                if all(c.view_id != x.view_id for x in got):
                    got.append(c)
                if len(got) >= CROPS_PER_SLOT:
                    break
            keep.extend(got)
            extra: list[Crop] = []
            for c in cands:
                if len(extra) >= reserve_per_slot:
                    break
                if all(c.view_id != x.view_id for x in got + extra):
                    extra.append(c)
            reserve.extend(extra)
        keep.sort(key=lambda c: -c.quality)
        reserve.extend(keep[MAX_IMAGES - 1:] if reserve_per_slot else [])
        keep = keep[:MAX_IMAGES - 1]
        keep.sort(key=lambda c: (SLOTS.index(c.slot), -c.quality))
        reserve.sort(key=lambda c: (SLOTS.index(c.slot), -c.quality))
        gdir = crops_dir / g.id
        gdir.mkdir(parents=True, exist_ok=True)
        spare = {id(c) for c in reserve}
        if reserve:
            (gdir / "reserve").mkdir(exist_ok=True)
        for c in keep + reserve:
            if verifier is not None:
                t = perf_counter()
                c.verifier_label, c.verifier_score, c.verifier_decoy, c.verifier_box = verifier(
                    cv2.cvtColor(c.image, cv2.COLOR_BGR2RGB), c.slot)
                scale = c.image.shape[1] / max(1.0, c.box[2] - c.box[0])
                c.clothes_share = clothes_share(masks.get((c.view_id, c.frame)), c.box, scale, c.verifier_box)
                t_verify += perf_counter() - t
            ok, buf = cv2.imencode(".png", c.image)
            if not ok:
                continue
            data = buf.tobytes()
            dest = (gdir / "reserve" if id(c) in spare else gdir) / f"{c.slot}-f{c.frame:07d}.png"
            dest.write_bytes(data)
            c.path = dest.relative_to(root).as_posix()
            c.sha256 = sha256(data).hexdigest()
            c.image = None
        result[g.id] = {"views": [r["id"] for r in chosen.get(g.id, [])],
                        "crops": [c.to_json() for c in keep if c.path]}
        if reserve_per_slot:
            result[g.id]["reserve"] = [c.to_json() for c in reserve if c.path]
    rec.count("t_verify_s", t_verify)
    rec.count("jewellery_crops", sum(len(v["crops"]) for v in result.values()))
    return result


# ── Gemini answers -> kept jewellery ──────────────────────────────────────────

SLOT_LABEL = {"ear_l": "ears", "ear_r": "ears", "nose": "nose", "forehead": "forehead", "neck": "neck",
              "hand_l": "hands", "hand_r": "hands", "waist": "waist", "ankle_l": "ankles", "ankle_r": "ankles"}


def request_images(group_crops: list[dict], context_frame: int | None = None, *,
                   context_frames: list[int] | None = None) -> list[dict]:
    """Image numbering used in a request: the whole-frame context images first (1..), then the
    crops in order.  context_frames=[] numbers the crops from 1 (crops-only requests)."""
    ctx = context_frames if context_frames is not None else ([] if context_frame is None else [context_frame])
    out = [{"n": i + 1, "slot": None, "frame": f} for i, f in enumerate(ctx)]
    return out + [{"n": len(ctx) + i + 1, "slot": c["slot"], "frame": c["frame"], "crop": c}
                  for i, c in enumerate(group_crops)]


KEEP_RULES = ("gemini", "frames2", "frames2_or_verifier", "frames2_and_verifier", "majority", "v2")
NOT_JEWELLERY = frozenset({"watch"})     # jewellery-only runs: watches are accessories, not jewellery


def keep_items(response: dict, images: list[dict], min_views: int = 2, verify_tau: float | None = None,
               rule: str = "frames2_or_verifier", min_conf: float = 0.0,
               exclude: frozenset = frozenset()) -> list[dict]:
    """Precision first. Default rule: an item is kept when it is seen in >= min_views distinct
    frames, or in one frame whose crop of that slot family the open-vocabulary verifier also
    fires on.  Other rules exist for the jewellery test bench (evaluate --jewellery --sweep):
      gemini               every item Gemini lists (no gate)
      frames2              >= min_views distinct frames only
      frames2_and_verifier >= min_views frames AND verifier
      majority             seen in >= half of the frames that show this body part, and
                           (>= min_views frames or verifier)
      v2                   seen in >= min_views different SHOTS (two frames of one shot share
                           its blur and lighting, so they are not independent), or one verifier
                           hit that beats the decoys, sits near the right keypoints (ring near
                           the fingers, bangle near the wrist, earring near the ear) and is not
                           mostly on clothing.  Gemini's own confidence is ignored."""
    from .verify import VERIFY_TAU, confirmed, confirmed_v2, slot_family
    if rule not in KEEP_RULES:
        raise ValueError(f"unknown keep rule {rule}")
    tau = VERIFY_TAU if verify_tau is None else verify_tau
    by_n = {im["n"]: im for im in images}
    kept = []
    for item in response.get("items", []):
        if item["type"] in exclude or (rule != "v2" and item.get("confidence", 1.0) < min_conf):
            continue
        fam = slot_family(item["slot"])
        seen = [by_n[n] for n in item.get("seen_in", []) if n in by_n]
        # crops of another body part cannot show this piece; the context frame can
        seen = [im for im in seen if im["slot"] is None or slot_family(im["slot"]) == fam]
        frames = {im["frame"] for im in seen}
        if not frames:
            continue
        verified = any(im.get("crop") and confirmed(im["crop"].get("verifier_score", 0.0),
                                                     im["crop"].get("verifier_decoy", 0.0), tau)
                       for im in seen)
        enough = len(frames) >= min_views
        if rule == "v2":
            shots = {im.get("shot") or (im.get("crop") or {}).get("shot") or f"frame-{im['frame']}" for im in seen}
            verified = any(im.get("crop") and confirmed_v2(im["crop"], tau) for im in seen)
            if len(shots) >= min_views or verified:
                kept.append({**item, "views": len(frames), "shots": len(shots), "frames": sorted(frames),
                             "verified": verified})
            continue
        if rule == "gemini":
            ok = True
        elif rule == "frames2":
            ok = enough
        elif rule == "frames2_and_verifier":
            ok = enough and verified
        elif rule == "majority":
            shown = {im["frame"] for im in images if im["slot"] is not None and slot_family(im["slot"]) == fam}
            share = len(frames & shown) / len(shown) if shown else 1.0
            ok = share >= 0.5 and (enough or verified)
        else:
            ok = enough or verified
        if ok:
            kept.append({**item, "views": len(frames), "frames": sorted(frames), "verified": verified})
    return kept


def jewellery_text(items: list[dict]) -> str:
    """Catalogue line for the outfits.csv `jewellery` column."""
    order = ["forehead", "ears", "nose", "neck", "hands", "waist", "ankles"]
    items = sorted(items, key=lambda it: (order.index(SLOT_LABEL[it["slot"]]), -it.get("confidence", 0)))
    seen, parts = set(), []
    for it in items:
        key = it["description"].lower()
        if key not in seen:
            seen.add(key)
            parts.append(it["description"])
    return "; ".join(parts)


def _same_piece(a: dict, b: dict) -> bool:
    if a["type"] != b["type"] or SLOT_LABEL[a["slot"]] != SLOT_LABEL[b["slot"]]:
        return False
    if a["metal_colour"] != b["metal_colour"] and "unclear" not in (a["metal_colour"], b["metal_colour"]):
        return False
    ta, tb = set(a["description"].lower().split()), set(b["description"].lower().split())
    return a["style_look"] == b["style_look"] or len(ta & tb) / max(1, len(ta | tb)) >= 0.5


PERSISTENT_SHARE = 0.5      # a piece seen in at least half of a character's outfits (and >= 2)


def persistent_pieces(outfit_items: dict[str, list[dict]]) -> list[dict]:
    """Per character: pieces that recur across outfits (mangalsutra, kada, watch, nose stud...).
    outfit_items: outfit id -> kept items.  Jewellery never changes the outfit groups."""
    n = len(outfit_items)
    if n < 2:
        return []
    clusters: list[dict] = []
    for oid, items in outfit_items.items():
        for it in items:
            for c in clusters:
                if _same_piece(c["item"], it):
                    c["outfits"].add(oid)
                    break
            else:
                clusters.append({"item": it, "outfits": {oid}})
    out = []
    for c in clusters:
        k = len(c["outfits"])
        if k >= 2 and k / n >= PERSISTENT_SHARE:
            it = c["item"]
            out.append({"type": it["type"], "slot": SLOT_LABEL[it["slot"]], "description": it["description"],
                        "outfits": sorted(c["outfits"]), "share": round(k / n, 2)})
    return out


def merge_pieces(looks: list[dict]) -> list[dict]:
    """One character's looks (time order, each {"id", "start_ms", "end_ms", "items"}) -> pieces.
    Items of different looks are the same piece only when `_same_piece` agrees (same type, body
    part, metal colour, and same style or similar wording): when unsure, two pieces are kept."""
    pieces: list[dict] = []
    for look in sorted(looks, key=lambda x: x["start_ms"]):
        for it in look["items"]:
            frames = sorted({f for f in it.get("frames", [])})
            app = {"look": look["id"], "start_ms": look["start_ms"], "end_ms": look["end_ms"],
                   "evidence_frames": frames, "views": it.get("views", 0), "verified": it.get("verified", False),
                   "slot": it["slot"], "seen_in": list(it.get("seen_in", [])), "items": [it.get("idx")]}
            for pc in pieces:
                if _same_piece(pc["item"], it):
                    last = pc["appearances"][-1]
                    if last["look"] != look["id"]:
                        pc["appearances"].append(app)
                    else:                       # e.g. the pair listed on both ears: one appearance
                        last["seen_in"] = sorted(set(last["seen_in"]) | set(app["seen_in"]))
                        last["evidence_frames"] = sorted(set(last["evidence_frames"]) | set(frames))
                        last["items"].append(it.get("idx"))
                    break
            else:
                pieces.append({"item": it, "appearances": [app]})
    return pieces
