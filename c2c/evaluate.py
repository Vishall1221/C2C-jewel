"""
evaluate.py — V2: score a run against hand labels.

Labels live in the project, one folder per video run name (stable across output folders):

    gt/<video-stem>-<video_key>/tracks.csv   track_id,person
    gt/<video-stem>-<video_key>/views.csv    view_id,person,outfit

`person`: a name ("NTR", "Alia"); "other" = someone we don't name (each such track is its own
person); blank or "?" = not labelled (not scored).  Pre-filled cluster ids that were never
renamed ("cast-007", "cast-001 outfit 3") are treated as not labelled.  `outfit`: any label unique per person
(e.g. "white kurta"); blank / "?" = not labelled.  Produce both files with
`python -m c2c label` (pre-filled from the run) and correct them in the browser.
"""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import metrics
from .config import ROOT

GT_DIR = ROOT / "gt"
SKIP = {"", "?"}
# Pre-filled labels the person never renamed are not ground truth: skip them.
UNREVIEWED = re.compile(r"^(cast-\d+|no-face|not grouped)( outfit \d+)?$")


def _skip(label: str) -> bool:
    return label in SKIP or bool(UNREVIEWED.match(label))


def _is_other(label: str) -> bool:
    low = label.lower()
    return low in ("other", "npc", "extra") or "not important" in low


def _norm(label: str) -> str:
    """Names are case-insensitive ("prabhu" == "Prabhu"); first spelling seen is kept."""
    key = " ".join(label.split()).lower()
    return _CANON.setdefault(key, " ".join(label.split()))


_CANON: dict[str, str] = {}


def gt_dir(run_root: Path) -> Path:
    return GT_DIR / Path(run_root).name


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))




def _raw_track_labels(run_root: Path) -> dict[str, str]:
    out = {}
    for row in _read_csv(gt_dir(run_root) / "tracks.csv"):
        person = (row.get("person") or "").strip()
        if _skip(person):
            continue
        tid = row["track_id"].strip()
        out[tid] = f"other#{tid}" if _is_other(person) else _norm(person)
    return out


def _raw_view_labels(run_root: Path) -> dict[str, tuple[str, str]]:
    out = {}
    for row in _read_csv(gt_dir(run_root) / "views.csv"):
        person, outfit = (row.get("person") or "").strip(), (row.get("outfit") or "").strip()
        if _skip(person) or _skip(outfit) or _is_other(person):
            continue
        out[row["view_id"].strip()] = (_norm(person), " ".join(outfit.split()).lower())
    return out


# ── Label transfer: labels survive a new scan (other detector / tracker) ──────
# Track and view ids come from the tracker, so a new scan renames them.  boxes.json freezes
# where every labelled track / view was (sample frame + box) in the scan that was labelled;
# a new scan's tracks and views take the label of the box they overlap (IoU >= 0.5).

BOX_IOU = 0.5


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _read_tracking(state_dir: Path) -> list:
    import json
    p = Path(state_dir) / "tracking_frames.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else []


def snapshot_boxes(run_root: Path, state_dir: Path, force: bool = False) -> Path | None:
    """Freeze frame + box of every labelled track and view (once, from the labelled scan)."""
    import json
    out = gt_dir(run_root) / "boxes.json"
    if out.is_file() and not force:
        return out
    tracks, views = set(_raw_track_labels(run_root)), set(_raw_view_labels(run_root))
    views |= {r["view_id"].strip() for r in _read_csv(gt_dir(run_root) / "views.csv")}
    if not tracks and not views:
        return None
    snap = {"tracks": defaultdict(list), "views": {}}
    for fr in _read_tracking(state_dir):
        for t in fr["tracks"]:
            if t["track"] in tracks:
                snap["tracks"][t["track"]].append([fr["frame"], t["box"]])
            vid = f"{t['track']}-f{fr['frame']:07}"
            if vid in views:
                snap["views"][vid] = [fr["frame"], t["box"]]
    out.write_text(json.dumps(snap), encoding="utf-8")
    return out


def _snapshot(run_root: Path) -> dict | None:
    import json
    p = gt_dir(run_root) / "boxes.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _transfer(snap_items: dict, labels: dict, state_dir: Path, per_view: bool) -> dict:
    by_frame = defaultdict(list)                    # frame -> [(box, label)]
    for key, label in labels.items():
        if key not in snap_items:
            continue
        entries = [snap_items[key]] if per_view else snap_items[key]
        for frame, box in entries:
            by_frame[int(frame)].append((box, label))
    out, votes, frames_of = {}, defaultdict(Counter), Counter()
    for fr in _read_tracking(state_dir):
        cands = by_frame.get(fr["frame"], [])
        for t in fr["tracks"]:
            frames_of[t["track"]] += 1
            best = max(((_iou(t["box"], b), lab) for b, lab in cands), default=(0.0, None), key=lambda x: x[0])
            if best[0] < BOX_IOU:
                continue
            if per_view:
                out[f"{t['track']}-f{fr['frame']:07}"] = best[1]
            else:
                votes[t["track"]][best[1]] += 1
    if not per_view:
        for tid, c in votes.items():
            label, n = c.most_common(1)[0]
            if n >= 0.5 * frames_of[tid]:
                out[tid] = label
    return out


def load_track_labels(run_root: Path, state_dir: Path | None = None) -> dict[str, str]:
    labels = _raw_track_labels(run_root)
    snap = _snapshot(run_root) if state_dir is not None else None
    if not snap or not labels:
        return labels
    return _transfer(snap["tracks"], labels, state_dir, per_view=False)


def load_view_labels(run_root: Path, state_dir: Path | None = None) -> dict[str, tuple[str, str]]:
    labels = _raw_view_labels(run_root)
    snap = _snapshot(run_root) if state_dir is not None else None
    if not snap or not labels:
        return labels
    return _transfer(snap["views"], labels, state_dir, per_view=True)


# ── identity ──────────────────────────────────────────────────────────────────

def true_top(labels: dict[str, str], weight: dict[str, float], k: int = 3) -> list[str]:
    tot = Counter()
    for tid, person in labels.items():
        if not person.startswith("other#"):
            tot[person] += weight.get(tid, 0.0)
    return [p for p, _ in tot.most_common(k)]


def identity_report(candidates: list[dict], tracks: list[dict], face_track_ids: set[str],
                    labels: dict[str, str], selected: list[str], k: int = 3) -> dict:
    """candidates: [{id, track_ids}], tracks: [{id, visible_ms}], selected: predicted main cast."""
    pred = {tid: c["id"] for c in candidates for tid in c["track_ids"]}
    weight = {t["id"]: float(t["visible_ms"]) for t in tracks}
    # Cluster scores use named people only ("other" = unnamed, so we can't tell which "other"
    # tracks are the same person). "other" still lowers main-cast precision below.
    named = {t: p for t, p in labels.items() if not p.startswith("other#")}
    face_gt = {t: p for t, p in named.items() if t in face_track_ids}
    top = true_top(labels, weight, k)
    return {
        "labelled_tracks": len(labels),
        "named_tracks": len(named),
        "clusters": len(candidates),
        "singletons": sum(1 for c in candidates if len(c["track_ids"]) == 1),
        "face_tracks": {"bcubed_time": metrics.bcubed(pred, face_gt, weight),
                        "bcubed": metrics.bcubed(pred, face_gt),
                        "pairwise": metrics.pairwise(pred, face_gt),
                        **metrics.splits_merges(pred, face_gt, weight)},
        "all_tracks": {"bcubed_time": metrics.bcubed(pred, named, weight)},
        "true_top": top,
        "main_cast": metrics.match_top(list(selected), pred, labels, top, weight),
    }


# ── outfits ───────────────────────────────────────────────────────────────────

def outfit_report(view_cluster: dict[str, str], view_labels: dict[str, tuple[str, str]]) -> dict:
    """view_cluster: view_id -> predicted outfit id (views not grouped are absent)."""
    per_person = defaultdict(dict)
    for vid, (person, outfit) in view_labels.items():
        per_person[person][vid] = outfit
    out, tot_true, tot_found, n_views, f_sum = {}, 0, 0, 0, 0.0
    for person, gt in sorted(per_person.items()):
        b = metrics.bcubed(view_cluster, gt)
        c = metrics.outfit_counts(view_cluster, gt)
        sm = metrics.splits_merges(view_cluster, gt)
        out[person] = {"bcubed": b, **c, "splits": sm["splits"], "merges": sm["merges"],
                       "unassigned_views": sum(1 for v in gt if v not in view_cluster)}
        tot_true += c["true_outfits"]
        tot_found += c["found"]
        n_views += b["n"]
        f_sum += (b["f1"] or 0) * b["n"]
    return {"per_person": out, "true_outfits": tot_true, "found": tot_found,
            "found_ci": metrics.wilson(tot_found, tot_true),
            "bcubed_f1_views": f_sum / n_views if n_views else None}


def view_clusters_from_groups(groups: list) -> dict[str, str]:
    return {m: g.id if hasattr(g, "id") else g["id"]
            for g in groups for m in (g.member_ids if hasattr(g, "member_ids") else g["member_ids"])}


# ── printing ──────────────────────────────────────────────────────────────────

def _pct(x) -> str:
    return "  -  " if x is None else f"{100 * x:5.1f}"


def format_identity(r: dict, title: str = "Identity") -> str:
    ft, mc = r["face_tracks"], r["main_cast"]
    lines = [f"{title}: {r['clusters']} clusters ({r['singletons']} singletons), "
             f"{r['labelled_tracks']} labelled tracks",
             f"  face tracks  BCubed(time) P {_pct(ft['bcubed_time']['precision'])}  "
             f"R {_pct(ft['bcubed_time']['recall'])}  F {_pct(ft['bcubed_time']['f1'])}   "
             f"splits {ft['splits']}  merges {ft['merges']}",
             f"  all tracks   BCubed(time) F {_pct(r['all_tracks']['bcubed_time']['f1'])}  "
             f"(face-less tracks count as unassigned)",
             f"  main cast    {mc['matched']}/{mc['of']} matched, same set: {mc['same_set']}  true top: {r['true_top']}"]
    for p in mc["pairs"]:
        lines.append(f"    {p['pred']} -> {p['gt']:<14} precision {_pct(p['precision'])}  "
                     f"screen time covered {_pct(p['recall'])}")
    return "\n".join(lines)


def format_outfits(r: dict, title: str = "Outfits") -> str:
    lo, hi = r["found_ci"]
    lines = [f"{title}: {r['found']}/{r['true_outfits']} true outfits found "
             f"(95% CI {_pct(lo)}-{_pct(hi)}%), view BCubed F {_pct(r['bcubed_f1_views'])}"]
    for person, x in r["per_person"].items():
        lines.append(f"  {person:<14} {x['found']}/{x['true_outfits']} found, {x['pred_outfits']} predicted, "
                     f"splits {x['splits']} merges {x['merges']}, BCubed F {_pct(x['bcubed']['f1'])}, "
                     f"unassigned views {x['unassigned_views']}")
    return "\n".join(lines)


# ── Jewellery + objects (scored from out/result.json) ─────────────────────────

def _family(slot: str) -> str:
    return slot.split("_")[0]


def jewellery_report(result: dict, groups: list[dict], run_root: Path) -> dict | None:
    """Per labelled (outfit, slot) with status yes/no: did the run keep a piece there?
    Precision first: a wrong piece in the catalogue costs more than a missed one."""
    labels = _read_csv(gt_dir(run_root) / "jewellery.csv")
    labels = [r for r in labels if r["status"] in ("yes", "no")]
    if not labels:
        return None
    group_of = {vid: g["id"] for g in groups for vid in g["member_ids"]}
    kept: dict[str, dict[str, set]] = {}
    for card in result.get("outfits", []):
        j = card.get("jewellery") or {}
        if j.get("status") != "ok":
            continue
        slots = kept.setdefault(card["group_id"], {})
        for it in j.get("items", []):
            slots.setdefault(it["slot"], set()).add(it["type"])
    per: dict[str, dict[str, int]] = {}
    type_hits = type_total = missing = 0
    for r in labels:
        gid = group_of.get(r["anchor_view"])
        if gid is None or gid not in kept:
            missing += 1
            continue
        fam = _family(r["slot"])
        c = per.setdefault(fam, {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
        pred = kept[gid].get(r["slot"], set())
        truth = r["status"] == "yes"
        if pred and truth:
            c["tp"] += 1
            want = {t.strip() for t in r.get("types", "").split(",") if t.strip()}
            if want:
                type_total += 1
                type_hits += bool(pred & want)
        elif pred:
            c["fp"] += 1
        elif truth:
            c["fn"] += 1
        else:
            c["tn"] += 1
    tot = {k: sum(c[k] for c in per.values()) for k in ("tp", "fp", "fn", "tn")}

    def prf(c):
        p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else None
        r_ = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else None
        f = 2 * p * r_ / (p + r_) if p and r_ else None
        return {**c, "precision": p, "recall": r_, "f1": f}
    return {"per_slot": {k: prf(v) for k, v in sorted(per.items())}, "all": prf(tot),
            "type_accuracy": type_hits / type_total if type_total else None,
            "labelled_slots_without_run_answer": missing}


def object_report(result: dict, run_root: Path) -> dict | None:
    labels = {r["track"]: r for r in _read_csv(gt_dir(run_root) / "objects.csv") if r["correct"] in ("yes", "no")}
    if not labels:
        return None
    from .storage import read_json
    obj_file = sorted(Path(run_root).glob("objects-*/objects.json"), key=lambda p: p.stat().st_mtime)
    tracks_of = {ob["id"]: ob["tracks"] for ob in (read_json(obj_file[-1]) if obj_file else [])}
    correct = wrong = make_ok = make_n = model_ok = model_n = 0
    for card in result.get("objects", []):
        lab = next((labels[t] for t in tracks_of.get(card["object_id"], []) if t in labels), None)
        if lab is None:
            continue
        if lab["correct"] == "no":
            wrong += 1
            continue
        correct += 1
        if lab.get("make"):
            make_n += 1
            make_ok += card.get("make", "").strip().lower() == lab["make"].strip().lower()
        if lab.get("model"):
            model_n += 1
            model_ok += (card.get("make", "").strip().lower() == lab.get("make", "").strip().lower()
                         and card.get("model", "").strip().lower() == lab["model"].strip().lower())
    n = correct + wrong
    return {"labelled": n, "link_precision": correct / n if n else None,
            "make_accuracy": make_ok / make_n if make_n else None, "make_labelled": make_n,
            "make_model_accuracy": model_ok / model_n if model_n else None, "model_labelled": model_n}


def format_jewellery(r: dict) -> str:
    lines = ["Jewellery (per body part, precision first)"]
    for fam, c in r["per_slot"].items():
        lines.append(f"  {fam:9s} P {_pct(c['precision'])}  R {_pct(c['recall'])}  "
                     f"(tp {c['tp']} fp {c['fp']} fn {c['fn']} tn {c['tn']})")
    a = r["all"]
    lines.append(f"  all       P {_pct(a['precision'])}  R {_pct(a['recall'])}  F1 {_pct(a['f1'])}  "
                 f"type accuracy {_pct(r['type_accuracy'])}")
    if r["labelled_slots_without_run_answer"]:
        lines.append(f"  ({r['labelled_slots_without_run_answer']} labelled slot(s) had no answer in this run)")
    return "\n".join(lines)


def format_objects(r: dict) -> str:
    return (f"Objects: {r['labelled']} labelled, link precision {_pct(r['link_precision'])}, "
            f"make {_pct(r['make_accuracy'])} (n={r['make_labelled']}), "
            f"make+model {_pct(r['make_model_accuracy'])} (n={r['model_labelled']})")
