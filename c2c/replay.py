"""
replay.py — V2: re-run face clustering or outfit grouping from the saved feature stores in
seconds (no decode, no models), optionally scored against the labels in gt/.

    python -m c2c replay --face-tau 0.40 0.45 0.50
    python -m c2c replay --group join=0.62 --group "join=0.70,colour_veto=0.75" [--oracle]

Nothing in the run folder is changed.
"""
from __future__ import annotations

from pathlib import Path

from . import evaluate as ev
from .config import UserError


def auto_cast(candidates: list[dict], max_cast: int) -> list[str]:
    from .pipeline import MIN_CAST_VISIBLE_MS
    return [c["id"] for c in candidates if c["visible_ms"] >= MIN_CAST_VISIBLE_MS][:max_cast]


def cluster_at(state_dir: Path, tau: float, found=None, repair: dict | None = None) -> list[dict]:
    from .facestore import load_found
    from .vision import group_cast
    found = found if found is not None else load_found(state_dir)
    candidates, _ = group_cast(found, None, tau=tau, repair=repair)
    return candidates


def parse_kv(text: str) -> dict:
    out = {}
    for part in filter(None, (x.strip() for x in text.split(","))):
        if "=" not in part:
            raise UserError(f"expected key=value pairs, got '{part}'")
        k, v = part.split("=", 1)
        out[k.strip()] = float(v)
    return out


def parse_params(text: str) -> dict:
    out = {}
    for part in filter(None, (x.strip() for x in text.split(","))):
        if "=" not in part:
            raise UserError(f"--group expects key=value pairs, got '{part}'")
        k, v = part.split("=", 1)
        out[k.strip()] = float(v)
    from .grouping import GroupParams
    try:
        return GroupParams.from_dict(out).to_dict()
    except (TypeError, ValueError) as exc:
        raise UserError(str(exc)) from exc


def replay_faces(run, taus: list[float], repairs: list[dict] | None = None) -> list[dict]:
    from .facestore import has_store, load_found
    if not has_store(run.state_dir):
        raise UserError("No face store in this run (state/faces.npz). Run `python -m c2c prepare` once in V2.")
    found = load_found(run.state_dir)
    tracks = [t for t, _, _ in found]
    face_ids = {t["id"] for t, v, _ in found if v is not None}
    labels = ev.load_track_labels(run.root, run.state_dir)
    max_cast = run.config.pipeline.max_cast
    results = []
    for tau, repair in [(t, r) for t in taus for r in (repairs or [None])]:
        cands = cluster_at(run.state_dir, tau, found, repair)
        sel = auto_cast(cands, max_cast)
        row = {"tau": tau, "repair": repair or {}, "clusters": len(cands),
               "double": [c["id"] for c in cands if c.get("flags")],
               "singletons": sum(1 for c in cands if len(c["track_ids"]) == 1),
               "top": [(c["id"], round(c["visible_ms"] / 1000, 1), len(c["track_ids"]))
                       for c in cands[:max_cast + 2]]}
        if labels:
            row["report"] = ev.identity_report(cands, tracks, face_ids, labels, sel, max_cast)
        results.append(row)
    return results


def current_wardrobe_dir(run) -> Path:
    prepared = run.prepare()
    sel = run.selection(prepared)
    d = run.root / f"wardrobe-{run.wardrobe_key(sel)}"
    if not (d / "features.npz").is_file():
        raise UserError(f"No wardrobe features in {d.name}. Run `python -m c2c wardrobe` once in V2.")
    return d


def replay_outfits(run, param_sets: list[dict], oracle: bool = False) -> list[dict]:
    from .wardrobe import group_outfits, load_features
    d = current_wardrobe_dir(run)
    rows, vectors, colors, sizes, duplicates, _ = load_features(d)
    view_labels = ev.load_view_labels(run.root, run.state_dir)
    if oracle:
        tracks = ev.load_track_labels(run.root, run.state_dir)
        if not tracks:
            raise UserError("--oracle needs gt/<run>/tracks.csv")
        keep = [i for i, r in enumerate(rows) if r["track"] in tracks and not tracks[r["track"]].startswith("other#")]
        rows = [{**rows[i], "cast": tracks[rows[i]["track"]]} for i in keep]
        vectors, colors, sizes = vectors[keep], colors[keep], sizes[keep]
    results = []
    for params in param_sets:
        outfits, unresolved = group_outfits(rows, vectors, colors, sizes, duplicates, params)
        clusters = {}
        for n, o in enumerate(outfits):
            for m in o["all_members"]:
                clusters[m["id"]] = f"{o['cast_id']}/o{n}"
        per_cast = {}
        for o in outfits:
            per_cast[o["cast_id"]] = per_cast.get(o["cast_id"], 0) + 1
        row = {"params": params, "outfits": len(outfits), "per_cast": per_cast, "unresolved": len(unresolved)}
        if view_labels:
            row["report"] = ev.outfit_report(clusters, view_labels)
        results.append(row)
    return results
