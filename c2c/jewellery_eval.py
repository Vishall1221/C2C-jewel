"""
jewellery_eval.py — `python -m c2c evaluate --jewellery [--sweep]`: score every jewellery-only
variant (out/jewellery-*/looks.json) against gt/<run>/jewellery_looks.csv and print one table.

Ground truth unit: (look, body part) -> yes / no / not_visible, types, clear (a viewer would
notice the piece), lookalike (what non-jewellery thing is there, e.g. "zari neckline"), and per
look whether it really is that character (ok / wrong_person).  Looks are keyed by their first view
id (anchor), so the labels survive re-runs of the jewellery stage.

Metrics (precision first):
  nj_fp       kept pieces where gt says the body part is bare (non-jewellery reported as jewellery)
  unverif     kept pieces where gt says the body part cannot be seen
  wrong_kind  jewellery is there but of another kind (necklace reported as earring...)
  precision   correct / kept pieces on labelled body parts
  recall      gt pieces found (clear ones and all)
  type_acc    exact type among correct pieces (jhumka vs drop vs stud ...)
--sweep re-applies other keep rules / verifier thresholds / confidence floors to the saved
answers: no Gemini requests.
"""
from __future__ import annotations

from pathlib import Path

from .accessories import KEEP_RULES, SLOT_LABEL
from .evaluate import _read_csv, gt_dir
from .storage import read_json

GT_FILE = "jewellery_looks.csv"
GT_HEADER = ["anchor_view", "character", "body_part", "status", "types", "clear", "lookalike", "look_ok"]
BODY_PARTS = ["forehead", "ears", "nose", "neck", "hands", "waist", "ankles"]

TYPE_GROUP = {}
for _g, _types in {
    "earring": ["jhumka", "chandbali", "stud_earring", "hoop_earring", "drop_earring", "ear_cuff"],
    "nose": ["nath", "nose_stud"], "head": ["maang_tikka", "matha_patti"],
    "necklace": ["choker", "haram", "kasu_mala", "mangalsutra", "chain", "pendant_necklace",
                 "beaded_necklace", "necklace_other", "rudraksha_mala"],
    "wrist": ["bangle", "kada", "bracelet", "hand_harness"], "finger": ["ring"],
    "waist": ["oddiyanam", "waist_chain"], "anklet": ["anklet"], "toe": ["toe_ring"],
}.items():
    for _t in _types:
        TYPE_GROUP[_t] = _g


def type_group(t: str) -> str:
    return TYPE_GROUP.get(t.strip(), t.strip())


def load_labels(run_root: Path) -> tuple[dict, dict]:
    """-> ({(anchor, body_part): row}, {anchor: look_ok})."""
    rows = _read_csv(gt_dir(run_root) / GT_FILE)
    labels, ok = {}, {}
    for r in rows:
        if r.get("look_ok"):
            ok[r["anchor_view"]] = r["look_ok"]
        if r.get("status") in ("yes", "no", "not_visible"):
            labels[(r["anchor_view"], r["body_part"])] = r
    return labels, ok


def _types(row: dict) -> list[str]:
    return [t.strip() for t in (row.get("types") or "").split(",") if t.strip()]


def score(looks: list[dict], settings: dict, labels: dict, look_ok: dict) -> dict:
    from .jewellery_only import apply_keep
    c = dict(kept=0, unlabelled=0, correct=0, nj_fp=0, unverif=0, wrong_kind=0, wrong_person=0,
             type_hits=0, type_n=0, gt=0, gt_found=0, gt_clear=0, gt_clear_found=0)
    errors = []
    pred: dict[tuple[str, str], list[dict]] = {}
    for lk in looks:
        for it in apply_keep(lk, settings):
            part = SLOT_LABEL[it["slot"]]
            pred.setdefault((lk["anchor"], part), []).append(it)
            c["kept"] += 1
            lab = labels.get((lk["anchor"], part))
            if lab is None:
                c["unlabelled"] += 1
                continue
            want = _types(lab)
            where = {"look": lk["anchor"], "cast": lk["cast_id"], "start_ms": lk["start_ms"], "part": part,
                     "type": it["type"], "description": it["description"]}
            if look_ok.get(lk["anchor"]) == "wrong_person":
                c["wrong_person"] += 1
                errors.append({**where, "error": "wrong person"})
            elif lab["status"] == "no":
                c["nj_fp"] += 1
                errors.append({**where, "error": "not jewellery", "lookalike": lab.get("lookalike", "")})
            elif lab["status"] == "not_visible":
                c["unverif"] += 1
                errors.append({**where, "error": "body part not visible in gt"})
            elif want and it["type"] != "other" and type_group(it["type"]) not in {type_group(t) for t in want}:
                c["wrong_kind"] += 1
                errors.append({**where, "error": f"wrong kind (gt: {', '.join(want)})"})
            else:
                c["correct"] += 1
                if want:
                    c["type_n"] += 1
                    c["type_hits"] += it["type"] in want
    anchors = {lk["anchor"] for lk in looks}
    for (anchor, part), lab in labels.items():
        if lab["status"] != "yes" or anchor not in anchors or look_ok.get(anchor) == "wrong_person":
            continue
        got = pred.get((anchor, part), [])
        clear = (lab.get("clear") or "").strip() in ("1", "yes", "true")
        for t in _types(lab) or [None]:
            found = bool(got) if t is None else any(
                it["type"] == "other" or type_group(it["type"]) == type_group(t) for it in got)
            c["gt"] += 1
            c["gt_found"] += found
            if clear:
                c["gt_clear"] += 1
                c["gt_clear_found"] += found
    judged = c["kept"] - c["unlabelled"]
    c["precision"] = c["correct"] / judged if judged else None
    c["recall"] = c["gt_found"] / c["gt"] if c["gt"] else None
    c["recall_clear"] = c["gt_clear_found"] / c["gt_clear"] if c["gt_clear"] else None
    c["type_acc"] = c["type_hits"] / c["type_n"] if c["type_n"] else None
    c["errors"] = errors
    c["pred"] = {f"{a}|{p}": sorted({type_group(it["type"]) for it in its}) for (a, p), its in pred.items()}
    return c


def variant_dirs(run) -> list[Path]:
    dirs = [d for d in run.out.glob("jewellery-*") if (d / "looks.json").is_file()]
    order = {"jewellery-default": 0, "jewellery-baseline": 1}
    return sorted(dirs, key=lambda d: (order.get(d.name, 2), d.stat().st_mtime))


def _f(x) -> str:
    return "  -  " if x is None else f"{x:5.2f}"


def _row(name: str, c: dict, cost: dict | None = None) -> str:
    cost = cost or {}
    req = cost.get("gemini_requests", "")
    return (f"{name:<34} {c['kept']:>4} {c['nj_fp']:>5} {c['unverif']:>7} {c['wrong_kind']:>5} "
            f"{_f(c['precision'])} {_f(c['recall_clear'])} {_f(c['recall'])} {_f(c['type_acc'])} {req!s:>5}")


HEAD = (f"{'variant':<34} {'kept':>4} {'njFP':>5} {'unverif':>7} {'kind':>5} {'prec':>5} "
        f"{'rcClr':>5} {'rcAll':>5} {'type':>5} {'req':>5}")


def report(run, sweep: bool = False) -> str:
    labels, look_ok = load_labels(run.root)
    dirs = variant_dirs(run)
    if not dirs:
        return "No jewellery runs yet. Run `python -m c2c jewellery` first."
    lines = []
    if not labels:
        lines.append(f"No jewellery labels yet ({gt_dir(run.root) / GT_FILE}): Jewellery tab in "
                     f"`python -m c2c label`. Showing what each variant kept, without scores.\n")
    lines += [HEAD, "-" * len(HEAD)]
    scored = []
    for d in dirs:
        data = read_json(d / "looks.json")
        cost = (read_json(d / "jewellery.json") or {}).get("gemini", {})
        c = score(data["looks"], data["settings"], labels, look_ok)
        scored.append((d.name.removeprefix("jewellery-"), c, cost, data))
        lines.append(_row(d.name.removeprefix("jewellery-"), c, cost))
    lines.append("njFP = non-jewellery reported as jewellery (target 0), prec = piece precision, "
                 "rcClr / rcAll = recall of clearly visible / all labelled pieces, req = Gemini requests sent")
    if labels:
        best = min(scored, key=lambda s: (s[1]["nj_fp"] + s[1]["unverif"] + s[1]["wrong_person"],
                                          -(s[1]["recall_clear"] or 0), s[2].get("gemini_requests", 0)))
        lines.append(f"\nBest so far: {best[0]}  (fewest false pieces, then highest clear recall, then fewest requests)")
        # stability: a variant and its +repeatN rerun
        by_name = {n: c for n, c, *_ in scored}
        for n, c in by_name.items():
            if "+repeat" in n:
                base = by_name.get(n.split("+repeat")[0])
                if base:
                    a, b = base["pred"], c["pred"]
                    flips = sum(1 for k in set(a) | set(b) if a.get(k) != b.get(k))
                    lines.append(f"Stability {n}: {flips} body part(s) changed answer between the two runs")
        for name, c, *_ in scored:
            if c["errors"]:
                lines.append(f"\nFalse pieces in {name}:")
                for e in sorted(c["errors"], key=lambda e: e["start_ms"]):
                    m, s_ = divmod(e["start_ms"] // 1000, 60)
                    extra = f" [{e['lookalike']}]" if e.get("lookalike") else ""
                    lines.append(f"  {m:02}:{s_:02} {e['cast']} {e['part']}: {e['description']} -> {e['error']}{extra}")
    if sweep:
        for name, _c, _cost, data in scored:
            if any(x in name for x in ("+keep", "+verify_tau", "+min_conf")):
                continue
            base = data["settings"]
            lines += [f"\nSweep on {name} (no new requests)", HEAD]
            for rule in KEEP_RULES:
                s = {**base, "keep": rule}
                lines.append(_row(f"  keep={rule}", score(data["looks"], s, labels, look_ok)))
            for tau in (0.10, 0.15, 0.20, 0.30, 0.40):
                s = {**base, "verify_tau": tau}
                lines.append(_row(f"  verify_tau={tau:.2f}", score(data["looks"], s, labels, look_ok)))
            for conf in (0.5, 0.7, 0.8, 0.9):
                s = {**base, "min_conf": conf}
                lines.append(_row(f"  min_conf={conf:.1f}", score(data["looks"], s, labels, look_ok)))
    text = "\n".join(lines)
    (run.out / "jewellery-eval.txt").write_text(text + "\n", encoding="utf-8")
    return text
