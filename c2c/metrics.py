"""
metrics.py — V2 accuracy metrics (pure functions, no I/O).

Identity and outfit grouping are both "clustering vs truth" problems, scored with:
  * BCubed precision / recall / F1 (Amigó et al. 2009), optionally weighted (screen time)
  * pairwise precision / recall / F1
  * split count (true class spread over extra clusters) and merge count (cluster holding
    extra classes), counted separately because they need different fixes
  * top-k match: predicted main characters vs true main characters (Hungarian)
  * Wilson 95% intervals for any "k of n correct" number

`pred` and `gt` are dicts item -> label.  Items missing from `pred` count as their own
singleton cluster (not assigned = never wrongly merged, but recall is lost).
Only items present in `gt` are scored.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict


def _prep(pred: dict, gt: dict, weight: dict | None):
    items = [i for i in gt if gt[i] is not None]
    w = {i: float(weight.get(i, 1.0)) if weight else 1.0 for i in items}
    p = {i: pred.get(i, ("__single__", i)) for i in items}
    return items, p, w


def bcubed(pred: dict, gt: dict, weight: dict | None = None) -> dict:
    """Weighted BCubed: for each item, precision = weight share of its cluster that shares its
    true class; recall = weight share of its class that shares its cluster."""
    items, p, w = _prep(pred, gt, weight)
    if not items:
        return {"precision": None, "recall": None, "f1": None, "n": 0}
    cluster_w = defaultdict(float)
    class_w = defaultdict(float)
    both_w = defaultdict(float)
    for i in items:
        cluster_w[p[i]] += w[i]
        class_w[gt[i]] += w[i]
        both_w[p[i], gt[i]] += w[i]
    total = sum(w.values())
    prec = sum(w[i] * both_w[p[i], gt[i]] / cluster_w[p[i]] for i in items) / total
    rec = sum(w[i] * both_w[p[i], gt[i]] / class_w[gt[i]] for i in items) / total
    return {"precision": prec, "recall": rec, "f1": _f1(prec, rec), "n": len(items)}


def pairwise(pred: dict, gt: dict) -> dict:
    items, p, _ = _prep(pred, gt, None)
    same_pred = sum(c * (c - 1) // 2 for c in Counter(p[i] for i in items).values())
    same_gt = sum(c * (c - 1) // 2 for c in Counter(gt[i] for i in items).values())
    both = sum(c * (c - 1) // 2 for c in Counter((p[i], gt[i]) for i in items).values())
    prec = both / same_pred if same_pred else 1.0
    rec = both / same_gt if same_gt else 1.0
    return {"precision": prec, "recall": rec, "f1": _f1(prec, rec)}


def splits_merges(pred: dict, gt: dict, weight: dict | None = None, min_share: float = 0.05) -> dict:
    """splits: for each true class, clusters holding >= min_share of its weight, minus one.
    merges: for each cluster, true classes holding >= min_share of its weight, minus one.
    Unassigned items are ignored here (they are a recall loss, not a split)."""
    items, p, w = _prep(pred, gt, weight)
    items = [i for i in items if i in pred]
    by_class, by_cluster = defaultdict(Counter), defaultdict(Counter)
    for i in items:
        by_class[gt[i]][p[i]] += w[i]
        by_cluster[p[i]][gt[i]] += w[i]

    def extra(table):
        out = {}
        for key, counts in table.items():
            tot = sum(counts.values())
            n = sum(1 for v in counts.values() if v >= min_share * tot)
            if n > 1:
                out[str(key)] = n - 1
        return out

    split, merge = extra(by_class), extra(by_cluster)
    return {"splits": sum(split.values()), "merges": sum(merge.values()),
            "split_detail": split, "merge_detail": merge}


def match_top(pred_top: list, pred: dict, gt: dict, gt_top: list, weight: dict | None = None) -> dict:
    """Hungarian match of predicted top clusters to true top classes by shared weight.
    Returns per matched pair the precision (pure cluster) and recall (class covered)."""
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    items, p, w = _prep(pred, gt, weight)
    shared = np.zeros((len(pred_top), len(gt_top)))
    cl_w, cls_w = Counter(), Counter()
    for i in items:
        cl_w[p[i]] += w[i]
        cls_w[gt[i]] += w[i]
        if p[i] in pred_top and gt[i] in gt_top:
            shared[pred_top.index(p[i]), gt_top.index(gt[i])] += w[i]
    pairs = []
    if shared.size:
        rows, cols = linear_sum_assignment(-shared)
        for r, c in zip(rows, cols):
            if shared[r, c] <= 0:
                continue
            pairs.append({"pred": pred_top[r], "gt": gt_top[c],
                          "precision": shared[r, c] / cl_w[pred_top[r]] if cl_w[pred_top[r]] else 0.0,
                          "recall": shared[r, c] / cls_w[gt_top[c]] if cls_w[gt_top[c]] else 0.0})
    return {"matched": len(pairs), "of": len(gt_top), "pairs": pairs,
            "same_set": {x["gt"] for x in pairs} == set(gt_top) and len(pairs) == len(gt_top)}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    den = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def outfit_counts(pred: dict, gt: dict, min_share: float = 0.5) -> dict:
    """Per true outfit: found (one cluster holds >= min_share of its views and that cluster is
    mostly this outfit), else missed. Duplicate rows = extra clusters on one true outfit."""
    items, p, _ = _prep(pred, gt, None)
    items = [i for i in items if i in pred]
    by_class, by_cluster = defaultdict(Counter), defaultdict(Counter)
    for i in items:
        by_class[gt[i]][p[i]] += 1
        by_cluster[p[i]][gt[i]] += 1
    found = 0
    for cls, counts in by_class.items():
        cl, n = counts.most_common(1)[0]
        major, _ = by_cluster[cl].most_common(1)[0]
        if n >= min_share * sum(counts.values()) and major == cls:
            found += 1
    true_n = len({gt[i] for i in gt if gt[i] is not None})
    return {"true_outfits": true_n, "found": found, "pred_outfits": len(by_cluster),
            "found_ci": wilson(found, true_n)}


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0
