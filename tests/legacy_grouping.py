"""
grouping.py — Outfit deduplication and cross-shot grouping per cast member.

Uses DINOv2 feature vectors + colour histograms + changed-layer veto
to cluster appearances into distinct outfits.
"""
from __future__ import annotations

from base64 import b64decode
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache

import cv2
import numpy as np

from c2c.clothing import wardrobe_view


# ── Pairwise fabric similarity ────────────────────────────────────────────────

def fabric_scores(
    left: np.ndarray,
    right: np.ndarray,
    vectors: np.ndarray,
    colors: np.ndarray,
    sizes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v, w   = vectors[left], vectors[right]
    c, d   = colors[left],  colors[right]
    appearance = np.einsum("ird,jrd->ijr", v, w, optimize=True)
    colour     = np.einsum("ird,jrd->ijr", c, d, optimize=True)
    visible    = np.minimum(sizes[left, None, 1:], sizes[right][None, :, 1:]) > 0.23
    parts      = 0.70 * appearance[:, :, 2:6] + 0.30 * colour[:, :, 1:]
    agreements = (parts * visible).sum(2) / np.maximum(visible.sum(2), 1)
    score      = (0.19 * appearance[:, :, 0] + 0.21 * appearance[:, :, 1]
                  + 0.14 * agreements + 0.24 * colour[:, :, 0]
                  + 0.22 * appearance[:, :, 6])
    mismatch   = np.any(
        visible & (appearance[:, :, 2:6] < 0.34) & (colour[:, :, 1:] < 0.25), axis=2
    )
    return score, colour[:, :, 0], mismatch


def changed_layer(a: np.ndarray, b: np.ndarray) -> bool:
    """Veto localized clothing changes when pose and background align."""
    outside = (a[:, :, 3] < 72)  & (b[:, :, 3] < 72)
    cloth   = (a[:, :, 3] > 160) & (b[:, :, 3] > 160)
    if outside.sum() < 90 or cloth.sum() < 40:
        return False
    delta      = a[:, :, :3] - b[:, :, :3]
    correction = np.median(delta[outside], axis=0)
    diff       = np.abs(delta - correction)
    close = (diff[:, :, 0] < 18) & (diff[:, :, 1:].max(axis=2) < 11)
    if close[outside].mean() < 0.77:
        return False
    changed = cloth & ((diff[:, :, 1:].max(axis=2) > 19) | (diff[:, :, 0] > 53))
    islands = cv2.connectedComponentsWithStats(changed.astype(np.uint8))[2][1:]
    return bool(len(islands) and islands[:, cv2.CC_STAT_AREA].max()
                >= max(10, 0.14 * cloth.sum()))


# ── Match cache ───────────────────────────────────────────────────────────────

class Matches:
    def __init__(self, rows, vectors, colors, sizes):
        self.rows    = rows
        self.vectors = vectors
        self.colors  = colors
        self.sizes   = sizes
        self.maps    = [
            np.frombuffer(b64decode(r["alignment_map"]), np.uint8)
              .reshape(24, 24, 4).astype(np.int16)
            for r in rows
        ]
        # Pre-compute full table when dataset is small
        self.table = None
        if len(rows) <= 384:
            idx = np.arange(len(rows))
            self.table = fabric_scores(idx, idx, vectors, colors, sizes)
        self.pair = lru_cache(maxsize=8192)(self._pair)

    def block_scores(self, indices: np.ndarray) -> np.ndarray:
        if self.table is not None:
            return self.table[0][np.ix_(indices, indices)]
        return fabric_scores(indices, indices, self.vectors, self.colors, self.sizes)[0]

    def _pair(self, i: int, j: int) -> tuple[float, float, bool]:
        if self.table is not None:
            score, color, mm = [a[i, j] for a in self.table]
        else:
            score, color, mm = [a[0, 0] for a in
                                 fabric_scores([i], [j], self.vectors, self.colors, self.sizes)]
        a, b = self.rows[i], self.rows[j]
        clash = (
            (mm and abs(a["coverage"] - b["coverage"]) < 0.20 and score > 0.52)
            or changed_layer(self.maps[i], self.maps[j])
        )
        return float(score), float(color), bool(clash)


# ── Cluster helpers ───────────────────────────────────────────────────────────

def _examples(group: list, rows: list, limit: int = 5) -> list:
    if len(group) <= limit:
        return group
    ranked = sorted(group, key=lambda i: -rows[i]["quality"])
    chosen = [ranked[0],
              min(group, key=lambda i: rows[i]["coverage"]),
              max(group, key=lambda i: rows[i]["coverage"])]
    return list(dict.fromkeys(chosen + ranked))[:limit]


def _join_strength(left, right, rows, matches: Matches) -> float:
    pairs = [(i, j, *matches.pair(min(i, j), max(i, j))) for i in left for j in right]
    if any(clash for _, _, _, _, clash in pairs):
        return 0.0
    weights = np.array([
        score + 0.10 * np.exp(-abs(rows[i]["ms"] - rows[j]["ms"]) / 12000)
        for i, j, score, _, _ in pairs
    ]).reshape(len(left), len(right))
    support = min(np.quantile(weights.max(0), 0.65), np.quantile(weights.max(1), 0.65))
    return float(min(weights.max(), support + 0.14))


def _cluster_anchors(indices: list, rows: list, matches: Matches) -> list[list]:
    groups  = {i: [i] for i in indices}
    owner   = {i: i  for i in indices}
    edges   = []
    for off, i in enumerate(indices):
        for j in indices[off + 1:]:
            score, _, clash = matches.pair(i, j)
            strength = score + 0.10 * np.exp(-abs(rows[i]["ms"] - rows[j]["ms"]) / 12000)
            if strength >= 0.66 and not clash:
                edges.append((strength, i, j))
    for _, i, j in sorted(edges, reverse=True):
        a, b = owner[i], owner[j]
        if a == b:
            continue
        if _join_strength(groups[a], groups[b], rows, matches) >= 0.66:
            groups[a].extend(groups.pop(b))
            for k in groups[a]:
                owner[k] = a
    return list(groups.values())


# ── Short-return attachment ───────────────────────────────────────────────────

def _attach_short_returns(groups: list[list], rows: list, matches: Matches):
    by_track = defaultdict(list)
    for idx, row in enumerate(rows):
        by_track[row["track"]].append(idx)

    for group in sorted(groups.copy(), key=len):
        if group not in groups or len(group) > 6 or len(groups) < 2:
            continue
        start = min(rows[i]["ms"] for i in group)
        end   = max(rows[i]["ms"] for i in group)
        others = [(rows[i]["ms"], g) for g in groups if g is not group for i in g]
        before_items = [(t, g) for t, g in others if t < start]
        after_items  = [(t, g) for t, g in others if t > end]
        before = max(before_items, key=lambda p: p[0], default=(None, None))
        after  = min(after_items,  key=lambda p: p[0], default=(None, None))

        neighbors = []
        if before[1] is not None and start - before[0] <= 14000:
            neighbors.append(before[1])
        if after[1] is not None and after[0] - end <= 14000 and after[1] is not before[1]:
            neighbors.append(after[1])

        eligible = []
        for other in neighbors:
            pairs = [matches.pair(min(i, j), max(i, j))
                     for i in group for j in _examples(other, rows)]
            if any(v for _, _, v in pairs):
                continue
            nearby = sorted(other, key=lambda j: min(abs(rows[j]["ms"] - rows[i]["ms"])
                                                     for i in group))[:4]
            checks = [matches.pair(min(i, j), max(i, j)) for i in group for j in nearby]
            if any(v for _, _, v in checks):
                continue
            same_both = other is before[1] and other is after[1] and end - start <= 12000
            viable   = [s for s, c, _ in checks + pairs if c >= (0.52 if same_both else 0.65)]
            agreement = max(viable, default=0.0)
            if agreement >= (0.50 if same_both else 0.565):
                eligible.append((agreement, other))

        eligible.sort(key=lambda it: -it[0])
        if eligible and (len(eligible) == 1 or eligible[0][0] - eligible[1][0] >= 0.045):
            eligible[0][1].extend(group)
            groups.remove(group)


# ── Main grouping entry-point ─────────────────────────────────────────────────

def group_views(
    rows: list,
    vectors: np.ndarray,
    colors: np.ndarray,
    sizes: np.ndarray,
) -> tuple[list[list], list]:
    """
    Cluster clothing appearances into distinct outfit groups.

    Returns:
        groups     – list of index groups (each group is a list of row indices)
        unresolved – indices that could not be confidently assigned
    """
    if not rows:
        return [], []

    anchors = [i for i, r in enumerate(rows) if wardrobe_view(r)]
    matches = Matches(rows, vectors, colors, sizes)
    groups: list[list] = []

    # Process in blocks of 192 to bound quadratic comparisons
    for off in range(0, len(anchors), 192):
        new = _cluster_anchors(anchors[off:off + 192], rows, matches)
        if off == 0:
            groups = new
            continue
        for grp in new:
            left   = _examples(grp, rows)
            scores = [_join_strength(left, _examples(g, rows), rows, matches) for g in groups]
            if scores and max(scores) >= 0.66:
                groups[int(np.argmax(scores))].extend(grp)
            else:
                groups.append(grp)

    _attach_short_returns(groups, rows, matches)

    # Assign weak views to best matching group
    anchor_set = set(anchors)
    banks      = [_examples(g, rows) for g in groups]
    unresolved = []
    for i, r in enumerate(rows):
        if i in anchor_set:
            continue
        options = []
        for n, grp in enumerate(groups):
            nearest = min((j for j in grp if j in anchor_set),
                          key=lambda j: abs(rows[j]["ms"] - r["ms"]), default=None)
            if nearest is None:
                continue
            checks = [matches.pair(min(i, j), max(i, j)) for j in set(banks[n] + [nearest])]
            if any(v for _, _, v in checks):
                continue
            score = max(s for s, _, _ in checks)
            score += 0.09 * np.exp(-abs(r["ms"] - rows[nearest]["ms"]) / 8000)
            options.append((score, n))
        options.sort(reverse=True)
        if options and options[0][0] >= 0.59 and (
            len(options) == 1 or options[0][0] - options[1][0] >= 0.045
        ):
            groups[options[0][1]].append(i)
        else:
            unresolved.append(i)

    return groups, unresolved
