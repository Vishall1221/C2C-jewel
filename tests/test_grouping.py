import sys, time, unittest
from base64 import b64encode
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c2c import grouping as new
from tests import legacy_grouping as old


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def make_scene(outfits=3, views=8, seed=0, similar_colour=False, weak=2, sigma=0.03, similar_cut=0.0):
    """Rows + features for `outfits` distinct looks seen `views` times each, interleaved in time.
    similar_cut > 0 pulls outfit 1's DINOv2 vectors towards outfit 0's (same garment shape)."""
    rng = np.random.default_rng(seed)
    centers = unit(rng.normal(size=(outfits, 7, 384)))
    if similar_cut:
        centers[1] = unit(similar_cut * centers[0] + (1 - similar_cut) * centers[1])
    base_hist = rng.dirichlet(np.ones(400) * 0.2, size=outfits)
    if similar_colour:
        base_hist[1] = base_hist[0]                       # same colours, different garment
    rows, V, C, S = [], [], [], []
    alpha = np.zeros((24, 24), np.uint8)
    alpha[6:20, 6:18] = 200
    for k in range(views):
        for o in range(outfits):
            weak_view = k >= views - weak
            ms = 1000 * (k * outfits * 6 + o * 6) + int(rng.integers(0, 500))
            packed = np.dstack([np.full((24, 24), 120, np.uint8), np.full((24, 24), 128, np.uint8),
                                np.full((24, 24), 128, np.uint8), alpha])
            rows.append(dict(
                id=f"v{len(rows)}", track="t%d" % o, cast="cast-001", shot="s", frame=len(rows), ms=ms,
                box=[0, 0, 10, 10], quality=0.40 if weak_view else 0.80, coverage=0.5 + 0.1 * rng.random(),
                clothing_fraction=0.4, clothing_pixels=9000, focus=50.0, overlap=0.0,
                alignment_map=b64encode(packed.tobytes()).decode()))
            V.append(unit(centers[o] + sigma * rng.normal(size=(7, 384))))
            h = np.abs(base_hist[o] + 0.002 * rng.random(400))
            C.append(np.stack([np.sqrt(h / h.sum())] * 5))
            S.append(0.5 + 0.1 * rng.random(5))
    truth = [i % outfits for i in range(len(rows))]
    return rows, np.stack(V).astype(np.float32), np.stack(C).astype(np.float32), np.stack(S).astype(np.float32), truth


def partition(groups):
    return sorted(tuple(sorted(g)) for g in groups)


class GroupingTests(unittest.TestCase):
    def test_same_partition_as_original_implementation(self):
        for seed in range(6):
            for similar in (False, True):
                rows, V, C, S, _ = make_scene(seed=seed, similar_colour=similar)
                g_old, u_old = old.group_views(rows, V, C, S)
                g_new, u_new = new.group_views(rows, V, C, S)
                self.assertEqual(partition(g_new), partition(g_old), (seed, similar))
                self.assertEqual(sorted(u_new), sorted(u_old), (seed, similar))

    def test_recovers_distinct_outfits(self):
        rows, V, C, S, truth = make_scene(outfits=4, views=7, seed=11)
        groups, unresolved = new.group_views(rows, V, C, S)
        self.assertEqual(len(groups), 4)
        for g in groups:
            self.assertEqual(len({truth[i] for i in g}), 1)       # no two outfits merged
        self.assertEqual(sorted(i for g in groups for i in g) + sorted(unresolved),
                         sorted(range(len(rows))) if not unresolved else sorted(range(len(rows))))

    def test_similar_colours_different_garment_stay_separate(self):
        rows, V, C, S, truth = make_scene(outfits=3, views=7, seed=4, similar_colour=True)
        groups, _ = new.group_views(rows, V, C, S)
        for g in groups:
            self.assertEqual(len({truth[i] for i in g}), 1)

    def test_same_cut_different_colours_not_bridged(self):
        # Two jackets of the same cut in different colours: appearance alone is enough to join
        # them, the colour veto keeps established groups apart (real clip: grey track jacket +
        # orange tee vs navy jacket + white tee).
        rows, V, C, S, truth = make_scene(outfits=2, views=6, seed=3, similar_cut=0.95, weak=0)
        rng = np.random.default_rng(5)
        for i, o in enumerate(truth):                     # partly shared colours: max cross 0.58
            h = np.zeros(400, np.float32)
            h[o * 50:o * 50 + 120] = rng.random(120) + 0.5
            C[i] = np.sqrt(h / h.sum())
        merged, _ = new.group_views(rows, V, C, S, {"colour_veto": 0.0})
        self.assertTrue(any(len({truth[i] for i in g}) > 1 for g in merged))   # bridge exists
        groups, _ = new.group_views(rows, V, C, S)
        self.assertEqual(len(groups), 2)
        for g in groups:
            self.assertEqual(len({truth[i] for i in g}), 1)

    def test_deterministic(self):
        rows, V, C, S, _ = make_scene(seed=2)
        a = partition(new.group_views(rows, V, C, S)[0])
        for _ in range(3):
            self.assertEqual(partition(new.group_views(rows, V, C, S)[0]), a)

    def test_empty_and_faster_than_original(self):
        self.assertEqual(new.group_views([], np.empty((0, 7, 384)), np.empty((0, 5, 400)), np.empty((0, 5))), ([], []))
        rows, V, C, S, _ = make_scene(outfits=5, views=40, seed=5, weak=4)      # 200 views
        t = time.perf_counter(); old.group_views(rows, V, C, S); t_old = time.perf_counter() - t
        t = time.perf_counter(); new.group_views(rows, V, C, S); t_new = time.perf_counter() - t
        print(f"\n  200 views: original {t_old:.3f}s, vectorised {t_new:.3f}s")
        self.assertLess(t_new, t_old * 1.2 + 0.05)

    def test_large_input_runs(self):
        rows, V, C, S, _ = make_scene(outfits=6, views=150, seed=8, weak=10)    # 900 views
        t = time.perf_counter()
        groups, _ = new.group_views(rows, V, C, S)
        dt = time.perf_counter() - t
        print(f"\n  900 views: {dt:.2f}s, {len(groups)} groups")
        self.assertEqual(len(groups), 6)
        self.assertLess(dt, 30)


if __name__ == "__main__":
    unittest.main()


class TinyViewAnchorTest(unittest.TestCase):
    """A figure covering < 4% of the frame may join an outfit but never start one."""

    def test_box_fraction_gate(self):
        from c2c.clothing import wardrobe_view
        good = {"quality": 0.8, "clothing_fraction": 0.5, "coverage": 0.6, "clothing_pixels": 9000}
        self.assertTrue(wardrobe_view(good))                       # old rows without box_frac
        self.assertTrue(wardrobe_view({**good, "box_frac": 0.10}))
        self.assertFalse(wardrobe_view({**good, "box_frac": 0.026}))  # the wide-shot saree view


class LinkGroupsTests(unittest.TestCase):
    """V2 group linking: whole groups of one outfit are merged by their average score."""

    class _M:
        def __init__(self, score, color, link_tau=0.43, link_small=0.48):
            from c2c.grouping import GroupParams
            self.score, self.color = score, color
            self.p = GroupParams(link_tau=link_tau, link_small=link_small)

    def _tables(self, cross, colour, n=20):
        import numpy as np
        k = 2 * n
        score = np.full((k, k), cross, np.float32)
        score[:n, :n] = score[n:, n:] = 0.8
        color = np.full((k, k), colour, np.float32)
        return score, color, [list(range(n)), list(range(n, k))]

    def test_links_big_groups_with_good_average(self):
        from c2c.grouping import _link_groups
        score, color, groups = self._tables(0.55, 0.5)
        color[0, -1] = color[-1, 0] = 0.9                        # one pair agrees under similar light
        self.assertEqual(len(_link_groups(groups, self._M(score, color))), 1)

    def test_keeps_apart_when_average_low_or_colour_wrong(self):
        from c2c.grouping import _link_groups
        score, color, groups = self._tables(0.50, 0.5, n=4)      # small groups need 0.43+0.24
        self.assertEqual(len(_link_groups(groups, self._M(score, color))), 2)
        score, color, groups = self._tables(0.60, 0.05)          # white vest vs light-blue vest
        self.assertEqual(len(_link_groups(groups, self._M(score, color))), 2)
        score, color, groups = self._tables(0.60, 0.55)          # no view pair agrees on colour
        self.assertEqual(len(_link_groups(groups, self._M(score, color))), 2)

    def test_final_pass_flag(self):
        from c2c.grouping import GroupParams
        self.assertTrue(GroupParams().link_final)
        self.assertFalse(GroupParams.from_dict({"link_final": False}).link_final)

    def test_off_switch(self):
        from c2c.grouping import _link_groups
        score, color, groups = self._tables(0.9, 0.9)
        self.assertEqual(len(_link_groups(groups, self._M(score, color, link_tau=2))), 2)
