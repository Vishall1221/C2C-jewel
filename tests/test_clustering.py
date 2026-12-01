import sys, unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c2c.clustering import UnionFind, constrained_hac, merge_tracklets


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def people(n_people=3, per=8, dim=32, noise=0.08, seed=0):
    rng = np.random.default_rng(seed)
    centers = [unit(rng.normal(size=dim)) for _ in range(n_people)]
    vecs, truth = [], []
    for p, c in enumerate(centers):
        for _ in range(per):
            vecs.append(unit(c + noise * rng.normal(size=dim)))
            truth.append(p)
    return np.stack(vecs), np.array(truth)


def pairs_same(labels):
    return {(i, j) for i in range(len(labels)) for j in range(i + 1, len(labels)) if labels[i] == labels[j]}


class ConstrainedHacTests(unittest.TestCase):
    def test_recovers_identities(self):
        v, truth = people()
        labels = constrained_hac(v @ v.T, np.zeros((len(v),) * 2, bool), tau=0.5)
        self.assertEqual(pairs_same(labels), pairs_same(truth))

    def test_order_independent(self):
        v, truth = people(seed=3)
        base = constrained_hac(v @ v.T, np.zeros((len(v),) * 2, bool), 0.5)
        perm = np.random.default_rng(9).permutation(len(v))
        shuffled = constrained_hac(v[perm] @ v[perm].T, np.zeros((len(v),) * 2, bool), 0.5)
        inv = np.empty_like(perm); inv[perm] = np.arange(len(perm))
        self.assertEqual(pairs_same(base), pairs_same(shuffled[inv]))

    def test_cannot_link_blocks_even_identical_faces(self):
        v = np.stack([unit([1, 0, 0])] * 2 + [unit([0, 1, 0])])
        cannot = np.zeros((3, 3), bool); cannot[0, 1] = cannot[1, 0] = True
        labels = constrained_hac(v @ v.T, cannot, 0.1)
        self.assertNotEqual(labels[0], labels[1])

    def test_cannot_link_survives_merges(self):
        # 0 and 3 are forbidden; 1,2 are near-identical to both -> 0,1,2,3 must not all join
        a, b = unit([1, 0, 0.0]), unit([0.98, 0.2, 0.0])
        v = np.stack([a, a, b, b])
        cannot = np.zeros((4, 4), bool); cannot[0, 3] = cannot[3, 0] = True
        labels = constrained_hac(v @ v.T, cannot, 0.5)
        self.assertNotEqual(labels[0], labels[3])

    def test_threshold_keeps_distinct_people_apart_and_empty_input(self):
        v, _ = people(2, 4)
        self.assertEqual(len(set(constrained_hac(v @ v.T, np.zeros((8, 8), bool), 0.99))), 8)
        self.assertEqual(len(constrained_hac(np.zeros((0, 0)), np.zeros((0, 0), bool), 0.5)), 0)

    def test_scales_to_a_665_track_scan(self):
        import time
        v, _ = people(30, 22, dim=64, seed=1)
        t = time.perf_counter()
        constrained_hac(v @ v.T, np.zeros((len(v),) * 2, bool), 0.5)
        self.assertLess(time.perf_counter() - t, 5.0)


class MergeTrackletsTests(unittest.TestCase):
    def test_merges_same_face_disjoint_frames(self):
        f = unit([1, 0, 0])
        roots = merge_tracklets([f, f, None], [{1, 2}, {5, 6}, {7}])
        self.assertEqual(roots[0], roots[1])
        self.assertNotEqual(roots[0], roots[2])

    def test_never_merges_cooccurring_tracklets(self):
        f = unit([1, 0, 0])
        roots = merge_tracklets([f, f], [{1, 2}, {2, 3}])
        self.assertNotEqual(roots[0], roots[1])

    def test_group_level_conflict_blocks_transitive_merge(self):
        f = unit([1, 0, 0])
        roots = merge_tracklets([f, f, f], [{1}, {2}, {1, 9}])
        self.assertEqual(roots[0], roots[1])
        self.assertNotEqual(roots[0], roots[2])     # third overlaps frame 1 of the group

    def test_different_faces_stay_apart(self):
        roots = merge_tracklets([unit([1, 0, 0]), unit([0, 1, 0])], [{1}, {2}])
        self.assertNotEqual(roots[0], roots[1])


class UnionFindTests(unittest.TestCase):
    def test_smaller_index_is_root(self):
        uf = UnionFind(5); uf.union(3, 1); uf.union(4, 3)
        self.assertEqual({uf.find(i) for i in (1, 3, 4)}, {1})


if __name__ == "__main__":
    unittest.main()
