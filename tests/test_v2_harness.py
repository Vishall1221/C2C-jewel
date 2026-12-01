"""V2 evaluation harness: metrics, face store round trip, settings split, label parsing."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from c2c import evaluate as ev
from c2c import metrics
from c2c.clustering import repair_clusters
from c2c.config import Config, GeminiConfig, PipelineConfig
from c2c.facestore import load_found, save_found
from c2c.grouping import COLOUR_VETO, JOIN, GroupParams
from c2c.vision import Face, cluster_tracks


class MetricsTests(unittest.TestCase):
    def test_bcubed_perfect_and_merge(self):
        gt = {"a": 1, "b": 1, "c": 2}
        self.assertAlmostEqual(metrics.bcubed({"a": "x", "b": "x", "c": "y"}, gt)["f1"], 1.0)
        merged = metrics.bcubed({"a": "x", "b": "x", "c": "x"}, gt)
        self.assertAlmostEqual(merged["recall"], 1.0)
        self.assertAlmostEqual(merged["precision"], (2 / 3 + 2 / 3 + 1 / 3) / 3)

    def test_bcubed_unassigned_is_singleton(self):
        r = metrics.bcubed({"a": "x"}, {"a": 1, "b": 1})
        self.assertAlmostEqual(r["precision"], 1.0)
        self.assertAlmostEqual(r["recall"], 0.5)

    def test_weighted_bcubed(self):
        gt = {"a": 1, "b": 1}
        r = metrics.bcubed({"a": "x", "b": "y"}, gt, {"a": 3, "b": 1})
        self.assertAlmostEqual(r["recall"], (3 * 0.75 + 1 * 0.25) / 4)

    def test_splits_merges(self):
        gt = {"a": 1, "b": 1, "c": 2, "d": 2}
        r = metrics.splits_merges({"a": "x", "b": "y", "c": "y", "d": "y"}, gt)
        self.assertEqual(r["splits"], 1)
        self.assertEqual(r["merges"], 1)

    def test_match_top(self):
        gt = {"a": "NTR", "b": "NTR", "c": "Ram"}
        pred = {"a": "cast-001", "b": "cast-002", "c": "cast-002"}
        r = metrics.match_top(["cast-001", "cast-002"], pred, gt, ["NTR", "Ram"])
        self.assertEqual(r["matched"], 2)
        self.assertTrue(r["same_set"])

    def test_wilson(self):
        lo, hi = metrics.wilson(16, 20)
        self.assertAlmostEqual(lo, 0.584, places=2)
        self.assertAlmostEqual(hi, 0.919, places=2)


class FaceStoreTests(unittest.TestCase):
    def test_round_trip_reproduces_clusters(self):
        rng = np.random.default_rng(0)
        centres = rng.normal(size=(3, 128))
        found = []
        for i in range(12):
            v = centres[i % 3] + 0.1 * rng.normal(size=128)
            v /= np.linalg.norm(v)
            faces = [Face(vector=v.astype(np.float32), portrait=b"jpg%d" % i, quality=0.5 + 0.01 * i,
                          time_ms=1000 * i, box=(1, 2, 3, 4))]
            track = {"id": f"shot-{i:07d}-p000", "shot_id": f"shot-{i:07d}", "start_ms": 1000 * i,
                     "end_ms": 1000 * i + 500, "visible_ms": 500, "prominence": 0.1, "flags": []}
            found.append((track, None if i == 11 else v, faces))
        with tempfile.TemporaryDirectory() as d:
            save_found(found, Path(d))
            back = load_found(Path(d))
        self.assertEqual([t for t, _, _ in back], [t for t, _, _ in found])
        self.assertIsNone(back[11][1])
        self.assertEqual(back[3][2][0].portrait, b"jpg3")
        self.assertEqual(cluster_tracks(back, 0.45), cluster_tracks(found, 0.45))


class SettingsTests(unittest.TestCase):
    def test_face_tau_not_in_scan_key(self):
        a = Config(gemini=GeminiConfig(api_key=""), pipeline=PipelineConfig(face_tau=0.45))
        b = Config(gemini=GeminiConfig(api_key=""), pipeline=PipelineConfig(face_tau=0.40))
        self.assertEqual(a.scan_signature(), b.scan_signature())
        self.assertNotEqual(a.cast_signature(), b.cast_signature())

    def test_group_params_defaults_are_v1(self):
        p = GroupParams()
        self.assertEqual((p.join, p.colour_veto), (JOIN, COLOUR_VETO))
        self.assertAlmostEqual(p.w_whole + p.w_clothes + p.w_parts + p.w_colour + p.w_fabric, 1.0)
        with self.assertRaises(ValueError):
            GroupParams.from_dict({"jion": 0.5})

    def test_only_31_flash_lite_allowed(self):
        from c2c.config import UserError, check_model
        check_model("gemini-3.1-flash-lite")
        with self.assertRaises(UserError):
            check_model("gemini-3.5-flash-lite")


class LabelTests(unittest.TestCase):
    def test_unreviewed_and_other(self):
        with tempfile.TemporaryDirectory() as d:
            ev_dir = Path(d) / "gt" / "run-x"
            ev_dir.mkdir(parents=True)
            (ev_dir / "tracks.csv").write_text(
                "track_id,person\nt1,NTR\nt2,cast-004\nt3,other\nt4,?\n", encoding="utf-8")
            (ev_dir / "views.csv").write_text(
                "view_id,person,outfit\nv1,NTR,white kurta\nv2,NTR,cast-001 outfit 2\n", encoding="utf-8")
            old = ev.GT_DIR
            ev.GT_DIR = Path(d) / "gt"
            try:
                tracks = ev.load_track_labels(Path("run-x"))
                views = ev.load_view_labels(Path("run-x"))
            finally:
                ev.GT_DIR = old
        self.assertEqual(tracks, {"t1": "NTR", "t3": "other#t3"})
        self.assertEqual(views, {"v1": ("NTR", "white kurta")})


if __name__ == "__main__":
    unittest.main()


class RepairTests(unittest.TestCase):
    def _data(self):
        rng = np.random.default_rng(3)
        a, b = rng.normal(size=64), rng.normal(size=64)
        vecs = []
        for base, n in ((a, 4), (a, 3), (b, 4)):
            for _ in range(n):
                v = base + 0.15 * rng.normal(size=64)
                vecs.append(v / np.linalg.norm(v))
        return np.array(vecs, np.float32)

    def test_split_is_repaired_and_cannot_link_needs_double_tau(self):
        from c2c.clustering import repair_clusters
        mat = self._data()
        clusters = [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9, 10]]
        none = np.zeros((11, 11), bool)
        out, double = repair_clusters(clusters, mat, none, np.ones(11), outlier_tau=-2, merge_tau=0.6, double_tau=2)
        self.assertEqual(sorted(map(sorted, out)), [[0, 1, 2, 3, 4, 5, 6], [7, 8, 9, 10]])
        self.assertEqual(double, set())
        cannot = none.copy(); cannot[0, 4] = cannot[4, 0] = True          # seen in the same frame
        out, _ = repair_clusters(clusters, mat, cannot, np.ones(11), outlier_tau=-2, merge_tau=0.6, double_tau=2)
        self.assertEqual(len(out), 3)                                      # blocked
        out, double = repair_clusters(clusters, mat, cannot, np.ones(11), outlier_tau=-2, merge_tau=0.6, double_tau=0.7)
        self.assertEqual(len(out), 2)
        self.assertEqual(len(double), 1)                                   # flagged as double role

    def test_outlier_leaves_group(self):
        from c2c.clustering import repair_clusters
        mat = self._data()
        out, _ = repair_clusters([[0, 1, 2, 3, 7]], mat, np.zeros((11, 11), bool), np.ones(11),
                                 outlier_tau=0.3, merge_tau=2, double_tau=2)
        self.assertIn([7], out)


class GateTests(unittest.TestCase):

    def test_repair_mean_link_does_not_glue_loose_groups(self):
        # two loose "crowd" groups of different people: their normalised centroids can look
        # alike, but the average face-pair similarity across the groups stays low
        rng = np.random.default_rng(3)
        base = rng.normal(size=128)
        mat = np.stack([base * 0.55 + rng.normal(size=128) for _ in range(12)])
        mat /= np.linalg.norm(mat, axis=1, keepdims=True)
        clusters = [list(range(6)), list(range(6, 12))]
        none = np.zeros((12, 12), bool)
        cent = mat[:6].mean(0) @ mat[6:].mean(0) / (np.linalg.norm(mat[:6].mean(0)) * np.linalg.norm(mat[6:].mean(0)))
        pair = float((mat[:6] @ mat[6:].T).mean())
        self.assertGreater(cent, pair + 0.2)
        tau = (cent + pair) / 2
        glued, _ = repair_clusters(clusters, mat, none, np.ones(12), outlier_tau=-2, merge_tau=tau, double_tau=2)
        kept, _ = repair_clusters(clusters, mat, none, np.ones(12), outlier_tau=-2, merge_tau=tau, double_tau=2,
                                  mean_link=True)
        self.assertEqual(len(glued), 1)
        self.assertEqual(len(kept), 2)
    def test_front_occlusion_only_counts_people_in_front(self):
        from c2c.clothing import _front_occlusion
        box, face = (100, 100, 200, 400), (130, 100, 170, 150)
        behind = [(120, 120, 180, 300)]            # ends higher in the frame -> behind
        front = [(90, 200, 210, 450)]              # reaches lower -> in front, covers y 200-400 of 150-400
        self.assertEqual(_front_occlusion(box, face, behind), 0.0)
        self.assertAlmostEqual(_front_occlusion(box, face, front), 0.8, delta=0.03)

    def test_presets(self):
        from c2c.clothing import GateParams
        self.assertFalse(GateParams.from_dict({"preset": "v1"}).require_face)
        self.assertTrue(GateParams.from_dict({}).require_face)
        with self.assertRaises(ValueError):
            GateParams.from_dict({"min_focuss": 3})


class ViewIdentityTests(unittest.TestCase):
    """Per-frame face check: reject only 'not her AND clearly someone else'."""

    def _vi(self):
        from c2c.identity import ViewIdentity
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=128), rng.normal(size=128)
        def tracks(base, n):
            out = []
            for _ in range(n):
                v = base + 0.3 * rng.normal(size=128)
                out.append(v / np.linalg.norm(v))
            return out
        found, cands = [], []
        for cid, base in (("cast-001", a), ("cast-002", b)):
            ids = []
            for k, v in enumerate(tracks(base, 4)):
                tid = f"{cid}-t{k}"
                found.append(({"id": tid}, v, []))
                ids.append(tid)
            cands.append({"id": cid, "track_ids": ids})
        vi = ViewIdentity(Path("unused.onnx"), found, cands, own_max=0.34, other_min=0.45)
        return vi, a / np.linalg.norm(a), b / np.linalg.norm(b)

    def test_decision(self):
        vi, a, b = self._vi()
        vi.scores = lambda image, box, lm, cast: (0.20, 0.60)   # not her, clearly someone else
        self.assertTrue(vi.is_other_person(None, [0, 0, 1, 1], [[0, 0]] * 5, "cast-001")[0])
        vi.scores = lambda image, box, lm, cast: (0.20, 0.38)   # side profile: matches nobody
        self.assertFalse(vi.is_other_person(None, [0, 0, 1, 1], [[0, 0]] * 5, "cast-001")[0])
        vi.scores = lambda image, box, lm, cast: (0.50, 0.60)   # looks like her
        self.assertFalse(vi.is_other_person(None, [0, 0, 1, 1], [[0, 0]] * 5, "cast-001")[0])
        vi.scores = lambda image, box, lm, cast: None           # no face / unknown cast
        self.assertFalse(vi.is_other_person(None, None, None, "cast-001")[0])

    def test_clusters_and_v1_off(self):
        vi, a, b = self._vi()
        self.assertEqual(set(vi.clusters), {"cast-001", "cast-002"})
        self.assertGreater(float((vi.own["cast-001"] @ a).mean()), 0.5)
        from c2c.clothing import GateParams
        self.assertGreaterEqual(GateParams.from_dict({"preset": "v1"}).face_other_min, 1)
        self.assertLess(GateParams().face_other_min, 1)


class OutfitSizeTests(unittest.TestCase):
    def test_split_by_size_and_settings(self):
        from c2c.wardrobe import split_by_size
        outs = [{"all_members": [1] * n} for n in (1, 2, 5, 9)]
        kept, dropped = split_by_size(outs, 1)
        self.assertEqual((len(kept), len(dropped)), (4, 0))      # default keeps everything
        kept, dropped = split_by_size(outs, 3)
        self.assertEqual([len(o["all_members"]) for o in kept], [5, 9])
        self.assertEqual(len(dropped), 2)
        self.assertEqual(PipelineConfig().min_outfit_views, 1)

    def test_outfit_group_flags_default(self):
        from c2c.records import OutfitGroup
        g = OutfitGroup.model_validate({"id": "x", "cast_id": "cast-001", "member_ids": [], "images": []})
        self.assertEqual(g.flags, [])


class TrackSplitTests(unittest.TestCase):
    """Identity-switch split inside one tracker id (V2 scan)."""

    def _faces(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=128), rng.normal(size=128)
        def face(base, t, noise=0.25):
            v = base + noise * rng.normal(size=128) * np.linalg.norm(base) / 11
            return Face(vector=v / np.linalg.norm(v), portrait=b"", quality=0.8, time_ms=t, box=(0, 0, 10, 10))
        return face, a, b

    def _run(self, seq):
        from c2c.vision import Scanner, _ShotState, _TrackBuilder
        sc = Scanner(fps=1, detector=None, tracker_factory=None, faces=None, split_tracks=True, face_first=True)
        st = _ShotState(number=0, shot_id="shot-0000001")
        st.builders[0] = _TrackBuilder("shot-0000001-p000", "shot-0000001", 0, 0)
        entries = []
        for t, f in enumerate(seq):
            b = st.builders[0]
            e = {"track": b.id}
            b = sc._check_switch(st, 0, b, f, e, t * 1000)
            b.add(t * 1000, 0.1, 1000, f, t)
            b.note_face(f)
            e["track"] = b.id
            entries.append(e)
        return st, entries

    def test_switch_to_other_person_splits(self):
        face, a, b = self._faces()
        st, entries = self._run([face(a, 0), face(a, 1), face(a, 2), face(b, 3), face(b, 4), face(b, 5)])
        self.assertEqual([e["track"] for e in entries[:3]], ["shot-0000001-p000"] * 3)
        self.assertEqual({e["track"] for e in entries[3:]}, {"shot-0000001-p000s1"})
        self.assertEqual(len(st.builders), 2)

    def test_two_unrelated_bad_faces_do_not_split(self):
        face, a, b = self._faces()
        rng = np.random.default_rng(7)
        def junk(t):
            v = rng.normal(size=128)
            return Face(vector=v / np.linalg.norm(v), portrait=b"", quality=0.5, time_ms=t, box=(0, 0, 10, 10))
        st, entries = self._run([face(a, 0), face(a, 1), face(a, 2), junk(3), junk(4), face(a, 5)])
        self.assertEqual({e["track"] for e in entries}, {"shot-0000001-p000"})
