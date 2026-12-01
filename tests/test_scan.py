import json, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c2c.vision import scan_video
from tests.stubs import FragmentingTracker, StubDetector, StubFaces, SteadyTracker, unit
from tests.synth import FPS, SCENES, make_video

A, B = unit([1, 0, 0, 0.1]), unit([0, 1, 0, 0.1])
SHOT_STARTS = np.cumsum([0] + [n for n, _, _ in SCENES])


def shot_of_ms(ms):
    frame = round(ms * FPS / 1000)
    return int(np.searchsorted(SHOT_STARTS, frame, side="right") - 1)


def person_of(shot):
    return A if shot % 2 == 0 else B          # shots 0,2,4 = A ; 1,3 = B


def config(**pipeline):
    p = dict(static_skip=True, face_first=False, face_tau=0.45, queue_size=4, device="cpu")
    p.update(pipeline)
    return SimpleNamespace(
        video=SimpleNamespace(sample_fps=1.0, cut_threshold=3.0, cut_min_content=15.0, cut_window=2, cut_min_len=15),
        pipeline=SimpleNamespace(**p))


class ScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls.tmp.name) / "s.mp4"
        make_video(cls.video)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_scan(self, tracker_factory, name, **pipeline):
        det = StubDetector()
        root = Path(self.tmp.name) / name
        res = scan_video(self.video, config(**pipeline), {}, root, detector=det,
                         tracker_factory=tracker_factory, faces=StubFaces(person_of, shot_of_ms), backend="cv2")
        return res, det, root

    def test_two_people_found_across_five_shots(self):
        res, _, root = self.run_scan(SteadyTracker, "a")
        self.assertEqual(len(res.timeline.shots), len(SCENES))
        self.assertEqual(len(res.candidates), 2)
        self.assertEqual(sorted(c["shots"] for c in res.candidates), [2, 3])
        # ranked by screen time, ids numbered in rank order
        self.assertEqual([c["id"] for c in res.candidates], ["cast-001", "cast-002"])
        self.assertGreaterEqual(res.candidates[0]["visible_ms"], res.candidates[1]["visible_ms"])
        for c in res.candidates:
            self.assertTrue(c["portraits"])
            self.assertTrue((root / c["portraits"][0]).is_file())

    def test_id_switches_inside_a_shot_are_merged(self):
        res, _, _ = self.run_scan(lambda: FragmentingTracker(period=2), "b")
        per_shot = {}
        for t in res.tracks:
            per_shot[t["shot_id"]] = per_shot.get(t["shot_id"], 0) + 1
        self.assertTrue(all(n == 1 for n in per_shot.values()), per_shot)
        # tracking rows must only reference surviving track ids
        alive = {t["id"] for t in res.tracks}
        used = {tr["track"] for row in res.tracking_rows for tr in row["tracks"]}
        self.assertTrue(used <= alive, used - alive)

    def test_every_shot_including_one_sample_shot_is_tracked(self):
        res, _, _ = self.run_scan(SteadyTracker, "c")
        shots_with_rows = {row["shot"] for row in res.tracking_rows}
        self.assertEqual(len(shots_with_rows), len(SCENES))
        frames = [row["frame"] for row in res.tracking_rows]
        self.assertEqual(frames, sorted(frames))
        self.assertEqual(len(frames), res.sampled_frames)

    def test_detector_call_accounting(self):
        res, det, _ = self.run_scan(SteadyTracker, "d", static_skip=False)
        self.assertEqual(det.calls, res.sampled_frames)

    def test_face_first_skips_when_no_face(self):
        class NoFaceAfterFirst(StubFaces):
            def rows(self, image):
                return []
            def assign(self, *a):
                return {}
        det = StubDetector()
        res = scan_video(self.video, config(face_first=True, static_skip=False), {}, Path(self.tmp.name) / "e",
                         detector=det, tracker_factory=SteadyTracker, backend="cv2",
                         faces=NoFaceAfterFirst(person_of, shot_of_ms))
        first_samples = len(res.timeline.shots)
        self.assertEqual(det.calls, first_samples)        # only the first sample of each shot
        self.assertEqual(res.candidates, [])


if __name__ == "__main__":
    unittest.main()
