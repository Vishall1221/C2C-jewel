import sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c2c.video import CutScorer, FrameStream, frame_path
from tests.synth import FPS, SCENES, make_video


class SingleDecodePassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls.tmp.name) / "synthetic.mp4"
        cls.true_cuts = make_video(cls.video)
        cls.frames_dir = Path(cls.tmp.name) / "frames"
        stream = FrameStream(cls.video, fps=1.0, frames_dir=cls.frames_dir, backend="cv2", queue_size=4)
        cls.samples = [(s.idx, s.ms, s.shot, s.image.shape) for s in stream]
        cls.timeline = stream.timeline
        cls.stream = stream

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_cuts_found_exactly(self):
        found = [s.start for s in self.timeline.shots[1:]]
        self.assertEqual(found, self.true_cuts)

    def test_timeline_covers_every_frame(self):
        total = sum(n for n, _, _ in SCENES)
        self.assertEqual(len(self.timeline.times_ms), total)
        self.assertEqual(self.timeline.shots[0].start, 0)
        self.assertEqual(self.timeline.shots[-1].end, total)
        for a, b in zip(self.timeline.shots, self.timeline.shots[1:]):
            self.assertEqual(a.end, b.start)

    def test_every_shot_has_a_sample_including_sub_second_shot(self):
        by_shot = {}
        for _, _, shot, _ in self.samples:
            by_shot[shot] = by_shot.get(shot, 0) + 1
        self.assertEqual(sorted(by_shot), list(range(len(SCENES))))
        self.assertLess(SCENES[2][0] / FPS, 1.0)       # shot 3 is shorter than the 1 s grid
        self.assertGreaterEqual(by_shot[2], 1)

    def test_samples_ordered_and_in_their_shot(self):
        idxs = [s[0] for s in self.samples]
        self.assertEqual(idxs, sorted(idxs))
        self.assertEqual(len(idxs), len(set(idxs)))
        for idx, _, shot, _ in self.samples:
            sh = self.timeline.shots[shot]
            self.assertTrue(sh.start <= idx < sh.end, (idx, shot, sh))

    def test_grid_is_about_one_per_second(self):
        # 236 frames at 24 fps = 9.8 s -> ~10 grid samples + <=1 extra for the short shot
        self.assertTrue(9 <= len(self.samples) <= 13, len(self.samples))

    def test_jpeg_cache_matches_samples(self):
        for idx, *_ in self.samples:
            self.assertTrue(frame_path(self.frames_dir, idx).is_file())

    def test_queue_stays_bounded(self):
        self.assertLessEqual(self.stream.max_queue_depth, 4)

    def test_decode_error_reaches_consumer(self):
        with self.assertRaises(Exception):
            list(FrameStream(Path(self.tmp.name) / "missing.mp4", backend="cv2"))


class CutScorerTests(unittest.TestCase):
    def test_static_scene_never_cuts(self):
        import numpy as np
        scorer = CutScorer()
        img = np.full((144, 256, 3), 90, np.uint8)
        self.assertEqual(sum(len(scorer.push(img.copy())) for _ in range(120)), 0)

    def test_min_len_blocks_flicker(self):
        import numpy as np
        scorer = CutScorer()
        cuts = []
        for i in range(30):                         # alternate black/white every frame
            img = np.full((144, 256, 3), 255 if i % 2 else 0, np.uint8)
            cuts += scorer.push(img)
        self.assertLessEqual(len(cuts), 1)


class YuvSmallFrameTests(unittest.TestCase):
    def test_matches_swscale(self):
        try:
            import av
        except ImportError:
            self.skipTest("PyAV not installed")
        import numpy as np
        from c2c.video import _small_from_yuv420, _small_size
        rng = np.random.default_rng(0)
        base = rng.integers(50, 200, (25, 60, 3), np.uint8)       # in-gamut, like real footage
        import cv2
        bgr = cv2.resize(base, (1920, 800), interpolation=cv2.INTER_CUBIC)   # smooth, colourful
        frame = av.VideoFrame.from_ndarray(bgr, format="bgr24").reformat(format="yuv420p")
        sw, sh = _small_size(1920, 800)
        ref = frame.reformat(width=sw, height=sh, format="bgr24").to_ndarray().astype(int)
        ours = _small_from_yuv420(frame, sw, sh).astype(int)
        self.assertEqual(ours.shape, ref.shape)
        self.assertLess(np.abs(ours - ref).mean(), 6.0)   # 4.8 here, ~3 on the real clip


if __name__ == "__main__":
    unittest.main()
