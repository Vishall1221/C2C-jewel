import json, os, sys, tempfile, threading, time, unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c2c import jobs, threads
from c2c.storage import StateStore, fingerprint, pacific_day, run_root, timestamp, video_key, write_json
from c2c.timing import Recorder


class StorageTests(unittest.TestCase):
    def test_timestamp_format(self):
        self.assertEqual(timestamp(0), "00:00:00.000")
        self.assertEqual(timestamp(12_500), "00:00:12.500")
        self.assertEqual(timestamp(3_785_040), "01:03:05.040")

    def test_video_key_depends_on_content_not_name_or_mtime(self):
        with tempfile.TemporaryDirectory() as d:
            a, b, c = Path(d, "a.bin"), Path(d, "b.bin"), Path(d, "c.bin")
            blob = os.urandom(9 << 20)
            a.write_bytes(blob); b.write_bytes(blob); c.write_bytes(blob[:-1] + b"x")
            os.utime(b, (1, 1))
            self.assertEqual(video_key(a), video_key(b))
            self.assertNotEqual(video_key(a), video_key(c))
            self.assertEqual(len(video_key(a)), 16)

    def test_two_videos_get_disjoint_run_folders(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d, "x.mkv"), Path(d, "y.mkv")
            a.write_bytes(b"1" * 1000); b.write_bytes(b"2" * 1000)
            self.assertNotEqual(run_root(a, Path(d, "o")), run_root(b, Path(d, "o")))
            self.assertEqual(run_root(a, Path(d, "o")), run_root(a, Path(d, "o")))

    def test_atomic_json_leaves_no_temp_files(self):
        with tempfile.TemporaryDirectory() as d:
            write_json(Path(d, "x", "a.json"), {"k": [1, 2]})
            self.assertEqual(json.loads(Path(d, "x", "a.json").read_text()), {"k": [1, 2]})
            self.assertEqual([p.name for p in Path(d, "x").iterdir()], ["a.json"])

    def test_fingerprint_is_order_independent_for_dicts(self):
        self.assertEqual(fingerprint({"a": 1, "b": 2}), fingerprint({"b": 2, "a": 1}))
        self.assertNotEqual(fingerprint({"a": 1}), fingerprint({"a": 2}))


class StateStoreTests(unittest.TestCase):
    def test_stage_keys_invalidate_on_change(self):
        with tempfile.TemporaryDirectory() as d:
            s = StateStore(Path(d, "s.sqlite"))
            self.assertFalse(s.stage_done("scan", "k1"))
            s.mark_stage("scan", "k1")
            self.assertTrue(s.stage_done("scan", "k1"))
            self.assertFalse(s.stage_done("scan", "k2"))            # config changed -> redo
            s.invalidate("scan")
            self.assertFalse(s.stage_done("scan", "k1"))
            s.close()

    def test_persists_across_connections_and_threads(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "s.sqlite")
            s = StateStore(path)
            threads_ = [threading.Thread(target=lambda i=i: s.put_response(f"k{i}", f"o{i}", f'{{"i":{i}}}')) for i in range(30)]
            [t.start() for t in threads_]; [t.join() for t in threads_]
            s.put_failure("bad", "o", "failed", "x")
            s.close()
            s2 = StateStore(path)
            self.assertEqual(s2.get_response("k7"), '{"i":7}')
            self.assertIsNone(s2.get_response("bad"))                # failures are not cache hits
            s2.close()

    def test_daily_counter(self):
        with tempfile.TemporaryDirectory() as d:
            s = StateStore(Path(d, "s.sqlite"))
            self.assertEqual(s.daily_count(), 0)
            s.bump_daily(); s.bump_daily()
            self.assertEqual(s.daily_count(), 2)
            self.assertEqual(s.daily_count("1999-01-01"), 0)
            self.assertRegex(pacific_day(), r"^\d{4}-\d\d-\d\d$")
            s.close()


class TimingTests(unittest.TestCase):
    def test_stage_records_and_progress_stream(self):
        with tempfile.TemporaryDirectory() as d:
            rec = Recorder(Path(d), echo=False)
            with rec.stage("scan"):
                rec.count("detector_calls", 3); rec.count("detector_calls", 2)
                rec.event("scan", "half", 5, 10)
                time.sleep(0.02)
            rec.skipped("wardrobe", "cached")
            timings = json.loads(Path(d, "timings.json").read_text())
            self.assertEqual(timings["scan"]["counters"]["detector_calls"], 5)
            self.assertGreaterEqual(timings["scan"]["wall_s"], 0.02)
            events = [json.loads(l) for l in Path(d, "progress.jsonl").read_text().splitlines()]
            self.assertEqual([(e["stage"], e["status"]) for e in events],
                             [("scan", "started"), ("scan", "running"), ("scan", "done"), ("wardrobe", "skipped")])

    def test_failed_stage_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            rec = Recorder(Path(d), echo=False)
            with self.assertRaises(ValueError):
                with rec.stage("scan"):
                    raise ValueError("boom")
            last = json.loads(Path(d, "progress.jsonl").read_text().splitlines()[-1])
            self.assertEqual(last["status"], "failed")


class ThreadBudgetTests(unittest.TestCase):
    def test_budget_never_oversubscribes(self):
        for cores in (1, 2, 4, 6, 8, 16):
            b = threads.budget(reserve=2, cores=cores)
            self.assertGreaterEqual(b["compute"], 1)
            self.assertLessEqual(b["compute"], max(1, cores - 2) if cores > 2 else 1)
            self.assertLessEqual(b["cv2"] + b["decoder"] + b["litert"] - 4, cores + 2)
        self.assertEqual(threads.budget(2, 6)["compute"], 4)


class JobsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.video = Path(self.tmp.name, "clip.mkv")
        self.video.write_bytes(b"v" * 5000)
        self.out = Path(self.tmp.name, "out")

    def tearDown(self):
        self.tmp.cleanup()

    def test_start_builds_command_rotates_progress_and_guards_double_start(self):
        popen = mock.Mock(return_value=mock.Mock(pid=os.getpid()))        # a pid that is alive
        root = run_root(self.video, self.out)
        (root / "out").mkdir(parents=True)
        (root / "out" / "progress.jsonl").write_text('{"old":1}\n')
        with mock.patch.object(jobs.subprocess, "Popen", popen):
            key, got = jobs.start_run(self.video, ["cast-002"], local_only=True, output_dir=self.out)
            self.assertEqual(got, root)
            self.assertEqual(key, root.name.rsplit("-", 1)[-1])
            cmd = popen.call_args[0][0]
            self.assertEqual(cmd[1:5], ["-m", "c2c", "run", "--video"])
            self.assertIn("--local-only", cmd)
            self.assertEqual(cmd[cmd.index("--cast-ids") + 1], "cast-002")
            self.assertTrue(jobs.is_running(root))
            self.assertFalse((root / "out" / "progress.jsonl").exists())      # fresh stream
            self.assertTrue((root / "out" / "progress.prev.jsonl").exists())
            jobs.start_run(self.video, output_dir=self.out)                   # already running -> no-op
            self.assertEqual(popen.call_count, 1)

    def test_dead_pid_means_not_running_and_find_root(self):
        root = run_root(self.video, self.out)
        (root / "state").mkdir(parents=True)
        jobs.pid_file(root).write_text("999999")
        self.assertFalse(jobs.is_running(root))
        key = root.name.rsplit("-", 1)[-1]
        self.assertEqual(jobs.find_root(key, self.out), root)
        self.assertIsNone(jobs.find_root("0" * 16, self.out))


if __name__ == "__main__":
    unittest.main()
