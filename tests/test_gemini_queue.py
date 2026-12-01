import asyncio, random, sys, tempfile, time, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c2c.gemini_queue import Job, RateLimiter, ValidationFailure, classify, run_jobs
from c2c.storage import StateStore


class ApiError(Exception):
    def __init__(self, code, message=""):
        super().__init__(message)
        self.code, self.message = code, message


def jobs(n, **kw):
    return [Job(f"k{i}", f"o{i}", priority=float(n - i), payload=i) for i in range(n)]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = StateStore(Path(self.tmp.name) / "state.sqlite")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def run_q(self, js, call, **kw):
        limiter = kw.pop("limiter", RateLimiter(60000))
        kw.setdefault("rng", random.Random(1))
        return asyncio.run(run_jobs(js, call, self.store, limiter, **kw))


class QueueTests(Base):
    def test_hung_request_is_hedged_and_first_answer_wins(self):
        calls = []
        async def call(job, repair):
            calls.append(job.payload)
            if len(calls) == 1:
                await asyncio.sleep(5)                          # the first send hangs
                return "late"
            return f"r{job.payload}"
        retries = []
        t = time.perf_counter()
        out = self.run_q(jobs(1), call, hedge_after=0.05, on_retry=lambda k, w, m="": retries.append(k))
        self.assertLess(time.perf_counter() - t, 2.0)
        self.assertEqual(out[0].response_json, "r0")
        self.assertEqual(retries, ["hedge"])
        self.assertEqual(self.store.daily_count(), 2)          # the duplicate counts as a request

    def test_no_hedge_when_rate_window_is_full(self):
        async def call(job, repair):
            await asyncio.sleep(0.1)
            return "ok"
        retries = []
        out = self.run_q(jobs(1), call, limiter=RateLimiter(1), hedge_after=0.01,
                         on_retry=lambda k, w, m="": retries.append(k))
        self.assertEqual(out[0].response_json, "ok")
        self.assertEqual(retries, [])

    def test_out_of_order_completion_returns_input_order(self):
        async def call(job, repair):
            await asyncio.sleep((5 - job.payload) * 0.01)       # later jobs finish first
            return f"r{job.payload}"
        out = self.run_q(jobs(5), call, concurrency=5)
        self.assertEqual([o.response_json for o in out], [f"r{i}" for i in range(5)])
        self.assertTrue(all(o.status == "ok" for o in out))

    def test_concurrency_cap(self):
        live = peak = 0
        async def call(job, repair):
            nonlocal live, peak
            live += 1; peak = max(peak, live)
            await asyncio.sleep(0.02)
            live -= 1
            return "x"
        self.run_q(jobs(10), call, concurrency=3)
        self.assertEqual(peak, 3)

    def test_cached_jobs_are_not_requested_again(self):
        calls = []
        async def call(job, repair):
            calls.append(job.key); return "v"
        self.run_q(jobs(4), call)
        calls.clear()
        out = self.run_q(jobs(4), call)
        self.assertEqual(calls, [])
        self.assertTrue(all(o.cached for o in out))

    def test_minute_429_honours_retry_delay_and_blocks_everyone(self):
        stamps = []
        state = {"n": 0}
        async def call(job, repair):
            stamps.append((job.key, time.monotonic()))
            state["n"] += 1
            if state["n"] == 1:
                raise ApiError(429, "quota exceeded. retryDelay: '0.4s' quotaId: PerMinutePerProject")
            return "ok"
        t0 = time.monotonic()
        out = self.run_q(jobs(3), call, concurrency=3)
        self.assertTrue(all(o.status == "ok" for o in out))
        first_fail = stamps[0][1]
        later = [t for _, t in stamps[1:]]
        self.assertGreaterEqual(min(later) - first_fail, 0.38)    # nobody retried early

    def test_day_quota_defers_rest_and_resume_finishes(self):
        async def call(job, repair):
            if job.payload >= 2:
                raise ApiError(429, "RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel retryDelay: '34s'")
            return f"r{job.payload}"
        out = self.run_q(jobs(6), call, concurrency=1)
        by = {o.job.key: o.status for o in out}
        self.assertEqual([by[f"k{i}"] for i in range(2)], ["ok", "ok"])
        self.assertTrue(all(by[f"k{i}"] == "deferred" for i in range(2, 6)))
        async def good(job, repair):
            return f"r{job.payload}"
        out2 = self.run_q(jobs(6), good)
        self.assertTrue(all(o.status == "ok" for o in out2))
        self.assertEqual(sum(o.cached for o in out2), 2)

    def test_validation_repair_retry_gets_hint_then_gives_up(self):
        seen = []
        async def call(job, repair):
            seen.append(repair)
            if job.payload == 0 and len(seen) == 1:
                raise ValidationFailure("garments missing")
            if job.payload == 1:
                raise ValidationFailure("always bad")
            return "ok"
        out = self.run_q(jobs(2), call, concurrency=1, repair_retries=2)
        self.assertEqual(out[0].status, "ok")
        self.assertEqual(out[1].status, "failed")
        self.assertIn("garments missing", seen)                    # hint was passed back
        self.assertEqual(out[1].attempts, 3)

    def test_transient_5xx_retries_with_backoff(self):
        n = {"c": 0}
        async def call(job, repair):
            n["c"] += 1
            if n["c"] < 3:
                raise ApiError(503, "unavailable")
            return "ok"
        async def fast_sleep(s):
            await asyncio.sleep(0)
        out = self.run_q(jobs(1), call, sleep=fast_sleep)
        self.assertEqual((out[0].status, out[0].attempts), ("ok", 3))

    def test_fatal_auth_error_stops_everything(self):
        async def call(job, repair):
            raise ApiError(403, "API key not valid")
        out = self.run_q(jobs(5), call, concurrency=1)
        self.assertEqual(out[0].status, "failed")
        self.assertTrue(all(o.status in ("deferred", "failed") for o in out))
        self.assertLessEqual(self.store.daily_count(), 1)

    def test_daily_budget_defers_lowest_priority(self):
        sent = []
        async def call(job, repair):
            sent.append(job.key); return "ok"
        out = self.run_q(jobs(5), call, rpd=3, concurrency=1)
        self.assertEqual(sorted(sent), ["k0", "k1", "k2"])          # highest priority first
        self.assertEqual([o.status for o in out], ["ok"] * 3 + ["deferred"] * 2)


class ClassifyAndLimiterTests(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(classify(ApiError(429, "retryDelay: '53s' PerMinute")).retry_after, 53.0)
        self.assertEqual(classify(ApiError(429, "x PerDay y")).kind, "rate_day")
        self.assertEqual(classify(ApiError(503)).kind, "transient")
        self.assertEqual(classify(ApiError(400, "bad")).kind, "fatal")
        self.assertEqual(classify(ApiError(401)).kind, "fatal_global")
        self.assertEqual(classify(TimeoutError()).kind, "transient")

    def test_token_bucket_spacing(self):
        async def go():
            lim = RateLimiter(rpm=600, burst=1)               # 10/s, no burst
            t = time.monotonic()
            for _ in range(4):
                await lim.acquire()
            return time.monotonic() - t
        self.assertGreaterEqual(asyncio.run(go()), 0.28)       # 3 waits of ~0.1 s

    def test_never_more_than_rpm_in_any_minute(self):
        now = [0.0]

        async def fake_sleep(sec):
            now[0] += sec

        async def go():
            lim = RateLimiter(rpm=12, clock=lambda: now[0], sleep=fake_sleep)
            times = []
            for _ in range(20):
                await lim.acquire()
                times.append(now[0])
            return times
        times = asyncio.run(go())
        self.assertEqual(times[:12], [0.0] * 12)                # full burst at the start
        for i, t in enumerate(times):                            # but never 13 in 60 s
            self.assertLessEqual(sum(1 for u in times if t - 60.0 < u <= t), 12, i)
        self.assertGreaterEqual(times[12], 60.0)


if __name__ == "__main__":
    unittest.main()
