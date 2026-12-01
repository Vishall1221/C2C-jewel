"""
bench.py — repeatable cold-run benchmark.

    python -m c2c.bench --video video/video.mkv --runs 3 --local-only

Each run is a fresh process writing to a fresh output folder (cold: no cached
stages; the OS file cache is NOT cleared).  Reports median wall time per stage
and in total, so a speed claim can be checked against run-to-run noise.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def summarize(runs: list[dict]) -> dict:
    """runs: [{"total_s": float, "stages": {name: {"wall_s":..,"peak_rss_mb":..}}}]"""
    stages = sorted({s for r in runs for s in r["stages"] if not s.startswith("_")})
    out = {"runs": len(runs), "total_median_s": round(statistics.median(r["total_s"] for r in runs), 2),
           "total_all_s": [round(r["total_s"], 2) for r in runs], "stages": {}}
    for s in stages:
        walls = [r["stages"][s]["wall_s"] for r in runs if s in r["stages"]]
        rss = [r["stages"][s].get("peak_rss_mb", 0) for r in runs if s in r["stages"]]
        out["stages"][s] = {"median_s": round(statistics.median(walls), 2), "min_s": min(walls), "max_s": max(walls),
                            "peak_rss_mb": max(rss) if rss else 0}
    out["peak_rss_mb"] = max((v["peak_rss_mb"] for v in out["stages"].values()), default=0)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--local-only", action="store_true", help="skip Gemini (default for benchmarking local speed)")
    ap.add_argument("--out", default="bench/results.json")
    a = ap.parse_args(argv)
    runs = []
    for i in range(a.runs):
        with tempfile.TemporaryDirectory(prefix="c2c-bench-") as tmp:
            cmd = [sys.executable, "-m", "c2c", "run", "--video", a.video, "--output", tmp]
            if a.local_only:
                cmd.append("--local-only")
            t = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            total = time.perf_counter() - t
            if proc.returncode:
                print(proc.stdout[-2000:], proc.stderr[-2000:], file=sys.stderr)
                return proc.returncode
            timings = next(Path(tmp).glob("*/out/timings.json"))
            runs.append({"total_s": total, "stages": json.loads(timings.read_text())})
            print(f"run {i + 1}/{a.runs}: {total:.1f}s")
    result = summarize(runs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
