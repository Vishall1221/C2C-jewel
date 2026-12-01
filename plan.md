# C2C V2 — implementation plan (Codex plan + deep-research review)

Goal: video -> automatic top-3 cast -> distinct outfits per person -> one Gemini
description per outfit -> `character_id, timestamp, outfit` JSON + CSV, fully
automatic, with a small local web UI. Accurate first, then fast.

## 1. Decisions (where this plan differs from the Codex plan)

| Topic | Codex plan | Decision | Why |
|---|---|---|---|
| Decoding | seek/sequential mix, 2 passes | **One decode pass** produces cut scores + 1 FPS samples; samples cached as JPEG | cuts alone cost ~130 s because the video was decoded twice; wardrobe decoded it two more times |
| Cut detector | PySceneDetect | Same algorithm (AdaptiveDetector: HSV delta, window 2, ratio 3.0, min 15) **reimplemented per-frame** in `video.py` | lets it run inside the single pass; PySceneDetect's per-frame API is not stable across 0.6/0.7 |
| Cast correction before sending | pause for correction | **No pause.** Run end-to-end; correction is optional afterwards (re-runs wardrobe + Gemini only) | "everything fully automatic" |
| Parallelism | YuNet/RF-DETR in parallel, 2 characters at a time | **One decode thread -> bounded queue -> one inference thread.** Explicit CPU thread budget set before importing torch/cv2. No parallel grouping | "parallel" mode was slower (431 s vs 274 s) from thread oversubscription; grouping is milliseconds once vectorised |
| Face clustering | greedy cosine | **Constrained average-link HAC** (cannot-link = tracks overlapping in the same shot) + within-shot tracklet merge by face (union-find) | order-independent, deterministic |
| Outfit grouping | up-to-5 exemplars | Keep the tuned Codex scoring (`fabric_scores`, clash veto, 0.66 join) but **vectorise** it (score/time matrices, lazy clash on candidate edges only) | thresholds are tuned; changing the algorithm without ground truth would risk accuracy |
| Dedup | BK-tree / multi-index | Keep per-track 24-entry window with 64-bit pHash | window is tiny; a tree adds nothing |
| Detector skipping | face-first (experiment) | Static-sample skip implemented but **OFF**: measured on the 10-min clip, 0 of 399 consecutive same-shot sample pairs had MAD < 2 (median 14; only 15% < 8). Face-first also OFF until regression-tested | the research's 20-40% skip estimate does not hold for this footage |
| Gemini | 2 in flight, lockstep | **asyncio queue**, token bucket (RPM), daily guard (RPD), RetryInfo-aware backoff, validation repair retries, SQLite response cache | free-tier limits are per project; SDK retry ignores retryDelay |
| Gemini model | `.env` = gemini-2.0-flash-lite | **`gemini-3.5-flash-lite`**; startup rejects known shut-down models | 2.0 Flash-Lite was shut down 2026-06-01 |
| State | global `output/final/.state` | **Per-video run folder** `output/<stem>-<video_key>/` (state.sqlite + JSON), stage keys include upstream keys | fixes the shared-state / missing-tracking bug |
| UI | Streamlit review app | **FastAPI + one static HTML page + SSE**; pipeline is a separate subprocess so it survives UI restarts | resumable, no reruns |

## 2. Architecture

```
video -> [decode thread: PyAV (cv2 fallback)] -> cut scorer + 1 FPS sampler
      -> Queue(maxsize=8) of SampledFrame (full-res kept only until JPEG written)
      -> [inference thread] YuNet+SFace faces, RF-DETR persons (skipped if static),
         ByteTrack per shot (fresh tracker each shot), tracklet merge by face
      -> constrained HAC over tracks -> rank by screen time -> top-3 cast (ids 1..3)
      -> wardrobe: gates (geometry -> blur -> clothes mask) on cached JPEGs
         -> per-track pHash dedup -> DINOv2 features -> vectorised outfit grouping
         -> 1-2 TARGET-marked frames per outfit
      -> Gemini async queue (1 request / outfit) -> export JSON + CSV (+ result.json for UI)
```

Data structures: columnar tracking rows, `np.float32` face/view matrices, union-find
for tracklets, heap-free HAC on a dense similarity matrix with a boolean cannot-link
mask, bounded `queue.Queue`, token-bucket limiter, SQLite (WAL) for stage status and
Gemini responses.

## 3. Bug list -> fix

1. State path mismatch -> `Run.root` per video, every stage reads/writes `root/state`.
2. All frames in RAM -> streaming generator + bounded queue; JPEG cache on disk.
3. `select --video` missing -> `--video` on every subcommand.
4. Double decode -> single pass; wardrobe reads cached JPEGs (no re-decode).
5. Export text -> Gemini returns `catalog_description`; named-attribute fallback.
6. Gemini retry/lockstep -> `gemini_queue.py`.
7. Grouping O(n^2) python -> vectorised.
8. Stale `.env` model -> fixed + startup guard.

## 4. Phases and status

- Phase 0 (done): paths, CLI, model guard, `timing.py`, per-stage `timings.json`/`progress.jsonl`.
- Phase 1 (done): `threads.py`, single-pass `video.py`, streaming `vision.py`, tracker per shot. Static skip and face-first are implemented but OFF by default (measured 0% skippable on the test clip).
- Phase 2 (done): constrained face HAC, vectorised grouping, async Gemini queue, new export.
- Phase 3 (done): `web/` UI + `c2c/jobs.py` (resumable background run).

### Measured so far (sandbox: 2-core Linux VM, no network, no model packages)

- 10-min clip: 603 samples, 204 shots, decode+cut scan ~95 s, ~90 MB RSS.
- Cut parity vs PySceneDetect reference: 204/204 exact; 1 reference cut (frame 7348) missed.
- 56 unit/integration tests pass (stub models); static check clean.
- NOT run here: real RF-DETR / ByteTrack / face / DINOv2 stages, PyAV path, Gemini calls, web UI, full end-to-end. Run on the Windows machine (see README).
- Phase 4 (optional, not built): CUDA venv, Nano detector benchmark, FashionSigLIP A/B, commerce index (LanceDB).

### First real run on the Windows machine (CPU, 2026-11-20)

- Completed end to end: 204 shots, 603 samples, cast 1-3 picked automatically, 22 outfits, 26 Gemini calls, 0 failures.
- Time: scan 1164 s, wardrobe 363 s, Gemini 100 s (targets: scan <= 150 s). Cause: RF-DETR on CPU,
  un-optimized, ~1.2-2.2 s/frame (slower after ~5 min: likely laptop power/thermal limit); CPU-only torch.
- Fixes since: RF-DETR optimized predictor (`inference()` / `optimize_for_inference()`, fp16 on CUDA),
  face detection runs beside the person detector, DINOv2 fp16 on CUDA, per-step timers in timings.json.
  Main remaining lever: CUDA PyTorch (README "Speed").
- Accuracy: the green saree (00:49) was split by a wide-shot view (person box 2.6% of the frame) -> views
  under 4% of the frame can no longer start an outfit (WARDROBE_VERSION 5). The 03:31 / 03:42 jackets
  are genuinely different and stay separate.
- Known limit: the lead actor appears to play two characters (same face in the same frame); face
  clustering cannot fully separate a double role (cast-001 vs cast-004).

## 5. Targets (10-min 1920x800 24 fps clip, CPU)

scan <= 150 s, end-to-end excl. Gemini <= 180 s, peak RSS <= 2.5 GB, top-3 cast correct,
green saree (00:49/00:56/01:07) = one outfit, pink saree (05:05) separate.
These are goals, not measurements. Measure with `python -m c2c.bench`.

## 6. Open items needing the user's machine

- Ground-truth labels (`gt/outfits.csv`) to calibrate `FACE_TAU` and outfit thresholds.
- Compare cut list against PySceneDetect (`python -m c2c.tools.cut_parity`).
- CUDA build of PyTorch for the RTX 3050 Ti (Phase 4).

### Reference vs Claude version (Windows laptop, CPU-only torch, 2026-11-21)

Both runs on `video/video.mkv` (10 min, 1920x800, 24 fps), one after the other, never together.
Gemini: both use the API key from `.env` and `gemini-3.1-flash-lite` with Google Search grounding OFF.
(The first reference run used Search grounding: every call got 429 on this key -> 900 s of retry
waits and 0 descriptions. Plain calls work; Search grounding has no quota on this key.)

**Fast CPU state** (YOLO11s probe ~87 ms/img):

| Stage | Reference | Claude v1 (cold-1) | Claude after fixes (cold-2) |
|---|---|---|---|
| decode / frames | extract 67.3 s | (inside scan) | (inside scan) |
| person + face scan | detect 53.4 s + dedupe 1.0 s | scan 229.7 s (decode wait 94 s) | scan 109.3 s (decode wait 0.5 s) |
| outfits | - | wardrobe 132.6 s | wardrobe 44.0 s |
| Gemini | 84.2 s, 10 calls, 13.8k in / 7.5k out tok | 246.8 s, 25 calls (gemini-3.5) | 83.1 s, 22 calls, 42.9k in / 4.0k out |
| index | 22.5 s (ChromaDB) | - | - |
| **total** | **228.5 s** | **609.1 s** | **236.4 s** |
| local CPU time | 559 s | 1964 s | 1357 s |

**Slow CPU state** (laptop stayed in a low-power state for >1 h, probe 170-240 ms/img; same pair
back to back): reference 296.2 s (local 222 s, Gemini 61 s, index 13 s) vs Claude cold-4 473.6 s
(scan 233 s, wardrobe 122 s, Gemini 118 s). cold-3/cold-4 include the scan pipelining below;
its full-run gain in the fast state is not measured yet (150-frame harness: 25.9 -> 20.7 s).

Speedups (Claude): v1 -> after fixes 2.6x end-to-end (scan 2.1x, wardrobe 3.0x, Gemini 3.0x).
Claude vs reference: **not faster** — 1.03x slower (fast CPU), 1.6x slower (slow CPU). Claude runs
YOLO11s + YuNet (1280 px) + SFace on every sample and DINOv2 + clothing mask per view (2.4x the
reference's CPU work); the reference runs only YOLO11n.

Outputs: cold-1, cold-2, cold-3, cold-4 have identical shots (203 cuts), cast tracks and outfit
groups. Claude: 19 distinct outfits for the 3 lead characters with character ids (vs the earlier v0
run: green-saree split and the duplicate mustard t-shirt are gone; the 02:54 grey sports jacket
from v0 is not in the list — not yet checked). Reference: 9 crop descriptions, no character ids,
only 4 distinct outfits (5 duplicates: mustard x2, green blouse x4, older woman's saree x2), only 2
of them on the lead cast; it misses ~17 of the lead cast's outfits.

What changed (all keep results identical; all also apply on the Mac M4):
- `video.py`: 256 px cut-detection frame built from the YUV planes with OpenCV (limited-range
  BT.601, same as swscale) instead of PyAV `reformat()` — 5.6 -> ~2 ms/frame, cut list 203/203 equal.
- `threads.py`: OpenCV 2 -> 4 threads (YuNet runs beside the detector), LiteRT 2 -> 6 threads
  (clothing mask 128 -> 51 ms). Thread counts scale with core count (M4: cv2 3, LiteRT 5).
- `wardrobe`: `EXECUTION=parallel` default — DINOv2 batches overlap the clothing-mask loop;
  `transformers` (10-20 s import) is imported on a background thread during the scan.
- `vision.py`: SFace face embedding of sample N runs on a worker thread while the person detector
  handles sample N+1 (tracker and track bookkeeping stay in order). Previous shot closes after the
  next sample's detection.
- Gemini: 45 s per-attempt timeout (was 120 s; cold-1 lost ~170 s to hung calls), retry/latency
  counters in timings.json, and a 60 s sliding-window cap on top of the token bucket (the bucket
  let ~19 requests out in 35 s at RPM 12 -> 429 + 47 s cooldown in cold-2).
- Rejected: YuNet at 960 px (misses 65 of 845 faces), YOLO11n (-14% scan time but different tracks),
  batched YOLO on CPU (no gain), SDPA attention for DINOv2 (no gain), more torch threads (no gain).

### Reference vs Claude v2 on GPU (RTX 3050 Ti, torch 2.15.0+cu132, 2026-11-21)

Both pipelines use CUDA automatically (reference: YOLO11n; Claude: YOLO11s fp16 + DINOv2 fp16).
Final pair run back to back at 18:09, CPU probe 89-91 ms before/between/after (cool state).
Google's Gemini service was overloaded all afternoon (503 "high demand", 504, hung requests),
so Gemini times are inflated for both; local compute is the clean comparison.

| Stage | Reference | Claude v2 (cold-gpu-3) |
|---|---|---|
| decode + cuts + sampling | extract 67.8 s | inside scan |
| people (+ faces for Claude) | detect 44.8 s, dedupe 1.6 s | scan 52.3 s |
| outfits | – | wardrobe 14.7 s |
| index | 6.9 s | – |
| **local compute** | **121.1 s** | **67.0 s (1.81x faster)** |
| Gemini | 338.5 s (13 requests, 4 retries) | 140.2 s (22 requests, 10 retries incl. 3 hedges) |
| **total** | **459.9 s** | **207.2 s (2.22x faster)** |
| CPU time, local stages | 226 s | 465 s |
| Gemini tokens in / out | 13,816 / 7,600 | 41,684 / 3,770 |
| outputs | 9 crops, no character ids | 19 outfits, 3 characters |

Earlier pair at 17:05 (same Gemini outage): reference 653.3 s (local 117.4, Gemini 535.6) vs
Claude cold-gpu-1 178.4 s (local 97.1, Gemini 81.3).

Changes in this round (outputs identical to cold-gpu-1 unless noted; all also apply on the M4):
- Gemini: when outfits > GEMINI_RPM, only the surplus is paired into one request (19 outfits ->
  7 pairs + 5 singles = 12 requests, all inside the first minute). A request still open after
  15 s gets one duplicate, first answer wins. 8 requests in flight (was 4). Retry events now
  carry the error text. Descriptions change wording (Gemini); pairing all 19 gave shorter
  descriptions, so pairing is limited to the surplus and the prompt asks for full detail.
- Decode thread: chroma planes read in place and shrunk like luma: 2.37 -> 0.36 ms/frame,
  cut list identical (203/203). Software decode alone is 16 s for the clip; NVDEC (cuda) and
  d3d11va were slower (23 s / 102 s), so no hardware decode.
- Face detection: 2 YuNet workers, started 2 samples ahead (76 -> 35 ms/frame isolated).
  Face embedding: 2 SFace workers, consumed in order. Tracks identical.
- Clothing mask: 2 LiteRT interpreters (63 -> 37 ms/view isolated; wardrobe 22.8 -> 16.7 s).
- torch CPU threads 10 -> 4 when the models run on cuda/mps (scan 57 -> 52 s).
- Scan on GPU: 73.7 s (cold-gpu-1 code) -> 52.3 s; wardrobe 21.7 -> 14.7 s.
- Windows-only: the CUDA torch build. GPU fp16 vs CPU fp32 changed one chosen image
  (cast-003 navy t-shirt 04:52 -> 04:31, same outfit) and kept 3 more views; same 19 groups.

Accuracy review (by eye, this run):
- Reference: 9 crops = 3 distinct outfits + 6 repeats; 2 belong to the lead cast (green floral
  saree 0:51, mustard top 4:18/4:22), 2 are side characters (magenta blouse 8:05/8:16, dark
  green blouse 9:45-9:48 x4). No character ids. Misses ~18 lead-cast outfits.
- Claude: 19 outfits with character id + timestamp, no repeats. Known error: group 03:31
  (59 views) merges two different looks (navy/maroon jacket over white tee with whistle, and
  grey track jacket over orange "ENERGY" tee) -> one outfit missing (the v0 02:54 jacket).
  Not caused by this round; it was already in the CPU runs. FIXED below.

Fix (GROUP_VERSION 5): the two looks were joined in anchor clustering by one DINOv2 pair
(3:09 <-> 3:29, strength 0.690 vs JOIN 0.66) although the groups' colours disagreed (cross
colour max 0.633, median 0.572; within each group ~0.95). New rule in `_join_strength`: two
groups of >= 3 views are not joined unless some cross pair has colour similarity >= 0.70.
On all 34 multi-view joins of the clip, the correct ones between >= 3-view groups had cross
colour max >= 0.826 (one correct 2+4 join at 0.719 is below the size limit and still happens).
Replay + real run (output/fix-1, scan from cold-gpu-3): only change is cast-001's 50-view group
-> 44 views (grey track jacket, 1:27-3:12) + 6 views (navy jacket, 3:23-3:33), both checked by
eye; all other groups and chosen images identical. 20 outfits, still 12 Gemini requests.
