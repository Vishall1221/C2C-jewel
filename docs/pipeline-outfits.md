# C2C V2 — video to outfit metadata (fully automatic)

Give it a video. It finds the three people on screen longest, groups each person's
distinct outfits, asks Gemini to describe each outfit once, and writes
`character_id, timestamp, outfit` as JSON and CSV. No pauses, no review step.

## Run it

All settings are in **`config.toml`** (one file: Gemini, device, models, thresholds).

```sh
python -m pip install -r requirements.txt        # Python 3.11+  (Mac: bash setup_mac.sh)
python -m pip install --no-deps rtmlib==0.0.16   # pose model runner (no-deps: avoids a 2nd OpenCV)
python -m c2c setup                              # download every model into models/, show device
# Gemini (model: gemini-3.1-flash-lite only), either:
#   Vertex AI: config.toml [gemini] GCP_PROJECT = "your-project", GCP_LOCATION = "global",
#              then once:  gcloud auth application-default login      (no key needed)
#   or API key: GEMINI_API_KEY=... in the environment / .env

python -m c2c serve                              # web page: pick or upload a video, press Run
python -m c2c run --video video/video.mkv        # or the command line
python -m c2c run --video video/video.mkv --local-only   # everything except Gemini
```

`python -m c2c run` is resumable: run the same command again and finished stages are
skipped and answered Gemini requests are reused. Stages can also be run alone:
`prepare`, `select cast-001 cast-004`, `wardrobe`, `extract` (all take `--video`).

## V2 at a glance (final, 2026-11-27)

V2 keeps V1's design (YOLO11s + ByteTrack + YuNet/SFace faces, DINOv2 + colour outfits, one
Gemini call per outfit) and fixes how it groups people and outfits. Measured on two labelled
videos with the same labels, V1 = V2 code with every V1 setting:

| | V1 | V2 |
|---|---|---|
| clip 1 (10 min): people grouped correctly (face BCubed F) | 88.4 | **98.2** |
| clip 1: lead actor's screen time in his main group | 67% | **91%** |
| clip 1: outfits (view BCubed F, true outfits found) | 83.3 (19/22) | **97.4 (21/22)** |
| film (142 min): outfits | 45.1 (6/14) | **87.1 (10/14)** |
| film: right 3 main characters | no (young woman split, a side character picked) | **yes** |
| speed | same scan; wardrobe +5-10% (per-frame face check) | |

What V2 changed (all ON by default, each can be switched back to V1 in `.env`):
1. Face groups: split repair + outlier removal + double-role flag, comparing all face pairs
   (`FACE_MERGE_TAU` 0.45, `FACE_DOUBLE_TAU` 0.55, `FACE_OUTLIER_TAU` 0.25, `FACE_MEAN_LINK` 1).
2. Stricter frame checks: face required, half-shot or more, dark/blurred/blocked frames dropped,
   and a per-frame face check (a frame whose face is clearly someone else is dropped) (`GATE_PARAMS`).
3. Outfit group linking, twice (before and after leftover views are attached), so an outfit that
   returns an hour later under other light stays one outfit (`GROUP_PARAMS`).
4. Small outfit groups are kept but flagged `brief` (`BRIEF_OUTFIT_VIEWS`, `MIN_OUTFIT_VIEWS`).
5. Tools: `label` (labelling page), `evaluate` (scores), `replay` (re-test settings in seconds);
   labels survive a re-scan (they are matched by frame + box, `gt/<run>/boxes.json`).
6. Only `gemini-3.1-flash-lite` is accepted.

Known limits of V2 (for V3): one actor in a double role stays one character; a few outfit
splits/merges remain on long films (see "Full-film test"); tiny groups can be fragments.

### V3 plan (architecture changes, not in V2)
- Person detector: YOLO11 is AGPL-3.0 -> RF-DETR (Apache-2.0) for company use. Note: the
  installed `rfdetr` failed to import with transformers 5.23 (`AutoBackbone`); fix versions first.
- Shot cuts + tracking: a learned cut detector (TransNetV2, MIT) and an appearance-aware
  tracker, so a track cannot jump from one person to another (V2 patches this with the
  per-frame face check). Code for an in-scan identity-switch split exists, OFF:
  `TRACK_SPLIT=1` (unit-tested, not measured on video).
- Outfit colour under different light: scene colour-cast correction exists, OFF:
  `COLOUR_NORM=1` (not measured).
- Gemini-assisted merge of duplicate outfits (same character, matching descriptions / a
  "same outfit?" check on borderline pairs) with `gemini-3.1-flash-lite`.
- A stronger face model (ArcFace class) - needs a model with a commercial licence
  (InsightFace's ready models are non-commercial).
- Label 3-5 more films before tuning further (two videos are too few).

## C2C Windows V2: accuracy testing (Phase 0-1)

V2 is the experiment copy. Results are identical to V1 with default settings; what is new is
a way to measure accuracy and re-tune thresholds in seconds.

1. **Label once per video** (pre-filled from the run, you only rename and fix):
   `python -m c2c label --video video/video.mkv` opens http://127.0.0.1:8770 (this computer only).
   - People tab: type the real name for each face cluster (e.g. NTR), fix wrong single tracks,
     `other` = a person you don't name, `?` = can't tell. Names you never change are not counted.
   - Outfits tab: type an outfit name per group (e.g. `white kurta`), fix wrong single views.
   - Save writes `gt/<run>/tracks.csv` and `gt/<run>/views.csv`.
2. **Score the run**: `python -m c2c evaluate --video video/video.mkv` prints identity
   (BCubed precision/recall/F weighted by screen time, splits, merges, main cast 3/3, screen time
   covered) and outfits (true outfits found with a 95% interval, splits, merges) and saves
   `out/eval.json`.
3. **Try settings in seconds** (no re-scan, nothing in the run is changed):
   - `python -m c2c replay --face-tau 0.40 0.45 0.50`
   - `python -m c2c replay --group --group "join=0.62" --group "join=0.70,colour_veto=0.75"`
     (empty `--group` = defaults; `--oracle` groups outfits using your labelled people).
   - Valid grouping keys: `join, time_bonus, time_scale_ms, colour_veto, colour_veto_min_views,
     w_whole, w_clothes, w_parts, w_colour, w_fabric, attach_min, attach_margin, short_return_gap_ms`.
4. To use a setting for real runs put it in `.env`: `FACE_TAU=0.40`, `FACE_MERGE_TAU=0.6`
   (re-cluster in ~1 s, no re-scan), `GROUP_PARAMS={"join": 0.62}` or
   `GATE_PARAMS={"anchor_coverage": 0.4}` (re-run the wardrobe stage, ~1 min).
   Face repair sweep: `python -m c2c replay --face-tau 0.45 --repair "merge_tau=0.45,double_tau=0.55,outlier_tau=0.25,mean_link=1"`.

### Phase 2 (first part): better face grouping and stricter frames — ON by default

Face grouping gets a second pass after the normal clustering (re-runs in ~1 s, no re-scan):
- **Split repair**: two groups whose faces match on average (average similarity of every
  face pair across the two groups >= `FACE_MERGE_TAU`, 0.45) are merged, so one actor does not
  end up as 2-4 characters. If the two groups have tracks seen in the same frame, they are
  merged only at >= `FACE_DOUBLE_TAU` (0.55): that is a **double role** (or the same actor
  twice in one frame); such groups get the flag "double role suspected".
- **Outlier removal**: a track whose average match with the rest of its group is below
  `FACE_OUTLIER_TAU` (0.25) leaves the group (random person inside a group).
- On the labelled 10-min clip: face-track BCubed F 88.4 -> 98.2, no wrong merges, Adhi's
  screen time in his main group 67% -> 91%.
- **Fixed on the full film (Modha Rathri, 142 min)**: the first version compared groups by
  their normalised *average face*. A loose group of dark crowd faces has a generic average
  face, so ~30 groups of different women were glued into one fake "character 3" (179 tracks,
  11 min). Comparing all face pairs instead (`FACE_MEAN_LINK=1`, default) keeps clip 1 at
  98.2 and stops the glueing (largest crowd piece 30 tracks, as without repair).

Stricter frame checks before outfit grouping (`GATE_PARAMS`, `{"preset": "v1"}` = old checks):

| Check | V1 | V2 default |
|---|---|---|
| Face visible in this frame | not needed | **required** (otherwise the person is not certain) |
| Mostly face (close-up) | coverage < 0.12 | coverage < **0.22** -> dropped |
| Can start an outfit / be sent to Gemini | coverage >= 0.30 | coverage >= **0.35** (chest-up) and nobody in front |
| Person **in front** covers the body | not checked (box overlap only) | > **30%** -> dropped |
| Too dark | clothing share 20-248 grey < 0.32 | < **0.50**, or whole person crop mean grey < **35** (black clothes are fine) |
| Blurred clothing | Laplacian variance < 5 | < **15** |

On the test clip: 23 outfits (V1 20; the extra ones are Adhi's double-role outfits and a
black-dress dance), no V1 outfit lost or merged, 119 frames dropped (V1 45).

### Phase 4 test: fashion model + garment masks — tested, NOT adopted

`c2c/fashion.py` (Marqo-FashionSigLIP, Apache-2.0; SegFormer-B2 clothes, licence unclear) was
tested against the outfit labels of the test clip (22 outfits, 262 views):

| Feature | Same/different outfit pair accuracy |
|---|---|
| current score (DINOv2 regions + colour, hand weights) | **0.925** |
| FashionSigLIP, whole outfit / upper garment | 0.756 / 0.761 (sees "a man's top", not this exact top) |
| DINOv2 on SegFormer garment cut-outs | 0.83 |
| garment colour (Lab) from SegFormer | 0.84 (light blue vs white: good; same jacket in new light: bad) |
| current + any of these | 0.92-0.93, and end-to-end grouping got WORSE (BCubed F 97.7 -> 86-93) |

So the outfit grouping stays as it is (BCubed F 97.7, 21/22 outfits). The remaining merge
(light-blue checked shirt vs white shirt) happens on one 0.66 link in the core join and no
setting fixes it without breaking others. FashionSigLIP is kept for Phase 5 (matching outfits
to catalogue products by text/image), which is what it was trained for. A bigger labelled test
set (a second film) is needed before tuning outfit grouping further.

### Full-film test (Modha Rathri, 142 min) — outfit group linking ON by default

Second test video: a whole film, run on the GPU (scan 12.5 min, wardrobe 1.7 min). Outfit
labels for the top 3 (524 tracks, 1,337 views) are in `gt/Modha rathri-158095df9c512bba/views.csv`
(visual review, track by track). The film has 14 true outfits for the top 3.

| | clip 1 (10 min) | film (142 min) |
|---|---|---|
| outfits before (V2 Phase 2) | 21/22, BCubed F 97.7 | 9/14, F 58.4, 33 groups |
| + group linking | 21/22, F 97.7 | 10/14, F 74.8, 29 groups |
| + per-frame face check + second linking pass (now) | 21/22, F 97.7 (people 98.2) | 10/14, **F 87.6**, 26 groups |

Why the film was much worse: an outfit that comes back after 15+ minutes (night, rain, yellow
light) loses its colour match (median colour similarity 0.93 -> 0.53), so single views never
reach the join bar (0.66) and the colour veto blocks the join -> the same shirt became 4-6 groups.
Whole groups still agree on average, so V2 adds **group linking** (`grouping._link_groups`):
groups of one person merge while their average cross score is >= `link_tau` + `link_small` /
sqrt(smaller group size) (0.43 + 0.48/sqrt(n)), the median cross colour >= 0.20 and at least
one view pair agrees on colour (>= 0.70). It runs twice: on the anchor groups, and again after
leftover views are attached (`link_final`), when groups are bigger and their average is more
reliable (this second pass joined the white-vest halves, 46 + 103 views, mean 0.575 vs 0.50
needed). Leftover views attach more easily (`attach_min` 0.59 -> 0.52, `attach_margin` 0.045 -> 0.02).
V1 grouping: `GROUP_PARAMS={"link_tau": 2, "link_final": false, "attach_min": 0.59, "attach_margin": 0.045}`.

**Per-frame face check** (`c2c/identity.py`, gates `face_own_max` 0.34 / `face_other_min` 0.45):
in one 4-minute "shot" (missed camera cuts in the same room) the person tracker switched from a
relative in a gold saree to the young woman inside one track, so the relative's frames counted
as the young woman's. Faces are clustered per TRACK, so this was invisible there. Now every
kept outfit view embeds its own face (SFace) and is rejected when it does not look like its
character (< 0.34) but clearly looks like another face cluster (>= 0.45); side profiles that
match nobody are kept. Film: 24 views rejected, all of the other woman; clip 1: 0. Runs after
the clothing loop with OpenCV on all cores (+38 s on the film; inside the mask threads it cost
+150 s). Off: `GATE_PARAMS={"face_other_min": 2}` (also off in `preset v1`).

Still wrong on the film:
- lead man: 44 checked-shirt views inside the cream-shirt group. One view pair 57 min apart
  (blue-grey check in daylight vs white shirt at night) scores 0.757 in the core join. A
  penalty for far-apart pairs in the core join was tested and made the film worse (80-86).
- lead woman: teal-blouse wedding saree split in two (49 + 26 views); 8 of its views inside the
  red-saree group.
- small fragments (1-7 views: orange-lit vest, 4 frames of the other woman that passed the
  face check) still become their own outfit groups. They cannot be dropped or merged safely:
  on clip 1 (a song) 8 real outfits have only 1-5 views (orange saree, purple saree, mustard
  outfit...) and the film has real 1-2 view outfits (black saree, plum kurta). A size limit of 3
  views lost 4 real outfits on clip 1 (21 -> 17) and 2 on the film (10 -> 8); merging tiny
  groups into their best match would have joined different jackets/tees on clip 1. So small
  groups are kept and **flagged "brief"** (< `BRIEF_OUTFIT_VIEWS` = 5 views incl.
  near-duplicates; `brief: true` in result.json): film 14 of 26 groups, clip 1 8 of 22.
  `MIN_OUTFIT_VIEWS=3` drops them for real (default 1 = keep all).
- a colour-free appearance score was tested for linking and was worse (0.906 vs 0.967).
- label note: the first film labels marked two whole tracks as "other"; frame by frame only 29
  of their 111 views are other women (fixed in gt/).

What V2 saves for this: `state/faces.npz` + `face_tracks.json` + `face_portraits/` (face store)
and `wardrobe-<key>/features.npz` + `views.json` (outfit features). FACE_TAU is no longer part
of the scan key. Only `gemini-3.1-flash-lite` is accepted as GEMINI_MODEL.

## Jewellery and foreground objects (V2.1, 2026-12)

Accuracy first (one run per video). Two new stages run after the wardrobe; both are cached like
the others, so `python -m c2c run` on an existing run only adds them.

1. **accessories** (`c2c/accessories.py`, `c2c/pose.py`, `c2c/verify.py`): for every outfit the
   6 best views (sharp, frontal, big face) are re-decoded from the video at full frame rate
   (+-6 frames, same shot; sharpest head region kept, no JPEG recompression). Whole-body pose
   (RTMW-x, 133 keypoints) places crops on ears, nose, forehead, neck/chest, hands/wrists,
   waist and ankles; the best 2 crops per body part are kept (PNG, small ones upscaled bicubic),
   and an open-vocabulary detector (OWLv2-base, Apache-2.0) scores each crop as a second opinion.
2. **objects** (`c2c/objects.py`): a second detector pass (YOLO11m at 1280 px) on the cast's
   frames finds car, motorcycle, bicycle, handbag and cell phone; ByteTrack per shot; rules link
   each object to a cast member (riding, in the car, holding, posing with; >= 2 samples);
   the same object across shots is merged (DINOv2 + colour); prominence = linked screen time x
   size x interaction. Best 3 crops per object are re-decoded from the video.
3. **Gemini** (same queue, cache and rate limits): the outfit requests are unchanged; plus one
   jewellery request per outfit (context frame + crops, thinking on) that must answer every body
   part `yes / no / not_visible` and list pieces with the images they are seen in; plus one
   make/model request per object (Indian vehicle list as a hint, make only when unsure, never a
   model year, number plates ignored).
4. **Keep rule (precision first)**: a piece is kept when it is seen in >= `JEWELLERY_MIN_VIEWS`
   (2) different frames, or in one frame where the verifier also fires. Pieces recurring in at
   least half of a character's outfits are listed once as `persistent_jewellery`.

Output: `outfits.csv/json` gain a `jewellery` column; new `objects.csv/json`
(`character_id, timestamp, object, make, model, colour, interaction, prominence, description`);
`result.json` has per-outfit body-part answers, crops, kept and all items, persistent pieces and
objects. Labels: `python -m c2c label` has Jewellery and Objects tabs; `python -m c2c evaluate`
prints per-body-part precision/recall and object link / make accuracy.

| Variable | Default | Meaning |
|---|---|---|
| `JEWELLERY` / `OBJECTS` | 1 / 1 | turn the new stages off with 0 |
| `POSE_MODEL` | rtmw-x | `rtmw-x` (most accurate; **trained on COCO-WholeBody, non-commercial terms - licence review needed before company use**), `rtmpose-m` (17 body keypoints, commercial-safe), `off` (face-only crops) |
| `VERIFIER` | owlv2-base | `off` to skip the second opinion |
| `JEWELLERY_MIN_VIEWS` | 2 | frames a piece must be seen in (unless verified) |
| `OBJECT_DETECTOR` / `OBJECT_IMGSZ` | yolo11m / 1280 | object pass detector and input size |

Install: `python -m pip install onnxruntime` and `python -m pip install --no-deps rtmlib==0.0.16`
(`--no-deps`: rtmlib requires opencv-contrib-python, which would clash with opencv-python).
Models download on first use into `models/` (`rtmw/`, `owlv2-base/`, `yolo11m.pt`).

### Mac (Apple silicon M1-M4)

`bash setup_mac.sh` (needs Python 3.12 and macOS 14+, where PyAV and ONNX Runtime ship
Apple-silicon wheels). `DEVICE = "auto"` picks the Apple GPU (MPS) for torch models (YOLO,
DINOv2, OWLv2, FashionSigLIP) and CoreML for the ONNX pose model; ops without a Metal kernel fall
back to the CPU (`PYTORCH_ENABLE_MPS_FALLBACK`, set automatically). Face models (YuNet/SFace) and
the clothes mask run on the CPU everywhere.

### Models used by `python -m c2c jewellery`

| Step | Model | Licence |
|---|---|---|
| people | YOLO11s (Ultralytics) + ByteTrack | AGPL-3.0 |
| faces / characters | YuNet (detect) + SFace (recognise), OpenCV zoo | MIT / Apache-2.0 |
| clothes mask (outfit gates, keep-v2 garment check) | MediaPipe selfie multiclass (LiteRT) | Apache-2.0 |
| looks (outfit grouping) | DINOv2-small | Apache-2.0 |
| body-part crops | RTMW-x whole-body pose (ONNX, rtmlib) | code Apache-2.0, **training data non-commercial** |
| second opinion / piece box | OWLv2-base | Apache-2.0 |
| naming + description | Gemini 3.1 Flash-Lite (Vertex AI or API key) | Google API terms |
| piece embedding | Marqo-FashionSigLIP (open_clip) | Apache-2.0 |

Not used by the jewellery run: YOLO11m (objects), RF-DETR, SegFormer.

### Jewellery only, every recurring character (2026-12-01)

```
python -m c2c jewellery --video video\video.mkv [--variant NAME] [--set "prompt=v2,views=4"]   # default: diet + keep rule v2
python -m c2c label --video video\video.mkv          # Jewellery tab -> gt/<run>/jewellery_looks.csv
python -m c2c evaluate --video video\video.mkv --jewellery [--sweep]
```
Writes `out/jewellery-<variant>/jewellery.json` (per character: pieces with type, body part,
description, colour, look, appearances and evidence; `looks_checked` = where it looked and found
nothing) and `looks.json` (every request, answer, crop and verifier score). Characters = face
clusters on screen ≥ `JEWELLERY_MIN_SCREEN_S` (5 s). Precision first: watches, threads, hair
accessories and fabric work are not jewellery; a piece needs 2 frames or 1 frame + OWLv2.
Gemini: one request per look (none for looks whose faces are < 60 px), no hedged duplicates,
1 repair retry, cached answers, at most `JEWELLERY_MAX_REQUESTS` (120) new requests per run.

Test bench (`c2c/jewellery_only.py` VARIANTS; one change at a time, scan and looks frozen):
paid = `prompt-v2`, `context-only`, `crops-only`, `gated`, `views-4`, `views-12`, `cached-pixels`,
`recheck` (second look per character), `diet` / `diet-low-context` / `diet-thinking-low` /
`diet-ultra-ears` (fewer, better crops: left/right merged, 2 crops only for ears, neck, hands and
forehead, preferably from different shots; ~30 % fewer input tokens on the ad); free = `keep-v2`
and `--sweep` (keep rules, OWLv2 threshold, confidence floor replayed from saved answers).
Keep rule `v2`: a piece needs 2 different **shots**, or one OWLv2 hit that beats the decoys, sits
near the right keypoints (ring near the fingers, bangle near the wrist, earring near the ear) and
is not mostly on clothing (hand / ear only); Gemini's own confidence is ignored.
Clear-picture floor (all variants, `min_piece_quality` 0.3): a piece whose best picture (OWLv2 finds
it again, size, sharpness, not cut off) scores below 0.3 is not reported; it is listed under
`dropped_blurry` in jewellery.json. On the ad this removed exactly the blurry rings / bangles. `--repeat 1` resends everything for a stability check.
`evaluate --jewellery` prints: njFP (non-jewellery reported, target 0), piece precision, recall
of clearly visible / all labelled pieces, type accuracy, Gemini requests, and every false piece.

## Speed: use the GPU (strongly recommended)

The first 10-min test on CPU took ~27 min (scan 19 min, wardrobe 6 min, Gemini 1.7 min):
RF-DETR runs once per sampled frame (603 calls) and the installed PyTorch is CPU-only.
With the RTX 3050 Ti the person detector and DINOv2 run on the GPU (fp16), which removes
most of that time. One-time setup:

```sh
nvidia-smi                                   # check the driver works
python -m pip uninstall -y torch torchvision
python -m pip install "torch==2.15.0+cu132" "torchvision==0.29.2+cu132" --index-url https://download.pytorch.org/whl/cu132
# (used on the RTX 3050 Ti laptop, driver 581.95 / CUDA 13.0; ~2.1 GB download)
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

`DEVICE=auto` (default) then picks the GPU. Each run writes a per-step breakdown to
`out/timings.json` (`t_person_detector_s`, `t_face_detect_s`, `t_decode_wait_s`,
`t_clothing_mask_s`, `t_dino_s`, …) plus `_run.device` and `_run.person_detector`
(the optimized-inference mode actually used). The web page shows it under "Run details".

To measure a cold run (nothing cached): `python -m c2c.bench --video video/video.mkv --runs 1 --local-only`.
Re-running the same video reuses the finished scan, so it will not show scan speed changes.

## What happens

1. **One decode pass** (PyAV; OpenCV fallback): camera cuts (AdaptiveDetector algorithm) and a
   1 FPS sample grid (plus one sample for any shot shorter than a second) come out of the same
   loop. Each sample is cached as `frames/f<idx>.jpg`; nothing decodes the video again.
2. **Scan** (bounded queue, one inference thread): YuNet/SFace faces, RF-DETR persons,
   ByteTrack with a fresh tracker per shot, tracklets of the same face merged per shot.
3. **Cast**: tracks clustered by face (average-link, "cannot be in the same frame twice"),
   ranked by screen time -> up to 3 characters, ids 1-3.
4. **Wardrobe**: clothing gates (geometry -> blur -> clothes mask), near-duplicate removal,
   DINOv2 + colour features, outfit grouping across cuts, 1-2 TARGET-marked frames per outfit.
5. **Gemini**: one request per outfit (surplus outfits paired when outfits > GEMINI_RPM) through a rate-limited async queue; answers are cached
   in SQLite; daily-quota exhaustion defers the rest instead of failing.
6. **Export** to `output/<video>-<key>/out/`: `outfits.json`, `outfits.csv`, `result.json`
   (for the web page), `issues.json`, `timings.json`, `progress.jsonl`.

## Settings (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | – | required for the Gemini stage |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | the only allowed model; anything else is rejected at start |
| `GEMINI_RPM` / `GEMINI_RPD` | 12 / 450 | requests per minute / per day budget |
| `GEMINI_CONCURRENCY` | 8 | requests in flight (a request still open after 15 s gets one duplicate; first answer wins) |
| `DEVICE` | auto | `auto`, `cpu`, `cuda` |
| `SAMPLE_FPS` | 1 | sampling rate |
| `MAX_CAST` | 3 | people to select (1-3) |
| `FACE_TAU` | 0.45 | face-cluster merge threshold |
| `MIN_OUTFIT_VIEWS` | 1 | drop outfit groups seen fewer views (1 = keep all; songs have real 1-5 s outfits) |
| `BRIEF_OUTFIT_VIEWS` | 5 | outfit groups below this get the flag `brief` |
| `EXECUTION` | parallel | `parallel`: DINOv2 batches and JPEG reads overlap the clothing-mask loop; `serial`: one thread |
| `STATIC_SKIP` / `FACE_FIRST` | 0 / 0 | experimental detector-skipping (see plan.md) |

## Tests and tools

```sh
python -m unittest discover -s tests -v          # unit + integration tests (stub models)
python tools/static_check.py c2c                 # undefined-name / import check
python -m c2c.bench --video video/video.mkv --runs 3 --local-only   # cold-run timings
python tools/cut_parity.py video/video.mkv       # compare cuts with PySceneDetect
```

`output/final/`, `output/frames/` etc. from earlier versions are no longer used and can be deleted.
