# C2C Jewel — jewellery worn by every character in a video

Give it a film clip or an ad. It finds every recurring character, looks closely at the places
where jewellery is worn (ears, nose, forehead, neck, wrists and hands, waist, ankles), asks
Gemini to name and describe what it sees, keeps only what is backed by independent evidence, and
writes one JSON file per video with each character's jewellery, a picture of every piece and an
embedding (vector) per piece for catalogue search.

**Design goal, in this order**
1. **Never report something that is not jewellery** (zari, sequins, buttons, threads, watches,
   hair clips, sleeves...).
2. Find most of the **clearly visible** jewellery. Blurry or tiny pieces are deliberately skipped.
3. Few Gemini requests: one per "look" (a character in one outfit or scene), answers cached.

Runs on **Mac with Apple silicon (M1–M4)**, Windows and Linux. Gemini runs on **Vertex AI**
(Google Cloud project + location `global`, no API key) or with an API key. Every setting is in
one file: [`config.toml`](config.toml).

This repository also contains the outfit pipeline it is built on (`python -m c2c run`, top-3 cast
outfits); see [docs/pipeline-outfits.md](docs/pipeline-outfits.md).

---

## Contents
1. [Quick start (Mac)](#1-quick-start-mac)
2. [Configuration: config.toml](#2-configuration-configtoml)
3. [The models: what each does, input, output, why](#3-the-models)
4. [Workflow, step by step](#4-workflow-step-by-step)
5. [Output files](#5-output-files)
6. [Testing and evaluation](#6-testing-and-evaluation)
7. [Approaches tried and why this one was chosen](#7-approaches-tried-and-why-this-one-was-chosen)
8. [Results so far](#8-results-so-far)
9. [Known limits and next steps](#9-known-limits-and-next-steps)
10. [Licences](#10-licences)
11. [Repository layout](#11-repository-layout)

---

## 1. Quick start (Mac)

Needs macOS 14+ and Python 3.12 (`brew install python@3.12`); PyAV and ONNX Runtime ship
Apple-silicon wheels for that combination.

```sh
git clone <this repo> && cd <repo>
bash setup_mac.sh                      # venv, packages, then downloads every model into models/
```

Set your Google Cloud project in `config.toml`:

```toml
[gemini]
GCP_PROJECT = "your-project-id"
GCP_LOCATION = "global"
```

Log in once (Google Cloud SDK: `brew install --cask google-cloud-sdk`):

```sh
gcloud auth application-default login
gcloud services enable aiplatform.googleapis.com --project your-project-id
```

Run:

```sh
source .venv/bin/activate
python -m c2c jewellery --video "/path/to/video.mp4"
```

Result: `output/<video>-<id>/out/jewellery-default/jewellery.json` (+ embeddings and piece
pictures, see [Output files](#5-output-files)). Running the same command again is free: every
finished stage and every Gemini answer is cached.

### Manual setup (Mac without setup_mac.sh, or Windows / Linux)

1. Python 3.12 (Mac: macOS 14+), own virtual environment, packages:
   ```sh
   python3.12 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. The pose runner is **not** in requirements.txt; install it without dependencies (its own
   dependency `opencv-contrib-python` would clash with `opencv-python`):
   ```sh
   pip install --no-deps rtmlib==0.0.16
   ```
3. Models: either let step 4 download them, or paste a ready `models/` folder into the repo root
   (the 8 items listed below).
4. Check (and download anything missing):
   ```sh
   python -m c2c setup
   ```
   Expected: eight `[OK]` lines, then `Device: mps` on a Mac (`cuda` / `cpu` elsewhere) and
   `Gemini: gemini-3.1-flash-lite via Vertex AI (project …, location global)`.
5. `config.toml` → `[gemini] GCP_PROJECT = "your-project-id"` (keep `GCP_LOCATION = "global"`).
6. Google Cloud, once per machine (Vertex refuses requests without it):
   ```sh
   gcloud auth application-default login
   gcloud services enable aiplatform.googleapis.com --project your-project-id
   ```
7. Run:
   ```sh
   python -m c2c jewellery --video "/path/to/video.mp4"
   ```

Models can also be copied by hand into `models/` (they are the same files on every OS):
`yolo11s.pt`, `face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx`,
`selfie_multiclass_256x256.tflite`, `dinov2-small/`, `rtmw/`, `owlv2-base/`,
`marqo-fashionSigLIP/` (≈1.75 GB in total).

---

## 2. Configuration: config.toml

One file for everything: Gemini, device, models, thresholds. Each key has the same name as its
environment variable; `[sections]` only group them. Precedence: built-in defaults < `.env`
(optional, old) < `config.toml` < real environment variables (for one-off experiments).
`GEMINI_API_KEY` is refused in `config.toml` (secrets do not belong in a shared file).

| Section | Key settings |
|---|---|
| `[gemini]` | `GCP_PROJECT`, `GCP_LOCATION` (`global`), `GEMINI_BACKEND` (auto: `vertex` when a project is set, else `api_key`), `GEMINI_MODEL` (only `gemini-3.1-flash-lite` is allowed), `GEMINI_RPM`, `GEMINI_RPD`, `GEMINI_CONCURRENCY` |
| `[device]` | `DEVICE = "auto"` → CUDA → Apple GPU (MPS) → CPU |
| `[models]` | `PERSON_DETECTOR`, `POSE_MODEL`, `VERIFIER` |
| `[jewellery]` | `JEWELLERY_MIN_SCREEN_S` (5), `JEWELLERY_MAX_REQUESTS` (120), `JEWELLERY_MIN_FACE_PX` (60), `JEWELLERY_VIEWS` (8), `JEWELLERY_IMAGES` (`diet`), `JEWELLERY_DIET_MIN_QUALITY` (0.3), `JEWELLERY_PROMPT` (`v1`), `JEWELLERY_CONTEXT_RES`, `JEWELLERY_THINKING`, `JEWELLERY_EAR_RES`, `JEWELLERY_RECHECK`, `JEWELLERY_KEEP` (`v2`), `JEWELLERY_VERIFY_TAU` (0.20), `JEWELLERY_GARMENT_MAX` (0.6), `JEWELLERY_MIN_PIECE_QUALITY` (0.3) |

Every `[jewellery]` value is explained in the comments of [`config.toml`](config.toml) and in
section 4 below.

---

## 3. The models

| # | Model | What it is | Input | Output | Why this one | Runs on (Mac) |
|---|---|---|---|---|---|---|
| 1 | **YOLO11s** (Ultralytics) + **ByteTrack** | person detector + tracker | each sampled frame (1 per second) | a box around every person, and a track id that follows the same person through a shot | fast and accurate enough; the alternative RF-DETR Small cost 1.2–2.2 s per frame on CPU | Apple GPU (MPS) |
| 2 | **YuNet** | face detector (OpenCV zoo) | person crop | face box + 5 landmarks (eyes, nose, mouth corners) | tiny (0.2 MB), fast, good on film faces | CPU |
| 3 | **SFace** | face recognition (OpenCV zoo) | aligned face | 128-number face fingerprint | groups tracks into characters across shots | CPU |
| 4 | **MediaPipe selfie multiclass** | person segmenter (LiteRT) | person crop, 256×256 | per pixel: background / hair / skin / face / **clothes** / other | decides which views show the outfit (looks), and gives keep rule v2 its "is this box on clothing?" check | CPU |
| 5 | **DINOv2-small** | general image features (Meta) | clothes regions of each view | feature vectors | groups each character's views into looks (outfits) | Apple GPU |
| 6 | **RTMW-x** | whole-body pose (133 keypoints incl. every finger joint), ONNX via rtmlib | sharp frame + person box | keypoints: ears, nose, eyes, shoulders, wrists, 21 points per hand, hips, ankles, toes | the only small open model with finger joints → ring and bangle crops; plus anchors for keep rule v2 | CoreML |
| 7 | **OWLv2-base** | open-vocabulary detector (Google): finds objects from words | a body-part crop + words ("jhumka earring", "bangle", "finger ring"... and decoys "embroidery", "sequins", "button", "strap", "hair") | best jewellery box, its score, and the best decoy score on the same spot | an independent second opinion that makes different mistakes than Gemini; also boxes the piece for its picture | Apple GPU |
| 8 | **Gemini 3.1 Flash-Lite** | vision-language model (Vertex AI) | one request per look: 1 whole frame (person outlined in green) + 8–11 labelled body-part crops | for every body part `yes` / `no` / `not_visible`, and each piece: type (jhumka, haram, kada...), colour, style, description, which images show it | the only model here that can *name and describe* jewellery; company rule fixes the model | Google Cloud |
| 9 | **Marqo-FashionSigLIP** | image + text embedding trained on fashion product photos | the best picture of a piece | 768 numbers (unit length) | catalogue search by image *or by text*; DINOv2-small was tested as the alternative (section 7.9) | Apple GPU |

Not used by the jewellery run: YOLO11m (car / bike / phone pass of the outfit pipeline),
RF-DETR Small, SegFormer (an outfit experiment that was not adopted).

On a Mac, `DEVICE = "auto"` uses the Apple GPU for the torch models (1, 5, 7, 9) and CoreML for
the pose model (6). Operations with no Metal kernel run on the CPU instead of failing
(`PYTORCH_ENABLE_MPS_FALLBACK=1`, set automatically).

---

## 4. Workflow, step by step

```
video ─► 1 decode + shots ─► 2 people + faces ─► 3 characters ─► 4 looks ─► 5 views
      ─► 6 sharp frames ─► 7 body-part crops ─► 8 second opinion ─► 9 Gemini (1 per look)
      ─► 10 keep rule ─► 11 pieces per character ─► 12 best picture + floor ─► 13 embedding ─► JSON
```

**1. Decode once, find shot cuts.** The video is read once (PyAV); one frame per second is kept
as a full-resolution JPEG and scene cuts are found (AdaptiveDetector on small frames).
*In:* video. *Out:* sampled frames, shot list.

**2. People and faces.** YOLO11s finds people in each sampled frame; ByteTrack links boxes of the
same person inside a shot (a new tracker per shot); YuNet finds faces and SFace turns each into a
fingerprint. *Out:* tracks with person boxes and face boxes.

**3. Characters.** Tracks are clustered by face fingerprint (average-link, threshold 0.45). A
cluster is a character when it is on screen at least `JEWELLERY_MIN_SCREEN_S` (5 s), lowered to
5 % of the video length for short videos (2.9 s for a 1-minute ad).
*Out:* clip 1 (10 min): 17 characters; the 1-minute ad: 5.

**4. Looks.** Each character's views are grouped into looks (outfits) from DINOv2 + colour
features of the clothes (selfie segmenter). Jewellery usually changes with the outfit, so a look
is the unit Gemini is asked about. Face close-ups that the outfit stage rejects for clothing
reasons ("mostly face", "not enough clothing detail") are added back: inside an existing look's
time span they join it; otherwise they form a close-up look of their own.

**5. Views.** Per look, the best `JEWELLERY_VIEWS` (8) views by face size × sharpness × frontal
face. Views whose face is smaller than 60 px are never used, and a look with none gets no Gemini
request at all.

**6. Sharp frames.** For each view, the source video is re-read ±6 frames (¼ s) at full frame rate
and the sharpest frame of the head region is kept (no JPEG loss).

**7. Body-part crops.** RTMW finds the 133 keypoints; crops are cut for ears, nose, forehead,
neck/chest, wrists+hands, waist, ankles/feet. Each crop keeps: its shot, the keypoints inside it
(finger joints, wrist, ear, nose) and a quality score. Small crops are enlarged (bicubic only,
never AI super-resolution, which invents stones).

**8. Second opinion.** OWLv2 checks every crop with jewellery words for that body part plus decoy
words. Stored per crop: best label, score, decoy score, box, and how much of the box the
segmenter calls clothing.

**9. Gemini, one request per look — the "image diet".**
- 1 whole frame with the person outlined (MEDIUM resolution) so Gemini knows whom we mean;
- crops at HIGH resolution, at most: ears 2, neck 2, hands 2, forehead 2, nose 1, waist 1,
  ankles 1 (left and right merged), the second one preferably from another shot; crops below
  quality 0.3 are not sent; ties are broken by the OWLv2 jewellery score so the crop that shows
  the piece is sent;
- structured answer (JSON schema): every body part `yes` / `no` / `not_visible`, items with
  type, metal colour, style, stones, a shopper description and `seen_in` image numbers.
Request hygiene: no duplicate ("hedged") requests, one repair retry when the answer breaks the
schema, cache keyed by the exact request content, at most `JEWELLERY_MAX_REQUESTS` new requests
per run, daily budget guard.

**10. Keep rule v2 (the precision gate).** A piece Gemini lists is kept only if
- it is seen in **2 different shots** (two frames of one shot share blur and lighting, so they
  are not independent), **or**
- one OWLv2 hit confirms it: score ≥ 0.20 and above every decoy, **near the right keypoints**
  (ring ≤ ½ box diagonal from a finger joint, bangle near the wrist, earring near the ear, nose
  ring near the nose) and, for hands and ears, **not mostly on clothing** (< 0.6).
Watches are never jewellery. Gemini's own "confidence" is ignored (section 7.5).

**11. Pieces per character.** The same piece seen in several looks becomes one piece with
several appearances (same type, body part, metal colour, and same style or similar wording);
when unsure, two pieces are kept.

**12. Best picture + clear-picture floor.** For every crop in which the piece was seen, OWLv2
looks for *that* piece with type-specific words ("finger ring", "jhumka earring"...); the crop is
scored on detector score × piece size in source pixels × sharpness × not cut off. The best one is
cut tightly around the piece (25 % margin) → `pieces/<id>.png`. **A piece whose best picture
scores below 0.3 is not reported** (listed under `dropped_blurry`): blurry evidence is where
false pieces come from.

**13. Embedding.** Marqo-FashionSigLIP turns each kept piece's picture into 768 numbers →
`jewellery_embeddings.json`.

Typical cost: 1-minute ad ≈ 5 Gemini requests; 10-minute film clip ≈ 30. One request ≈ 12k input
tokens with the image diet.

---

## 5. Output files

`output/<video>-<id>/out/jewellery-<variant>/`

| File | Content |
|---|---|
| `jewellery.json` | per character: pieces (type, body part, description, metal colour, style, stones, appearances with times, evidence, picture, picture quality); `looks_checked` = where jewellery was looked for and nothing passed; `dropped_blurry`; Gemini request / token counts |
| `jewellery_embeddings.json` | one vector per piece: `piece_id`, character, time, picture, box, quality, `vector` (768, unit length), model name |
| `pieces/<piece_id>.png` | the best picture of each piece |
| `looks.json` | every request, answer, crop, verifier score and shot (lets `evaluate` re-score keep rules without new requests) |
| `timings.json`, `progress.jsonl` | per-stage time and counters |

```json
{"character_id": 3, "cluster": "cast-003", "screen_time_s": 4,
 "jewellery": [{"piece_id": "c3-j2", "type": "maang_tikka", "body_part": "forehead",
   "description": "Gold-coloured maang tikka with green and white stones",
   "metal_colour": "gold", "style_look": "kundan_look", "stones_or_colours": ["green", "white"],
   "appearances": [{"start": "00:00:23", "end": "00:00:34", "evidence_times": ["00:00:32"]}],
   "evidence": {"frames": 2, "verifier": true, "second_look": false},
   "image": "pieces/c3-j2.png", "best_time": "00:00:32", "picture_quality": 0.82}]}
```

---

## 6. Testing and evaluation

```sh
python -m c2c label --video V                 # Jewellery tab -> gt/<run>/jewellery_looks.csv
python -m c2c evaluate --video V --jewellery --sweep
python -m c2c jewellery --video V --variant NAME [--set "key=value,..."] [--repeat 1]
python tools/jewellery_embed_check.py output/<run>/out/jewellery-default
python -m unittest discover -s tests          # 147 tests, stub models
```

- **Ground truth** per look and body part: `yes` / `no` / `not_visible`, jewellery types,
  *clear* (a viewer would notice it), *looks like* (what a non-jewellery look-alike is), and
  whether the look really is that character. Unlabelled rows are not judged.
- **Metrics:** non-jewellery reported (target 0), piece precision, recall of clearly visible
  pieces, recall of all labelled pieces, exact type accuracy, Gemini requests. Every false piece
  is listed with time and body part.
- **Variants** change one thing at a time, scan and looks frozen. Free (no requests, replayed
  from saved answers): keep rules, verifier threshold, confidence floor (`--sweep`). Paid:
  `prompt-v2`, `context-only`, `crops-only`, `gated`, `views-4`, `views-12`, `cached-pixels`,
  `recheck`, `diet-low-context`, `diet-thinking-low`, `diet-ultra-ears`. `--repeat 1` resends
  every request for a stability check.

---

## 7. Approaches tried and why this one was chosen

Everything below was run on a 10-minute Indian film clip ("clip 1") and a 1-minute jewellery ad.
Ad scores use labels made by eye at full resolution (15 labelled pieces) — enough to catch broken
behaviour, not to prove small differences.

### 7.1 Where to look: body-part crops vs whole frames
Whole frames make an earring a few pixels after Gemini scales the image to its fixed budget; a
crop spends the same budget on the ear. Crops come from pose keypoints (RTMW), so each crop is
tied to one body part, which also stops "necklace called earring". A whole frame is still sent
once per request for context (whose ear, skin or fabric). *Implemented as a test variant
(`context-only`), not yet measured.*

### 7.2 Which characters: top-3 cast → every recurring character
The first build (inside the outfit pipeline) did the top 3. The requirement is every character,
so clusters on screen ≥ 5 s are used. On the 1-minute ad only 2 people reached 5 s (ads cut every
few seconds) → the floor became `min(5 s, 5 % of the length)`: 5 characters, matching the people
a viewer would name.

### 7.3 Looks: outfit groups + face close-ups
Looks come from the outfit stage, which rejects face close-ups as "mostly face" — exactly the best
jewellery views. On the ad this lost one woman entirely. Re-admitting rejected views with a
confirmed face (joined to the look they fall in, else a close-up look) recovered her 5 pieces.

### 7.4 What to send to Gemini: 14 images → image diet (9–11)
| | first build | **diet (chosen)** |
|---|---|---|
| images per request | 14 (2 crops × 10 slots + frame, capped) | 9–11 |
| input tokens per request | ≈17k (estimate) | ≈12k (measured) |
| ad: non-jewellery reported / precision / clear recall | 0 / 1.00 / 0.87 | 0 / 1.00 / 0.87 |
Two diet bugs found and fixed on the way: one forehead crop lost a maang tikka (now 2), and crop
quality saturates at 1.0 for half the crops, so the "best" crop was arbitrary (now OWLv2 score
breaks ties; this also made Gemini stop reporting a doubtful ring). Research (multi-image studies)
also suggests fewer, better images help accuracy.

### 7.5 Keep rules (all replayed on saved answers, no extra requests; ad, before the clear-picture floor)
| rule | ad: clear recall | note |
|---|---|---|
| everything Gemini lists | 1.00 | no gate at all |
| ≥ 2 frames | 0.80 | drops real one-shot pieces |
| ≥ 2 frames OR verifier (first build) | 1.00 | |
| ≥ 2 frames AND verifier | 0.80 | too strict |
| Gemini confidence ≥ 0.7 | 0.73 | **dropped 4 real pieces** → Gemini's self-confidence is not used |
| **v2: 2 shots OR verifier at the right keypoints, not on clothing** (chosen) | 1.00 | stricter by construction; equal on the ad because the ad had no false pieces to remove |
Gemini 3.x returns no probabilities (Google confirmed logprobs are not returned for 3.x), and
VLM self-reported confidence is known to be over-confident, so the gate uses outside evidence.

### 7.6 Verifier details
- Generic hand words boxed an embellished sleeve instead of a ring → type-specific words when
  locating a known piece; "kada" alone missed clear bangles → bangle-type pieces also search
  "bangle" / "bracelet".
- The clothing check flagged real bangles worn over a lace sleeve (63–83 % "clothing"); they were
  still kept via 2 shots. It applies to hands and ears only (necklaces lie on fabric); the 0.6
  threshold must be tuned on labels.

### 7.7 Clear-picture floor (chosen)
On the ad, best-picture quality separated cleanly: blurry evidence ≤ 0.24, clear pieces ≥ 0.43.
A floor of 0.3 removed exactly the three blurry pieces (a ring that could not be confirmed, a
real but blurry ring, real but blurry bangles) and nothing clear. This matches the goal:
identify jewellery reliably, not every piece.

### 7.8 Other implemented variants (not measured yet)
Strict prompt v2 (lists what is *not* jewellery, requires an evidence phrase), crops-only,
detector-gated crops, 4 / 12 views, cached 1 FPS frames instead of re-decoding, a second-look
request per character for borderline pieces, low-resolution context frame, low thinking,
ultra-high-resolution ear/nose crops.

### 7.9 Embeddings
One embedding per piece from its best frame (other frames were mostly blurrier). Same-piece test
on the ad (12 pieces, 28 frames; is the nearest other frame of the same type the same piece?):
Marqo-FashionSigLIP 54 %, DINOv2-small 57 %. The vectors capture the matching set's style and the
scene's lighting more than the individual piece, so pieces are merged by attributes, not by
embedding. Research suggests the crop matters as much as the model: cut the piece out on white
like a catalogue photo; DINOv3 for "same piece", SigLIP2 for catalogue matching
([reports/Jewellery pipeline accuracy improvements.md](reports/Jewellery%20pipeline%20accuracy%20improvements.md)).

---

## 8. Results so far

**1-minute jewellery ad** (5 characters, 7 looks, 5 Gemini requests): 11 pieces reported,
**0 non-jewellery**, precision 1.00, recall of clearly visible labelled pieces 0.87 — the missed
ones are the blurry pieces the floor removes on purpose. Earrings, necklaces, maang tikka, kadas
and bangles of four people; a black wrist band and a watch correctly not reported.

**10-minute film clip** (first build, before the diet and the floor): 17 characters, 32 looks,
~30 requests, 27 pieces; 10 watches correctly dropped. Not scored yet (labels pending).

---

## 9. Known limits and next steps

- Everything hangs on a **visible face**: back views, hands-only shots and product-only shots
  (jewellery in a box) are not covered.
- **Rings and bangles** on moving hands are often too blurry; the floor drops them.
- The lead actor's **double role** is one face cluster.
- Not yet measured on hard footage where the old rule makes mistakes; the ad has none.
- Vertex AI per-image media resolution and model availability at `global` to be confirmed on
  the first Vertex run.

Planned, in order (research report): keep rule tuning on labels → prompt v3 → hand-anchored crops
for rings/bangles → stronger verifier (OWLv2-large / LLMDet) → second look for borderline pieces
only → shot-based units, faceless coverage and a product-shot branch → masked catalogue-style
crops + DINOv3 / SigLIP2 embeddings.

---

## 10. Licences

| Component | Licence |
|---|---|
| YOLO11 (Ultralytics) | AGPL-3.0 |
| ByteTrack (`trackers`) | Apache-2.0 |
| YuNet / SFace | MIT / Apache-2.0 |
| MediaPipe selfie multiclass | Apache-2.0 |
| DINOv2 | Apache-2.0 |
| **RTMW** | code Apache-2.0; **trained on COCO-WholeBody, non-commercial research only** — `POSE_MODEL = "rtmpose-m"` is the commercial-safe switch (no finger joints) |
| OWLv2 | Apache-2.0 |
| Marqo-FashionSigLIP | Apache-2.0 |
| Gemini 3.1 Flash-Lite | Google Cloud terms |

---

## 11. Repository layout

```
c2c/                    the package
  jewellery_only.py     `python -m c2c jewellery`: characters, looks, requests, keep, pieces, JSON
  accessories.py        views, sharp frames, body-part crops, keep rules, piece merge
  pose.py               RTMW keypoints -> body-part regions
  verify.py             OWLv2 second opinion, keypoint anchors, clothing check
  piece_embed.py        best picture per piece + embedding
  gemini.py             prompts, schemas, validation, Vertex / API-key client
  gemini_queue.py       rate limit, cache, retries
  jewellery_eval.py     evaluate --jewellery
  label.py              labelling page
  config.py             config.toml loader
  vision.py, video.py, wardrobe.py, clothing.py, grouping.py   scan, faces, looks (outfit pipeline)
config.toml             all settings
setup_mac.sh            Mac setup
tests/                  unit tests (stub models)
tools/                  embedding check, static check
reports/                research reports (detection plan, accuracy improvements)
docs/pipeline-outfits.md  the outfit pipeline this is built on
```
