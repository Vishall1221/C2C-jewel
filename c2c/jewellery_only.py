"""
jewellery_only.py — `python -m c2c jewellery`: the jewellery worn by EVERY recurring character,
nothing else (no outfit descriptions, no objects).

    scan + face clusters (cached)  ->  characters on screen >= JEWELLERY_MIN_SCREEN_S
    -> looks (wardrobe outfit groups for those characters)
    -> body-part crops (accessories stage: re-decode, RTMW pose, OWLv2 score per crop)
    -> ONE Gemini request per look  [-> optional second look per character]
    -> keep rule (precision gate)  -> pieces per character  -> out/jewellery-<variant>/jewellery.json

Precision first: a piece is reported only when it passes the keep rule (default: seen in >= 2
different frames, or once and confirmed by the OWLv2 verifier).  Watches, threads, hair
accessories, fabric work ... are not jewellery here.

Gemini efficiency: no hedged duplicates, one repair retry, every answer cached in state.sqlite
(a rerun or a variant whose requests are unchanged sends nothing), and a hard cap on new
requests per run (JEWELLERY_MAX_REQUESTS).

Variants (test bench): `--variant NAME` from VARIANTS and/or `--set key=value,...`.  Each variant
writes its own folder out/jewellery-<label>/ with jewellery.json (the deliverable) and looks.json
(every request, answer, crop and verifier score: `evaluate --jewellery` re-scores keep rules from
it without new requests).
"""
from __future__ import annotations

import asyncio
import hashlib
import time
from collections import defaultdict
from pathlib import Path

from .accessories import (KEEP_RULES, NOT_JEWELLERY, SLOT_LABEL, keep_items, merge_pieces,
                          request_images)
from .config import UserError
from .export import _read_checked, load_upload
from .gemini import GeminiCaller, JewelleryPayload, RecheckPayload, media_request_key
from .gemini_queue import Job, RateLimiter, run_jobs
from .records import CastSelection, JewelleryResponse, RecheckResponse, StrictJewelleryResponse
from .storage import read_json, timestamp, write_json
from .timing import Recorder

JEWELLERY_ONLY_VERSION = 1
MIN_FACE_PX = 60           # a look whose best face is smaller than this gets no request
RESERVE_PER_SLOT = 2       # extra crops per slot kept for the second look and the label tool
MAX_RECHECK_IMAGES = 14
RECHECK_IMAGES_PER_ITEM = 3

# Default (2026-12-02): image diet + keep rule v2 + clear-picture floor.  Every value can be set in
# config.toml ([jewellery] JEWELLERY_<NAME>, see configure()).
BASE = {"prompt": "v1", "views": 8, "images": "diet", "pixels": "redecode", "recheck": False,
        "keep": "v2", "verify_tau": 0.20, "min_conf": 0.0,
        "context_res": "medium", "thinking": "high", "ear_res": "high", "min_piece_quality": 0.3}
PAID = ("prompt", "views", "images", "pixels", "recheck", "context_res", "thinking", "ear_res")
CHOICES = {"prompt": ("v1", "v2"), "images": ("crops+context", "context", "crops", "gated", "diet"),
           "pixels": ("redecode", "cached"), "keep": KEEP_RULES, "context_res": ("medium", "low"),
           "thinking": ("high", "low"), "ear_res": ("high", "ultra")}
VARIANTS = {
    "default": {},                                                    # diet + keep rule v2
    "baseline": {"images": "crops+context", "keep": "frames2_or_verifier"},   # the first build
    "keep-v2": {"images": "crops+context"},                           # first build, keep rule v2
    "diet": {"keep": "frames2_or_verifier"},                          # diet, first keep rule
    "prompt-v2": {"prompt": "v2"},          # E4
    "context-only": {"images": "context"},  # E5
    "crops-only": {"images": "crops"},
    "gated": {"images": "gated"},
    "views-4": {"views": 4},                # E6
    "views-12": {"views": 12},
    "cached-pixels": {"pixels": "cached"},  # E7
    "recheck": {"recheck": True},           # E8
    "diet-low-context": {"context_res": "low"},
    "diet-thinking-low": {"thinking": "low"},
    "diet-ultra-ears": {"ear_res": "ultra"},
}

# config.toml [jewellery] keys -> variant settings (BASE) and module constants
TUNING_SETTINGS = {f"JEWELLERY_{k.upper()}": k for k in BASE}
TUNING_CONSTANTS = {"JEWELLERY_MIN_FACE_PX": ("MIN_FACE_PX", int), "JEWELLERY_RESERVE_PER_SLOT": ("RESERVE_PER_SLOT", int),
                    "JEWELLERY_DIET_MIN_QUALITY": ("DIET_MIN_QUALITY", float),
                    "JEWELLERY_GARMENT_MAX": ("GARMENT_MAX", float)}


def configure(tuning: dict) -> dict:
    """Apply config.toml's [jewellery] thresholds; -> the default variant settings."""
    global MIN_FACE_PX, RESERVE_PER_SLOT, DIET_MIN_QUALITY
    base = dict(BASE)
    for key, raw in (tuning or {}).items():
        if key in TUNING_SETTINGS:
            base[TUNING_SETTINGS[key]] = _value(TUNING_SETTINGS[key], str(raw))
        elif key in TUNING_CONSTANTS:
            name, cast = TUNING_CONSTANTS[key]
            try:
                value = cast(raw)
            except ValueError as exc:
                raise UserError(f"{key} must be a number.") from exc
            if name == "GARMENT_MAX":
                from . import verify
                verify.GARMENT_MAX = value
            elif name == "MIN_FACE_PX":
                MIN_FACE_PX = value
            elif name == "RESERVE_PER_SLOT":
                RESERVE_PER_SLOT = value
            else:
                DIET_MIN_QUALITY = value
    return base

# Image diet: ~13 crops -> at most 11 (usually 8-9). Left and right ear / hand count as one body
# part; two crops only where a second moment matters (preferably from another shot, so keep rule
# v2 can count two shots); crops of poor quality are not sent at all.  Forehead gets 2: with one
# crop the ad lost a maang tikka that only one of its frames showed clearly.
DIET_BUDGET = {"ear": 2, "neck": 2, "hand": 2, "forehead": 2, "nose": 1, "waist": 1, "ankle": 1}
DIET_MIN_QUALITY = 0.3

PART = {"ear_l": "left ear", "ear_r": "right ear", "nose": "nose", "forehead": "forehead and hair parting",
        "neck": "neck and chest", "hand_l": "left wrist and hand", "hand_r": "right wrist and hand",
        "waist": "waist", "ankle_l": "left ankle and foot", "ankle_r": "right ankle and foot"}


# ── variants ──────────────────────────────────────────────────────────────────

def _value(key: str, raw: str):
    if key == "views":
        v = int(raw)
        if not 1 <= v <= 20:
            raise UserError("views must be 1-20")
        return v
    if key in ("verify_tau", "min_conf", "min_piece_quality"):
        return float(raw)
    if key == "recheck":
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if key in CHOICES:
        if raw not in CHOICES[key]:
            raise UserError(f"{key} must be one of {', '.join(CHOICES[key])}")
        return raw
    raise UserError(f"Unknown variant setting {key!r}. Known: {', '.join(BASE)}")


def resolve_variant(name: str = "default", overrides: str | None = None, base: dict | None = None) -> tuple[str, dict]:
    """-> (label used for the output folder, full settings)."""
    if name not in VARIANTS:
        raise UserError(f"Unknown variant {name!r}. Known: {', '.join(VARIANTS)}")
    settings = {**(base or BASE), **VARIANTS[name]}
    label = name
    if overrides:
        parts = []
        for pair in overrides.split(","):
            if not pair.strip():
                continue
            if "=" not in pair:
                raise UserError(f"--set expects key=value pairs, got {pair!r}")
            k, v = (x.strip() for x in pair.split("=", 1))
            settings[k] = _value(k, v)
            parts.append(f"{k}-{v}")
        if parts:
            label = f"{name}+" + "+".join(parts)
    return label.replace("=", "-").replace("/", "-"), settings


# ── characters and looks ──────────────────────────────────────────────────────

SHORT_VIDEO_SHARE = 0.05   # in a short video (an ad), 5 % of its length is enough screen time


def min_screen_ms(min_screen_s: float, duration_ms: int) -> float:
    """JEWELLERY_MIN_SCREEN_S, lowered for short videos: a 1-minute ad cuts every few seconds,
    so its main people are on screen for ~4 s (10-min clip: 5 s; 1-min ad: 2.9 s)."""
    return min(min_screen_s * 1000, SHORT_VIDEO_SHARE * duration_ms) if duration_ms else min_screen_s * 1000


def characters(candidates, min_ms: float) -> list:
    keep = [c for c in candidates if c.visible_ms >= min_ms]
    return sorted(keep, key=lambda c: -c.visible_ms)


def _rows(views: dict) -> dict:
    rows = {r["id"]: r for r in views.get("rows", [])}
    for dups in views.get("duplicates", {}).values():
        for r in dups:
            rows.setdefault(r["id"], r)
    return rows


def look_span(g, rows: dict) -> tuple[int, int]:
    ms = [rows[v]["ms"] for v in g.member_ids if v in rows] or [g.images[0].timestamp_ms]
    return min(ms), max(ms)


# Views the wardrobe rejected for CLOTHING reasons still show the person's face (and jewellery):
# a face close-up is "Mostly face" for outfits but the best view of earrings and necklaces.
CLOSEUP_REASONS = ("Mostly face", "Insufficient clothing detail", "Outfit seen too briefly",
                   "Another person in front blocks the outfit", "Clothing is blurred or poorly exposed")
CLOSEUP_JOIN_MS = 2000      # a rejected view this close to a look's time span joins that look
CLOSEUP_GAP_MS = 8000       # other rejected views of one character within this gap form one look


def closeup_looks(groups: list, spans: dict[str, tuple[int, int]], rejected: list[dict], cast_ids: set[str],
                  *, render) -> tuple[list, list[dict]]:
    """-> (looks, extra view rows).  Looks = the wardrobe groups, those with rejected close-up views
    inside their time span extended with them (new id, same marked frame), plus new close-up looks
    for the remaining views (one per character and run of views <= CLOSEUP_GAP_MS apart).
    spans: group id -> (first ms, last ms).  render(row) -> Attachment (TARGET frame) or None."""
    from .records import OutfitGroup
    from .storage import fingerprint
    known = {m for g in groups for m in g.member_ids}
    extra = sorted((r for r in rejected if r.get("cast") in cast_ids and r["id"] not in known
                    and str(r.get("reason", "")).startswith(CLOSEUP_REASONS)), key=lambda r: r["ms"])
    if not extra:
        return groups, []
    added: dict[str, list[str]] = {}
    pending: dict[str, list[dict]] = {}
    for r in extra:
        home = next((g for g in groups if g.cast_id == r["cast"]
                     and spans[g.id][0] - CLOSEUP_JOIN_MS <= r["ms"] <= spans[g.id][1] + CLOSEUP_JOIN_MS), None)
        if home is not None:
            added.setdefault(home.id, []).append(r["id"])
        else:
            pending.setdefault(r["cast"], []).append(r)
    out = []
    for g in groups:
        ids = added.get(g.id)
        out.append(g if not ids else OutfitGroup(
            id=f"{g.id}-x{fingerprint(ids)[:6]}", cast_id=g.cast_id, member_ids=g.member_ids + ids,
            images=g.images, flags=g.flags + ["closeups"]))
    for cid, rows in pending.items():
        runs: list[list[dict]] = [[rows[0]]]
        for r in rows[1:]:
            if r["ms"] - runs[-1][-1]["ms"] > CLOSEUP_GAP_MS:
                runs.append([])
            runs[-1].append(r)
        for run_rows in runs:
            best = max(run_rows, key=lambda x: (x.get("box_frac", 0.0), -x["ms"]))
            att = render(best)
            if att is not None:
                ids = [x["id"] for x in run_rows]
                out.append(OutfitGroup(id=f"closeup-{fingerprint(cid, ids)[:12]}", cast_id=cid,
                                       member_ids=ids, images=[att], flags=["closeup"]))
    return out, extra


def render_target(run_root: Path, frames_dir: Path, out_dir: Path):
    """row -> Attachment: the frame with the TARGET outline, like the wardrobe's marked frames."""
    from hashlib import sha256
    import cv2
    from .clothing import draw_target_outline
    from .records import Attachment
    from .video import frame_path

    def render(row: dict):
        img = cv2.imread(str(frame_path(frames_dir, row["frame"])))
        if img is None:
            return None
        ok, buf = cv2.imencode(".jpg", draw_target_outline(img, row["box"]), [cv2.IMWRITE_JPEG_QUALITY, 94])
        if not ok:
            return None
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / f"{row['id']}.jpg"
        data = buf.tobytes()
        dest.write_bytes(data)
        return Attachment(id=f"target-{row['id']}", frame_index=row["frame"], timestamp_ms=row["ms"],
                          path=dest.relative_to(run_root).as_posix(), score=float(row.get("quality", 0.5)),
                          sha256=sha256(data).hexdigest())
    return render


# ── requests ──────────────────────────────────────────────────────────────────

def _family(slot: str) -> str:
    return slot.split("_")[0]


def gated_crops(crops: list[dict], tau: float) -> list[dict]:
    """Crops of the body parts where the verifier fired on at least one crop."""
    from .verify import confirmed
    fams = {_family(c["slot"]) for c in crops
            if confirmed(c.get("verifier_score", 0.0), c.get("verifier_decoy", 0.0), tau)}
    return [c for c in crops if _family(c["slot"]) in fams]


def shot_lookup(timeline: dict):
    """frame index -> shot id (shots are [id, first frame, end frame) in the timeline)."""
    import bisect
    shots = sorted((int(a), int(b), sid) for sid, a, b in (timeline or {}).get("shots", []))
    starts = [a for a, _, _ in shots]

    def shot_of(frame: int) -> str:
        i = bisect.bisect_right(starts, frame) - 1
        return shots[i][2] if i >= 0 and frame < shots[i][1] else ""
    return shot_of


def diet_crops(crops: list[dict], shot_of=None) -> list[dict]:
    """Best crop per body part (left/right merged), a second one from another shot (else another
    frame) for ears, neck and hands. Input: the look's crops + reserve crops."""
    from .pose import SLOTS
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for c in crops:
        if c.get("quality", 0.0) >= DIET_MIN_QUALITY:
            by_fam[_family(c["slot"])].append(c)

    def shot(c):
        return c.get("shot") or (shot_of(c["frame"]) if shot_of else "") or f"frame-{c['frame']}"
    out = []
    for fam, cands in by_fam.items():
        # crop quality saturates at 1.0 for half the crops: the verifier's jewellery score breaks
        # the tie, so the crop that actually shows the piece is sent
        cands.sort(key=lambda c: -(min(1.0, c["quality"]) + 0.5 * c.get("verifier_score", 0.0)))
        picked = [cands[0]]
        if DIET_BUDGET.get(fam, 1) > 1:
            other = next((c for c in cands[1:] if shot(c) != shot(picked[0])), None) or \
                next((c for c in cands[1:] if c["frame"] != picked[0]["frame"]), None)
            if other is not None:
                picked.append(other)
        out.extend(picked)
    return sorted(out, key=lambda c: (SLOTS.index(c["slot"]), -c["quality"]))


def build_look_request(g, info: dict, root: Path, model: str, settings: dict, repeat: int = 0, shot_of=None):
    """-> (Job, image map) or (None, reason) when nothing is worth sending for this look."""
    from .pose import SLOT_NAMES
    crops = (info or {}).get("crops") or []
    if not crops:
        return None, "no usable views (face too small or body parts not found)"
    mode = settings["images"]
    if mode == "context":
        ctx, sent = list(g.images), []
    elif mode == "crops":
        ctx, sent = [], crops
    elif mode == "gated":
        ctx, sent = [g.images[0]], gated_crops(crops, settings["verify_tau"])
        if not sent:
            return None, "verifier found nothing on any body part"
    elif mode == "diet":
        ctx, sent = [g.images[0]], diet_crops(crops + ((info or {}).get("reserve") or []), shot_of)
        if not sent:
            return None, "no crop good enough to send"
    else:
        ctx, sent = [g.images[0]], crops
    strict = settings["prompt"] == "v2"
    images = []
    ctx_res = ("MEDIA_RESOLUTION_HIGH" if mode == "context" else
               "MEDIA_RESOLUTION_LOW" if settings["context_res"] == "low" else "MEDIA_RESOLUTION_MEDIUM")
    for att in ctx:
        n = len(images) + 1
        images.append((f"Image {n}: whole frame, TARGET person in the green box | source time "
                       f"{timestamp(att.timestamp_ms)}", load_upload(root / att.path, att.sha256),
                       "image/jpeg", ctx_res))
    for c in sent:
        n = len(images) + 1
        if strict:
            part = PART[c["slot"]]
        else:              # v1 keeps the exact captions of the full pipeline (cached answers stay valid)
            part = SLOT_NAMES[c["slot"]].replace("the person's ", "").removeprefix("the ")
        note = " (this request has no whole-frame image: every image shows the TARGET person)" if not ctx and n == 1 else ""
        res = ("MEDIA_RESOLUTION_ULTRA_HIGH" if settings["ear_res"] == "ultra" and _family(c["slot"]) in ("ear", "nose")
               else "MEDIA_RESOLUTION_HIGH")
        images.append((f"Image {n}: close-up of the TARGET person's {part} | slot {c['slot']} | "
                       f"source time {timestamp(c['ms'])}{note}",
                       _read_checked(root / c["path"], c["sha256"]), "image/png", res))
    from .pose import SLOTS
    slots = sorted({c["slot"] for c in (sent if mode == "diet" else crops)}, key=SLOTS.index)
    payload = JewelleryPayload(outfit_id=g.id, slots=slots, images=images, prompt=settings["prompt"],
                               thinking=settings["thinking"].upper())
    key = media_request_key(model, payload)
    if repeat:
        key = hashlib.sha1(f"{key}|repeat{repeat}".encode()).hexdigest()
    job = Job(key=key, outfit_id=f"jewellery:{g.id}", priority=-1.0, payload=payload)
    meta = request_images(sent, context_frames=[a.frame_index for a in ctx])
    if shot_of is not None:
        for im in meta:
            im["shot"] = (im.get("crop") or {}).get("shot") or shot_of(im["frame"])
    return job, meta


def recheck_questions(looks: list[dict], settings: dict) -> list[dict]:
    """Items Gemini listed that the keep rule dropped, with reserve crops from other frames."""
    out = []
    for lk in looks:
        if lk["status"] != "ok":
            continue
        kept_idx = {it["idx"] for it in lk["kept"]}
        for it in keep_items({"items": lk["items"]}, lk["images"], 1, settings["verify_tau"], "gemini",
                             settings["min_conf"], NOT_JEWELLERY):
            if it["idx"] in kept_idx:
                continue
            seen = set(it["frames"])
            fam = _family(it["slot"])
            fresh = [c for c in lk["reserve"] + lk["crops"]
                     if _family(c["slot"]) == fam and c["frame"] not in seen]
            uniq, frames = [], set()
            for c in fresh:
                if c["frame"] not in frames:
                    frames.add(c["frame"])
                    uniq.append(c)
            if uniq:
                out.append({"look": lk["id"], "idx": it["idx"], "item": it,
                            "crops": uniq[:RECHECK_IMAGES_PER_ITEM]})
    return out


def build_recheck_jobs(cast_id: str, questions: list[dict], root: Path, model: str, repeat: int = 0):
    """One request per character (split only when the images would not fit)."""
    jobs, chunk, n_img = [], [], 0
    chunks = []
    for q in questions:
        if chunk and n_img + len(q["crops"]) > MAX_RECHECK_IMAGES:
            chunks.append(chunk)
            chunk, n_img = [], 0
        chunk.append(q)
        n_img += len(q["crops"])
    if chunk:
        chunks.append(chunk)
    for k, chunk in enumerate(chunks):
        images, qs, refs = [], [], {}
        for qn, q in enumerate(chunk, 1):
            nums = []
            for c in q["crops"]:
                images.append((f"Image {len(images) + 1}: close-up of the TARGET person's {PART[c['slot']]} | "
                               f"source time {timestamp(c['ms'])}",
                               _read_checked(root / c["path"], c["sha256"]), "image/png", "MEDIA_RESOLUTION_HIGH"))
                nums.append(len(images))
                refs[len(images)] = c["frame"]
            it = q["item"]
            qs.append((qn, SLOT_LABEL[it["slot"]], it["description"], it["type"], nums))
            q["question"], q["images"] = qn, nums
        payload = RecheckPayload(character=cast_id, questions=qs, images=images)
        key = media_request_key(model, payload)
        if repeat:
            key = hashlib.sha1(f"{key}|repeat{repeat}".encode()).hexdigest()
        jobs.append((Job(key=key, outfit_id=f"recheck:{cast_id}:{k}", priority=-2.0, payload=payload), chunk, refs))
    return jobs


def send(jobs: list[Job], run, rec: Recorder, cap: int) -> dict[str, object]:
    """Run jobs through the cached queue (no hedging, one repair retry). -> key -> Outcome."""
    if not jobs:
        return {}
    new = [j for j in jobs if run.store.get_response(j.key) is None]
    if len(new) > cap:
        raise UserError(f"This run would send {len(new)} new Gemini requests (cap {cap}). "
                        f"Raise JEWELLERY_MAX_REQUESTS in .env if that is intended.")
    g = run.config.gemini
    caller = GeminiCaller(g)

    def on_done(outcome, done, total):
        rec.event("gemini", f"{done}/{total} requests ({outcome.status}{', cached' if outcome.cached else ''})",
                  done, total)

    def on_retry(kind, wait, message=""):
        rec.count(f"gemini_retry_{kind}")
        why = " ".join(str(message).split())[:160]
        rec.event("gemini", f"retry ({kind}), waiting {wait:.1f} s" + (f": {why}" if why else ""))

    rec.event("gemini", f"{len(jobs)} request(s), {len(new)} not cached", 0, len(jobs))
    outcomes = asyncio.run(run_jobs(jobs, caller, run.store, RateLimiter(g.rpm), concurrency=g.concurrency,
                                    rpd=g.rpd, repair_retries=1, on_done=on_done, on_retry=on_retry,
                                    hedge_after=None))
    rec.count("gemini_requests", sum(o.attempts for o in outcomes))
    rec.count("gemini_cached", sum(1 for o in outcomes if o.cached))
    rec.count("gemini_failed", sum(1 for o in outcomes if o.status != "ok"))
    rec.count("gemini_input_tokens", caller.input_tokens)
    rec.count("gemini_output_tokens", caller.output_tokens)
    return {o.job.key: o for o in outcomes}


# ── main ──────────────────────────────────────────────────────────────────────

def _item_out(it: dict) -> dict:
    return {k: it[k] for k in ("type", "slot", "metal_colour", "style_look", "stones_or_colours",
                               "description", "seen_in", "confidence", "evidence") if k in it}


def apply_keep(lk: dict, settings: dict) -> list[dict]:
    """Keep rule + second-look rescues + clear-picture floor for one look (pure: used by the run
    and by evaluate)."""
    if lk["status"] != "ok":
        return []
    kept = _keep_rule(lk, settings)
    floor = settings.get("min_piece_quality", 0.0)
    quality = lk.get("item_quality")
    if floor and quality is not None:
        # a piece whose best picture is blurry / tiny / not found again is not reported:
        # blurry evidence is where the false pieces come from (precision first)
        kept = [it for it in kept if quality.get(str(it["idx"]), 0.0) >= floor]
    return kept


def _keep_rule(lk: dict, settings: dict) -> list[dict]:
    kept = keep_items({"items": lk["items"]}, lk["images"], 2, settings["verify_tau"], settings["keep"],
                      settings["min_conf"], NOT_JEWELLERY)
    have = {it["idx"] for it in kept}
    for idx, rc in (lk.get("recheck") or {}).items():
        idx = int(idx)
        if rc["status"] == "yes" and idx not in have and 0 <= idx < len(lk["items"]):
            it = lk["items"][idx]
            if it["type"] in NOT_JEWELLERY or it.get("confidence", 1.0) < settings["min_conf"]:
                continue
            frames = sorted(set(rc["first_frames"]) | set(rc["frames"]))
            kept.append({**it, "views": len(frames), "frames": frames, "verified": False, "rechecked": True})
    return kept


def run_jewellery(run, variant: str = "default", overrides: str | None = None, repeat: int = 0) -> Path:
    label, settings = resolve_variant(variant, overrides, configure(run.config.pipeline.jewellery_tuning))
    if repeat:
        label += f"+repeat{repeat}"
    out_dir = run.out / f"jewellery-{label}"
    rec = Recorder(out_dir)
    run.rec = rec
    started = time.perf_counter()
    p = run.config.pipeline
    prepared = run.prepare()
    floor = min_screen_ms(p.jewellery_min_screen_s, prepared.duration_ms)
    chars = characters(prepared.candidates, floor)
    if not chars:
        raise UserError("No character is on screen long enough. Lower JEWELLERY_MIN_SCREEN_S.")
    rec.event("jewellery", f"{len(chars)} character(s) on screen >= {floor / 1000:.1f} s")
    selection = CastSelection(candidate_ids=[c.id for c in chars])
    groups = run.wardrobe(prepared, selection)
    wkey = run.wardrobe_key(selection)
    wdir = run.root / f"wardrobe-{wkey}"
    rows = _rows(read_json(wdir / "views.json") or {})
    spans = {g.id: look_span(g, rows) for g in groups}
    rejected = read_json(run.state_dir / f"wardrobe-{wkey}-rejected.json") or []
    groups, extra = closeup_looks(groups, spans, rejected, set(selection.candidate_ids),
                                  render=render_target(run.root, run.frames, run.root / f"jewellery-closeups-{wkey}"))
    rows.update({r["id"]: r for r in extra})
    extra_ids = {r["id"] for r in extra}
    rec.count("closeup_views", len(extra))
    rec.count("closeup_looks", sum(1 for g in groups if "closeup" in g.flags))
    crops = run.accessories(selection, groups, n_views=settings["views"], cached_pixels=settings["pixels"] == "cached",
                            min_face_px=MIN_FACE_PX, reserve=RESERVE_PER_SLOT, force=True, extra_rows=extra)
    timeline = read_json(run.state_dir / "timeline.json") or {}
    times_ms = timeline.get("times_ms", [])
    shot_of = shot_lookup(timeline)
    model = run.config.gemini.model

    looks: list[dict] = []
    jobs: list[Job] = []
    for g in groups:
        start, end = look_span(g, rows)
        info = crops.get(g.id) or {}
        # label key: first view of the ORIGINAL outfit group (close-up views added later must not move it)
        base = [m for m in g.member_ids if m not in extra_ids] or list(g.member_ids)
        lk = {"id": g.id, "anchor": sorted(base)[0], "cast_id": g.cast_id, "start_ms": start,
              "end_ms": end, "status": "skipped", "reason": "", "slots": [], "items": [], "images": [],
              "crops": info.get("crops", []), "reserve": info.get("reserve", []), "context": [a.path for a in g.images]}
        job, meta = build_look_request(g, info, run.root, model, settings, repeat, shot_of)
        if job is None:
            lk["reason"] = meta
        else:
            lk["job"], lk["images"] = job, meta
            jobs.append(job)
        looks.append(lk)
    rec.count("jewellery_looks", len(looks))
    rec.count("jewellery_requests_planned", len(jobs))
    with rec.stage("gemini"):
        outcomes = send(jobs, run, rec, p.jewellery_max_requests)
    for lk in looks:
        job = lk.pop("job", None)
        if job is None:
            continue
        o = outcomes[job.key]
        lk["request_key"] = job.key
        if o.status != "ok":
            lk["status"], lk["reason"] = o.status, o.error or ""
            continue
        schema = StrictJewelleryResponse if settings["prompt"] == "v2" else JewelleryResponse
        resp = schema.model_validate_json(o.response_json).model_dump()
        lk["status"], lk["slots"] = "ok", resp["slots"]
        lk["target_visible"] = resp["target_visible"]
        lk["items"] = [{**it, "idx": i} for i, it in enumerate(resp["items"])]
        lk["kept"] = apply_keep(lk, settings)

    if settings["recheck"]:
        by_char: dict[str, list[dict]] = defaultdict(list)
        for lk in looks:
            by_char[lk["cast_id"]].append(lk)
        rjobs = []
        for cid, lks in by_char.items():
            qs = recheck_questions(lks, settings)
            rjobs += build_recheck_jobs(cid, qs, run.root, model, repeat) if qs else []
        rec.count("recheck_requests_planned", len(rjobs))
        with rec.stage("recheck"):
            routs = send([j for j, *_ in rjobs], run, rec, p.jewellery_max_requests)
        look_of = {lk["id"]: lk for lk in looks}
        for job, chunk, refs in rjobs:
            o = routs[job.key]
            answers = {}
            if o.status == "ok":
                answers = {a["question"]: a for a in RecheckResponse.model_validate_json(o.response_json).model_dump()["answers"]}
            for q in chunk:
                a = answers.get(q["question"])
                lk = look_of[q["look"]]
                lk.setdefault("recheck", {})[str(q["idx"])] = {
                    "status": a["status"] if a else o.status, "reason": (a or {}).get("reason", o.error or ""),
                    "frames": sorted({refs[n] for n in (a or {}).get("seen_in", []) if n in refs}),
                    "first_frames": q["item"]["frames"], "asked_frames": [c["frame"] for c in q["crops"]]}
            for lk in {id(look_of[q["look"]]): look_of[q["look"]] for q in chunk}.values():
                lk["kept"] = apply_keep(lk, settings)

    def ts(ms):
        return timestamp(ms)[:8]

    chars_out, to_embed = [], []
    for num, c in enumerate(chars, 1):
        lks = [lk for lk in looks if lk["cast_id"] == c.id]
        pieces = merge_pieces([{"id": lk["id"], "start_ms": lk["start_ms"], "end_ms": lk["end_ms"],
                                "items": lk.get("kept", [])} for lk in lks])
        jewels = []
        for k, pc in enumerate(pieces, 1):
            it = pc["item"]
            jewels.append({
                "piece_id": f"c{num}-j{k}", "type": it["type"], "body_part": SLOT_LABEL[it["slot"]],
                "description": it["description"], "metal_colour": it["metal_colour"], "style_look": it["style_look"],
                "stones_or_colours": it.get("stones_or_colours", []),
                "appearances": [{"start": ts(a["start_ms"]), "end": ts(a["end_ms"]),
                                 "evidence_times": [ts(times_ms[f]) if f < len(times_ms) else str(f)
                                                    for f in a["evidence_frames"]]} for a in pc["appearances"]],
                "evidence": {"frames": max(a["views"] for a in pc["appearances"]),
                             "verifier": any(a["verified"] for a in pc["appearances"]),
                             "second_look": bool(it.get("rechecked")), "confidence": it.get("confidence")}})
            to_embed.append({"piece_id": jewels[-1]["piece_id"], "character_id": num, "piece": pc, "out": jewels[-1]})
        checked = []
        for lk in sorted(lks, key=lambda x: x["start_ms"]):
            seen = sorted({SLOT_LABEL[a["slot"]] for a in lk["slots"] if a["status"] in ("yes", "no")})
            checked.append({"start": ts(lk["start_ms"]), "end": ts(lk["end_ms"]), "status": lk["status"],
                            "body_parts_seen": seen, **({"note": lk["reason"]} if lk["reason"] else {})})
        chars_out.append({"character_id": num, "cluster": c.id, "screen_time_s": round(c.visible_ms / 1000),
                          "portrait": c.portraits[0] if c.portraits else None,
                          "jewellery": jewels, "looks_checked": checked})

    if to_embed:
        with rec.stage("embeddings"):
            emb = embed_best_frames(run, to_embed, looks, out_dir, times_ms)
        # clear-picture floor: pieces whose best picture scores below min_piece_quality are dropped
        look_of = {lk["id"]: lk for lk in looks}
        quality = {r["piece_id"]: r["quality"] for r in emb["pieces"]}
        for t in to_embed:
            q = quality.get(t["piece_id"], 0.0)
            t["out"]["picture_quality"] = q
            for app in t["piece"]["appearances"]:
                iq = look_of[app["look"]].setdefault("item_quality", {})
                for idx in app.get("items", []):
                    iq[str(idx)] = max(q, iq.get(str(idx), 0.0))
        for lk in looks:
            if lk["status"] == "ok":
                lk.setdefault("item_quality", {})
                lk["kept"] = apply_keep(lk, settings)
        floor = settings["min_piece_quality"]
        low = {t["piece_id"] for t in to_embed if t["out"]["picture_quality"] < floor}
        dropped = []
        for c in chars_out:
            dropped += [{"character_id": c["character_id"], "piece_id": j["piece_id"], "description": j["description"],
                         "picture_quality": j["picture_quality"]} for j in c["jewellery"] if j["piece_id"] in low]
            c["jewellery"] = [j for j in c["jewellery"] if j["piece_id"] not in low]
        emb["pieces"] = [r for r in emb["pieces"] if r["piece_id"] not in low]
        emb["dropped_low_quality"] = sorted(low)
        write_json(out_dir / "jewellery_embeddings.json", emb)
        rec.count("pieces_dropped_blurry", len(dropped))

    gem = {k: int(sum(st.get(k, 0) for st in rec.counters.values()))
           for k in ("gemini_requests", "gemini_cached", "gemini_failed", "gemini_input_tokens", "gemini_output_tokens")}
    result = {"video": run.source.name, "variant": label, "settings": settings,
              "version": JEWELLERY_ONLY_VERSION, "characters": chars_out, "gemini": gem,
              "dropped_blurry": dropped if to_embed else [],
              "elapsed_s": round(time.perf_counter() - started, 1)}
    path = out_dir / "jewellery.json"
    write_json(path, result)
    for lk in looks:
        lk.pop("job", None)
    write_json(out_dir / "looks.json", {"variant": label, "settings": settings, "looks": looks,
                                        "characters": [c.id for c in chars]})
    rec.note("variant", label)
    rec.save()
    n_pieces = sum(len(c["jewellery"]) for c in chars_out)
    rec.event("jewellery", f"{n_pieces} piece(s) for {len(chars_out)} character(s) -> {path}", status="complete")
    return path


def embed_best_frames(run, to_embed: list[dict], looks: list[dict], out_dir: Path, times_ms: list[int]) -> dict:
    """Best frame per piece -> tight PNG + one Marqo-FashionSigLIP vector (piece_embed.py)."""
    from .fashion import FashionEncoder
    from .piece_embed import embed_pieces
    from .verify import JewelleryVerifier
    from .vision import pick_device
    device = pick_device(run.config.pipeline.device)
    verifier = JewelleryVerifier(run.config.pipeline.verifier if run.config.pipeline.verifier != "off"
                                 else "owlv2-base", device)
    encoder = FashionEncoder(device=device)
    return embed_pieces(to_embed, looks, run.root, out_dir, times_ms, locator=verifier.locate, encoder=encoder)
