"""
export.py — send outfits to Gemini through the async queue, then write
  out/outfits.json   [{character_id, timestamp, outfit}]  (sorted by character, time)
  out/outfits.csv    same rows, UTF-8 with BOM for Excel
  out/result.json    cast + outfit cards + status for the web UI
  out/issues.json    outfits that failed / were deferred / not visible
  out/objects.json   [{character_id, timestamp, object, make, model, colour, interaction, ...}]
  out/objects.csv    same rows
Python owns character ids and timestamps; Gemini only describes clothing, jewellery and objects.
outfits.json/csv carry a `jewellery` column (kept pieces of that outfit, "" when none).
"""
from __future__ import annotations

import asyncio
import csv
import io
import math
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .config import GeminiConfig, UserError
from .gemini import (BatchPayload, GeminiCaller, JewelleryPayload, VehiclePayload, media_request_key,
                     request_key, split_batch)
from .gemini_queue import Job, RateLimiter, run_jobs
from .records import (Candidate, CastSelection, JewelleryResponse, ObjectExportRow, OutfitExportRow,
                      OutfitGroup, OutfitResponse, VehicleResponse)
from .storage import StateStore, timestamp, write_json
from .timing import NULL, Recorder

UPLOAD_MAX_SIDE = 1536       # long side; token cost is fixed by media resolution, this saves upload bytes


# ── Text ──────────────────────────────────────────────────────────────────────

def outfit_text(resp: OutfitResponse) -> str:
    """Catalog description from Gemini; named-attribute template if it is missing."""
    if resp.catalog_description:
        return resp.catalog_description
    items = []
    for g in resp.garments:
        bits = [" ".join(g.colors[:2]), g.fabric, g.pattern, g.type]
        text = " ".join(b for b in bits if b)
        extra = [x for x in (g.work, f"{g.sleeve} sleeves" if g.sleeve else None,
                             f"{g.neckline} neckline" if g.neckline else None, g.drape_or_fit) if x]
        items.append(text + (f" with {', '.join(extra)}" if extra else ""))
    return "; ".join(items)


def character_numbers(selection: CastSelection) -> dict[str, int]:
    return {cid: n for n, cid in enumerate(selection.candidate_ids, 1)}


# ── Images ────────────────────────────────────────────────────────────────────

def load_upload(path: Path, expected_sha: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha:
        raise UserError(f"Marked frame changed on disk: {path.name}. Rebuild the wardrobe.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise UserError(f"Could not read marked frame: {path.name}")
    h, w = img.shape[:2]
    if max(h, w) <= UPLOAD_MAX_SIDE:
        return data
    s = UPLOAD_MAX_SIDE / max(h, w)
    small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes() if ok else data


HEDGE_AFTER_S = 15.0         # answered calls take 2-14 s; a request still open at 15 s has usually hung
MAX_PER_REQUEST = 3          # outfits packed into one request at most (only above the RPM cap)


def requests_needed(n_outfits: int, rpm: int) -> int:
    """One request per outfit while every outfit fits in the first minute; otherwise exactly
    `rpm` requests, with the surplus outfits paired up.

    The 60 s window cap lets `rpm` requests out at once and makes the rest wait for the
    window to reopen (19 outfits at rpm 12: requests 13-19 waited ~50 s). Pairing only the
    surplus (19 -> 7 pairs + 5 singles) keeps most outfits in their own request; a test with
    every outfit paired gave visibly shorter descriptions.
    """
    rpm = max(1, rpm)
    if n_outfits <= rpm:
        return n_outfits
    return max(rpm, math.ceil(n_outfits / MAX_PER_REQUEST))


def _outfit_images(g: OutfitGroup, root: Path, label: str | None) -> list[tuple[str, bytes]]:
    if not 1 <= len(g.images) <= 2:
        raise UserError(f"{g.id} needs one or two marked frames. Rebuild the wardrobe.")
    images = []
    for i, att in enumerate(g.images, 1):
        path = root / att.path
        if not path.is_file():
            raise UserError(f"Marked frame is missing: {att.path}")
        head = (f"OUTFIT {label} - image {i} of {len(g.images)}" if label else f"Image {att.id}")
        images.append((f"{head} | source time {timestamp(att.timestamp_ms)} | TARGET",
                       load_upload(path, att.sha256)))
    return images


def build_jobs(groups: list[OutfitGroup], candidates: list[Candidate], root: Path, model: str,
               n_requests: int | None = None) -> list[Job]:
    screen = {c.id: c.visible_ms for c in candidates}
    prio = {g.id: float(screen.get(g.cast_id, 0)) + g.images[0].score for g in groups}
    n_req = min(len(groups), n_requests or len(groups))
    # Groups arrive sorted by character then time; striding pairs outfit i with i+n_req, which
    # is usually another character, so two looks of the same person rarely share a request.
    jobs = []
    for r in range(n_req):
        members = groups[r::n_req]
        if len(members) == 1:                # same request (and cache key) as an unbatched run
            g = members[0]
            images = _outfit_images(g, root, None)
            jobs.append(Job(key=request_key(model, images), outfit_id=g.id, priority=prio[g.id], payload=images))
            continue
        labels = [chr(ord("A") + i) for i in range(len(members))]
        images = [im for g, lab in zip(members, labels) for im in _outfit_images(g, root, lab)]
        payload = BatchPayload(labels=labels, outfit_ids=[g.id for g in members], images=images)
        jobs.append(Job(key=request_key(model, images, batch=True), outfit_id="+".join(payload.outfit_ids),
                        priority=max(prio[g.id] for g in members), payload=payload))
    return jobs


def _read_checked(path: Path, expected_sha: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha:
        raise UserError(f"Crop changed on disk: {path.name}. Re-run the accessories stage.")
    return data


def build_jewellery_jobs(groups: list[OutfitGroup], crops_by_group: dict, root: Path, model: str) -> list[Job]:
    """One request per outfit: context frame (MEDIUM) + body-part crops (HIGH). Never paired."""
    from .pose import SLOT_NAMES
    jobs = []
    for g in groups:
        crops = (crops_by_group.get(g.id) or {}).get("crops") or []
        if not crops:
            continue
        att = g.images[0]
        images = [(f"Image 1: whole frame, TARGET person in the green box | source time {timestamp(att.timestamp_ms)}",
                   load_upload(root / att.path, att.sha256), "image/jpeg", "MEDIA_RESOLUTION_MEDIUM")]
        for i, c in enumerate(crops, 2):
            part = SLOT_NAMES[c["slot"]].replace("the person's ", "").removeprefix("the ")
            images.append((f"Image {i}: close-up of the TARGET person's {part} | slot {c['slot']} | "
                           f"source time {timestamp(c['ms'])}",
                           _read_checked(root / c["path"], c["sha256"]), "image/png", "MEDIA_RESOLUTION_HIGH"))
        slots = sorted({c["slot"] for c in crops}, key=lambda x: list(SLOT_NAMES).index(x))
        payload = JewelleryPayload(outfit_id=g.id, slots=slots, images=images)
        jobs.append(Job(key=media_request_key(model, payload), outfit_id=f"jewellery:{g.id}",
                        priority=-1.0, payload=payload))
    return jobs


def build_vehicle_jobs(objects: list[dict], root: Path, model: str) -> list[Job]:
    jobs = []
    for ob in objects:
        images = []
        for i, c in enumerate(ob.get("crops", []), 1):
            images.append((f"Image {i} | source time {timestamp(c['ms'])}",
                           _read_checked(root / c["path"], c["sha256"]), "image/png", "MEDIA_RESOLUTION_HIGH"))
        if not images:
            continue
        payload = VehiclePayload(object_id=ob["id"], hint=ob["hint"], images=images)
        jobs.append(Job(key=media_request_key(model, payload), outfit_id=f"object:{ob['id']}",
                        priority=-2.0 + ob.get("prominence", 0), payload=payload))
    return jobs


def outcomes_by_outfit(outcomes) -> dict[str, tuple[str, str | None, str | None]]:
    """outfit_id -> (status, OutfitResponse JSON, error), unpacking batched requests."""
    out = {}
    for o in outcomes:
        batch = o.job.payload if isinstance(o.job.payload, BatchPayload) else None
        if batch is None:
            out[o.job.outfit_id] = (o.status, o.response_json, o.error)
            continue
        parts = split_batch(o.response_json) if o.status == "ok" else {}
        for label, gid in zip(batch.labels, batch.outfit_ids):
            out[gid] = (o.status, parts.get(label), o.error) if o.status != "ok" or label in parts                 else ("failed", None, f"no answer for OUTFIT {label}")
    return out


# ── Main ──────────────────────────────────────────────────────────────────────

def describe_and_export(
    groups: list[OutfitGroup],
    candidates: list[Candidate],
    selection: CastSelection,
    gemini: GeminiConfig,
    *, root: Path, out_dir: Path, store: StateStore, rec: Recorder = NULL, video_name: str = "",
    caller=None, jewellery: dict | None = None, objects: list[dict] | None = None,
    jewellery_min_views: int = 2,
) -> tuple[Path, Path]:
    if not groups:
        raise UserError("No outfit groups to describe. Check that the cast has clearly visible clothing.")
    jobs = build_jobs(groups, candidates, root, gemini.model, requests_needed(len(groups), gemini.rpm))
    rec.count("gemini_batched_outfits", sum(len(j.payload.labels) for j in jobs if isinstance(j.payload, BatchPayload)))
    jewel_jobs = build_jewellery_jobs(groups, jewellery or {}, root, gemini.model)
    object_jobs = build_vehicle_jobs(objects or [], root, gemini.model)
    rec.count("gemini_jewellery_requests", len(jewel_jobs))
    rec.count("gemini_object_requests", len(object_jobs))
    jobs = jobs + jewel_jobs + object_jobs
    caller = caller or GeminiCaller(gemini)
    limiter = RateLimiter(gemini.rpm)

    def on_done(outcome, done, total):
        unit = "requests"
        rec.event("gemini", f"{done}/{total} {unit} ({outcome.status})", done, total)

    def on_retry(kind, wait, message=""):
        rec.count(f"gemini_retry_{kind}")
        rec.count("t_gemini_retry_wait_s", wait)
        why = " ".join(str(message).split())[:160]
        rec.event("gemini", f"retry ({kind}), waiting {wait:.1f} s" + (f": {why}" if why else ""))

    rec.event("gemini", f"Describing {len(groups)} outfits ({len(jewel_jobs)} jewellery, "
                        f"{len(object_jobs)} object request(s)) in {len(jobs)} request(s)", 0, len(jobs))
    outcomes = asyncio.run(run_jobs(
        jobs, caller, store, limiter, concurrency=gemini.concurrency, rpd=gemini.rpd,
        on_done=on_done, on_retry=on_retry, hedge_after=HEDGE_AFTER_S))
    by_key = outcomes_by_outfit(outcomes)
    rec.count("gemini_requests", sum(o.attempts for o in outcomes))
    rec.count("gemini_cached", sum(1 for o in outcomes if o.cached))
    rec.count("gemini_failed", sum(1 for o in outcomes if o.status == "failed"))
    rec.count("gemini_deferred", sum(1 for o in outcomes if o.status == "deferred"))
    rec.count("gemini_input_tokens", getattr(caller, "input_tokens", 0))
    rec.count("gemini_output_tokens", getattr(caller, "output_tokens", 0))
    for name in ("t_gemini_call_s", "t_gemini_call_max_s"):
        if hasattr(caller, name[2:]):
            rec.count(name, getattr(caller, name[2:]))

    nums = character_numbers(selection)
    cand = {c.id: c for c in candidates}
    cards, issues = [], []
    from .accessories import jewellery_text, keep_items, persistent_pieces, request_images
    jewel_by_group: dict[str, dict] = {}
    for g in groups:
        info = (jewellery or {}).get(g.id)
        if not info or not info.get("crops"):
            continue
        st, resp_json, err = by_key.get(f"jewellery:{g.id}", ("failed", None, "no result"))
        entry = {"status": st, "error": err, "slots": [], "items": [], "crops": [c["path"] for c in info["crops"]]}
        if st == "ok" and resp_json:
            resp = JewelleryResponse.model_validate_json(resp_json).model_dump()
            images = request_images(info["crops"], g.images[0].frame_index)
            entry["slots"] = resp["slots"]
            entry["all_items"] = resp["items"]
            entry["items"] = keep_items(resp, images, jewellery_min_views)
        elif st != "ok":
            issues.append({"group_id": g.id, "kind": "jewellery", "status": st, "error": err})
        jewel_by_group[g.id] = entry
    for g in groups:
        num = nums.get(g.cast_id)
        if num is None:
            continue
        att = g.images[0]
        outcome = by_key.get(g.id)          # (status, response_json, error)
        card = {
            "character_id": num, "cast_id": g.cast_id, "group_id": g.id,
            "timestamp": timestamp(att.timestamp_ms), "timestamp_ms": att.timestamp_ms,
            "image": att.path, "images": [a.path for a in g.images],
            "appearances": len(g.member_ids), "brief": "brief" in g.flags,
            "status": "pending", "description": None,
            "garments": [], "uncertain": [], "error": None,
            "jewellery": jewel_by_group.get(g.id),
            "jewellery_text": jewellery_text(jewel_by_group[g.id]["items"]) if g.id in jewel_by_group else "",
        }
        if outcome is None:
            card["status"] = "failed"; card["error"] = "no result"
        elif outcome[0] != "ok":
            card["status"], card["error"] = outcome[0], outcome[2]
        else:
            resp = OutfitResponse.model_validate_json(outcome[1])
            if not resp.target_visible or not resp.garments:
                card["status"], card["error"] = "not_visible", "Gemini could not see the target's clothing."
            else:
                card.update(status="ok", description=outfit_text(resp),
                            garments=[x.model_dump() for x in resp.garments], uncertain=resp.uncertain_aspects)
        if card["status"] != "ok":
            issues.append({"group_id": g.id, "character_id": num, "timestamp": card["timestamp"],
                           "status": card["status"], "error": card["error"]})
        cards.append(card)

    cards.sort(key=lambda c: (c["character_id"], c["timestamp_ms"]))
    rows = [OutfitExportRow(character_id=c["character_id"], timestamp=c["timestamp"],
                            outfit=c["description"], jewellery=c["jewellery_text"]).model_dump()
            for c in cards if c["status"] == "ok"]
    persistent = {}
    for cid, num in nums.items():
        items = {c["group_id"]: c["jewellery"]["items"] for c in cards
                 if c["cast_id"] == cid and c.get("jewellery") and c["jewellery"]["status"] == "ok"}
        persistent[num] = persistent_pieces(items)

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, csv_path = out_dir / "outfits.json", out_dir / "outfits.csv"
    write_json(json_path, rows)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["character_id", "timestamp", "outfit", "jewellery"])
    for r in rows:
        writer.writerow([r["character_id"], r["timestamp"], _cell(r["outfit"]), _cell(r["jewellery"])])
    csv_path.write_bytes(buf.getvalue().encode("utf-8-sig"))

    object_cards = _object_cards(objects or [], by_key, nums, issues)
    obj_rows = [ObjectExportRow(**{k: c[k] for k in ObjectExportRow.model_fields}).model_dump()
                for c in object_cards if c["status"] == "ok"]
    write_json(out_dir / "objects.json", obj_rows)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    fields = list(ObjectExportRow.model_fields)
    writer.writerow(fields)
    for r in obj_rows:
        writer.writerow([_cell(r[f]) if isinstance(r[f], str) else r[f] for f in fields])
    (out_dir / "objects.csv").write_bytes(buf.getvalue().encode("utf-8-sig"))

    write_json(out_dir / "issues.json", issues)
    write_json(out_dir / "result.json", {
        "video": video_name,
        "complete": not issues,
        "cast": [{"character_id": n, "cast_id": cid, "screen_time_s": round(cand[cid].visible_ms / 1000, 1),
                  "shots": cand[cid].shots, "portraits": cand[cid].portraits}
                 for cid, n in nums.items() if cid in cand],
        "outfits": cards,
        "persistent_jewellery": persistent,
        "objects": object_cards,
    })
    rec.event("export", f"Saved {len(rows)} outfits ({len(issues)} issue(s))", 1, 1)
    return json_path, csv_path


def _cell(text: str) -> str:
    if text and text.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + text                       # neutralise spreadsheet formulas
    return text


def _object_cards(objects: list[dict], by_key: dict, nums: dict, issues: list) -> list[dict]:
    cards = []
    for ob in objects:
        num = nums.get(ob["cast_id"])
        if num is None:
            continue
        st, resp_json, err = by_key.get(f"object:{ob['id']}", ("failed", None, "no result"))
        card = {"object_id": ob["id"], "character_id": num, "cast_id": ob["cast_id"],
                "timestamp": timestamp(ob["first_ms"]), "timestamp_ms": ob["first_ms"],
                "object": ob["class"], "interaction": ob["interaction"], "prominence": ob["prominence"],
                "screen_time_s": round(ob["visible_ms"] / 1000, 1), "crops": [c["path"] for c in ob.get("crops", [])],
                "make": "", "model": "", "colour": "", "description": "", "evidence": "",
                "status": st, "error": err}
        if st == "ok" and resp_json:
            r = VehicleResponse.model_validate_json(resp_json)
            if not r.object_visible:
                card["status"], card["error"] = "not_visible", "Gemini could not see the object."
            else:
                card.update(object=r.object_type if r.object_type != "other" else ob["class"],
                            make=r.make or "", model=r.model or "", colour=r.colour,
                            description=r.description, evidence=r.evidence)
        if card["status"] != "ok":
            issues.append({"object_id": ob["id"], "kind": "object", "character_id": num,
                           "timestamp": card["timestamp"], "status": card["status"], "error": card["error"]})
        cards.append(card)
    cards.sort(key=lambda c: (c["character_id"], -c["prominence"]))
    return cards
