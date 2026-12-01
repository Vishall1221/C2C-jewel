"""
pipeline.py — `Run`: one video, one folder, cached stages.

    output/<video-stem>-<video_key>/
        manifest.json        which video / settings produced this folder
        state.sqlite         stage completion keys + Gemini response cache (WAL)
        state/               scan.json, prepared.json, tracking_frames.json, timeline.json,
                             faces.npz + face_tracks.json + face_portraits/ (face store),
                             selection.json, wardrobe-<key>.json
        frames/              f<idx>.jpg   one full-res JPEG per sampled frame
        characters/          cast face photos
        wardrobe-<key>/      filtered_frames/ (TARGET-marked frames sent to Gemini)
        accessories-<key>/   slots.json + crops/<outfit>/*.png (jewellery body-part crops)
        objects-<key>/       objects.json + crops/ (car / motorcycle / bicycle / handbag / phone)
        out/                 outfits.json, outfits.csv, result.json, issues.json,
                             timings.json, progress.jsonl

Every stage key includes its upstream key, so changing a setting invalidates
exactly the stages that depend on it and nothing else.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from .config import OUTPUT_DIR, UserError
from .records import CastSelection, OutfitGroup, Prepared
from .storage import StateStore, fingerprint, read_json, run_root, video_key, write_json
from .timing import Recorder

PIPELINE_VERSION = 3
WARDROBE_VERSION = 6   # 6: V2 per-frame face check + group linking (5: tiny wide-shot views cannot start an outfit)
MIN_CAST_VISIBLE_MS = 2000       # ignore faces seen for less than this when auto-selecting


def _preload_wardrobe_imports() -> None:
    """Import transformers / LiteRT on a background thread while the scan runs.

    `from transformers import Dinov2Model` alone takes 10-20 s (it pulls in
    torch.distributed, sympy, ...).  The scan is busy in native code (torch, OpenCV),
    so overlapping the import hides it instead of adding it to the wardrobe stage.
    """
    import threading

    def work():
        try:
            from transformers import Dinov2Model  # noqa: F401
            from ai_edge_litert.interpreter import Interpreter  # noqa: F401
        except Exception:  # noqa: BLE001 - the wardrobe stage reports real import errors
            pass

    threading.Thread(target=work, daemon=True, name="c2c-preload").start()


class Run:
    def __init__(self, source: Path, config, output_dir: Path | None = None, echo: bool = True):
        self.source = Path(source).resolve()
        if not self.source.is_file():
            raise UserError(f"Video not found: {source}")
        self.config = config
        self.key = video_key(self.source)
        self.root = run_root(self.source, output_dir)
        self.state_dir = self.root / "state"
        self.out = self.root / "out"
        self.frames = self.root / "frames"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.store = StateStore(self.root / "state.sqlite")
        self.rec = Recorder(self.out, echo=echo)
        write_json(self.root / "manifest.json", {
            "video": str(self.source), "video_key": self.key,
            "pipeline_version": PIPELINE_VERSION, "scan": config.scan_signature(),
            "cast": config.cast_signature()})

    def close(self) -> None:
        self.store.close()

    # ── keys ──────────────────────────────────────────────────────────────────
    def scan_key(self) -> str:
        return fingerprint(PIPELINE_VERSION, self.key, self.config.scan_signature())

    def cast_key(self) -> str:
        return fingerprint(self.scan_key(), self.config.cast_signature())

    def wardrobe_key(self, selection: CastSelection) -> str:
        from .grouping import GroupParams
        from .clothing import GateParams
        params = GroupParams.from_dict(self.config.pipeline.group_params).to_dict()
        gates = GateParams.from_dict(self.config.pipeline.gate_params).to_dict()
        size = (self.config.pipeline.min_outfit_views, self.config.pipeline.brief_outfit_views,
                self.config.pipeline.colour_norm)
        return fingerprint(self.cast_key(), WARDROBE_VERSION, selection.model_dump(), params, gates, size)[:16]

    def _p(self, name: str) -> Path:
        return self.state_dir / name

    # ── stage 1: scan (decode, persons, tracks, face vectors) ────────────────
    def scan(self) -> dict:
        key = self.scan_key()
        from .facestore import has_store, save_found
        have = all(self._p(n).is_file() for n in ("scan.json", "tracking_frames.json", "timeline.json"))
        if (have and has_store(self.state_dir) and self.store.stage_done("scan", key)
                and any(self.frames.glob("f*.jpg"))):
            self.rec.skipped("scan", "already scanned — reusing cached result")
            return read_json(self._p("scan.json"))
        self.store.invalidate("cast")
        with self.rec.stage("scan"):
            _preload_wardrobe_imports()
            from .vision import scan_video
            from .weights import ensure_weights
            models = ensure_weights(self.rec.progress)
            res = scan_video(self.source, self.config, models, self.root, self.rec, cluster=False)
            scan = {"duration_ms": res.timeline.duration_ms, "shot_count": len(res.timeline.shots),
                    "sampled_frames": res.sampled_frames, "tracks": res.tracks}
            save_found(res.found, self.state_dir)
            write_json(self._p("tracking_frames.json"), res.tracking_rows)
            write_json(self._p("timeline.json"), res.timeline.to_json())
            write_json(self._p("scan.json"), scan)
            self.store.mark_stage("scan", key)
        return scan

    # ── stage 1b: cast clustering (from the face store, ~1 s) ─────────────────
    def prepare(self) -> Prepared:
        scan = self.scan()
        key = self.cast_key()
        if self._p("prepared.json").is_file() and self.store.stage_done("cast", key):
            self.rec.skipped("cast-clustering", "face clusters cached")
            return Prepared.model_validate(read_json(self._p("prepared.json")))
        import shutil
        from .facestore import load_found
        from .vision import group_cast
        chars = self.root / "characters"
        if chars.exists():
            shutil.rmtree(chars)
        candidates, _ = group_cast(load_found(self.state_dir), self.root, tau=self.config.pipeline.face_tau,
                                   repair=self.config.pipeline.face_repair)
        prepared = Prepared(**scan, candidates=candidates)
        write_json(self._p("prepared.json"), prepared.model_dump())
        self.store.mark_stage("cast", key)
        self.rec.event("cast", f"{len(candidates)} face cluster(s) at FACE_TAU={self.config.pipeline.face_tau}")
        return prepared

    # ── stage 2: cast ─────────────────────────────────────────────────────────
    def selection(self, prepared: Prepared, ids: list[str] | None = None) -> CastSelection:
        key = self.cast_key()
        saved = read_json(self._p("selection.json"))
        if ids is None and saved and saved.get("source") == "manual" and saved.get("cast_key") == key:
            return CastSelection(candidate_ids=saved["candidate_ids"], overrides=saved.get("overrides", {}))
        known = {c.id for c in prepared.candidates}
        if ids is not None:
            ids = list(dict.fromkeys(ids))
            bad = sorted(set(ids) - known)
            if bad:
                raise UserError(f"Unknown cast ids {bad}. Valid: {sorted(known)[:10]} …")
            if not 1 <= len(ids) <= self.config.pipeline.max_cast:
                raise UserError(f"Select 1–{self.config.pipeline.max_cast} people.")
            source = "manual"
        else:
            eligible = [c for c in prepared.candidates if c.visible_ms >= MIN_CAST_VISIBLE_MS]
            ids = [c.id for c in eligible[:self.config.pipeline.max_cast]]
            source = "auto"
            if not ids:
                raise UserError("No recurring person was found on screen long enough to select a cast.")
        sel = CastSelection(candidate_ids=ids)
        write_json(self._p("selection.json"), {**sel.model_dump(), "source": source, "cast_key": key})
        self.rec.event("cast", f"{source} cast: {', '.join(ids)}")
        return sel

    # ── stage 3: wardrobe ─────────────────────────────────────────────────────
    def _groups_valid(self, groups: list[OutfitGroup]) -> bool:
        for g in groups:
            if not 1 <= len(g.images) <= 2:
                return False
            for im in g.images:
                p = self.root / im.path
                if not p.is_file() or sha256(p.read_bytes()).hexdigest() != im.sha256:
                    return False
        return True

    def wardrobe(self, prepared: Prepared, selection: CastSelection) -> list[OutfitGroup]:
        if not selection.candidate_ids:
            raise UserError("No cast selected.")
        key = self.wardrobe_key(selection)
        cache = self._p(f"wardrobe-{key}.json")
        raw = read_json(cache)
        if raw is not None:
            groups = [OutfitGroup.model_validate(g) for g in raw]
            if self._groups_valid(groups):
                self.rec.skipped("wardrobe", f"cached — {len(groups)} outfit group(s)")
                return groups
        tracking = read_json(self._p("tracking_frames.json"))
        if tracking is None:
            raise UserError("Scan data missing. Run prepare first.")
        with self.rec.stage("wardrobe"):
            from .facestore import has_store, load_found
            from .wardrobe import build_wardrobe
            from .weights import ensure_weights
            found = load_found(self.state_dir) if has_store(self.state_dir) else None
            groups, rejected = build_wardrobe(
                self.frames, tracking, prepared.candidates, selection, ensure_weights(),
                self.config.pipeline, self.rec,
                output_dir=self.root / f"wardrobe-{key}", root=self.root,
                params=self.config.pipeline.group_params, gates=self.config.pipeline.gate_params,
                found=found)
            write_json(cache, [g.model_dump() for g in groups])
            write_json(self._p(f"wardrobe-{key}-rejected.json"), rejected)
            self.rec.event("wardrobe", f"{len(groups)} outfit group(s), {len(rejected)} view(s) rejected")
        return groups

    # ── stage 3b: jewellery crops ─────────────────────────────────────────────
    def _crops_valid(self, entries) -> bool:
        for c in entries:
            p = self.root / c["path"]
            if not p.is_file() or sha256(p.read_bytes()).hexdigest() != c["sha256"]:
                return False
        return True

    def _frame_height(self) -> int:
        import cv2
        first = next(iter(sorted(self.frames.glob("f*.jpg"))), None)
        img = cv2.imread(str(first)) if first else None
        return img.shape[0] if img is not None else 1080

    def accessories(self, selection: CastSelection, groups: list[OutfitGroup], *,
                    n_views: int | None = None, cached_pixels: bool = False, min_face_px: int = 0,
                    reserve: int = 0, force: bool = False, extra_rows: list | None = None) -> dict:
        """Jewellery crops. The keyword options are used by `python -m c2c jewellery` variants;
        with their defaults the cache key (and folder) is the same as before they existed."""
        from .accessories import ACCESSORY_VERSION, VIEWS_PER_OUTFIT
        if not (self.config.pipeline.jewellery or force):
            return {}
        wkey = self.wardrobe_key(selection)
        extra = {k: v for k, v in (("views", n_views), ("cached_pixels", cached_pixels),
                                   ("min_face_px", min_face_px), ("reserve", reserve))
                 if v not in (None, False, 0)}
        if extra_rows:     # jewellery close-up views the wardrobe rejected for clothing reasons
            extra["members"] = fingerprint([(g.id, g.member_ids) for g in groups], sorted(r["id"] for r in extra_rows))
        key = fingerprint(wkey, ACCESSORY_VERSION, self.config.accessory_signature(),
                          sorted(g.id for g in groups), *([extra] if extra else []))[:16]
        out_dir = self.root / f"accessories-{key}"
        cache = read_json(out_dir / "slots.json")
        if cache is not None and self._crops_valid(c for v in cache.values() for c in v["crops"]):
            self.rec.skipped("accessories", f"cached — {sum(len(v['crops']) for v in cache.values())} crop(s)")
            return cache
        with self.rec.stage("accessories"):
            from .accessories import build_accessories
            from .vision import pick_device
            p = self.config.pipeline
            device = pick_device(p.device)
            pose = None
            if p.pose_model != "off":
                from .pose import PoseEstimator
                pose = PoseEstimator(p.pose_model, device)
            verifier = None
            if p.verifier != "off":
                from .verify import JewelleryVerifier
                verifier = JewelleryVerifier(p.verifier, device)
            clothing = None
            try:                      # clothes mask: keep rule v2 vetoes verifier boxes on sleeves
                from .clothing import ClothingMask
                from .weights import ensure_weights
                clothing = ClothingMask(ensure_weights()["clothing"])
            except Exception as exc:  # noqa: BLE001 - optional evidence, the stage still works
                self.rec.event("accessories", f"clothes mask unavailable: {exc}")
            views = read_json(self.root / f"wardrobe-{wkey}" / "views.json")
            if views is None:
                raise UserError("Wardrobe views missing. Re-run the wardrobe stage.")
            if extra_rows:
                views = {**views, "rows": views["rows"] + list(extra_rows)}
            result = build_accessories(
                self.source, groups, views, read_json(self._p("tracking_frames.json")),
                read_json(self._p("timeline.json")), pose=pose, verifier=verifier,
                out_dir=out_dir, root=self.root, frame_h=self._frame_height(), rec=self.rec,
                views_per_outfit=n_views or VIEWS_PER_OUTFIT, frames_dir=self.frames if cached_pixels else None,
                min_face_px=min_face_px, reserve_per_slot=reserve, clothing=clothing)
            write_json(out_dir / "slots.json", result)
            self.rec.note("pose_model", p.pose_model)
            self.rec.event("accessories", f"{sum(len(v['crops']) for v in result.values())} jewellery crop(s) "
                                          f"for {len(result)} outfit(s)")
        return result

    # ── stage 3c: foreground objects ──────────────────────────────────────────
    def objects(self, prepared: Prepared, selection: CastSelection) -> list[dict]:
        from .objects import OBJECT_VERSION
        if not self.config.pipeline.objects:
            return []
        key = fingerprint(self.cast_key(), OBJECT_VERSION, self.config.object_signature(),
                          selection.model_dump())[:16]
        out_dir = self.root / f"objects-{key}"
        cache = read_json(out_dir / "objects.json")
        if cache is not None and self._crops_valid(c for ob in cache for c in ob.get("crops", [])):
            self.rec.skipped("objects", f"cached — {len(cache)} object(s)")
            return cache
        with self.rec.stage("objects"):
            from .objects import build_objects
            from .vision import pick_device
            result = build_objects(
                self.source, self.frames, read_json(self._p("tracking_frames.json")),
                read_json(self._p("timeline.json")), prepared.candidates, selection,
                self.config.pipeline, device=pick_device(self.config.pipeline.device),
                out_dir=out_dir, root=self.root, rec=self.rec)
            write_json(out_dir / "objects.json", result)
            self.rec.event("objects", f"{len(result)} object(s) linked to the cast")
        return result

    # ── stage 4: Gemini + export ──────────────────────────────────────────────
    def extract(self, prepared: Prepared, selection: CastSelection, groups: list[OutfitGroup],
                jewellery: dict | None = None, objects: list[dict] | None = None) -> tuple[Path, Path]:
        from .export import describe_and_export
        with self.rec.stage("gemini"):
            return describe_and_export(
                groups, prepared.candidates, selection, self.config.gemini,
                root=self.root, out_dir=self.out, store=self.store, rec=self.rec,
                video_name=self.source.name, jewellery=jewellery, objects=objects,
                jewellery_min_views=self.config.pipeline.jewellery_min_views)

    # ── everything ────────────────────────────────────────────────────────────
    def run_all(self, cast_ids: list[str] | None = None, *, send: bool = True) -> dict:
        from time import perf_counter
        started = perf_counter()
        try:
            prepared = self.prepare()
            selection = self.selection(prepared, cast_ids)
            groups = self.wardrobe(prepared, selection)
            if not groups:
                raise UserError("No outfit groups were produced. The selected people never showed clear clothing.")
            jewellery = self.accessories(selection, groups)
            objects = self.objects(prepared, selection)
            result = {"outfit_groups": len(groups), "cast": selection.candidate_ids,
                      "jewellery_outfits": len(jewellery), "objects": len(objects)}
            if send:
                json_path, csv_path = self.extract(prepared, selection, groups, jewellery, objects)
                result.update(json=str(json_path), csv=str(csv_path))
            self.rec.note("total_s", round(perf_counter() - started, 1))
            self.rec.save()
            self.rec.event("pipeline", "complete", status="complete")
            return result
        except BaseException as exc:
            self.rec.event("pipeline", f"{type(exc).__name__}: {exc}", status="error")
            raise
