"""
main.py — command line.

  python -m c2c setup                       download / verify model weights
  python -m c2c run [--video V]             everything, no pauses (scan -> cast -> outfits -> Gemini -> export)
  python -m c2c prepare|select|wardrobe|extract [--video V]     single stages
  python -m c2c serve                       local web page (upload / pick a video, one Run button)
  python -m c2c label [--video V]           V2: label people / outfits for accuracy tests (gt/)
  python -m c2c evaluate [--video V]        V2: score the current run against gt/ labels
  python -m c2c jewellery [--variant NAME] [--set k=v,...]   jewellery only, every recurring character
  python -m c2c evaluate --jewellery [--sweep]               compare jewellery variants against gt/
  python -m c2c replay --face-tau 0.4 0.5   V2: re-cluster / re-group from saved features in seconds

The first thing this file does is set the CPU thread budget (before torch/cv2 import).
"""
from __future__ import annotations

from . import threads

BUDGET = threads.configure()

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from .config import ROOT, VIDEO_DIR, UserError, load_config  # noqa: E402

VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm"}


def find_video(arg: str | None) -> Path:
    if arg:
        p = Path(arg)
        for candidate in (p, VIDEO_DIR / p):
            if candidate.is_file():
                return candidate
        raise UserError(f"Video not found: {arg}")
    clips = sorted(p for p in VIDEO_DIR.glob("*") if p.suffix.lower() in VIDEO_EXT) if VIDEO_DIR.is_dir() else []
    if not clips:
        raise UserError(f"Put a video in {VIDEO_DIR} or pass --video PATH.")
    if len(clips) > 1:
        raise UserError("Several videos in video/: " + ", ".join(c.name for c in clips) + ". Pass --video NAME.")
    return clips[0]


def _run(args):
    from .pipeline import Run
    return Run(find_video(args.video), load_config(), Path(args.output) if args.output else None)


def cmd_setup(_a):
    """Download every model once (also what the jewellery run needs), then report the device."""
    from .fashion import ensure_fashion_model
    from .pose import ensure_pose_model
    from .verify import ensure_verifier
    from .vision import _yolo_weights, pick_device
    from .weights import ensure_weights
    config = load_config()
    p = config.pipeline
    paths = dict(ensure_weights(lambda m, _: print("  " + m)))
    if p.person_detector.startswith("yolo"):
        paths[f"person detector ({p.person_detector})"] = Path(_yolo_weights(p.person_detector))
    if p.pose_model != "off":
        paths[f"pose ({p.pose_model})"] = ensure_pose_model(p.pose_model)
    if p.verifier != "off":
        paths[f"verifier ({p.verifier})"] = ensure_verifier(p.verifier) / "config.json"
    paths["piece embeddings (Marqo-FashionSigLIP)"] = ensure_fashion_model() / "open_clip_model.safetensors"
    for key, path in paths.items():
        print(f"  {'[OK]' if Path(path).exists() else '[MISSING]'}  {key}: {path}")
    g = config.gemini
    print(f"  Device: {pick_device(p.device)}   Gemini: {g.model} via "
          + (f"Vertex AI (project {g.project or '?'}, location {g.location})" if g.backend == "vertex" else "API key"))


def cmd_prepare(a):
    run = _run(a)
    prepared = run.prepare()
    print(f"\n{prepared.shot_count} shots, {prepared.sampled_frames} sampled frames, "
          f"{len(prepared.candidates)} cast candidates")
    for c in prepared.candidates[:6]:
        print(f"  {c.id}  {c.visible_ms / 1000:6.1f}s on screen  {c.shots:3d} shots")
    print(f"Run folder: {run.root}")


def cmd_select(a):
    run = _run(a)
    sel = run.selection(run.prepare(), a.cast_ids)
    print("Cast saved:", sel.candidate_ids)


def cmd_wardrobe(a):
    run = _run(a)
    prepared = run.prepare()
    groups = run.wardrobe(prepared, run.selection(prepared))
    from .storage import timestamp
    for g in groups:
        print(f"  {g.cast_id}  {len(g.images)} image(s)  @ {timestamp(g.images[0].timestamp_ms)}")


def cmd_extract(a):
    run = _run(a)
    prepared = run.prepare()
    sel = run.selection(prepared)
    groups = run.wardrobe(prepared, sel)
    j, c = run.extract(prepared, sel, groups, run.accessories(sel, groups), run.objects(prepared, sel))
    print(f"JSON: {j}\nCSV:  {c}")


def cmd_run(a):
    run = _run(a)
    result = run.run_all(a.cast_ids or None, send=not a.local_only)
    print("\nDone:", result)
    print(f"Timings: {run.out / 'timings.json'}")


def cmd_label(a):
    from .label import serve
    run = _run(a)
    run.prepare()
    serve(run, a.port, open_browser=not a.no_browser)


def cmd_jewellery(a):
    import json
    from .jewellery_only import run_jewellery
    run = _run(a)
    path = run_jewellery(run, a.variant, a.set, a.repeat)
    data = json.loads(path.read_text(encoding="utf-8"))
    print()
    for c in data["characters"]:
        pieces = "; ".join(f"{j['description']} ({j['body_part']})" for j in c["jewellery"]) or "none found"
        print(f"  {c['character_id']:>2} {c['cluster']} ({c['screen_time_s']} s): {pieces}")
    g = data["gemini"]
    print()
    print(f"Gemini: {g['gemini_requests']} request(s) sent, {g['gemini_cached']} cached, "
          f"{g['gemini_failed']} failed")
    print(f"JSON: {path}")


def cmd_evaluate(a):
    import json
    from . import evaluate as ev
    from .storage import read_json, write_json
    run = _run(a)
    if getattr(a, "jewellery", False):
        from .jewellery_eval import report
        print(report(run, sweep=a.sweep))
        return
    prepared = run.prepare()
    sel = run.selection(prepared)
    labels = ev.load_track_labels(run.root, run.state_dir)
    gdir = ev.gt_dir(run.root)
    if not labels and not ev.load_view_labels(run.root, run.state_dir)             and not (gdir / "jewellery.csv").is_file() and not (gdir / "objects.csv").is_file():
        raise UserError(f"No labels yet in {gdir}. Run `python -m c2c label` first.")
    report = {}
    if labels:
        from .facestore import load_found
        found = load_found(run.state_dir)
        face_ids = {t["id"] for t, v, _ in found if v is not None}
        report["identity"] = ev.identity_report([c.model_dump() for c in prepared.candidates],
                                                [t.model_dump() for t in prepared.tracks], face_ids,
                                                labels, sel.candidate_ids, run.config.pipeline.max_cast)
        print(ev.format_identity(report["identity"]))
    else:
        print("Identity: no people labels yet (People tab in `python -m c2c label`).")
    groups = read_json(run.state_dir / f"wardrobe-{run.wardrobe_key(sel)}.json")
    views = ev.load_view_labels(run.root, run.state_dir)
    if groups is not None and views:
        report["outfits"] = ev.outfit_report(ev.view_clusters_from_groups(groups), views)
        print(ev.format_outfits(report["outfits"]))
    elif not views:
        print("Outfits: no outfit labels yet (Outfits tab in `python -m c2c label`).")
    else:
        print("Outfits: run `python -m c2c wardrobe` first.")
    result = read_json(run.out / "result.json") or {}
    if groups is not None:
        jr = ev.jewellery_report(result, groups, run.root)
        if jr:
            report["jewellery"] = jr
            print(ev.format_jewellery(jr))
    orp = ev.object_report(result, run.root)
    if orp:
        report["objects"] = orp
        print(ev.format_objects(orp))
    write_json(run.out / "eval.json", json.loads(json.dumps(report, default=list)))
    print(f"Saved: {run.out / 'eval.json'}")


def cmd_replay(a):
    from . import evaluate as ev
    from . import replay
    run = _run(a)
    if a.face_tau:
        repairs = [replay.parse_kv(x) for x in a.repair] if a.repair else None
        for r in replay.replay_faces(run, a.face_tau, repairs):
            print()
            print(f"FACE_TAU={r['tau']} {r['repair'] or ''}: {r['clusters']} clusters, {r['singletons']} singletons; "
                  f"top: " + ", ".join(f"{c} {s}s/{n} tracks" for c, s, n in r["top"]))
            if "report" in r:
                print(ev.format_identity(r["report"], "  Identity"))
    if a.group is not None:
        sets = [replay.parse_params(g) for g in (a.group or [""])]
        for r in replay.replay_outfits(run, sets, oracle=a.oracle):
            changed = {k: v for k, v in r["params"].items() if v != replay.parse_params("")[k]}
            print()
            print(f"Grouping {changed or '(defaults)'}{' [oracle identity]' if a.oracle else ''}: "
                  f"{r['outfits']} outfits {r['per_cast']}, {r['unresolved']} unresolved views")
            if "report" in r:
                print(ev.format_outfits(r["report"], "  Outfits"))
    if not a.face_tau and a.group is None:
        raise UserError("Give --face-tau VALUES and/or --group key=value[,key=value] (repeatable).")


def cmd_serve(a):
    try:
        import uvicorn
    except ImportError as exc:
        raise UserError("Install the web extras: pip install fastapi uvicorn") from exc
    print(f"C2C web UI: http://127.0.0.1:{a.port}")
    uvicorn.run("c2c.web.app:app", host="127.0.0.1", port=a.port, log_level="warning")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="c2c", description="Content-to-Commerce V2 outfit metadata pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    def with_video(p):
        p.add_argument("--video", help="video path, or a filename inside video/ (auto-detected if only one)")
        p.add_argument("--output", help="output folder (default: ./output)")
        return p

    sub.add_parser("setup", help="download / verify model weights")
    with_video(sub.add_parser("prepare", help="scan: cuts, people, faces, cast ranking"))
    with_video(sub.add_parser("select", help="choose the cast manually")).add_argument("cast_ids", nargs="+")
    with_video(sub.add_parser("wardrobe", help="group outfits for the cast"))
    with_video(sub.add_parser("extract", help="describe outfits with Gemini and export"))
    p = with_video(sub.add_parser("run", help="full automatic pipeline"))
    p.add_argument("--cast-ids", nargs="*", help="override the automatic cast, e.g. cast-001 cast-004")
    p.add_argument("--local-only", action="store_true", help="stop before Gemini (no API key / quota needed)")
    sub.add_parser("serve", help="local web UI").add_argument("--port", type=int, default=8765)
    p = with_video(sub.add_parser("label", help="V2: labelling page for accuracy tests"))
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--no-browser", action="store_true")
    p = with_video(sub.add_parser("evaluate", help="V2: score the run against gt/ labels"))
    p.add_argument("--jewellery", action="store_true", help="compare the jewellery-only variants (out/jewellery-*)")
    p.add_argument("--sweep", action="store_true", help="with --jewellery: also try keep rules / thresholds offline")
    p = with_video(sub.add_parser("jewellery", help="jewellery only, for every recurring character"))
    p.add_argument("--variant", default="default", help="test variant (default = image diet + keep rule v2; see c2c/jewellery_only.py VARIANTS)")
    p.add_argument("--set", help='variant overrides, e.g. "prompt=v2,views=4"')
    p.add_argument("--repeat", type=int, default=0, help="N > 0: resend every request (stability test, new cache keys)")
    p = with_video(sub.add_parser("replay", help="V2: re-run clustering/grouping from saved features"))
    p.add_argument("--face-tau", nargs="+", type=float, help="face clustering thresholds to try")
    p.add_argument("--repair", action="append",
                   help='face repair settings, e.g. "merge_tau=0.6,double_tau=0.75,outlier_tau=0.3" (repeatable)')
    p.add_argument("--group", action="append", nargs="?", const="",
                   help='grouping overrides, e.g. "join=0.62,colour_veto=0.75" (repeat for more sets; empty = defaults)')
    p.add_argument("--oracle", action="store_true", help="group outfits using the labelled people (gt) instead of the clusters")

    args = parser.parse_args(argv)
    try:
        {"setup": cmd_setup, "prepare": cmd_prepare, "select": cmd_select, "wardrobe": cmd_wardrobe,
         "extract": cmd_extract, "run": cmd_run, "serve": cmd_serve, "label": cmd_label,
         "evaluate": cmd_evaluate, "replay": cmd_replay, "jewellery": cmd_jewellery}[args.command](args)
        return 0
    except UserError as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Finished stages are cached; run the same command to resume.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
