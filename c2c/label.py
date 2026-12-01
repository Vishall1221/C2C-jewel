"""
label.py — V2: a small local labelling page for the ground truth in gt/<run>/.

    python -m c2c label [--video V] [--port 8770]

Opens http://127.0.0.1:8770 (this computer only).  The page is pre-filled from the run's own
clusters, so labelling is mostly renaming clusters and fixing the odd track:

  * People tab: one block per face cluster (main cast first) + face-less tracks.
    Type a name for the block (e.g. NTR); fix single tracks that are wrong.
    "other" = a person we don't name; blank / "?" = not labelled.
  * Outfits tab: the selected cast's views grouped by the run's outfit groups.
    Type an outfit name per group (unique per person); fix single views.
  * Jewellery tab: per outfit, the body-part crops of the accessories stage. Per body part:
    yes / no / not visible, and the jewellery types seen (e.g. "jhumka, maang_tikka").
  * Objects tab: per linked object (car, motorcycle, ...): is it real and the cast member's,
    who owns it, make and model.

Save writes gt/<run>/tracks.csv, views.csv, jewellery.csv and objects.csv (existing labels are
loaded, never lost).  Jewellery labels are keyed by the outfit's first view id, object labels
by the object's first track id, so they survive a re-run of later stages.
"""
from __future__ import annotations

import csv
import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from . import evaluate as ev
from .storage import read_json
from .video import frame_path

THUMB_H = 150


def _thumb(src: Path, box, dest: Path, height: int = THUMB_H) -> str | None:
    if dest.is_file():
        return dest.name
    img = cv2.imread(str(src))
    if img is None:
        return None
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = img[y1:y2, x1:x2]
    s = height / crop.shape[0]
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), height), interpolation=cv2.INTER_AREA)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return dest.name


def build_data(run) -> dict:
    root, state = run.root, run.state_dir
    thumbs = root / "label" / "thumbs"
    prepared = read_json(state / "prepared.json")
    tracking = read_json(state / "tracking_frames.json") or []
    if prepared is None:
        raise SystemExit("Run `python -m c2c prepare` first.")
    sel = read_json(state / "selection.json") or {}
    selected = sel.get("candidate_ids", [])

    best = {}   # track -> (area, frame, box, ms)
    for fr in tracking:
        for t in fr["tracks"]:
            x1, y1, x2, y2 = t["box"]
            area = (x2 - x1) * (y2 - y1)
            if area > best.get(t["track"], (0,))[0]:
                best[t["track"]] = (area, fr["frame"], t["box"], fr["timestamp_ms"])

    old_tracks = {r["track_id"]: r["person"] for r in ev._read_csv(ev.gt_dir(root) / "tracks.csv")}
    old_views = {r["view_id"]: (r["person"], r["outfit"]) for r in ev._read_csv(ev.gt_dir(root) / "views.csv")}

    track_info = {t["id"]: t for t in prepared["tracks"]}
    cluster_of = {tid: c["id"] for c in prepared["candidates"] for tid in c["track_ids"]}

    def track_item(tid):
        b = best.get(tid)
        img = _thumb(frame_path(run.frames, b[1]), b[2], thumbs / f"t-{tid}.jpg") if b else None
        t = track_info.get(tid, {})
        return {"id": tid, "img": img, "sec": round(t.get("visible_ms", 0) / 1000, 1),
                "at": round((b[3] if b else t.get("start_ms", 0)) / 1000), "label": old_tracks.get(tid)}

    people = []
    order = sorted(prepared["candidates"], key=lambda c: (c["id"] not in selected, -c["visible_ms"]))
    for c in order:
        people.append({"id": c["id"], "main": c["id"] in selected, "sec": round(c["visible_ms"] / 1000, 1),
                       "tracks": [track_item(t) for t in sorted(c["track_ids"], key=lambda t: track_info[t]["start_ms"])]})
    faceless = [t["id"] for t in sorted(prepared["tracks"], key=lambda t: -t["visible_ms"]) if t["id"] not in cluster_of]
    people.append({"id": "no-face", "main": False, "faceless": True,
                   "sec": round(sum(track_info[t]["visible_ms"] for t in faceless) / 1000, 1),
                   "tracks": [track_item(t) for t in faceless]})

    outfits = []
    try:
        from .replay import current_wardrobe_dir
        wdir = current_wardrobe_dir(run)
        groups = read_json(state / f"{wdir.name}.json") or []
        views = read_json(wdir / "views.json") or {}
        rows = {r["id"]: r for r in views.get("rows", [])}
        for dups in views.get("duplicates", {}).values():
            for r in dups:
                rows.setdefault(r["id"], r)
        grouped = set()
        for n, g in enumerate(groups, 1):
            items = []
            for vid in g["member_ids"]:
                r = rows.get(vid)
                if r is None:
                    continue
                grouped.add(vid)
                img = _thumb(frame_path(run.frames, r["frame"]), r["box"], thumbs / f"v-{vid}.jpg")
                items.append({"id": vid, "img": img, "at": round(r["ms"] / 1000), "track": r["track"],
                              "label": old_views.get(vid)})
            outfits.append({"id": f"{g['cast_id']} outfit {n}", "cast": g["cast_id"], "views": items})
        rest = [r for vid, r in rows.items() if vid not in grouped]
        if rest:
            outfits.append({"id": "not grouped", "cast": "", "views": [
                {"id": r["id"], "img": _thumb(frame_path(run.frames, r["frame"]), r["box"], thumbs / f"v-{r['id']}.jpg"),
                 "at": round(r["ms"] / 1000), "track": r["track"], "label": old_views.get(r["id"])} for r in rest]})
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - outfits tab is optional until the wardrobe ran
        outfits = [{"id": f"(no outfits yet: {exc})", "cast": "", "views": []}]
    return {"run": root.name, "people": people, "outfits": outfits,
            "jewellery": _jewellery_data(run, thumbs), "objects": _object_data(run, thumbs)}


def _latest(root: Path, pattern: str) -> Path | None:
    files = sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def _thumb_file(src: Path, dest: Path, height: int = THUMB_H) -> str | None:
    if dest.is_file():
        return dest.name
    img = cv2.imread(str(src))
    if img is None:
        return None
    return _thumb(src, [0, 0, img.shape[1], img.shape[0]], dest, height)


def _jewellery_data(run, thumbs: Path) -> list[dict]:
    """Looks of the jewellery-only run (`python -m c2c jewellery`), every recurring character.
    Per body part: the crops sent to Gemini + reserve crops from other frames, and what the
    variants kept (shown as a hint only: every body part still needs an answer)."""
    from .accessories import SLOT_LABEL
    from .jewellery_eval import BODY_PARTS, GT_FILE, variant_dirs
    dirs = variant_dirs(run)
    if not dirs:
        return []
    base = read_json(dirs[0] / "looks.json") or {}
    old = {(r["anchor_view"], r["body_part"]): r for r in ev._read_csv(ev.gt_dir(run.root) / GT_FILE)}
    look_ok = {r["anchor_view"]: r.get("look_ok", "ok") for r in old.values()}
    hints: dict[tuple[str, str], set] = {}
    for d in dirs:
        for lk in (read_json(d / "looks.json") or {}).get("looks", []):
            for it in lk.get("kept", []):
                hints.setdefault((lk["anchor"], SLOT_LABEL[it["slot"]]), set()).add(it["description"])
    names = _cluster_names(run)
    out = []
    for lk in sorted(base.get("looks", []), key=lambda x: (base["characters"].index(x["cast_id"])
                                                          if x["cast_id"] in base["characters"] else 99, x["start_ms"])):
        ctx = [_thumb_file(run.root / pth, thumbs / f"jc-{Path(pth).stem}.jpg", 260) for pth in lk.get("context", [])]
        parts = []
        for part in BODY_PARTS:
            crops = [c for c in lk.get("crops", []) + lk.get("reserve", []) if SLOT_LABEL[c["slot"]] == part]
            imgs = [(_thumb_file(run.root / c["path"], thumbs / f"j-{lk['id']}-{Path(c['path']).parent.name}-"
                                                                f"{Path(c['path']).stem}.jpg", 200), c["path"]) for c in crops]
            prev = old.get((lk["anchor"], part), {})
            parts.append({"part": part, "imgs": [[i, pth] for i, pth in imgs if i], "status": prev.get("status", "?"),
                          "types": prev.get("types", ""), "clear": prev.get("clear", "") in ("1", "yes", "true"),
                          "lookalike": prev.get("lookalike", ""), "hint": sorted(hints.get((lk["anchor"], part), []))})
        m1, s1 = divmod(lk["start_ms"] // 1000, 60)
        m2, s2 = divmod(lk["end_ms"] // 1000, 60)
        out.append({"anchor": lk["anchor"], "cast": lk["cast_id"], "name": names.get(lk["cast_id"], ""),
                    "span": f"{m1:02}:{s1:02}-{m2:02}:{s2:02}", "status": lk["status"],
                    "ctx": [[i, pth] for i, pth in zip(ctx, lk.get("context", [])) if i],
                    "ok": look_ok.get(lk["anchor"], "ok"), "parts": parts})
    return out


def _cluster_names(run) -> dict[str, str]:
    """cast id -> the most common person name given to its tracks in the People tab."""
    from collections import Counter
    labels = {r["track_id"]: r["person"] for r in ev._read_csv(ev.gt_dir(run.root) / "tracks.csv")}
    prepared = read_json(run.state_dir / "prepared.json") or {}
    out = {}
    for c in prepared.get("candidates", []):
        names = Counter(labels[t] for t in c["track_ids"] if labels.get(t) not in (None, "", "?", c["id"]))
        if names:
            out[c["id"]] = names.most_common(1)[0][0]
    return out


def _object_data(run, thumbs: Path) -> list[dict]:
    obj_file = _latest(run.root, "objects-*/objects.json")
    if obj_file is None:
        return []
    old = {r["track"]: r for r in ev._read_csv(ev.gt_dir(run.root) / "objects.csv")}
    out = []
    for ob in read_json(obj_file) or []:
        key = ob["tracks"][0]
        imgs = [_thumb_file(run.root / c["path"], thumbs / f"o-{Path(c['path']).stem}.jpg") for c in ob["crops"]]
        prev = old.get(key, {})
        out.append({"track": key, "cast": ob["cast_id"], "cls": ob["class"], "how": ob["interaction"],
                    "at": round(ob["first_ms"] / 1000), "imgs": [i for i in imgs if i],
                    "correct": prev.get("correct", "?"), "owner": prev.get("owner", ob["cast_id"]),
                    "label_cls": prev.get("class", ob["class"]), "make": prev.get("make", ""),
                    "model": prev.get("model", "")})
    return out


def _csv(rows: list[list[str]], header: list[str]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def serve(run, port: int = 8770, open_browser: bool = True) -> None:
    data = build_data(run)
    thumbs = run.root / "label" / "thumbs"
    gdir = ev.gt_dir(run.root)
    page = PAGE.replace("__DATA__", json.dumps(data))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype="text/plain; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            if self.path.startswith("/file/"):            # full-size crop / frame, inside the run folder only
                from urllib.parse import unquote
                p = (run.root / unquote(self.path[len("/file/"):])).resolve()
                if p.is_file() and run.root.resolve() in p.parents and p.suffix.lower() in (".png", ".jpg"):
                    return self._send(200, p.read_bytes(), "image/png" if p.suffix.lower() == ".png" else "image/jpeg")
            if self.path.startswith("/thumbs/"):
                name = Path(self.path[len("/thumbs/"):]).name
                p = thumbs / name
                if p.is_file():
                    return self._send(200, p.read_bytes(), "image/jpeg")
            self._send(404, b"not found")

        def do_POST(self):
            if self.path != "/save":
                return self._send(404, b"not found")
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            gdir.mkdir(parents=True, exist_ok=True)
            tracks = [[t, p] for t, p in body.get("tracks", [])]
            views = [[v, p, o] for v, p, o in body.get("views", [])]
            (gdir / "tracks.csv").write_text(_csv(tracks, ["track_id", "person"]), encoding="utf-8")
            if views:
                (gdir / "views.csv").write_text(_csv(views, ["view_id", "person", "outfit"]), encoding="utf-8")
            jew = [list(r) for r in body.get("jewellery", [])]
            if jew:
                from .jewellery_eval import GT_FILE, GT_HEADER
                (gdir / GT_FILE).write_text(_csv(jew, GT_HEADER), encoding="utf-8")
            objs = [list(r) for r in body.get("objects", [])]
            if objs:
                (gdir / "objects.csv").write_text(
                    _csv(objs, ["track", "correct", "owner", "class", "make", "model"]), encoding="utf-8")
            self._send(200, f"Saved {len(tracks)} tracks, {len(views)} views, {len(jew)} jewellery slots, "
                            f"{len(objs)} objects to {gdir}".encode())

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"Labelling page: {url}   (labels are saved to {gdir})\nPress Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    finally:
        server.server_close()


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>C2C labels</title>
<style>
body{font-family:system-ui,Segoe UI,sans-serif;margin:0;background:#f4f4f6;color:#222}
header{position:sticky;top:0;background:#222;color:#fff;padding:8px 16px;display:flex;gap:12px;align-items:center;z-index:2}
header button{padding:6px 14px;font-size:14px;cursor:pointer}
.tab.on{background:#4a7;color:#fff}
#msg{margin-left:auto;font-size:13px}
main{padding:12px 16px}
.block{background:#fff;border-radius:8px;padding:10px;margin:10px 0;box-shadow:0 1px 2px #0002}
.block.main{border-left:5px solid #4a7}
.bh{display:flex;gap:10px;align-items:center;margin-bottom:6px}
.bh input{font-size:15px;padding:4px 8px;width:200px}
.grid{display:flex;flex-wrap:wrap;gap:6px}
.it{display:flex;flex-direction:column;align-items:center;font-size:11px;width:104px}
.it img{height:110px;max-width:104px;object-fit:contain;background:#ddd}
.it input{width:98px;font-size:12px;margin-top:2px}
.it.diff input{background:#ffe08a}
.help{font-size:13px;color:#555;max-width:900px}
</style></head><body>
<header><b>C2C labels</b><span id="run"></span>
<button class="tab on" data-t="people">People</button><button class="tab" data-t="outfits">Outfits</button>
<button class="tab" data-t="jewellery">Jewellery</button><button class="tab" data-t="objects">Objects</button>
<button id="save">Save</button><span id="msg"></span></header>
<main><p class="help" id="help"></p><div id="view"></div></main>
<script>
const D = __DATA__;
document.getElementById('run').textContent = D.run;
const HELP = {
 people: 'Each block is one face cluster made by the pipeline (green = selected main cast). Type the real name in the block box: it fills every track in the block that you have not changed. Fix single wrong tracks in their own box. Use "other" for people you do not want to name, leave "?" if you cannot tell. Face-less tracks are at the bottom.',
 outfits: 'Each block is one outfit group made by the pipeline. Type an outfit name (e.g. "white kurta"), it fills the views you have not changed. Fix single views. The person comes from the People tab. Leave "?" if you cannot tell.',
 jewellery: 'One block per look (a character in one outfit / scene), every recurring character. Check the whole frames too, not only the crops (click any image for full size). Per body part: yes = real jewellery visible, no = body part clearly visible and bare (watch, thread, hair clip, zari, buttons are NOT jewellery: answer no and write what it is under "looks like"), not_visible = hidden / blurred / too small, ? = skip. Types: comma list (jhumka chandbali stud_earring hoop_earring drop_earring ear_cuff nath nose_stud maang_tikka matha_patti choker haram kasu_mala mangalsutra chain pendant_necklace beaded_necklace necklace_other bangle kada bracelet ring hand_harness oddiyanam waist_chain anklet toe_ring other). clear = a viewer would notice it. Grey text = what the system reported (a hint, may be wrong).',
 objects: 'One block per object the pipeline linked to a cast member. correct: yes = a real car/motorcycle/bicycle/handbag/phone used by or posed with that person, no = wrong object or wrong person. owner: the cast id (or a name from the People tab). Make / model as precise as you know (blank = unknown).'};
let tab = 'people';
const trackLabel = {}, viewLabel = {};
for (const b of D.people) for (const t of b.tracks)
  trackLabel[t.id] = t.label != null ? t.label : (b.faceless ? '?' : b.id);
for (const b of D.outfits) for (const v of b.views)
  viewLabel[v.id] = v.label ? v.label[1] : b.id;
function el(tag, attrs, ...kids){const e=document.createElement(tag);Object.assign(e,attrs||{});kids.forEach(k=>e.append(k));return e;}
function item(id, img, caption, value, set, orig){
  const inp = el('input',{value});
  const box = el('div',{className:'it'+(value!==orig?' diff':'')},
     img ? el('img',{src:'/thumbs/'+img,loading:'lazy',title:id}) : el('div',{textContent:'(no image)'}),
     el('span',{textContent:caption}), inp);
  inp.oninput = () => {set(inp.value); box.classList.toggle('diff', inp.value!==orig);};
  return [box, inp];
}
function render(){
  document.querySelectorAll('.tab').forEach(b=>b.classList.toggle('on', b.dataset.t===tab));
  document.getElementById('help').textContent = HELP[tab];
  const V = document.getElementById('view'); V.innerHTML='';
  if (tab==='people') for (const b of D.people){
    const head = el('input',{value: b.faceless ? '' : b.id, placeholder: b.faceless ? '(name all)' : ''});
    const grid = el('div',{className:'grid'}); const inputs=[];
    for (const t of b.tracks){
      const [box, inp] = item(t.id, t.img, `${t.sec}s @${t.at}s`, trackLabel[t.id], v=>trackLabel[t.id]=v, b.faceless?'?':b.id);
      inputs.push([t.id, inp]); grid.append(box);
    }
    let prev = head.value;
    head.oninput = () => { for (const [id, inp] of inputs) if (trackLabel[id]===prev || (b.faceless && trackLabel[id]==='?')) {trackLabel[id]=head.value; inp.value=head.value; inp.dispatchEvent(new Event('input'));} prev = head.value; };
    V.append(el('div',{className:'block'+(b.main?' main':'')},
      el('div',{className:'bh'}, el('b',{textContent:b.faceless?'No face':b.id}), head,
        el('span',{textContent:`${b.tracks.length} tracks, ${b.sec}s on screen${b.main?' — main cast':''}`})), grid));
  } else if (tab==='jewellery') { if (!D.jewellery.length) V.append(el('p',{textContent:'No jewellery run yet: python -m c2c jewellery'}));
   for (const b of D.jewellery){
    const pic = ([im, path], h) => el('a',{href:'/file/'+encodeURI(path),target:'_blank'}, el('img',{src:'/thumbs/'+im,style:`height:${h}px;margin:2px`,loading:'lazy'}));
    const ok = el('select',{}); for (const o of ['ok','wrong_person','mixed']) ok.append(el('option',{value:o,textContent:o}));
    ok.value = b.ok; ok.onchange = () => b.ok = ok.value;
    const done = b.parts.filter(p=>p.status!=='?').length;
    const box = el('div',{className:'block'}, el('div',{className:'bh'},
      el('b',{textContent:`${b.cast}${b.name?' ('+b.name+')':''} · ${b.span}`}),
      el('span',{textContent:`request: ${b.status} · ${done}/${b.parts.length} labelled · person:`}), ok));
    const cg = el('div',{className:'grid'}); for (const c of b.ctx) cg.append(pic(c, 200)); box.append(cg);
    for (const s of b.parts){
      const sel = el('select',{}); for (const o of ['?','yes','no','not_visible']) sel.append(el('option',{value:o,textContent:o}));
      sel.value = s.status; sel.onchange = () => s.status = sel.value;
      const ty = el('input',{value:s.types, placeholder:'types'}); ty.oninput = () => s.types = ty.value;
      const cl = el('input',{type:'checkbox',checked:s.clear}); cl.onchange = () => s.clear = cl.checked;
      const la = el('input',{value:s.lookalike, placeholder:'looks like (if not jewellery)'}); la.oninput = () => s.lookalike = la.value;
      const g = el('div',{className:'grid'});
      if (!s.imgs.length) g.append(el('span',{textContent:'(no crop: judge from the whole frames)',style:'font-size:12px;color:#888'}));
      for (const im of s.imgs) g.append(pic(im, 130));
      box.append(el('div',{className:'bh'}, el('span',{textContent:s.part,style:'width:70px;font-weight:600'}), sel, ty,
        el('label',{},cl,' clear'), la, el('span',{textContent:s.hint.length?'system: '+s.hint.join('; '):'',style:'font-size:12px;color:#888'})), g);
    }
    V.append(box);
  }
  } else if (tab==='objects') for (const o of D.objects){
    const f = (k, ph) => { const i = el('input',{value:o[k], placeholder:ph}); i.oninput = () => o[k] = i.value; return i; };
    const sel = el('select',{}); for (const x of ['?','yes','no']) sel.append(el('option',{value:x,textContent:x}));
    sel.value = o.correct; sel.onchange = () => o.correct = sel.value;
    const g = el('div',{className:'grid'}); for (const im of o.imgs) g.append(el('img',{src:'/thumbs/'+im,style:'height:110px'}));
    V.append(el('div',{className:'block'}, el('div',{className:'bh'},
      el('b',{textContent:`${o.cls} · ${o.how} · ${o.cast} @${o.at}s`}), el('span',{textContent:'correct'}), sel,
      f('owner','owner'), f('label_cls','class'), f('make','make'), f('model','model')), g));
  } else for (const b of D.outfits){
    const head = el('input',{value:b.id}); const grid = el('div',{className:'grid'}); const inputs=[];
    for (const v of b.views){
      const [box, inp] = item(v.id, v.img, `@${v.at}s · ${trackLabel[v.track]||'?'}`, viewLabel[v.id], x=>viewLabel[v.id]=x, b.id);
      inputs.push([v.id, inp]); grid.append(box);
    }
    let prev = head.value;
    head.oninput = () => { for (const [id, inp] of inputs) if (viewLabel[id]===prev){viewLabel[id]=head.value; inp.value=head.value; inp.dispatchEvent(new Event('input'));} prev=head.value; };
    V.append(el('div',{className:'block'}, el('div',{className:'bh'}, el('b',{textContent:b.id}), head,
      el('span',{textContent:`${b.views.length} views`})), grid));
  }
}
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{tab=b.dataset.t;render();});
document.getElementById('save').onclick = async () => {
  const trackOf = {}; for (const b of D.outfits) for (const v of b.views) trackOf[v.id]=v.track;
  const body = {tracks: Object.entries(trackLabel),
                views: Object.entries(viewLabel).map(([v,o])=>[v, trackLabel[trackOf[v]]||'?', o]),
                jewellery: D.jewellery.flatMap(b => { const rows = b.parts.filter(s => s.status !== '?').map(s => [b.anchor, b.cast, s.part, s.status, s.types, s.clear?'1':'', s.lookalike, b.ok]);
                  if (!rows.length && b.ok !== 'ok') rows.push([b.anchor, b.cast, '-', '', '', '', '', b.ok]); return rows; }),
                objects: D.objects.filter(o => o.correct !== '?').map(o => [o.track, o.correct, o.owner, o.label_cls, o.make, o.model])};
  const r = await fetch('/save',{method:'POST',body:JSON.stringify(body)});
  document.getElementById('msg').textContent = await r.text();
};
render();
</script></body></html>"""
