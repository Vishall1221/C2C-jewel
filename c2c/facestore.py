"""
facestore.py — V2: the scan's face data on disk, so face clustering can be re-run in
about a second (no re-scan) when FACE_TAU or the clustering logic changes.

    state/faces.npz          track_ids, track_vec (NaN row = no usable face vector),
                             face_track (index into track_ids), face_vec, face_quality,
                             face_time_ms, face_box
    state/face_tracks.json   track dicts in scan order (+ portrait files per track)
    state/face_portraits/    <track_id>-<k>.jpg for the two best faces of each track

`load_found()` rebuilds the scanner's `found` list: (track dict, vector | None, [Face]).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from .storage import read_json, write_json

DIM = 128
PORTRAITS = 2   # faces per track kept as JPEG (group_cast uses the top 2)


def _paths(state_dir: Path) -> tuple[Path, Path, Path]:
    state_dir = Path(state_dir)
    return state_dir / "faces.npz", state_dir / "face_tracks.json", state_dir / "face_portraits"


def has_store(state_dir: Path) -> bool:
    npz, js, _ = _paths(state_dir)
    return npz.is_file() and js.is_file()


def save_found(found: list, state_dir: Path) -> None:
    npz, js, pdir = _paths(state_dir)
    if pdir.exists():
        shutil.rmtree(pdir)
    pdir.mkdir(parents=True, exist_ok=True)
    dim = next((len(v) for _, v, _ in found if v is not None),
               next((len(f.vector) for _, _, fs in found for f in fs), DIM))
    track_ids, track_vec, rows = [], [], []
    ft, fv, fq, fms, fbox = [], [], [], [], []
    for ti, (track, vec, faces) in enumerate(found):
        track_ids.append(track["id"])
        track_vec.append(np.asarray(vec, np.float64) if vec is not None else np.full(dim, np.nan))
        portraits = []
        for k, face in enumerate(faces):
            ft.append(ti)
            fv.append(np.asarray(face.vector, np.float32))
            fq.append(face.quality)
            fms.append(face.time_ms)
            fbox.append(face.box)
            if k < PORTRAITS and face.portrait:
                name = f"{track['id']}-{k}.jpg"
                (pdir / name).write_bytes(face.portrait)
                portraits.append(name)
            else:
                portraits.append(None)
        rows.append({"track": track, "has_vector": vec is not None, "portraits": portraits})
    np.savez_compressed(
        npz,
        track_ids=np.array(track_ids, dtype=str),
        track_vec=np.stack(track_vec) if track_vec else np.zeros((0, dim), np.float32),
        face_track=np.array(ft, np.int32),
        face_vec=np.stack(fv) if fv else np.zeros((0, dim), np.float32),
        face_quality=np.array(fq, np.float64),
        face_time_ms=np.array(fms, np.int64),
        face_box=np.array(fbox, np.int32).reshape(-1, 4),
    )
    write_json(js, rows)


def load_arrays(state_dir: Path) -> dict:
    npz, _, _ = _paths(state_dir)
    with np.load(npz) as z:
        return {k: z[k] for k in z.files}


def load_found(state_dir: Path) -> list:
    """Rebuild `found` exactly as the scanner produced it (vectors, qualities, portraits)."""
    from .vision import Face
    _, js, pdir = _paths(state_dir)
    arr = load_arrays(state_dir)
    rows = read_json(js) or []
    per_track: list[list] = [[] for _ in rows]
    for n, ti in enumerate(arr["face_track"]):
        per_track[int(ti)].append(n)
    found = []
    for ti, row in enumerate(rows):
        faces = []
        for k, n in enumerate(per_track[ti]):
            name = row["portraits"][k] if k < len(row["portraits"]) else None
            faces.append(Face(
                vector=arr["face_vec"][n], quality=float(arr["face_quality"][n]),
                time_ms=int(arr["face_time_ms"][n]), box=tuple(int(v) for v in arr["face_box"][n]),
                portrait=(pdir / name).read_bytes() if name else b""))
        vec = arr["track_vec"][ti] if row["has_vector"] else None
        found.append((row["track"], vec, faces))
    return found
