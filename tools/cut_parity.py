"""
Compare this project's cut list with PySceneDetect's AdaptiveDetector on the same video.

    python tools/cut_parity.py video/video.mkv            (needs scenedetect installed)
    python tools/cut_parity.py video/video.mkv --ref shared-cuts.json   (a saved benchmark list)
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c2c.video import FrameStream


def reference_cuts(video, ref):
    if ref:
        return [s["start_frame"] for s in json.load(open(ref))["shots"]]
    from scenedetect import AdaptiveDetector, SceneManager, open_video
    v = open_video(str(video)); m = SceneManager()
    m.add_detector(AdaptiveDetector(adaptive_threshold=3.0, min_content_val=15.0))
    m.detect_scenes(v, show_progress=False)
    return [s.get_frames() for s, _ in m.get_scene_list()]


ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--ref")
a = ap.parse_args()
fs = FrameStream(Path(a.video), fps=1.0)
for _ in fs: pass
mine = [s.start for s in fs.timeline.shots]
ref = reference_cuts(a.video, a.ref)
print(f"mine {len(mine)} shots, reference {len(ref)} shots")
print("exact:", len(set(mine) & set(ref)), "| only reference:", sorted(set(ref) - set(mine))[:10],
      "| only mine:", sorted(set(mine) - set(ref))[:10])
