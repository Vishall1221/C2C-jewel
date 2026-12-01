"""
Central configuration — ONE file: config.toml in the project root (or the file named by the
C2C_CONFIG environment variable).  Every setting has the same name as its environment variable;
the [sections] only group them.  Precedence: built-in defaults < .env (legacy, optional) <
config.toml < real environment variables (handy for one-off experiments).
Never put GEMINI_API_KEY in config.toml; on Vertex AI no key is needed at all.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .errors import UserError

try:
    from dotenv import dotenv_values
except ImportError:  # minimal fallback so the module works without python-dotenv
    def dotenv_values(path, encoding="utf-8"):
        out = {}
        try:
            for line in Path(path).read_text(encoding=encoding).splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    out[k.strip()] = v.strip().strip('"').strip("'")
        except OSError:
            pass
        return out

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
MODELS_DIR = ROOT / "models"
VIDEO_DIR = ROOT / "video"

DEFAULT_MODEL = "gemini-3.1-flash-lite"
ALLOWED_MODELS = {DEFAULT_MODEL}   # company rule: only Gemini 3.1 Flash-Lite
# Models Google has already shut down; calls with them always fail.
DEAD_MODELS = {
    "gemini-2.0-flash-lite", "gemini-2.0-flash-lite-001", "gemini-2.0-flash",
    "gemini-2.0-flash-001", "gemini-1.5-flash", "gemini-1.5-pro", "gemini-1.0-pro",
}


def config_file() -> Path:
    return Path(os.environ.get("C2C_CONFIG") or ROOT / "config.toml")


def _toml_values(path: Path) -> dict[str, str]:
    """config.toml -> {SETTING: text}. Sections only group settings; names are the env names."""
    import json
    if not path.is_file():
        return {}
    try:
        import tomllib
    except ImportError:                      # Python < 3.11
        import tomli as tomllib              # type: ignore[no-redef]
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:  # noqa: BLE001
        raise UserError(f"{path.name} is not valid TOML: {exc}") from exc
    out: dict[str, str] = {}

    def put(key: str, value) -> None:
        if isinstance(value, bool):
            out[key.upper()] = "1" if value else "0"
        elif isinstance(value, (dict, list)):
            out[key.upper()] = json.dumps(value)
        else:
            out[key.upper()] = str(value)
    for key, value in data.items():
        if isinstance(value, dict) and key.lower() in CONFIG_SECTIONS:
            for k, v in value.items():
                put(k, v)
        else:
            put(key, value)
    if "GEMINI_API_KEY" in out:
        raise UserError(f"Do not put GEMINI_API_KEY in {path.name}: use the environment / .env "
                        f"(or GEMINI_BACKEND = \"vertex\", which needs no key).")
    return out


CONFIG_SECTIONS = ("gemini", "device", "models", "video", "pipeline", "jewellery", "objects")


def _env() -> dict[str, str]:
    values = {k: v for k, v in dotenv_values(ROOT / ".env", encoding="utf-8-sig").items() if v is not None}
    values.update(_toml_values(config_file()))
    values.update(os.environ)
    return values


@dataclass
class GeminiConfig:
    api_key: str
    model: str = DEFAULT_MODEL
    backend: str = "api_key"    # api_key (Gemini Developer API) | vertex (Google Cloud, no key: ADC login)
    project: str = ""           # vertex: Google Cloud project id
    location: str = "global"    # vertex: region, "global" = Google picks capacity (fewer 503s)
    concurrency: int = 8        # requests in flight (the RPM window cap still applies)
    rpm: int = 12               # requests per minute (free tier is ~15; keep headroom)
    rpd: int = 450              # requests per day guard (free tier is ~500)


PERSON_DETECTORS = ("yolo11n", "yolo11s", "yolo11m", "rfdetr-small")
POSE_MODEL_NAMES = ("rtmw-x", "rtmpose-m", "off")
VERIFIERS = ("owlv2-base", "off")


@dataclass
class VideoConfig:
    sample_fps: float = 1.0
    cut_threshold: float = 3.0      # AdaptiveDetector ratio
    cut_min_content: float = 15.0   # minimum absolute HSV delta for a cut
    cut_window: int = 2             # neighbouring frames each side
    cut_min_len: int = 15           # minimum frames between cuts


@dataclass
class PipelineConfig:
    device: str = "auto"            # auto | cuda | mps | cpu
    person_detector: str = "yolo11s"  # yolo11n | yolo11s | yolo11m | rfdetr-small
    max_cast: int = 3
    execution: str = "parallel"     # parallel: DINOv2 batches + JPEG reads overlap the clothing-mask loop (73 -> 60 s on the test clip); serial: one thread
    static_skip: bool = False       # reuse boxes for ~identical samples. OFF: on the 10-min film 0% of samples qualified (median frame diff 14/255)
    face_first: bool = False        # experimental: run RF-DETR only on shots with a visible face
    face_tau: float = 0.45          # face-cluster merge threshold (average-link cosine)
    face_repair: dict = field(default_factory=dict)  # V2: merge_tau / double_tau / outlier_tau
    queue_size: int = 8             # bounded decode -> inference queue
    group_params: dict = field(default_factory=dict)  # V2: outfit-grouping overrides, e.g. {"join": 0.62}
    gate_params: dict = field(default_factory=dict)   # V2: frame-quality gates, e.g. {"preset": "v1"}
    # V2 outfit size: groups with fewer views (incl. near-duplicates, ~seconds on screen) than
    # min_outfit_views are dropped (1 = keep all: song montages have real 1-5 s outfits);
    # groups smaller than brief_outfit_views are kept but flagged "brief".
    track_split: bool = False       # V3 experiment (OFF, not measured on video): split a track whose faces turn into another person
    colour_norm: float = 0.0        # V3 experiment (OFF, not measured): remove the scene's colour cast before outfit colour
    min_outfit_views: int = 1
    brief_outfit_views: int = 5
    # Jewellery + foreground objects (accuracy first: one run per video)
    jewellery: bool = True          # body-part crops + one Gemini jewellery request per outfit
    objects: bool = True            # car / motorcycle / bicycle / handbag / cell phone per cast member
    pose_model: str = "rtmw-x"      # rtmw-x (whole-body, NON-COMMERCIAL COCO-WholeBody terms) | rtmpose-m (commercial) | off
    verifier: str = "owlv2-base"    # open-vocabulary second check on jewellery crops | off
    jewellery_min_views: int = 2    # an item is kept when seen in >= this many images (or verifier-confirmed)
    object_detector: str = "yolo11m"  # object pass (own stage, does not change person tracks)
    object_imgsz: int = 1280
    # `python -m c2c jewellery` (jewellery-only run for every recurring character)
    jewellery_min_screen_s: float = 5.0   # characters on screen at least this long (face clusters)
    jewellery_max_requests: int = 120     # new Gemini requests one jewellery run may send
    jewellery_tuning: dict = field(default_factory=dict)   # every other JEWELLERY_* setting (jewellery_only.configure)


@dataclass
class Config:
    gemini: GeminiConfig
    video: VideoConfig = field(default_factory=VideoConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)

    def scan_signature(self) -> dict:
        """Only settings that change scan results (not speed-only knobs)."""
        v, p = self.video, self.pipeline
        return {"fps": v.sample_fps, "thr": v.cut_threshold, "min": v.cut_min_content,
                "win": v.cut_window, "len": v.cut_min_len, "skip": p.static_skip,
                "face_first": p.face_first, "det": p.person_detector, "v": 4,
                **({"split": True} if p.track_split else {})}

    def accessory_signature(self) -> dict:
        p = self.pipeline
        return {"pose": p.pose_model, "verifier": p.verifier}

    def object_signature(self) -> dict:
        p = self.pipeline
        return {"det": p.object_detector, "imgsz": p.object_imgsz}

    def cast_signature(self) -> dict:
        """Settings of the face-clustering (cast) stage; re-run from the face store in ~1 s."""
        return {"tau": self.pipeline.face_tau, "repair": self.pipeline.face_repair, "v": 2}


def check_model(model: str) -> None:
    if model.strip().lower() in DEAD_MODELS:
        raise UserError(
            f"GEMINI_MODEL={model} has been shut down by Google. "
            f"Set GEMINI_MODEL={DEFAULT_MODEL} in .env."
        )
    if model.strip().lower() not in ALLOWED_MODELS:
        raise UserError(f"GEMINI_MODEL={model} is not allowed. Only {DEFAULT_MODEL} may be used.")


def _group_params(text: str) -> dict:
    """GROUP_PARAMS in .env: JSON object of grouping.GroupParams overrides."""
    import json
    if not text.strip():
        return {}
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise UserError('GROUP_PARAMS must be JSON, e.g. GROUP_PARAMS={"join": 0.62}') from exc
    from .grouping import GroupParams
    try:
        return GroupParams.from_dict(value).to_dict()
    except (TypeError, ValueError) as exc:
        raise UserError(str(exc)) from exc


def _gate_params(text: str) -> dict:
    """GATE_PARAMS in .env: JSON object of clothing.GateParams overrides ({"preset": "v1"} = V1 gates)."""
    import json
    if not text.strip():
        return {}
    try:
        value = json.loads(text)
        from .clothing import GateParams
        GateParams.from_dict(value)
    except (TypeError, ValueError) as exc:
        raise UserError(f"GATE_PARAMS: {exc}") from exc
    return value


def load_config() -> Config:
    env = _env()
    api_key = env.get("GEMINI_API_KEY", "").strip()
    if api_key == "your_key_here":
        api_key = ""

    def num(name, default, cast=int):
        try:
            return cast(env.get(name, default))
        except (TypeError, ValueError) as exc:
            raise UserError(f"{name} in .env must be a number.") from exc

    project = (env.get("GCP_PROJECT") or env.get("GOOGLE_CLOUD_PROJECT") or "").strip()
    backend = (env.get("GEMINI_BACKEND") or ("vertex" if project else "api_key")).strip().lower()
    gemini = GeminiConfig(
        api_key=api_key,
        backend=backend,
        project=project,
        location=(env.get("GCP_LOCATION") or env.get("GOOGLE_CLOUD_LOCATION") or "global").strip(),
        model=env.get("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        concurrency=num("GEMINI_CONCURRENCY", 8),
        rpm=num("GEMINI_RPM", 12),
        rpd=num("GEMINI_RPD", 450),
    )
    video = VideoConfig(sample_fps=num("SAMPLE_FPS", 1.0, float))
    pipeline = PipelineConfig(
        device=env.get("DEVICE", "auto").strip(),
        max_cast=num("MAX_CAST", 3),
        execution=env.get("EXECUTION", "parallel").strip(),
        static_skip=env.get("STATIC_SKIP", "0").strip() in ("1", "true", "yes"),
        face_first=env.get("FACE_FIRST", "0").strip() in ("1", "true", "yes"),
        face_tau=num("FACE_TAU", 0.45, float),
        person_detector=env.get("PERSON_DETECTOR", "yolo11s").strip().lower() or "yolo11s",
        group_params=_group_params(env.get("GROUP_PARAMS", "")),
        gate_params=_gate_params(env.get("GATE_PARAMS", "")),
        track_split=env.get("TRACK_SPLIT", "0").strip() in ("1", "true", "yes"),
        colour_norm=num("COLOUR_NORM", 0.0, float),
        min_outfit_views=max(1, num("MIN_OUTFIT_VIEWS", 1)),
        brief_outfit_views=max(1, num("BRIEF_OUTFIT_VIEWS", 5)),
        face_repair={k: num(e, d, float) for k, e, d in (
            ("merge_tau", "FACE_MERGE_TAU", 0.45), ("double_tau", "FACE_DOUBLE_TAU", 0.55),
            ("outlier_tau", "FACE_OUTLIER_TAU", 0.25), ("mean_link", "FACE_MEAN_LINK", 1.0))},
        jewellery=env.get("JEWELLERY", "1").strip() in ("1", "true", "yes"),
        objects=env.get("OBJECTS", "1").strip() in ("1", "true", "yes"),
        pose_model=env.get("POSE_MODEL", "rtmw-x").strip().lower() or "rtmw-x",
        verifier=env.get("VERIFIER", "owlv2-base").strip().lower() or "owlv2-base",
        jewellery_min_views=max(1, num("JEWELLERY_MIN_VIEWS", 2)),
        object_detector=env.get("OBJECT_DETECTOR", "yolo11m").strip().lower() or "yolo11m",
        object_imgsz=num("OBJECT_IMGSZ", 1280),
        jewellery_min_screen_s=max(0.0, num("JEWELLERY_MIN_SCREEN_S", 5.0, float)),
        jewellery_max_requests=max(1, num("JEWELLERY_MAX_REQUESTS", 120)),
        jewellery_tuning={k: v for k, v in env.items() if k.startswith("JEWELLERY_") and str(v).strip() != ""},
    )
    if gemini.backend not in ("api_key", "vertex"):
        raise UserError('GEMINI_BACKEND must be "vertex" (Google Cloud project) or "api_key".')
    if not 0 < video.sample_fps <= 30:
        raise UserError("SAMPLE_FPS must be greater than 0 and at most 30.")
    if not 1 <= pipeline.max_cast <= 3:
        raise UserError("MAX_CAST must be 1–3.")
    if not 1 <= gemini.concurrency <= 8 or gemini.rpm < 1 or gemini.rpd < 1:
        raise UserError("GEMINI_CONCURRENCY must be 1–8; GEMINI_RPM and GEMINI_RPD must be positive.")
    if pipeline.execution not in ("serial", "parallel") or pipeline.device not in ("auto", "cpu", "cuda", "mps"):
        raise UserError("Check DEVICE (auto/cpu/cuda/mps) and EXECUTION in .env.")
    if pipeline.person_detector not in PERSON_DETECTORS:
        raise UserError(f"PERSON_DETECTOR must be one of {', '.join(PERSON_DETECTORS)}.")
    if pipeline.pose_model not in POSE_MODEL_NAMES:
        raise UserError(f"POSE_MODEL must be one of {', '.join(POSE_MODEL_NAMES)}.")
    if pipeline.verifier not in VERIFIERS:
        raise UserError(f"VERIFIER must be one of {', '.join(VERIFIERS)}.")
    if pipeline.object_detector not in ("yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"):
        raise UserError("OBJECT_DETECTOR must be yolo11n/s/m/l/x.")
    if not 320 <= pipeline.object_imgsz <= 1920:
        raise UserError("OBJECT_IMGSZ must be 320-1920.")
    return Config(gemini=gemini, video=video, pipeline=pipeline)
