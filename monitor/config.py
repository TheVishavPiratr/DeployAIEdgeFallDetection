"""Cameras, rooms and app settings, saved as JSON in data/monitor.json."""

from __future__ import annotations

import json
import platform
import threading
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CONFIG_FILE = DATA / "monitor.json"

# Sensitivity -> (change to the classifier's own threshold, seconds the fall must last)
SENSITIVITY = {
    "low": (+0.15, 1.5),
    "normal": (0.0, 1.0),
    "high": (-0.15, 0.5),
}
SENSITIVITY_LABELS = {"low": "Low - fewer false alarms", "normal": "Normal",
                      "high": "High - catches more falls"}

# Where the camera hangs decides which skeleton model is used (trained per viewpoint).
MOUNTS = {"eye": "Eye level (shelf, wall, table)", "high": "High (ceiling corner)"}
ROTATIONS = {0: "None", 90: "90° right", 180: "180°", 270: "90° left"}


def is_jetson() -> bool:
    return platform.machine() == "aarch64" and Path("/etc/nv_tegra_release").exists()


@dataclass
class Camera:
    name: str
    room: str
    source: str               # webcam index "0", rtsp://..., video file, or "gst:<pipeline>"
    mount: str = "eye"        # key of MOUNTS
    rotate: int = 0           # clockwise degrees, key of ROTATIONS
    enabled: bool = True
    model: str = "auto"       # "auto" (chosen by mount) or a model path from monitor.models
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


@dataclass
class Settings:
    sensitivity: str = "normal"
    recognize_people: bool = True   # face recognition of registered people (People screen)
    sound: bool = True
    save_clips: bool = True
    clip_pre: float = 5.0           # seconds of video kept before a fall
    clip_post: float = 5.0          # seconds recorded after it
    infer_fps: float = 15.0         # frames per second analysed per camera
    imgsz: int = 640
    half: bool = True               # FP16 on the GPU
    pose_model: str = "models/ultralytics__yolo11-pose/yolo11s-pose.pt"
    fall_model_eye: str = "models/trained/app3_eye_stgcn.pt"
    fall_model_high: str = "models/trained/app3_high_stgcn.pt"


def _load_dc(cls, d: dict):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


class Config:
    """Thread-safe holder of cameras + settings. UI edits, engine reads."""

    def __init__(self, path: Path = CONFIG_FILE):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.cameras: list[Camera] = []
        self.settings = Settings()
        if self.path.exists():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.settings = _load_dc(Settings, d.get("settings", {}))
            self.cameras = [_load_dc(Camera, c) for c in d.get("cameras", [])]

    def save(self):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            d = {"settings": asdict(self.settings), "cameras": [asdict(c) for c in self.cameras]}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=2), encoding="utf-8")
            tmp.replace(self.path)

    def camera(self, cam_id: str) -> Camera | None:
        with self.lock:
            return next((c for c in self.cameras if c.id == cam_id), None)

    def rooms(self) -> list[str]:
        with self.lock:
            return sorted({c.room for c in self.cameras})

    def upsert(self, cam: Camera):
        with self.lock:
            for i, c in enumerate(self.cameras):
                if c.id == cam.id:
                    self.cameras[i] = cam
                    break
            else:
                self.cameras.append(cam)
            self.save()

    def remove(self, cam_id: str):
        with self.lock:
            self.cameras = [c for c in self.cameras if c.id != cam_id]
            self.save()


def model_path(rel: str, prefer_engine: bool = True) -> Path:
    """Absolute path of a model; a TensorRT .engine next to the .pt wins (built on the
    Jetson with tools/export_tensorrt.py)."""
    p = Path(rel)
    p = p if p.is_absolute() else ROOT / p
    if prefer_engine and p.suffix == ".pt":
        eng = p.with_suffix(".engine")
        if eng.exists():
            return eng
    return p
