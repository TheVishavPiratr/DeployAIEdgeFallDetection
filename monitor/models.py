"""Fall models a camera can use, found under models/, with plain-language names.

Two kinds:
  skeleton   GRU / ST-GCN / TSSTG classifiers. They run on the keypoints of the shared
             pose model (one pose pass for all these cameras), over a 1-2 s window.
  detector   YOLO detectors with a fall class (e.g. fallen / sitting / standing). They look
             at single frames; each detector runs as its own batch.

Hidden: pose models, backups (folders starting with "_"), byte-identical copies, and YOLO
models without a fall class (e.g. plain COCO models) - those can never raise an alarm.
"""

from __future__ import annotations

import hashlib
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path

import skeleton_models as sk

from .config import ROOT

MODELS_DIR = ROOT / "models"
EXTS = {".pt", ".pth", ".engine", ".onnx"}
AUTO = "auto"

GROUP_TEXT = {"eye": "for eye-level cameras", "high": "for ceiling cameras"}
ARCH_TEXT = {"gru": "GRU", "stgcn": "ST-GCN", "tsstg": "TSSTG"}


@dataclass
class ModelChoice:
    key: str          # path relative to the project, e.g. "models/trained/app3_eye_stgcn.pt"
    kind: str         # "skeleton" | "detector"
    label: str        # short name shown in the menu
    note: str         # one sentence shown under the menu


def is_fall_name(name: str) -> bool:
    n = name.lower().replace("-", "").replace("_", "").replace(" ", "")
    return "fall" in n and not n.startswith(("non", "no", "not"))


def _ultralytics_pickle(p: Path) -> bytes | None:
    try:
        with zipfile.ZipFile(p) as z:
            name = next((n for n in z.namelist() if n.endswith("data.pkl")), None)
            pkl = z.read(name) if name else b""
    except Exception:
        return None
    return pkl if b"ultralytics" in pkl else None


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def display_name(p: Path) -> str:
    """The model's own file name; generic names like best.pt keep their folder (hf_fall/best.pt)."""
    if p.stem.lower() in ("best", "last", "model", "weights"):
        return f"{p.parent.name}/{p.name}"
    return p.name


def _skeleton_choice(p: Path) -> ModelChoice:
    import torch
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "arch" in ck:
        arch = ARCH_TEXT.get(ck["arch"], ck["arch"])
        if "classes" in ck:
            what = GROUP_TEXT.get(ck.get("group"), "general")
        else:
            what = "fall / no fall"
        v = ck.get("val_video") or {}
        note = f"Body movement ({arch}), {what}."
        if v.get("videos"):
            note += (f" Tested on {v['videos']} videos: caught {v['recall'] * 100:.0f}% of falls, "
                     f"false alarm on {v['adl_fp_rate'] * 100:.1f}% of normal videos.")
        return ModelChoice(_rel(p), "skeleton", display_name(p), note)
    return ModelChoice(_rel(p), "skeleton", display_name(p),
                       "Body movement (TSSTG), 7 actions. Public model trained on Le2i. Not tested here yet.")


def _detector_choice(p: Path, pkl: bytes | None) -> ModelChoice | None:
    if pkl is not None and b"fall" not in pkl.lower():
        return None   # no fall class
    return ModelChoice(_rel(p), "detector", display_name(p),
                       "YOLO fall detector: looks for fallen people in each picture. Quick to react, "
                       "more false alarms when someone lies on a sofa or bed.")


_cache: list[ModelChoice] | None = None
_lock = threading.Lock()


def discover(refresh: bool = False) -> list[ModelChoice]:
    """All usable fall models, recommended ones first. Cached; refresh=True rescans."""
    global _cache
    with _lock:
        if _cache is not None and not refresh:
            return list(_cache)
        out: list[ModelChoice] = []
        seen: set[str] = set()
        for p in sorted(MODELS_DIR.rglob("*")) if MODELS_DIR.exists() else []:
            if not p.is_file() or p.suffix.lower() not in EXTS or ".cache" in p.parts:
                continue
            rel_parts = p.relative_to(MODELS_DIR).parts[:-1]
            if any(part.startswith("_") for part in rel_parts) or "pose" in p.stem.lower():
                continue
            if "face" in rel_parts or p.stem.lower().startswith(("face_", "osnet", "reid")):
                continue   # person-recognition models, not fall models
            digest = _md5(p)
            if digest in seen:
                continue
            seen.add(digest)
            try:
                if p.suffix.lower() in (".pt", ".pth"):
                    pkl = _ultralytics_pickle(p)
                    if pkl is None:
                        if sk.is_skeleton_checkpoint(p):
                            out.append(_skeleton_choice(p))
                        continue
                    c = _detector_choice(p, pkl)
                else:   # exported detector (.engine / .onnx): class names not readable cheaply
                    c = _detector_choice(p, None)
                if c:
                    out.append(c)
            except Exception:
                continue
        rank = {"skeleton": 0, "detector": 1}
        out.sort(key=lambda c: (rank[c.kind], "app3" not in c.key, "_eye_" not in c.key,
                                "stgcn" not in c.key, c.label))
        _cache = out
        return list(out)


def kind_of(path: Path) -> str:
    """'skeleton' or 'detector' for a model file (used for cameras saved with a model)."""
    rel = _rel(path)
    for c in discover():
        if c.key == rel:
            return c.kind
    if path.suffix.lower() in (".pt", ".pth") and _ultralytics_pickle(path) is None:
        return "skeleton"
    return "detector"


def label_of(key: str) -> str:
    if key in ("", AUTO):
        return "Automatic"
    return display_name(Path(key))
