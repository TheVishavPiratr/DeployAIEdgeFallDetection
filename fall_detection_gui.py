"""
Fall detection GUI - live webcam / IP camera / video file, running the YOLO model on CUDA.

    python fall_detection_gui.py

Panels
------
Left    model picker (fall detectors and skeleton classifiers under models/, ↻ rescans;
        backups, duplicates and models without a fall class are left out), what the
        model is and how well it tested, source (webcam / file / stream URL), Start/Stop,
        detection settings and options (hover any of them for help), actions
Centre  annotated video + live confidence graph (fall classes vs threshold)
Right   alarm status + hold timer, per-class confidence bars and who is in view, then
        tabs: Session (source, counters, last alarm, peak score), System (device, FPS,
        GPU load / memory / temperature), Alarms (double-click = snapshot) and Activity

Alarms latch (flashing red) until you press "Acknowledge". Every alarm is written to
results/live/events.csv with a snapshot and a clip (pre/post seconds) - same as the CLI.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import queue
import sys
import threading
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import live_fall_detection as live
import skeleton_models as sk

ROOT = live.ROOT
OUT = ROOT / "results" / "live"
MODEL_PATH = live.DEFAULT_MODEL
MODELS_DIR = ROOT / "models"
MODEL_EXT = {".pt", ".onnx", ".engine", ".torchscript"}
DATASETS_DIR = Path(r"D:\FallDetectionDatasets\processed")  # default folder for "File" browse

# palette
BG, PANEL, PANEL2, FG, MUTED = "#0f1216", "#181d24", "#222934", "#e8ebf0", "#8a94a3"
GREEN, ORANGE, RED, BLUE = "#2ecc71", "#f39c12", "#e74c3c", "#3498db"
CLASS_COL = {"fallen": RED, "sitting": ORANGE, "standing": GREEN, "person": BLUE,
             "nonfall": GREEN, "normal": GREEN}
EXTRA_COL = ["#9b59b6", "#1abc9c", "#e67e22", "#f1c40f", "#95a5a6"]

# Portrait mode: how the camera is turned. The frame is rotated back upright right after
# capture, so detection / pose / tracking / clips all work on the upright portrait image.
PORTRAIT_MODES = {
    "Off (landscape)": None,
    "Portrait - rotate 90° right": cv2.ROTATE_90_CLOCKWISE,
    "Portrait - rotate 90° left": cv2.ROTATE_90_COUNTERCLOCKWISE,
    "Upside down - rotate 180°": cv2.ROTATE_180,
}
FONT = ("Segoe UI", 10)
FONT_B = ("Segoe UI", 10, "bold")
FONT_BIG = ("Segoe UI", 20, "bold")
FONT_MONO = ("Consolas", 10)


# =========================================================================== models
def _ultralytics_pickle(p: Path) -> bytes | None:
    """The data.pkl of an Ultralytics checkpoint, read without unpickling; None for
    anything else. Ultralytics checkpoints reference the `ultralytics` package in their
    pickle; plain state-dict checkpoints (GRU / ST-GCN / TSSTG weights) don't, and
    can't be run by YOLO()."""
    import zipfile
    try:
        with zipfile.ZipFile(p) as z:
            name = next((n for n in z.namelist() if n.endswith("data.pkl")), None)
            pkl = z.read(name) if name else b""
    except Exception:
        return None
    return pkl if b"ultralytics" in pkl else None


def _file_hash(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_models():
    """Sort the model files under models/ into what the GUI can use.

    Returns (fall, skeleton, pose, hidden), the first three as {label: path}:
      fall     YOLO detectors that have a fall class
      skeleton GRU / ST-GCN / TSSTG classifiers (they run on top of a pose model)
      pose     YOLO pose models (only offered as the pose model for a classifier)
      hidden   {reason: count} for files left out: backups (in a folder starting with
               "_"), byte-identical duplicates, and detectors without a fall class
               (e.g. plain COCO models), which could never raise an alarm."""
    fall: dict[str, Path] = {}
    skeleton: dict[str, Path] = {}
    pose: dict[str, Path] = {}
    hidden: dict[str, int] = {}
    if not MODELS_DIR.exists():
        return fall, skeleton, pose, hidden
    seen: set[str] = set()
    for p in sorted(MODELS_DIR.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in MODEL_EXT | {".pth"} or ".cache" in p.parts:
            continue
        rel = p.relative_to(MODELS_DIR)
        label = rel.as_posix()
        if any(part.startswith("_") for part in rel.parts[:-1]):
            hidden["backup"] = hidden.get("backup", 0) + 1
            continue
        digest = _file_hash(p)
        if digest in seen:
            hidden["duplicate"] = hidden.get("duplicate", 0) + 1
            continue
        seen.add(digest)
        if p.suffix.lower() in (".pt", ".pth"):
            pkl = _ultralytics_pickle(p)
            if pkl is None:
                if sk.is_skeleton_checkpoint(p):
                    skeleton[label] = p
            elif is_pose_label(label):
                pose[label] = p
            elif b"fall" in pkl.lower():  # class names are plain strings in the pickle
                fall[label] = p
            else:
                hidden["no fall class"] = hidden.get("no fall class", 0) + 1
        else:  # exported formats: class names can't be read cheaply, so list them
            (pose if is_pose_label(label) else fall)[label] = p
    return fall, skeleton, pose, hidden


def offline_eval(model_path: Path) -> dict | None:
    """Best (largest) offline test of this model from results/*/summary.json, written by
    test_human_fall_detection.py; None if it was never tested."""
    best = None
    for f in (ROOT / "results").glob("*/summary.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            if Path(d["settings"]["model"]).resolve() != Path(model_path).resolve():
                continue
            o = d["overall"]
            if best is None or o["n"] > best["n"]:
                best = dict(o, datasets=d["settings"]["datasets"])
        except Exception:
            continue
    return best


def is_pose_label(label: str) -> bool:
    return "pose" in Path(label).stem.lower()


COCO_EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
              (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


def draw_tracks(frame, people, colors):
    """Skeleton mode: box + skeleton per tracked person, labelled with its top class."""
    h, w = frame.shape[:2]
    fs = max(0.45, min(1.0, w / 1000))
    lw = max(2, int(w / 400))
    for tid, box, kp, label, cname in people:
        col = hex_to_bgr(colors.get(cname, "#ffffff")) if cname else (200, 200, 200)
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, lw)
        for a, b in COCO_EDGES:
            if kp[a, 2] >= sk.CONF_MIN and kp[b, 2] >= sk.CONF_MIN:
                cv2.line(frame, (int(kp[a, 0]), int(kp[a, 1])), (int(kp[b, 0]), int(kp[b, 1])), col, max(1, lw - 1), cv2.LINE_AA)
        for x, y, c in kp:
            if c >= sk.CONF_MIN:
                cv2.circle(frame, (int(x), int(y)), lw + 1, (255, 255, 0), -1, cv2.LINE_AA)
        text = f"#{tid} {label}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        y0 = max(y1, th + 6)
        cv2.rectangle(frame, (x1, y0 - th - 6), (x1 + tw + 6, y0), col, -1)
        cv2.putText(frame, text, (x1 + 3, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def _no_boxes():
    """Empty result for live.draw(), which then only draws the status banner."""
    import torch
    z = torch.zeros(0)
    return SimpleNamespace(boxes=SimpleNamespace(xyxy=torch.zeros(0, 4), cls=z, conf=z))


def is_fall_name(name: str) -> bool:
    n = name.lower().replace("-", "").replace("_", "").replace(" ", "")
    return "fall" in n and not n.startswith(("non", "no", "not"))


def class_color(name: str, idx: int) -> str:
    if is_fall_name(name):
        return RED
    return CLASS_COL.get(name.lower().replace("-", "").replace("_", ""), EXTRA_COL[idx % len(EXTRA_COL)])


def hex_to_bgr(h: str) -> tuple[int, int, int]:
    return int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)


# =========================================================================== engine
class Settings:
    """Shared, live-editable settings (GUI writes, worker reads every frame)."""

    def __init__(self):
        self.thresh = 0.5
        self.hold = 0.5
        self.cooldown = 10.0
        self.reset = 2.0
        self.show_conf = 0.30
        self.imgsz = 640
        self.half = True
        self.overlay = True
        self.mirror = False
        self.rotate: int | None = None  # portrait mode: cv2.ROTATE_* applied to every frame
        self.save_clips = True
        self.realtime = True
        self.pre = 5.0
        self.post = 5.0


def draw_boxes(frame, result, names, min_conf):
    """Boxes + labels only (the GUI shows status itself); scaled to frame size."""
    h, w = frame.shape[:2]
    fs = max(0.45, min(1.0, w / 1000))
    th_line = max(2, int(w / 400))
    for box, c, conf in zip(result.boxes.xyxy.cpu().numpy().astype(int),
                            result.boxes.cls.cpu().numpy().astype(int),
                            result.boxes.conf.cpu().numpy()):
        if conf < min_conf:
            continue
        name = names[c]
        col = live.COLORS.get(name, (255, 255, 255))
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, th_line)
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        y0 = max(y1, th + 6)
        cv2.rectangle(frame, (x1, y0 - th - 6), (x1 + tw + 6, y0), col, -1)
        cv2.putText(frame, label, (x1 + 3, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    kp = getattr(result, "keypoints", None)  # pose models: draw the joints too
    if kp is not None and kp.data is not None and len(kp.data):
        pts = kp.data.cpu().numpy()
        for person, conf in zip(pts, result.boxes.conf.cpu().numpy()):
            if conf < min_conf:
                continue
            for x, y, *v in person:
                if not v or v[0] > 0.5:
                    cv2.circle(frame, (int(x), int(y)), max(2, th_line), (255, 255, 0), -1, cv2.LINE_AA)
    return frame


class Engine:
    """Owns the model and the capture/inference thread. Never touches Tk."""

    def __init__(self, settings: Settings, events: queue.Queue):
        self.s = settings
        self.events = events
        self.model = None
        self.model_path: Path | None = None
        self.names: dict[int, str] = {}
        self.fall_ids: list[int] = []
        self.person_ids: list[int] = []
        self.display: list[tuple[int, str]] = []  # classes shown as bars / graph lines
        self.colors: dict[str, str] = {}
        self.mode = "yolo"                     # "yolo" = detector, "skeleton" = pose + classifier
        self.clf: sk.SkeletonClassifier | None = None
        self.pose_path: Path | None = None
        self.tracker = sk.PoseSequencer()
        self.cuda = False
        self.dev = "cpu"
        self.device_str = "-"
        self.precision = "-"
        self.gpu_name = "-"
        self._half_loaded = None
        self.lock = threading.Lock()
        self.latest: dict | None = None
        self.seq = 0
        self.thread: threading.Thread | None = None
        self.reader = None
        self._stop = threading.Event()
        self.snap_request = threading.Event()

    # ---------------------------------------------------------------- model
    def load(self, path: Path = MODEL_PATH, pose_path: Path | None = None):
        """path = YOLO detector, or a skeleton classifier (then pose_path = YOLO pose model)."""
        import torch
        from ultralytics import YOLO
        self.cuda = torch.cuda.is_available()
        self.dev = 0 if self.cuda else "cpu"
        self.gpu_name = torch.cuda.get_device_name(0) if self.cuda else "none"
        clf = None
        if pose_path is not None:
            clf = sk.SkeletonClassifier(Path(path), "cuda:0" if self.cuda else "cpu")
            model = YOLO(str(pose_path))
            if getattr(model, "task", None) != "pose":
                raise ValueError(f"{Path(pose_path).name} is not a pose model")
        else:
            model = YOLO(str(path))
        keys = ("model", "model_path", "names", "fall_ids", "person_ids", "display", "colors",
                "mode", "clf", "pose_path")
        old = {k: getattr(self, k) for k in keys}
        try:
            self._apply_model(model, Path(path), clf, pose_path)
        except Exception:
            for k, v in old.items():
                setattr(self, k, v)
            if self.model is not None:
                self._setup()
            raise
        del old, model
        if self.cuda:
            torch.cuda.empty_cache()

    def _apply_model(self, model, path: Path, clf=None, pose_path=None):
        self.model, self.model_path = model, path
        self.clf, self.pose_path = clf, (Path(pose_path) if pose_path else None)
        self.mode = "skeleton" if clf is not None else "yolo"
        if clf is not None:
            self.tracker = sk.PoseSequencer(fps=clf.window_fps)
            self.names = dict(enumerate(clf.classes))
            self.fall_ids = [i for i, n in self.names.items() if n in clf.fall_classes]
            self.person_ids = []
            self.display = [(c, n) for c, n in self.names.items() if c in self.fall_ids] + \
                           [(c, n) for c, n in self.names.items() if c not in self.fall_ids]
        else:
            self.names = dict(model.names)
            self.fall_ids = [c for c, n in self.names.items() if is_fall_name(n)]
            self.person_ids = [c for c, n in self.names.items() if n.lower() == "person"]
            disp = [(c, n) for c, n in self.names.items() if c in self.fall_ids] + \
                   [(c, n) for c, n in self.names.items() if c not in self.fall_ids]
            if len(disp) > 6:  # e.g. 80 COCO classes: keep only fall + person
                disp = [(c, n) for c, n in disp if c in self.fall_ids or c in self.person_ids] or disp[:6]
            self.display = disp
        self.colors = {n: class_color(n, i) for i, (_, n) in enumerate(self.display)}
        live.COLORS.update({n: hex_to_bgr(col) for n, col in self.colors.items()})
        self._setup()

    @property
    def task(self) -> str:
        if self.mode == "skeleton" and self.clf is not None:
            return f"pose + {self.clf.kind.upper()}"
        return getattr(self.model, "task", "detect") if self.model is not None else "-"

    def _skeleton_step(self, r, t, frame_shape):
        """Pose result -> per-person tracks -> classifier on each full 2 s window."""
        import torch
        clf, s = self.clf, self.s
        boxes = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        kp = r.keypoints.data.cpu().numpy() if r.keypoints is not None else np.zeros((0, 17, 3), np.float32)
        if kp.shape[-1] == 2:  # no visibility channel
            kp = np.concatenate([kp, np.ones(kp.shape[:-1] + (1,), np.float32)], -1)
        keep = conf >= s.show_conf
        boxes, conf, kp = boxes[keep], conf[keep], kp[keep]
        dets = self.tracker.update(t, boxes, kp, conf)
        ready = self.tracker.ready()
        if ready:
            if clf.kind == "tsstg":
                h, w = frame_shape[:2]
                for _, tr in ready:
                    tr["probs"] = clf.predict(*sk.tsstg_input(np.stack(tr["k"]), w, h))[0]
            else:
                x = np.stack([sk.normalize_window(np.stack(tr["k"]), np.stack(tr["b"])) for _, tr in ready])
                for (_, tr), p in zip(ready, clf.predict(torch.from_numpy(x))):
                    tr["probs"] = p
        scores = {n: 0.0 for _, n in self.display}
        fall, people = 0.0, []
        for tid, i in dets:
            p = self.tracker.tracks[tid]["probs"]
            if p is None:
                label, cname = "buffering...", None
            else:
                for c, n in self.display:
                    scores[n] = max(scores[n], float(p[c]))
                f = clf.fall_score(p)
                fall = max(fall, f)
                if clf.binary:
                    label, cname = f"fall {f:.2f}", self.names[0] if f >= s.thresh else None
                else:
                    top = int(np.argmax(p))
                    label, cname = f"{self.names[top]} {p[top]:.2f}", self.names[top]
            people.append((tid, boxes[i], kp[i], label, cname))
        return scores, fall, people

    def _kw(self) -> dict:
        kw = dict(imgsz=self.s.imgsz, conf=0.05, device=self.dev, verbose=False)
        if self.cuda and self.s.half:
            kw["quantize"] = "fp16"
        return kw

    def _setup(self):
        """(Re)build the predictor so device/precision changes take effect, and warm up."""
        self.model.predictor = None
        self._half_loaded = self.s.half
        dummy = np.zeros((480, 640, 3), np.uint8)
        for _ in range(3):
            self.model.predict(dummy, **self._kw())
        p = self.model.predictor
        self.device_str = f"cuda:0" if self.cuda else "cpu"
        if p is not None and hasattr(p, "device"):
            self.device_str = str(p.device)
        fp16 = bool(getattr(getattr(p, "model", None), "fp16", False))
        self.precision = "FP16" if fp16 else "FP32"

    # ---------------------------------------------------------------- run
    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, source: str, resolution: str | None, transport: str = "auto"):
        """Non-blocking: connecting (which can take seconds for RTSP) happens on the worker
        thread; the GUI gets ("started", info) or ("open_failed", message)."""
        if self.s.half != self._half_loaded:
            self._setup()
        self._stop.clear()
        self.reader = None
        self.thread = threading.Thread(target=self._run, args=(source, resolution, transport), daemon=True)
        self.thread.start()

    def stop(self, wait: bool = False):
        self._stop.set()
        r = self.reader
        if r is not None and isinstance(r, live.LiveCapture):
            r.release()  # unblocks a stalled read / stops reconnect attempts
        if wait and self.thread:
            self.thread.join(timeout=3)

    def _run(self, source, resolution, transport):
        w = h = None
        if resolution and "x" in resolution:
            w, h = map(int, resolution.split("x"))
        try:
            reader, is_live, fps, n, info = live.open_source(source, w, h, transport=transport)
        except Exception as e:
            self.events.put(("stopped", "cancelled") if self._stop.is_set() else ("open_failed", str(e)))
            return
        if self._stop.is_set():
            reader.release()
            self.events.put(("stopped", "cancelled"))
            return
        self.reader = reader
        self.events.put(("started", dict(live=is_live, fps=fps, n=n, info=info)))
        self._loop(reader, is_live, fps, n, live.mask_url(source))

    def link_status(self) -> str | None:
        r = self.reader
        if isinstance(r, live.LiveCapture):
            extra = f", {r.reconnects} reconnect(s)" if r.reconnects else ""
            return r.status + extra
        return None

    def _loop(self, reader, is_live, src_fps, n_frames, source):
        s = self.s
        det = live.FallDetector(s.thresh, s.hold, s.cooldown, s.reset)
        self.tracker.reset()
        buf: deque = deque()
        clips: list[live.ClipWriter] = []
        ns = SimpleNamespace(thresh=s.thresh, show_conf=s.show_conf)
        t0 = time.monotonic()
        wall0 = t0
        i, fps, last = 0, 0.0, t0
        reason = "stopped"
        cur_rot = s.rotate
        try:
            while not self._stop.is_set():
                ok, frame = reader.read()
                if not ok:
                    err = getattr(reader, "error", None)
                    reason = f"error: {err}" if err else ("end of video" if not is_live else "stream closed")
                    break
                if frame is None:  # stalled or reconnecting - keep waiting
                    continue
                if s.rotate != cur_rot:  # orientation changed while running: old pose
                    cur_rot = s.rotate   # windows and half-written clips no longer fit
                    self.tracker.reset()
                    buf.clear()
                    for c in clips:
                        c.w.release()
                    clips = []
                if cur_rot is not None:  # portrait mode: the model itself sees the upright frame
                    frame = cv2.rotate(frame, cur_rot)
                if s.mirror:
                    frame = cv2.flip(frame, 1)
                i += 1
                t = time.monotonic() - t0 if is_live else i / src_fps

                ti = time.perf_counter()
                r = self.model.predict(frame, **self._kw())[0]
                inf_ms = (time.perf_counter() - ti) * 1000

                tracks = None
                if self.mode == "skeleton":
                    scores, fall, tracks = self._skeleton_step(r, t, frame.shape)
                    inf_ms = (time.perf_counter() - ti) * 1000
                    people = len(tracks)
                    detail = [f"#{tid} {label}" for tid, _, _, label, _ in tracks]
                else:
                    cls = r.boxes.cls.cpu().numpy().astype(int)
                    conf = r.boxes.conf.cpu().numpy()
                    scores = {n: float(conf[cls == c].max()) if (cls == c).any() else 0.0
                              for c, n in self.display}
                    fmask = np.isin(cls, self.fall_ids)
                    fall = float(conf[fmask].max()) if fmask.any() else 0.0
                    shown = conf >= s.show_conf
                    keep = shown & np.isin(cls, self.person_ids) if self.person_ids else shown
                    people = int(keep.sum())
                    counts = Counter(self.names[c] for c in cls[shown])
                    detail = [f"{n} ×{k}" for n, k in counts.most_common(4)]

                det.thresh, det.hold, det.cooldown, det.reset = s.thresh, s.hold, s.cooldown, s.reset
                state, progress = det.update(t, fall)

                now = time.monotonic()
                inst = 1.0 / max(now - last, 1e-6)
                fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
                last = now

                ns.thresh, ns.show_conf = s.thresh, s.show_conf
                if tracks is not None:
                    vis = live.draw(draw_tracks(frame.copy(), tracks, self.colors), _no_boxes(),
                                    self.names, state, progress, fps, fall, ns)
                else:
                    vis = live.draw(frame.copy(), r, self.names, state, progress, fps, fall, ns)

                if state == "ALARM":
                    # MPEG-4 can't encode above ~65 fps (files can be processed faster than real time)
                    self._alarm(vis, t, fall, buf, clips, min(max(fps, 5.0), 60.0), source)
                else:
                    clips = [c for c in clips if c.write(vis)]

                if s.save_clips:
                    buf.append(cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
                    while len(buf) > max(1, int(s.pre * max(fps, 5.0))):
                        buf.popleft()
                elif buf:
                    buf.clear()

                if self.snap_request.is_set():
                    self.snap_request.clear()
                    p = OUT / "snapshots" / f"manual_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                    cv2.imwrite(str(p), vis)
                    self.events.put(("info", f"Snapshot saved: {p.name}"))

                if not s.overlay:
                    view = frame
                elif tracks is not None:
                    view = draw_tracks(frame.copy(), tracks, self.colors)
                else:
                    view = draw_boxes(frame.copy(), r, self.names, s.show_conf)
                with self.lock:
                    self.latest = dict(
                        frame=view, state=state, progress=progress,
                        scores=scores, fall=fall, people=people, detail=detail,
                        fps=fps, inf_ms=inf_ms, t=t,
                        frame_i=i, n_frames=n_frames, live=is_live)
                    self.seq += 1

                if not is_live and s.realtime:  # play files at their real speed
                    lag = (wall0 + i / src_fps) - time.monotonic()
                    if lag > 0:
                        time.sleep(lag)
                    else:
                        wall0 -= lag  # don't try to catch up after slow frames
        except Exception as e:  # report to GUI instead of dying silently
            reason = f"error: {type(e).__name__}: {e}"
        finally:
            for c in clips:
                c.w.release()
            reader.release()
            self.events.put(("stopped", reason))

    def _alarm(self, vis, t, conf, buf, clips, clip_fps, source):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap = OUT / "snapshots" / f"fall_{stamp}.jpg"
        cv2.imwrite(str(snap), vis)
        clip = ""
        if self.s.save_clips:
            frames = [cv2.imdecode(b, cv2.IMREAD_COLOR) for b in buf] + [vis]
            clip_path = OUT / "clips" / f"fall_{stamp}.mp4"
            clips.append(live.ClipWriter(clip_path, frames, clip_fps, self.s.post))
            clip = str(clip_path)
        f = OUT / "events.csv"
        new = not f.exists()
        with open(f, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["wall_time", "source", "stream_time_s", "fallen_conf", "snapshot", "clip"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), source, f"{t:.2f}",
                        f"{conf:.3f}", str(snap), clip])
        self.events.put(("alarm", dict(time=datetime.now().strftime("%H:%M:%S"), t=t, conf=conf,
                                       snap=str(snap), clip=clip)))


class GpuMonitor:
    def __init__(self):
        self.h = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            pass

    def read(self) -> dict | None:
        if self.h is None:
            return None
        try:
            u = self.nv.nvmlDeviceGetUtilizationRates(self.h)
            m = self.nv.nvmlDeviceGetMemoryInfo(self.h)
            temp = self.nv.nvmlDeviceGetTemperature(self.h, self.nv.NVML_TEMPERATURE_GPU)
            try:
                power = self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000
            except Exception:
                power = None
            return dict(util=u.gpu, mem_used=m.used / 2**20, mem_total=m.total / 2**20, temp=temp, power=power)
        except Exception:
            return None


# =========================================================================== widgets
class Tip:
    """Help text shown while the mouse is over a widget."""

    def __init__(self, widget, text: str):
        self.widget, self.text, self.top = widget, text, None
        widget.bind("<Enter>", self.show, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")

    def show(self, _=None):
        if self.top is not None or not self.text:
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.top = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tk.Label(tw, text=self.text, bg="#2b3340", fg=FG, font=("Segoe UI", 9), justify="left",
                 wraplength=320, padx=8, pady=5).pack()

    def hide(self, _=None):
        if self.top is not None:
            self.top.destroy()
            self.top = None


TIPS = {
    "thresh": "Fall score needed to count as a possible fall.\nLower = more sensitive, but more "
              "false alarms. Higher = fewer false alarms, but falls can be missed.\n"
              "Skeleton models set this to their own tuned value when loaded.",
    "hold": "How long the fall score must stay above the threshold before the alarm fires. "
            "Filters out one-frame blips.",
    "cooldown": "Minimum time between two alarms. A new alarm also needs the score to drop "
                "below the threshold first.",
    "show_conf": "Detections below this confidence are ignored: not drawn and not counted. "
                 "In skeleton mode such people are also not tracked.",
    "half": "Half precision on the GPU: about 2x faster, same accuracy. Applied at the next Start.",
    "overlay": "Draw boxes and skeletons on the video.",
    "mirror": "Flip the picture left-right (natural for a front-facing webcam).",
    "save_clips": "Save an MP4 of the seconds before and after every alarm to results/live/clips.",
    "realtime": "Play video files at their normal speed. Off = process as fast as possible.",
    "portrait": "Use when the camera is mounted sideways or upside down: frames are rotated "
                "upright before detection.",
    "beep": "Play a sound when an alarm fires.",
    "repeat": "Repeat the sound every few seconds until you press Acknowledge.",
}


class Bar(tk.Canvas):
    """Horizontal confidence bar with optional threshold marker."""

    def __init__(self, master, label, color, width=280, height=26):
        super().__init__(master, width=width, height=height, bg=PANEL, highlightthickness=0)
        self.label, self.color, self.w, self.h = label, color, width, height
        self.set(0.0)

    def set(self, value: float, marker: float | None = None, text: str | None = None):
        self.delete("all")
        lw = 72
        bw = self.w - lw - 48
        self.create_text(0, self.h / 2, text=self.label, anchor="w", fill=FG, font=FONT)
        self.create_rectangle(lw, 5, lw + bw, self.h - 5, fill=PANEL2, outline="")
        self.create_rectangle(lw, 5, lw + bw * max(0.0, min(1.0, value)), self.h - 5, fill=self.color, outline="")
        if marker is not None:
            x = lw + bw * marker
            self.create_line(x, 1, x, self.h - 1, fill="white", width=2)
        self.create_text(self.w, self.h / 2, text=text if text is not None else f"{value:.2f}",
                         anchor="e", fill=FG, font=FONT_MONO)


class Graph(tk.Canvas):
    """Scrolling plot of per-class confidence vs. time with threshold line."""

    def __init__(self, master, window_s=30.0, **kw):
        super().__init__(master, bg=PANEL, highlightthickness=0, **kw)
        self.window = window_s
        self.data: deque = deque()
        self.series: list[tuple[str, str, bool]] = []  # (class name, colour, is_fall)

    def set_series(self, series):
        self.series = series
        self.clear()

    def add(self, t, scores, state):
        self.data.append((t, dict(scores), state))
        while self.data and self.data[0][0] < t - self.window:
            self.data.popleft()

    def clear(self):
        self.data.clear()

    def redraw(self, thresh):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 50 or h < 40:
            return
        l, r, top, bot = 34, 10, 22, 20
        pw, ph = w - l - r, h - top - bot
        for v in (0, 0.25, 0.5, 0.75, 1.0):
            y = top + ph * (1 - v)
            self.create_line(l, y, l + pw, y, fill=PANEL2)
            self.create_text(l - 4, y, text=f"{v:.2f}".rstrip("0").rstrip("."), anchor="e", fill=MUTED, font=("Segoe UI", 8))
        self.create_text(l + pw, h - 4, text="now", anchor="se", fill=MUTED, font=("Segoe UI", 8))
        self.create_text(l, h - 4, text=f"-{self.window:.0f}s", anchor="sw", fill=MUTED, font=("Segoe UI", 8))
        if not self.data:
            return
        t_end = self.data[-1][0]
        x = lambda t: l + pw * (1 - (t_end - t) / self.window)
        y = lambda v: top + ph * (1 - v)
        # shade periods in fall state
        start = None
        for t, _, st in self.data:
            if st in ("FALL", "ALARM") and start is None:
                start = t
            elif st not in ("FALL", "ALARM") and start is not None:
                self.create_rectangle(x(start), top, x(t), top + ph, fill="#3a1717", outline="")
                start = None
        if start is not None:
            self.create_rectangle(x(start), top, x(t_end), top + ph, fill="#3a1717", outline="")
        ty = y(thresh)
        self.create_line(l, ty, l + pw, ty, fill="white", dash=(4, 3))
        self.create_text(l + 4, ty - 2, text=f"threshold {thresh:.2f}", anchor="sw", fill="white", font=("Segoe UI", 8))
        for name, col, is_fall in sorted(self.series, key=lambda s: s[2]):  # fall lines on top
            pts = []
            for d in self.data:
                pts += [x(d[0]), y(d[1].get(name, 0.0))]
            if len(pts) >= 4:
                self.create_line(*pts, fill=col, width=2 if is_fall else 1)
        lx = l + pw - 70 * len(self.series)
        for k, (name, col, _) in enumerate(self.series):
            self.create_rectangle(lx + k * 70, 3, lx + k * 70 + 10, 11, fill=col, outline="")
            self.create_text(lx + k * 70 + 14, 7, text=name[:9], anchor="w", fill=MUTED, font=("Segoe UI", 8))


# =========================================================================== app
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Fall Detection - live monitor")
        self.configure(bg=BG)
        self.geometry("1500x900")
        self.minsize(1200, 760)
        try:
            self.state("zoomed")
        except tk.TclError:
            pass
        for d in ("snapshots", "clips"):
            (OUT / d).mkdir(parents=True, exist_ok=True)

        self.s = Settings()
        self.events: queue.Queue = queue.Queue()
        self.engine = Engine(self.s, self.events)
        self.gpu = GpuMonitor()
        self.model_ready = False
        self.last_seq = -1
        self.last_frame = None
        self.photo = None
        self.alarm_active = False
        self.flash_on = False
        self.last_beep = 0.0
        self.n_alarms = 0          # this run
        self.started_at = None
        self.event_rows: dict[str, dict] = {}
        self.peak = 0.0            # highest fall score this run
        self.flagged = 0.0         # seconds spent in "possible fall" / "fall" this run
        self.prev_t = None
        self.last_alarm = "-"
        self.hidden_note = ""
        self._thr_from_model = False

        self._style()
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.bind("<space>", lambda e: self.toggle())
        self.bind("<Key-a>", lambda e: self.acknowledge())

        self.load_selected_model()
        self.after(15, self.poll)
        self.after(250, self.slow_poll)
        self.after(400, self.flash)

    # ------------------------------------------------------------------ layout
    def _style(self):
        st = ttk.Style(self)
        st.theme_use("clam")
        st.configure(".", background=PANEL, foreground=FG, font=FONT, fieldbackground=PANEL2)
        st.configure("TFrame", background=PANEL)
        st.configure("Bg.TFrame", background=BG)
        st.configure("TLabel", background=PANEL, foreground=FG)
        st.configure("Muted.TLabel", foreground=MUTED)
        st.configure("H.TLabel", font=("Segoe UI", 11, "bold"), foreground=FG)
        st.configure("TCheckbutton", background=PANEL, foreground=FG)
        st.map("TCheckbutton", background=[("active", PANEL)])
        st.configure("TRadiobutton", background=PANEL, foreground=FG)
        st.map("TRadiobutton", background=[("active", PANEL)])
        st.configure("TButton", background=PANEL2, foreground=FG, borderwidth=0, padding=(10, 6))
        st.map("TButton", background=[("active", "#2d3642"), ("disabled", PANEL)],
               foreground=[("disabled", MUTED)])
        st.configure("Start.TButton", background="#1f6f43", font=FONT_B)
        st.map("Start.TButton", background=[("active", "#26894f"), ("disabled", PANEL2)])
        st.configure("Stop.TButton", background="#8e2b22", font=FONT_B)
        st.map("Stop.TButton", background=[("active", "#a8352a")])
        st.configure("Ack.TButton", background="#b03a2e", font=FONT_B)
        st.configure("TCombobox", fieldbackground=PANEL2, background=PANEL2, foreground=FG, arrowcolor=FG)
        st.map("TCombobox", fieldbackground=[("readonly", PANEL2)], foreground=[("readonly", FG)])
        st.configure("TEntry", fieldbackground=PANEL2, foreground=FG, insertcolor=FG)
        st.configure("Treeview", background=PANEL2, fieldbackground=PANEL2, foreground=FG, rowheight=22, borderwidth=0)
        st.configure("Treeview.Heading", background=PANEL, foreground=MUTED, borderwidth=0)
        st.map("Treeview", background=[("selected", "#2d4a6b")])
        st.configure("Horizontal.TScale", background=BLUE, troughcolor=PANEL2, borderwidth=0,
                     lightcolor=BLUE, darkcolor=BLUE, bordercolor=PANEL)
        st.configure("Hold.Horizontal.TProgressbar", troughcolor=PANEL2, background=ORANGE, borderwidth=0)
        st.configure("Seek.Horizontal.TProgressbar", troughcolor=PANEL2, background=BLUE, borderwidth=0)
        st.configure("TNotebook", background=PANEL, borderwidth=0, tabmargins=(0, 0, 0, 0))
        st.configure("TNotebook.Tab", background=PANEL2, foreground=MUTED, padding=(9, 4), borderwidth=0)
        st.map("TNotebook.Tab", background=[("selected", "#2d3642")], foreground=[("selected", FG)])

    def section(self, parent, title):
        f = ttk.Frame(parent, padding=(12, 8))
        f.pack(fill="x", pady=(0, 6))
        ttk.Label(f, text=title, style="H.TLabel").pack(anchor="w", pady=(0, 4))
        return f

    def _build(self):
        root = ttk.Frame(self, style="Bg.TFrame", padding=8)
        root.pack(fill="both", expand=True)
        left = ttk.Frame(root, style="Bg.TFrame", width=300)
        left.pack(side="left", fill="y", padx=(0, 8))
        left.pack_propagate(False)
        right = ttk.Frame(root, style="Bg.TFrame", width=340)
        right.pack(side="right", fill="y", padx=(8, 0))
        right.pack_propagate(False)
        centre = ttk.Frame(root, style="Bg.TFrame")
        centre.pack(side="left", fill="both", expand=True)
        self._build_left(left)
        self._build_centre(centre)
        self._build_right(right)

    def _build_left(self, p):
        f = self.section(p, "Model")
        row = ttk.Frame(f)
        row.pack(fill="x")
        self.model_var = tk.StringVar()
        self.model_box = ttk.Combobox(row, textvariable=self.model_var, state="readonly")
        self.model_box.pack(side="left", fill="x", expand=True)
        self.model_box.bind("<<ComboboxSelected>>", lambda e: self.load_selected_model())
        self.model_box.configure(postcommand=self._widen_model_list)
        self.model_tip = Tip(self.model_box, "")
        self.model_refresh = ttk.Button(row, text="↻", width=3, command=self.refresh_models)
        self.model_refresh.pack(side="left", padx=(4, 0))
        self.pose_holder = ttk.Frame(f)  # keeps the pose row directly under the model row
        self.pose_holder.pack(fill="x")
        self.pose_row = ttk.Frame(self.pose_holder)
        ttk.Label(self.pose_row, text="Pose").pack(side="left")
        self.pose_var = tk.StringVar()
        self.pose_box = ttk.Combobox(self.pose_row, textvariable=self.pose_var, state="readonly")
        self.pose_box.pack(side="left", fill="x", expand=True, padx=(6, 0))
        self.pose_box.bind("<<ComboboxSelected>>", lambda e: self.load_selected_model())
        self.model_info = ttk.Label(f, text="", style="Muted.TLabel", wraplength=275, justify="left")
        self.model_info.pack(anchor="w", pady=(4, 0))
        self.refresh_models(load=False)

        f = self.section(p, "Source")
        self.src_type = tk.StringVar(value="Webcam")
        row = ttk.Frame(f)
        row.pack(fill="x")
        for v in ("Webcam", "File", "Stream"):
            ttk.Radiobutton(row, text=v, value=v, variable=self.src_type, command=self._src_changed).pack(side="left", padx=(0, 10))
        holder = ttk.Frame(f)  # keeps webcam/path rows above the Start button when swapped
        holder.pack(fill="x")
        self.cam_row = ttk.Frame(holder)
        ttk.Label(self.cam_row, text="Camera").pack(side="left")
        self.cam_idx = ttk.Combobox(self.cam_row, values=[str(i) for i in range(5)], width=4, state="readonly")
        self.cam_idx.set("0")
        self.cam_idx.pack(side="left", padx=6)
        self.cam_res = ttk.Combobox(self.cam_row, values=["default", "640x480", "1280x720", "1920x1080"], width=10, state="readonly")
        self.cam_res.set("1280x720")
        self.cam_res.pack(side="left")
        self.path_row = ttk.Frame(holder)
        self.file_var, self.url_var = tk.StringVar(), tk.StringVar()
        self.path_entry = ttk.Entry(self.path_row, textvariable=self.file_var)
        self.path_entry.pack(side="left", fill="x", expand=True)
        self.path_entry.bind("<Return>", lambda e: self.toggle())
        self.browse_btn = ttk.Button(self.path_row, text="...", width=3, command=self.browse)
        self.browse_btn.pack(side="left", padx=(4, 0))
        self.tr_row = ttk.Frame(holder)
        ttk.Label(self.tr_row, text="RTSP transport").pack(side="left")
        self.transport = ttk.Combobox(self.tr_row, values=["auto", "tcp", "udp"], width=6, state="readonly")
        self.transport.set("auto")
        self.transport.pack(side="left", padx=6)
        self.src_hint = ttk.Label(holder, text="", style="Muted.TLabel", wraplength=270)
        self._src_changed()

        self.start_btn = ttk.Button(f, text="Loading model...", style="Start.TButton", command=self.toggle, state="disabled")
        self.start_btn.pack(fill="x", pady=(10, 0))
        self.seek = ttk.Progressbar(f, style="Seek.Horizontal.TProgressbar", maximum=1.0)

        f = self.section(p, "Detection")
        self.sliders = {}
        self._slider(f, "thresh", "Fallen threshold", 0.05, 0.95, 0.05)
        self._slider(f, "hold", "Hold time (s)", 0.0, 3.0, 0.1)
        self._slider(f, "cooldown", "Alarm cooldown (s)", 0, 60, 1)
        self._slider(f, "show_conf", "Min box conf. shown", 0.05, 0.9, 0.05)

        f = self.section(p, "Options")
        self.vars = {}
        for key, text in (("half", "FP16 on GPU (applied at Start)"), ("overlay", "Show boxes / overlay"),
                          ("mirror", "Mirror webcam"), ("save_clips", "Save alarm clips"),
                          ("realtime", "Play files at real speed")):
            v = tk.BooleanVar(value=getattr(self.s, key))
            v.trace_add("write", lambda *_, k=key, var=v: setattr(self.s, k, var.get()))
            cb = ttk.Checkbutton(f, text=text, variable=v)
            cb.pack(anchor="w")
            Tip(cb, TIPS[key])
            self.vars[key] = v
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(4, 2))
        ttk.Label(row, text="Portrait mode").pack(side="left")
        self.portrait = ttk.Combobox(row, values=list(PORTRAIT_MODES), state="readonly", width=20)
        self.portrait.set("Off (landscape)")
        self.portrait.pack(side="left", padx=(6, 0), fill="x", expand=True)
        self.portrait.bind("<<ComboboxSelected>>", lambda e: self._portrait_changed())
        Tip(row, TIPS["portrait"])
        row = ttk.Frame(f)
        row.pack(fill="x")
        self.beep_var = tk.BooleanVar(value=True)
        Tip(ttk.Checkbutton(row, text="Sound alarm", variable=self.beep_var), TIPS["beep"]).widget.pack(side="left")
        self.repeat_var = tk.BooleanVar(value=True)
        Tip(ttk.Checkbutton(row, text="repeat until ack.", variable=self.repeat_var),
            TIPS["repeat"]).widget.pack(side="left", padx=(10, 0))

        f = self.section(p, "Actions")
        row = ttk.Frame(f)
        row.pack(fill="x")
        ttk.Button(row, text="Snapshot", command=self.snapshot).pack(side="left", fill="x", expand=True, padx=(0, 3))
        ttk.Button(row, text="Output folder", command=lambda: os.startfile(OUT)).pack(side="left", fill="x", expand=True)
        self.msg = ttk.Label(f, text="", style="Muted.TLabel", wraplength=270)
        self.msg.pack(anchor="w", pady=(6, 0))

    def note(self, text: str):
        """Show a message under Actions and keep it in the Activity tab."""
        self.msg.configure(text=text)
        self.activity.insert(0, f"{datetime.now():%H:%M:%S}  {text}")
        if self.activity.size() > 200:
            self.activity.delete(200, "end")

    def _portrait_changed(self):
        self.s.rotate = PORTRAIT_MODES[self.portrait.get()]
        self.note(f"Portrait mode: {self.portrait.get()}"
                  + (" - person tracks restarted" if self.engine.running else ""))

    def _slider(self, parent, key, label, lo, hi, res):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(2, 2))
        head = ttk.Frame(row)
        head.pack(fill="x")
        Tip(ttk.Label(head, text=label + "  ⓘ"), TIPS[key]).widget.pack(side="left")
        fmt = "{:.2f}" if res < 0.1 else "{:.1f}" if res < 1 else "{:.0f}"
        val = ttk.Label(head, text=fmt.format(getattr(self.s, key)), font=FONT_MONO, foreground=BLUE)
        val.pack(side="right")

        def changed(v, k=key):
            v = round(round(float(v) / res) * res, 4)
            setattr(self.s, k, v)
            val.configure(text=fmt.format(v))

        sc = ttk.Scale(row, from_=lo, to=hi, orient="horizontal", command=changed)
        sc.set(getattr(self.s, key))
        sc.pack(fill="x")
        self.sliders[key] = sc

    def _build_centre(self, p):
        # graph is packed first (bottom) so the video can never push it off-screen
        gf = ttk.Frame(p, padding=(10, 6))
        gf.pack(side="bottom", fill="x", pady=(8, 0))
        ttk.Label(gf, text="Confidence over time (last 30 s)", style="H.TLabel").pack(anchor="w")
        self.graph = Graph(gf, height=150)
        self.graph.pack(fill="x", pady=(4, 0))
        vf = tk.Frame(p, bg="black", highlightthickness=6, highlightbackground=PANEL)
        vf.pack(fill="both", expand=True)
        vf.pack_propagate(False)
        self.video_frame = vf
        self.video = tk.Label(vf, bg="black", fg=MUTED, font=("Segoe UI", 14),
                              text="Choose a source and press Start  (Space)")
        self.video.pack(fill="both", expand=True)

    def _build_right(self, p):
        f = ttk.Frame(p, padding=(12, 10))
        f.pack(fill="x", pady=(0, 8))
        self.status_box = tk.Label(f, text="", font=FONT_BIG, fg="white", bg=MUTED, height=2)
        self.status_box.pack(fill="x")
        self.status_sub = ttk.Label(f, text="", style="Muted.TLabel", wraplength=310, justify="left")
        self.status_sub.pack(anchor="w", pady=(6, 2))
        self.hold_lbl = ttk.Label(f, text="Fall confirmation")
        self.hold_lbl.pack(anchor="w")
        Tip(self.hold_lbl, TIPS["hold"])
        self.hold_bar = ttk.Progressbar(f, style="Hold.Horizontal.TProgressbar", maximum=1.0)
        self.hold_bar.pack(fill="x", pady=(2, 6))
        self.ack_btn = ttk.Button(f, text="Acknowledge alarm  (A)", style="Ack.TButton", command=self.acknowledge)

        f = self.section(p, "Class confidence")
        self.bars_frame = ttk.Frame(f)
        self.bars_frame.pack(fill="x")
        self.bars: dict[str, Bar] = {}
        self.fall_bars: set[str] = set()
        self.people_lbl = ttk.Label(f, text="In view: -", wraplength=310, justify="left")
        self.people_lbl.pack(anchor="w", pady=(4, 0))

        tabs = ttk.Notebook(p)
        tabs.pack(fill="both", expand=True)
        self.tabs = tabs
        self.ind = {}
        self._indicator_tab(tabs, "Session", [
            ("source", "Source"), ("link", "Link"), ("res", "Resolution"), ("frames", "Frames"),
            ("uptime", "Running for"), ("alarms", "Alarms this run"), ("last", "Last alarm"),
            ("peak", "Peak fall score"), ("flagged", "Time flagged")])
        self._indicator_tab(tabs, "System", [
            ("device", "GPU"), ("prec", "Precision"), ("fps", "Pipeline FPS"), ("inf", "Inference"),
            ("util", "GPU load"), ("mem", "GPU memory"), ("temp", "GPU temp / power")])

        f = ttk.Frame(tabs, padding=(8, 8))
        tabs.add(f, text="Alarms")
        self.alarm_tab = f
        ttk.Label(f, text="Double-click a row to open its snapshot", style="Muted.TLabel").pack(anchor="w", pady=(0, 4))
        self.log = ttk.Treeview(f, columns=("time", "t", "conf", "clip"), show="headings", height=6)
        for c, txt, w in (("time", "Time", 80), ("t", "Video t", 70), ("conf", "Score", 60), ("clip", "Clip", 60)):
            self.log.heading(c, text=txt)
            self.log.column(c, width=w, anchor="center")
        self.log.pack(fill="both", expand=True)
        self.log.bind("<Double-1>", self.open_event)
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(6, 0))
        ttk.Button(row, text="Open clip", command=self.open_clip).pack(side="left")
        ttk.Button(row, text="events.csv", command=self.open_events_csv).pack(side="left", padx=(4, 0))
        ttk.Button(row, text="Clear", command=self.clear_log).pack(side="right")

        f = ttk.Frame(tabs, padding=(8, 8))
        tabs.add(f, text="Activity")
        self.activity = tk.Listbox(f, bg=PANEL2, fg=FG, font=("Consolas", 9), borderwidth=0,
                                   highlightthickness=0, selectbackground="#2d4a6b", activestyle="none")
        self.activity.pack(fill="both", expand=True)

    def _indicator_tab(self, tabs, title, rows):
        f = ttk.Frame(tabs, padding=(10, 8))
        tabs.add(f, text=title)
        for r, (k, label) in enumerate(rows):
            ttk.Label(f, text=label, style="Muted.TLabel").grid(row=r, column=0, sticky="w", pady=1)
            dot = tk.Label(f, text="●", bg=PANEL, fg=PANEL2, font=("Segoe UI", 9))
            dot.grid(row=r, column=1, padx=6)
            v = ttk.Label(f, text="-", font=FONT_MONO)
            v.grid(row=r, column=2, sticky="w")
            self.ind[k] = (v, dot)

    # ------------------------------------------------------------------ helpers
    def indicator(self, key, text, level=None):
        v, dot = self.ind[key]
        v.configure(text=text)
        dot.configure(fg={"ok": GREEN, "warn": ORANGE, "bad": RED, None: PANEL2}[level])

    def set_status(self, text, color, sub=""):
        self.status_box.configure(text=text, bg=color)
        self.status_sub.configure(text=sub)

    def _src_changed(self):
        for w in (self.cam_row, self.path_row, self.tr_row, self.src_hint):
            w.pack_forget()
        t = self.src_type.get()
        if t == "Webcam":
            self.cam_row.pack(fill="x", pady=(8, 0))
            return
        self.path_row.pack(fill="x", pady=(8, 0))
        if t == "File":
            self.path_entry.configure(textvariable=self.file_var, show="")
            self.browse_btn.pack(side="left", padx=(4, 0))
            self.src_hint.configure(text="Video file (.mp4 .avi .mov ...)")
        else:
            self.path_entry.configure(textvariable=self.url_var)
            self.browse_btn.pack_forget()
            self.tr_row.pack(fill="x", pady=(6, 0))
            self.src_hint.configure(text="rtsp://user:pass@IP:554/path  (Enter = connect; TLS auto-detected)\n"
                                         "Hikvision /Streaming/Channels/101 · Dahua /cam/realmonitor?channel=1&subtype=0")
        self.src_hint.pack(anchor="w", pady=(4, 0))

    def browse(self):
        p = filedialog.askopenfilename(initialdir=DATASETS_DIR if DATASETS_DIR.exists() else ROOT,
                                       filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.mpg *.wmv"), ("All", "*.*")])
        if p:
            self.file_var.set(p)

    # ------------------------------------------------------------------ model selection
    def refresh_models(self, load=True):
        fall, skel, pose, hidden = discover_models()
        self.models: dict[str, Path] = {f"{rel}  [YOLO detector]": p for rel, p in fall.items()}
        self.skeleton_labels: set[str] = set()
        for rel, p in skel.items():
            stem = p.stem.lower()
            kind = "TSSTG" if "tsstg" in stem else "ST-GCN" if "stgcn" in stem else "GRU" if "gru" in stem else "skeleton"
            label = f"{rel}  [pose + {kind}]"
            self.skeleton_labels.add(label)
            self.models[label] = p
        self.pose_models = dict(pose)
        self.hidden_note = ", ".join(f"{why}: {n}" for why, n in hidden.items())
        self.model_tip.text = ("Lists fall detectors and skeleton classifiers in models/.\n"
                               + (f"Not listed - {self.hidden_note}." if self.hidden_note else ""))
        labels = list(self.models)
        self.model_box.configure(values=labels)
        self.pose_box.configure(values=list(self.pose_models))
        if self.pose_var.get() not in self.pose_models and self.pose_models:
            pref = [k for k in self.pose_models if "yolo11s-pose" in k] or list(self.pose_models)
            self.pose_var.set(pref[0])
        cur = self.model_var.get()
        if cur not in self.models:
            default = next((k for k, v in self.models.items() if v.resolve() == Path(MODEL_PATH).resolve()), None)
            self.model_var.set(default or (labels[0] if labels else ""))
        self._show_pose_row()
        if not labels:
            self.model_info.configure(text=f"No models found in {MODELS_DIR}")
        elif not load:
            self.model_info.configure(text=f"{len(labels)} fall models, {len(pose)} pose models in models/")
        if load:
            self.note(f"Models rescanned: {len(fall)} detectors, {len(skel)} skeleton classifiers, "
                      f"{len(pose)} pose models" + (f" (hidden: {self.hidden_note})" if self.hidden_note else ""))

    def _show_pose_row(self):
        if self.model_var.get() in self.skeleton_labels:
            self.pose_row.pack(fill="x", pady=(4, 0))
        else:
            self.pose_row.pack_forget()

    def _widen_model_list(self):
        """Make the drop-down list wide enough for long model paths."""
        try:
            n = max((len(s) for s in self.model_box.cget("values")), default=30)
            pop = self.model_box.tk.call("ttk::combobox::PopdownWindow", self.model_box)
            self.model_box.tk.call(f"{pop}.f.l", "configure", "-width", n + 2)
        except tk.TclError:
            pass

    def load_selected_model(self):
        if self.engine.running:
            return
        label = self.model_var.get()
        path = self.models.get(label)
        self._show_pose_row()
        if path is None:
            self.set_status("NO MODEL", RED, "put models in models/ and press ↻")
            return
        pose = None
        if label in self.skeleton_labels:
            pose = self.pose_models.get(self.pose_var.get())
            if pose is None:
                self.set_status("NO POSE MODEL", RED, "skeleton models need a *-pose.pt in models/")
                return
        self.model_ready = False
        self._lock_model_ui(True)
        self.start_btn.configure(text="Loading model...", state="disabled")
        self.set_status("LOADING MODEL", MUTED, f"{path.name}" + (f" + {pose.name}" if pose else "") + " ...")
        threading.Thread(target=self._load_model, args=(path, pose), daemon=True).start()

    def _lock_model_ui(self, locked: bool):
        st = "disabled" if locked else "readonly"
        self.model_box.configure(state=st)
        self.pose_box.configure(state=st)
        self.model_refresh.configure(state="disabled" if locked else "normal")

    def _load_model(self, path, pose=None):
        try:
            self.engine.load(path, pose)
            self.events.put(("ready", None))
        except Exception as e:
            self.events.put(("fatal", f"{path.name}\n\n{type(e).__name__}: {e}"))

    def _model_loaded(self):
        e = self.engine
        for w in self.bars_frame.winfo_children():
            w.destroy()
        self.bars = {}
        self.fall_bars = {e.names[c] for c in e.fall_ids}
        many = len(e.display) > 6
        for _, n in e.display:
            b = Bar(self.bars_frame, n[:10], e.colors[n], width=310, height=20 if many else 26)
            b.pack(anchor="w", pady=0 if many else 1)
            self.bars[n] = b
        series = [(c, n) for c, n in e.display if c in e.fall_ids] + \
                 [(c, n) for c, n in e.display if c not in e.fall_ids][:max(0, 4 - len(e.fall_ids))]
        self.graph.set_series([(n, e.colors[n], n in self.fall_bars) for _, n in series])
        names = ", ".join(e.names.values()) if len(e.names) <= 6 else f"{len(e.names)} classes"
        size = e.model_path.stat().st_size / 2**20
        if e.mode == "skeleton":
            c = e.clf
            cam = {"eye": "eye-level camera", "high": "high-mounted camera"}.get(c.group)
            mt = c.metrics or {}
            lines = [f"{c.kind.upper()} on {e.pose_path.name} · {names}",
                     f"Alarm: {' + '.join(c.fall_classes)} ≥ {c.thr:.2f} (tuned)"
                     f" · warm-up {sk.WIN / c.window_fps:.1f} s"]
            if "f1" in mt:
                lines.append(f"Validation F1 {mt['f1']:.2f}, {mt['adl_fp_rate']:.0%} false alarms"
                             + (f" · {cam}" if cam else ""))
            elif cam:
                lines.append(f"Trained for {cam}")
            self.sliders["thresh"].set(c.thr)  # use the threshold the model was tuned with
            self._thr_from_model = True
        else:
            if self._thr_from_model:  # back to a detector: default threshold
                self.sliders["thresh"].set(Settings().thresh)
                self._thr_from_model = False
            lines = [f"YOLO {e.task}, {size:.1f} MB · {names}",
                     f"Alarm: {' / '.join(sorted(self.fall_bars))} ≥ threshold for the hold time"
                     if e.fall_ids else "⚠ no fall class - boxes only, alarms disabled"]
            ev = offline_eval(e.model_path)
            if ev:
                lines.append(f"Tested on {ev['n']} videos: F1 {ev['f1']:.2f}, {ev['recall']:.0%} caught, "
                             f"{ev['fp'] / max(ev['n_adl'], 1):.0%} false alarms")
        self.model_info.configure(text="\n".join(lines))
        self.title(f"Fall Detection - live monitor  [{self.model_var.get()}]")
        self.note(f"Model ready: {e.model_path.name}" + (f" + {e.pose_path.name}" if e.mode == "skeleton" else "")
                  + f" on {e.device_str} ({e.precision})")

    def clear_log(self):
        self.log.delete(*self.log.get_children())
        self.event_rows.clear()
        self.tabs.tab(self.alarm_tab, text="Alarms")

    def open_events_csv(self):
        f = OUT / "events.csv"
        if f.exists():
            os.startfile(f)
        else:
            self.note("No alarms saved yet - events.csv does not exist.")

    # ------------------------------------------------------------------ actions
    def toggle(self):
        if not self.model_ready:
            return
        if self.engine.running:
            self.engine.stop()
            return
        t = self.src_type.get()
        if t == "Webcam":
            src, res = self.cam_idx.get(), self.cam_res.get()
            res = None if res == "default" else res
        else:
            src, res = (self.file_var if t == "File" else self.url_var).get().strip(), None
            if not src:
                messagebox.showwarning("Source", "Enter a file path or stream URL first.")
                return
            if t == "Stream" and not live.is_stream(src):
                messagebox.showwarning("Stream", f"That doesn't look like a stream address:\n{src}\n\n"
                                                 "Example: rtsp://user:pass@192.168.1.20:554/stream1")
                return
        self.engine.start(src, res, self.transport.get())
        self._lock_model_ui(True)
        self.start_btn.configure(text="✕  Cancel", style="Stop.TButton", state="normal")
        what = live.mask_url(live.normalize_stream_url(src)) if t == "Stream" else \
            (f"webcam {src}" if t == "Webcam" else Path(src).name)
        self.set_status("CONNECTING", BLUE, what[:48])
        self.indicator("source", what[:30], None)
        self.indicator("link", "connecting...", "warn")
        self.note(f"Connecting to {what}")

    def on_started(self, info):
        self.indicator("prec", self.engine.precision, "ok" if self.engine.precision == "FP16" else None)
        self.graph.clear()
        self.started_at = time.monotonic()
        self.n_alarms, self.peak, self.flagged, self.prev_t, self.last_alarm = 0, 0.0, 0.0, None, "-"
        self.start_btn.configure(text="■  Stop", style="Stop.TButton", state="normal")
        if not info["live"] and info["n"]:
            self.seek.pack(fill="x", pady=(6, 0))
        self.set_status("MONITORING", GREEN, f"{info['info'][:40]}, {info['fps']:.0f} fps")
        self.note(f"Connected: {info['info']}")

    def snapshot(self):
        if self.engine.running:
            self.engine.snap_request.set()

    def acknowledge(self):
        self.alarm_active = False
        self.ack_btn.pack_forget()
        self.video_frame.configure(highlightbackground=PANEL)

    def open_event(self, _=None):
        sel = self.log.selection()
        if sel and Path(self.event_rows[sel[0]]["snap"]).exists():
            os.startfile(self.event_rows[sel[0]]["snap"])

    def open_clip(self):
        sel = self.log.selection()
        if not sel:
            return
        clip = self.event_rows[sel[0]]["clip"]
        if clip and Path(clip).exists():
            os.startfile(clip)
        else:
            self.note("No clip for this alarm (still recording, or clips disabled).")

    # ------------------------------------------------------------------ loops
    def poll(self):
        """Fast loop: events + newest frame."""
        try:
            while True:
                kind, data = self.events.get_nowait()
                self.handle_event(kind, data)
        except queue.Empty:
            pass

        latest = None
        with self.engine.lock:
            if self.engine.seq != self.last_seq and self.engine.latest is not None:
                latest = self.engine.latest
                self.last_seq = self.engine.seq
        if latest is not None:
            self.show(latest)
        self.after(15, self.poll)

    def show(self, d):
        self.last_frame = d
        frame = d["frame"]
        W, H = self.video.winfo_width(), self.video.winfo_height()
        if W > 10 and H > 10:
            h, w = frame.shape[:2]
            k = min(W / w, H / h)
            frame = cv2.resize(frame, (max(1, int(w * k)), max(1, int(h * k))),
                               interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.photo = ImageTk.PhotoImage(img)
        self.video.configure(image=self.photo, text="")

        sc, fall, state = d["scores"], d["fall"], d["state"]
        for n, b in self.bars.items():
            b.set(sc.get(n, 0.0), marker=self.s.thresh if n in self.fall_bars else None)
        detail = d["detail"]
        self.people_lbl.configure(text=f"In view: {d['people']} " + ("person" if d["people"] == 1 else "people")
                                  + (f"  ·  {', '.join(detail)}" if detail else ""))
        self.hold_bar["value"] = d["progress"]
        if state in ("suspect", "FALL", "ALARM"):
            self.hold_lbl.configure(text=f"Fall confirmation: {d['progress'] * self.s.hold:.1f} / {self.s.hold:.1f} s")
        else:
            self.hold_lbl.configure(text=f"Fall confirmation: idle (needs {self.s.hold:.1f} s)")
        self.graph.add(d["t"], sc, state)
        if d["n_frames"]:
            self.seek["value"] = d["frame_i"] / d["n_frames"]
        self.peak = max(self.peak, fall)
        if self.prev_t is not None and state in ("suspect", "FALL", "ALARM"):
            self.flagged += max(0.0, d["t"] - self.prev_t)
        self.prev_t = d["t"]

        if self.alarm_active:
            return
        score = f"fall score {fall:.2f} (threshold {self.s.thresh:.2f})"
        if state in ("FALL", "ALARM"):
            self.set_status("FALL DETECTED", RED, f"{score}\nwaiting for cooldown before the next alarm")
        elif state == "suspect":
            self.set_status("POSSIBLE FALL", ORANGE, f"{score}\nconfirming... {d['progress'] * 100:.0f}%")
        elif not self.engine.fall_ids:
            self.set_status("MONITORING", GREEN, "this model has no fall class - no alarms")
        elif d["people"] == 0:
            self.set_status("MONITORING", GREEN, "nobody in view")
        elif self.engine.mode == "skeleton" and all("buffering" in x for x in detail):
            self.set_status("WARMING UP", BLUE, f"collecting {sk.WIN / self.engine.clf.window_fps:.1f} s "
                                                f"of movement before the first score")
        else:
            self.set_status("MONITORING", GREEN, score)

    def handle_event(self, kind, data):
        if kind == "ready":
            self.model_ready = True
            e = self.engine
            gpu = e.gpu_name.replace("NVIDIA ", "").replace("GeForce ", "")
            self.indicator("device", gpu[:24] if e.cuda else "CPU (no CUDA)", "ok" if e.cuda else "bad")
            self.indicator("prec", e.precision, "ok" if e.precision == "FP16" else None)
            self.start_btn.configure(text="▶  Start", state="normal")
            self._lock_model_ui(False)
            self._model_loaded()
            self.set_status("READY", BLUE, f"{e.model_path.name} on {e.device_str}" + ("" if e.cuda else " - CUDA NOT AVAILABLE"))
            if not e.cuda and not getattr(self, "_cuda_warned", False):
                self._cuda_warned = True
                messagebox.showwarning("CUDA", "CUDA is not available - running on CPU (slow).\n"
                                               "Install the CUDA build of PyTorch, see requirements.txt.")
        elif kind == "fatal":
            self._lock_model_ui(False)
            self.note("Model failed to load: " + data.splitlines()[0])
            if self.engine.model is not None:  # previous model is still usable
                self.model_ready = True
                self.start_btn.configure(text="▶  Start", state="normal")
                prev = next((k for k, v in self.models.items() if v == self.engine.model_path), "")
                self.model_var.set(prev)
                self._model_loaded()
            self.set_status("ERROR", RED, "model failed to load")
            messagebox.showerror("Model", data)
        elif kind == "alarm":
            self.n_alarms += 1
            self.last_alarm = data["time"]
            iid = self.log.insert("", 0, values=(data["time"], f"{data['t']:.1f}s", f"{data['conf']:.2f}",
                                                 "saved" if data["clip"] else "off"))
            self.event_rows[iid] = data
            self.tabs.tab(self.alarm_tab, text=f"Alarms ({len(self.event_rows)})")
            self.tabs.select(self.alarm_tab)
            self.alarm_active = True
            self.set_status("FALL DETECTED", RED, f"at {data['time']}, fall score {data['conf']:.2f}\n"
                                                  "press Acknowledge (A) to clear")
            self.ack_btn.pack(fill="x", pady=(4, 0))
            self.last_beep = 0.0
            self.note(f"ALARM at {data['time']} (score {data['conf']:.2f}) - saved {Path(data['snap']).name}")
            self.lift()
        elif kind == "info":
            self.note(data)
        elif kind == "started":
            self.on_started(data)
        elif kind == "open_failed":
            self.start_btn.configure(text="▶  Start", style="Start.TButton", state="normal")
            self._lock_model_ui(False)
            self.set_status("NOT CONNECTED", RED, "could not open source")
            self.indicator("link", "failed", "bad")
            self.note("Could not open source - see message.")
            messagebox.showerror("Could not open source", data)
        elif kind == "stopped":
            self.start_btn.configure(text="▶  Start", style="Start.TButton", state="normal")
            self._lock_model_ui(False)
            self.seek.pack_forget()
            if not self.alarm_active:
                self.set_status("STOPPED", MUTED, data)
            self.note(f"Stopped: {data}")
            self.indicator("fps", "-")
            self.indicator("inf", "-")
            self.indicator("link", data, None)
            if data.startswith("error"):
                messagebox.showerror("Stopped", data)

    def slow_poll(self):
        """Indicators + graph, 4x per second."""
        d = self.last_frame if self.engine.running else None
        if d:
            fps = d["fps"]
            self.indicator("fps", f"{fps:5.1f}", "ok" if fps >= 15 else "warn" if fps >= 8 else "bad")
            self.indicator("inf", f"{d['inf_ms']:5.1f} ms", "ok" if d["inf_ms"] < 30 else "warn" if d["inf_ms"] < 80 else "bad")
            h, w = d["frame"].shape[:2]
            self.indicator("res", f"{w}x{h}", "ok")
            n = d["n_frames"]
            self.indicator("frames", f"{d['frame_i']}" + (f" / {n} ({d['frame_i'] / n:.0%})" if n else ""), "ok")
            up = int(time.monotonic() - self.started_at) if self.started_at else 0
            self.indicator("uptime", f"{up // 3600:02d}:{up % 3600 // 60:02d}:{up % 60:02d}", "ok")
            self.indicator("peak", f"{self.peak:.2f}", "bad" if self.peak >= self.s.thresh else "ok")
            self.indicator("flagged", f"{self.flagged:.1f} s", "warn" if self.flagged else "ok")
        link = self.engine.link_status() if self.engine.running else None
        if link is not None:
            ok = link.startswith("connected")
            self.indicator("link", link[:30], "ok" if ok else "bad")
            if not ok:
                self.indicator("fps", "stalled", "bad")
                self.indicator("inf", "-")
                if not self.alarm_active:
                    self.set_status("RECONNECTING", ORANGE, "stream lost - retrying automatically")
        elif self.engine.running and self.engine.reader is not None:
            self.indicator("link", "file", "ok")
        self.indicator("alarms", str(self.n_alarms), "bad" if self.n_alarms else "ok")
        self.indicator("last", self.last_alarm, "bad" if self.last_alarm != "-" else None)
        g = self.gpu.read()
        if g:
            self.indicator("util", f"{g['util']:3d} %", "ok" if g["util"] < 85 else "warn")
            self.indicator("mem", f"{g['mem_used']:.0f} / {g['mem_total']:.0f} MB",
                           "ok" if g["mem_used"] / g["mem_total"] < 0.85 else "warn")
            pw = f" / {g['power']:.0f} W" if g["power"] is not None else ""
            self.indicator("temp", f"{g['temp']} °C{pw}", "ok" if g["temp"] < 80 else "warn" if g["temp"] < 90 else "bad")
        else:
            self.indicator("util", "n/a")
        self.graph.redraw(self.s.thresh)
        self.after(250, self.slow_poll)

    def flash(self):
        if self.alarm_active:
            self.flash_on = not self.flash_on
            col = RED if self.flash_on else "#5c1a14"
            self.status_box.configure(bg=col)
            self.video_frame.configure(highlightbackground=col)
            now = time.monotonic()
            if self.beep_var.get() and (self.last_beep == 0.0 or (self.repeat_var.get() and now - self.last_beep > 2.5)):
                live.beep()
                self.last_beep = now
        self.after(400, self.flash)

    def on_close(self):
        self.engine.stop(wait=True)
        self.destroy()


def enable_dpi_awareness():
    """Crisp rendering on scaled Windows displays (125% / 150%)."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass


if __name__ == "__main__":
    enable_dpi_awareness()
    App().mainloop()
