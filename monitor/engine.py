"""Monitoring engine.

    all cameras ──► newest frame each
       ├─ cameras with a SKELETON model ──► ONE pose model, batched ──► ByteTrack per camera
       │      ──► per person: 1-2 s keypoint window ──► that camera's GRU / ST-GCN / TSSTG
       └─ cameras with a YOLO FALL DETECTOR ──► one batch per detector ──► ByteTrack per camera
              ──► per person: "fallen" confidence in this frame
    ──► per person: hold / re-arm logic ──► alert: snapshot + clip + history row + UI event

Each camera chooses its model (Camera.model; "auto" = skeleton model picked by mount).
Models are loaded once and shared by every camera that uses them.

Runs on one background thread. The UI only reads `view(cam_id)`, `status(cam_id)` and the
`events` queue, so it never waits on the GPU.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

import live_fall_detection as live
import skeleton_models as sk

from . import models as mdl
from .camera import CameraReader
from .config import SENSITIVITY, Camera, Config, model_path
from .events import AlertStore, ClipWriter, alert_paths
from .faces import FaceWorker, PeopleDB, models_present

FACE_RETRY_S = 0.4         # unknown person: look for a face this often
FACE_RECHECK_S = 8.0       # named person: re-check now and then (catches ID mix-ups)

ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
EMPTY_AFTER_S = 3.0        # no one seen for this long -> room "empty"
FORGET_PERSON_S = 2.5      # drop a track not seen for this long
CAMERA_COOLDOWN_S = 20.0   # at most one alert per camera in this window (ID switches)
PERSON_REARM_S = 3.0       # a person must be "not fallen" this long before alarming again
CLIP_MAX_W = 960           # clips / pre-buffer are scaled down to this width
DETECTOR_THR = 0.5         # base "fallen" confidence for YOLO detectors (offline-tested default)

# muted palette (BGR), same family as the app
C_OK = (127, 163, 52)      # emerald
C_ALERT = (110, 90, 212)   # rose
C_WAIT = (150, 139, 139)   # grey
C_JOINT = (210, 200, 190)

FRIENDLY = {"normal": "OK", "fall": "falling", "fallen": "fallen", "sit_down": "sitting down",
            "sitting": "sitting", "lie_down": "lying down", "lying": "lying", "stand_up": "getting up",
            "crouch": "crouching", "Standing": "standing", "Walking": "walking", "Sitting": "sitting",
            "Lying Down": "lying", "Stand up": "getting up", "Sit down": "sitting down",
            "Fall Down": "fallen", "standing": "standing", "person": "person"}

COCO_EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
              (11, 13), (13, 15), (12, 14), (14, 16)]


def _tracker():
    from ultralytics.trackers.byte_tracker import BYTETracker
    import ultralytics
    cfg = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml"
    args = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    return BYTETracker(SimpleNamespace(**args))


class Detector:
    """A YOLO fall detector shared by the cameras that chose it."""

    def __init__(self, path: Path):
        from ultralytics import YOLO
        self.path = path
        self.yolo = YOLO(str(path), task="detect")
        self.names = dict(self.yolo.names)
        self.fall_ids = {c for c, n in self.names.items() if mdl.is_fall_name(n)}
        if not self.fall_ids:
            raise ValueError(f"{path.name} has no 'fall' class, so it can never raise an alarm")
        self.thr = DETECTOR_THR
        self.batch_ok = True


# =========================================================================== state
class Person:
    """One tracked person in one camera."""

    def __init__(self, tid: int, window_fps: float):
        self.tid = tid
        self.k: deque = deque(maxlen=sk.WIN)
        self.b: deque = deque(maxlen=sk.WIN)
        self.dt = 1.0 / window_fps
        self.last_sample = -1e9
        self.fresh = False
        self.probs: np.ndarray | None = None
        self.score = 0.0
        self.label = "..."
        self.state = "ok"
        self.box = None
        self.kp = None
        self.seen = 0.0
        self.name: str | None = None   # set by face recognition once confirmed
        self.votes: dict[str, int] = {}
        self.last_face_try = -1e9
        self.alert_id: int | None = None   # last alert raised for this person
        self.detector = live.FallDetector(0.5, 1.0, cooldown=60.0, reset=PERSON_REARM_S)

    def vote(self, name: str) -> bool:
        """Count a face match; the name changes only with 2 matches (and a lead of 2 over the
        current name). Returns True when the name changed."""
        self.votes[name] = self.votes.get(name, 0) + 1
        best = max(self.votes, key=self.votes.get)
        n = self.votes[best]
        if best == self.name or n < 2:
            return False
        if self.name is not None and n < self.votes.get(self.name, 0) + 2:
            return False
        self.name = best
        return True

    def add(self, t: float, kp: np.ndarray, box: np.ndarray):
        if t - self.last_sample >= self.dt * 0.999:
            self.k.append(kp)
            self.b.append(box)
            self.last_sample = t if t - self.last_sample > 2 * self.dt else self.last_sample + self.dt
            self.fresh = True

    def ready(self) -> bool:
        if len(self.k) == sk.WIN and self.fresh:
            self.fresh = False
            return True
        return False


class CamState:
    def __init__(self, cam: Camera, kind: str, path: Path):
        self.cam = cam
        self.kind = kind            # "skeleton" | "detector"
        self.path = path            # model file
        self.model = None           # SkeletonClassifier | Detector, set by the engine thread
        self.error = ""             # model could not be loaded
        self.pending = None         # (kind, path) set by sync_cameras when the model changes
        self.reader = CameraReader(cam)
        self.tracker = _tracker()
        self.people: dict[int, Person] = {}
        self.last_seq = -1
        self.last_proc = 0.0
        self.fps = 0.0
        self.prebuf: deque = deque()
        self.clips: list[ClipWriter] = []
        self.view = None
        self.view_seq = 0
        self.visible: list[Person] = []
        self.last_person_t = -1e9
        self.last_alarm_t = -1e9
        self.falling = False

    def close(self):
        self.reader.stop()
        for c in self.clips:
            c.close()
        self.clips = []


# =========================================================================== engine
class Monitor:
    def __init__(self, config: Config, store: AlertStore, people: PeopleDB | None = None):
        self.config = config
        self.store = store
        self.people = people if people is not None else PeopleDB()
        self.faces: FaceWorker | None = None
        self.last_seen: dict[str, tuple[str, float]] = {}   # name -> (room, unix time)
        self.events: queue.Queue = queue.Queue()   # ("alert", Alert) | ("error", str) | ("ready", None)
        self.states: dict[str, CamState] = {}
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.pose = None
        self.pose_path: Path | None = None
        self.loaded: dict[str, object] = {}      # model file -> SkeletonClassifier | Detector
        self.cuda = False
        self.device = "cpu"
        self._half_kw: dict = {}
        self._pose_batch_ok = True
        self.info = {}
        self.loop_ms = 0.0

    # ------------------------------------------------------------------ models
    def resolve(self, cam: Camera) -> tuple[str, Path]:
        """(kind, model file) for a camera."""
        s = self.config.settings
        if cam.model in ("", mdl.AUTO):
            rel = s.fall_model_high if cam.mount == "high" else s.fall_model_eye
            return "skeleton", model_path(rel, prefer_engine=False)
        p = model_path(cam.model, prefer_engine=False)
        return mdl.kind_of(p), p

    def _kw(self, path: Path) -> dict:
        s = self.config.settings
        kw = dict(imgsz=s.imgsz, conf=0.25, device=self.device, verbose=False)
        if self.cuda and s.half and path.suffix == ".pt":
            kw.update(self._half_kw)
        return kw

    def load_models(self):
        """Pose model + the models of the configured cameras (more load later on demand)."""
        import torch
        from ultralytics import YOLO
        s = self.config.settings
        self.cuda = torch.cuda.is_available()
        self.device = 0 if self.cuda else "cpu"
        self.pose_path = model_path(s.pose_model)
        self.pose = YOLO(str(self.pose_path), task="pose")
        dummy = np.zeros((480, 640, 3), np.uint8)
        self._half_kw = {"quantize": "fp16"} if self.cuda else {}
        try:
            self.pose.predict([dummy, dummy], **self._kw(self.pose_path))
        except (SyntaxError, TypeError, KeyError):   # older Ultralytics: `half` instead of `quantize`
            if not self._half_kw:
                raise
            self._half_kw = {"half": True}
            self.pose.predict([dummy, dummy], **self._kw(self.pose_path))
        except Exception:
            self._pose_batch_ok = False   # e.g. TensorRT engine built for batch 1
            self.pose.predict(dummy, **self._kw(self.pose_path))
        with self.config.lock:
            cams = [c for c in self.config.cameras if c.enabled]
        for c in cams:
            try:
                self._get(*self.resolve(c))
            except Exception:
                pass   # reported per camera once it runs
        self.info = dict(device=torch.cuda.get_device_name(0) if self.cuda else "CPU",
                         pose=self.pose_path.name)

    def _get(self, kind: str, path: Path):
        key = str(path)
        m = self.loaded.get(key)
        if m is not None:
            return m
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path.name}")
        if kind == "skeleton":
            m = sk.SkeletonClassifier(path, "cuda:0" if self.cuda else "cpu")
        else:
            m = Detector(path)
            dummy = np.zeros((480, 640, 3), np.uint8)
            try:
                m.yolo.predict([dummy, dummy], **self._kw(path))
            except Exception:
                m.batch_ok = False
                m.yolo.predict(dummy, **self._kw(path))
        self.loaded[key] = m
        return m

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        if self.pose is None:
            self.load_models()
        if self.faces is None and models_present():
            self.faces = FaceWorker(self.people)
        self.sync_cameras()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="monitor", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        if self.faces is not None:
            self.faces.stop()
        with self.lock:
            for st in self.states.values():
                st.close()
            self.states.clear()

    def sync_cameras(self):
        """Start/stop readers to match the config (call after editing cameras)."""
        with self.config.lock:
            wanted = {c.id: c for c in self.config.cameras if c.enabled}
        with self.lock:
            for cid in list(self.states):
                st = self.states[cid]
                c = wanted.get(cid)
                if c is None or (c.source, c.rotate) != (st.cam.source, st.cam.rotate):
                    st.close()
                    del self.states[cid]
                    continue
                kind, path = self.resolve(c)
                if (kind, path) != (st.kind, st.path):
                    st.pending = (kind, path)   # applied by the engine thread (no race with _step)
                st.cam = c
            for cid, c in wanted.items():
                if cid not in self.states:
                    self.states[cid] = CamState(c, *self.resolve(c))

    # ------------------------------------------------------------------ UI accessors
    def view(self, cam_id: str):
        """(seq, annotated BGR frame or None)."""
        st = self.states.get(cam_id)
        return (st.view_seq, st.view) if st else (0, None)

    def status(self, cam_id: str) -> dict:
        st = self.states.get(cam_id)
        if st is None:
            return dict(link="off", people=0, falling=False, message="")
        link, msg = st.reader.status, st.reader.message
        if link == "online" and st.error:
            link, msg = "model_error", st.error
        elif link == "online" and st.view is None:
            link = "connecting"
        vis = list(st.visible)
        names = sorted({p.name for p in vis if p.name})
        return dict(link=link, message=msg, people=len(vis), names=names,
                    unknown=sum(p.name is None for p in vis),
                    empty=time.monotonic() - st.last_person_t > EMPTY_AFTER_S,
                    falling=st.falling, fps=st.fps, model=mdl.label_of(st.cam.model))

    def raw(self, cam_id: str):
        """Newest camera picture without drawings (upright), or None - for registering faces."""
        st = self.states.get(cam_id)
        if st is None:
            return None
        _, f = st.reader.latest()
        if f is None:
            return None
        return cv2.rotate(f, ROT[st.cam.rotate]) if st.cam.rotate in ROT else f.copy()

    @property
    def faces_status(self) -> str:
        if not models_present():
            return "missing"
        if self.faces is not None and self.faces.error:
            return "error"
        return "ok"

    # ------------------------------------------------------------------ main loop
    def _loop(self):
        last_err = None
        while not self._stop.is_set():
            try:
                if not self._step():
                    time.sleep(0.004)
            except Exception as e:  # keep monitoring; report once per distinct error
                msg = f"{type(e).__name__}: {e}"
                if msg != last_err:
                    self.events.put(("error", msg))
                    last_err = msg
                time.sleep(0.5)

    def _thresholds(self, base: float) -> tuple[float, float]:
        off, hold = SENSITIVITY.get(self.config.settings.sensitivity, SENSITIVITY["normal"])
        return float(np.clip(base + off, 0.15, 0.95)), hold

    def _predict(self, yolo, frames, path, batch_ok) -> list:
        kw = self._kw(path)
        if batch_ok and len(frames) > 1:
            return yolo.predict(frames, **kw)
        return [yolo.predict(f, **kw)[0] for f in frames]

    def _step(self) -> bool:
        s = self.config.settings
        min_dt = 1.0 / max(s.infer_fps, 1.0)
        self._apply_faces()
        now = time.monotonic()
        due = []
        with self.lock:
            states = list(self.states.values())
        for st in states:
            seq, frame = st.reader.latest()
            if frame is None or seq == st.last_seq or now - st.last_proc < min_dt * 0.9:
                continue
            dt = now - st.last_proc
            st.fps = 1 / dt if st.fps == 0 or dt > 2 else 0.9 * st.fps + 0.1 / max(dt, 1e-3)
            st.last_seq, st.last_proc = seq, now
            if st.cam.rotate in ROT:
                frame = cv2.rotate(frame, ROT[st.cam.rotate])
            if st.pending:   # model changed in the app: keep the stream, start people afresh
                (st.kind, st.path), st.pending = st.pending, None
                st.model, st.error = None, ""
                st.people.clear()
                st.visible = []
                st.tracker = _tracker()
            if st.model is None and not st.error:
                try:
                    st.model = self._get(st.kind, st.path)
                except Exception as e:
                    st.error = f"{e}"
            if st.error:   # show the picture, but no detection
                st.view, st.visible = frame, []
                st.view_seq += 1
                continue
            due.append((st, frame))
        if not due:
            return False

        t0 = time.perf_counter()
        # group: all skeleton cameras share the pose model; each detector is its own batch
        groups: dict[str, list] = {}
        for st, frame in due:
            groups.setdefault("pose" if st.kind == "skeleton" else str(st.path), []).append((st, frame))
        ready = []   # (person, classifier, frame shape)
        for key, items in groups.items():
            frames = [f for _, f in items]
            if key == "pose":
                results = self._predict(self.pose, frames, self.pose_path, self._pose_batch_ok)
                for (st, frame), r in zip(items, results):
                    for p in self._track_skeleton(st, r, frame, now):
                        ready.append((p, st.model, frame.shape))
            else:
                det = items[0][0].model
                results = self._predict(det.yolo, frames, det.path, det.batch_ok)
                for (st, frame), r in zip(items, results):
                    self._track_detector(st, r, frame, now)
        self._classify(ready)
        for st, frame in due:
            self._decide_and_draw(st, frame, now)
            self._face_jobs(st, frame, now)
        self.loop_ms = 0.9 * self.loop_ms + 0.1 * (time.perf_counter() - t0) * 1000
        return True

    # ------------------------------------------------------------------ faces
    def _face_jobs(self, st: CamState, frame, now):
        fw = self.faces
        if fw is None or not self.config.settings.recognize_people or not fw.has_people:
            return
        h, w = frame.shape[:2]
        for p in st.visible:
            if now - p.last_face_try < (FACE_RETRY_S if p.name is None else FACE_RECHECK_S):
                continue
            x1, y1, x2, y2 = p.box
            bw, bh = x2 - x1, y2 - y1
            if max(bw, bh) < 40:
                continue
            crop = frame[max(0, int(y1 - 0.1 * bh)):min(h, int(y2 + 0.05 * bh)),
                         max(0, int(x1 - 0.15 * bw)):min(w, int(x2 + 0.15 * bw))]
            if crop.size and fw.submit(st.cam.id, p.tid, crop.copy()):
                p.last_face_try = now

    def _apply_faces(self):
        fw = self.faces
        if fw is None:
            return
        while True:
            try:
                cam_id, tid, name, _score = fw.results.get_nowait()
            except queue.Empty:
                return
            st = self.states.get(cam_id)
            p = st.people.get(tid) if st else None
            if p is None or name is None or not p.vote(name):
                continue
            if p.alert_id is not None:   # recognised just after the fall: name the alert
                a = self.store.set_person_if_unknown(p.alert_id, name)
                if a is not None:
                    self.events.put(("alert_update", a))

    # ------------------------------------------------------------------ per camera
    def _update_people(self, st: CamState, tracks, now, window_fps) -> list[tuple[Person, int]]:
        out = []
        for row in tracks:
            tid, idx = int(row[4]), int(row[7])
            p = st.people.get(tid)
            if p is None:
                p = st.people[tid] = Person(tid, window_fps)
            p.seen = now
            out.append((p, idx))
        for tid in [k for k, p in st.people.items() if now - p.seen > FORGET_PERSON_S]:
            del st.people[tid]
        st.visible = [p for p, _ in out]
        if out:
            st.last_person_t = now
        return out

    def _track_skeleton(self, st: CamState, r, frame, now) -> list[Person]:
        boxes = r.boxes.cpu().numpy()
        if r.keypoints is not None and len(boxes):
            kps = r.keypoints.data.cpu().numpy()
            if kps.shape[-1] == 2:
                kps = np.concatenate([kps, np.ones(kps.shape[:-1] + (1,), np.float32)], -1)
        else:
            kps = np.zeros((len(boxes), 17, 3), np.float32)
        ready = []
        for p, idx in self._update_people(st, st.tracker.update(boxes, frame), now, st.model.window_fps):
            p.box, p.kp = boxes.xyxy[idx], kps[idx]
            p.add(now, kps[idx], boxes.xyxy[idx])
            if p.ready():
                ready.append(p)
        return ready

    def _track_detector(self, st: CamState, r, frame, now):
        det: Detector = st.model
        boxes = r.boxes.cpu().numpy()
        for p, idx in self._update_people(st, st.tracker.update(boxes, frame), now, 15.0):
            c, conf = int(boxes.cls[idx]), float(boxes.conf[idx])
            p.box, p.kp = boxes.xyxy[idx], None
            p.score = conf if c in det.fall_ids else 0.0
            p.probs = np.array([p.score], np.float32)
            name = det.names.get(c, str(c))
            p.label = FRIENDLY.get(name, name)

    def _classify(self, ready):
        import torch
        groups: dict[int, list] = {}
        for p, clf, shape in ready:
            groups.setdefault(id(clf), []).append((p, clf, shape))
        for items in groups.values():
            clf = items[0][1]
            if clf.kind == "tsstg":
                for p, _, shape in items:
                    p.probs = clf.predict(*sk.tsstg_input(np.stack(p.k), shape[1], shape[0]))[0]
            else:
                x = np.stack([sk.normalize_window(np.stack(p.k), np.stack(p.b)) for p, _, _ in items])
                for (p, _, _), pr in zip(items, clf.predict(torch.from_numpy(x))):
                    p.probs = pr
        for p, clf, _ in ready:
            p.score = clf.fall_score(p.probs)
            top = clf.classes[int(np.argmax(p.probs))] if not clf.binary else ("fall" if p.score >= clf.thr else "OK")
            p.label = FRIENDLY.get(top, top)

    def _decide_and_draw(self, st: CamState, frame, now):
        s = self.config.settings
        thresh, hold = self._thresholds(st.model.thr)
        trigger = None
        falling = False
        for p in st.visible:
            if p.probs is None:
                continue
            p.detector.thresh, p.detector.hold = thresh, hold
            p.state, _ = p.detector.update(now, p.score)
            if p.state in ("FALL", "ALARM"):
                falling = True
            if p.state == "ALARM" and (trigger is None or p.score > trigger.score):
                trigger = p
        st.falling = falling
        wall = time.time()
        for p in st.visible:
            if p.name:
                self.last_seen[p.name] = (st.cam.room, wall)

        vis = draw_people(frame.copy(), st.visible, thresh)
        small = _shrink(vis, CLIP_MAX_W)

        if trigger is not None and now - st.last_alarm_t >= CAMERA_COOLDOWN_S:
            st.last_alarm_t = now
            self._alarm(st, vis, small, trigger)
        else:
            st.clips = [c for c in st.clips if c.write(small)]

        if s.save_clips:
            st.prebuf.append(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1])
            keep = max(1, int(s.clip_pre * max(st.fps, 1.0)))
            while len(st.prebuf) > keep:
                st.prebuf.popleft()
        elif st.prebuf:
            st.prebuf.clear()

        st.view = vis
        st.view_seq += 1

    def _alarm(self, st: CamState, vis, small, p: Person):
        s = self.config.settings
        snap, clip = alert_paths(st.cam.room)
        cv2.imwrite(str(snap), vis)
        clip_s = ""
        if s.save_clips:
            fps = max(st.fps, 1.0)
            st.clips.append(ClipWriter(clip, list(st.prebuf) + [cv2.imencode(".jpg", small)[1]],
                                       fps, int(s.clip_post * fps)))
            clip_s = str(clip)
        alert = self.store.add(st.cam.id, st.cam.name, st.cam.room, p.name, round(p.score, 3), str(snap), clip_s)
        p.alert_id = alert.id
        self.events.put(("alert", alert))


# =========================================================================== drawing
def _shrink(img, max_w):
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    return cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)


def draw_people(frame, people: list[Person], thresh: float):
    h, w = frame.shape[:2]
    lw = max(1, int(w / 500))
    fs = max(0.45, min(0.9, w / 1100))
    for p in people:
        if p.probs is None:
            col, text = C_WAIT, "..."   # OpenCV's Hershey font is ASCII only
        elif p.state in ("FALL", "ALARM") or (p.state == "suspect" and p.score >= thresh):
            col, text = C_ALERT, "FALL"
        else:
            col, text = C_OK, p.label
        if p.name:
            text = f"{p.name} - {text}"
        x1, y1, x2, y2 = p.box.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, lw + 1)
        kp = p.kp
        if kp is not None:
            for a, b in COCO_EDGES:
                if kp[a, 2] >= sk.CONF_MIN and kp[b, 2] >= sk.CONF_MIN:
                    cv2.line(frame, (int(kp[a, 0]), int(kp[a, 1])), (int(kp[b, 0]), int(kp[b, 1])),
                             C_JOINT, lw, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        y0 = max(y1, th + 8)
        cv2.rectangle(frame, (x1, y0 - th - 8), (x1 + tw + 8, y0), col, -1)
        cv2.putText(frame, text, (x1 + 4, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), 1, cv2.LINE_AA)
    return frame
