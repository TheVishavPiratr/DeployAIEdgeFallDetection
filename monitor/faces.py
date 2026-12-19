"""Person recognition by face (OpenCV YuNet + SFace, both run on the CPU).

  models/face/face_detection_yunet_2023mar.onnx    finds faces            (MIT)
  models/face/face_recognition_sface_2021dec.onnx  128-d face "fingerprint" (Apache 2.0)
  Download: https://github.com/opencv/opencv_zoo  (models/face_detection_yunet, models/face_recognition_sface)

People are registered in the app (People screen) with a few photos each. Only the aligned
112x112 face crops and their fingerprints are stored, locally, in data/people/.

At run time the engine sends person crops to FaceWorker (its own thread, small queue: when
it is busy, jobs are dropped - fall detection never waits for it). A person's name is
locked after 2 matching looks, so one bad match cannot rename someone.
"""

from __future__ import annotations

import json
import queue
import shutil
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import DATA, ROOT

PEOPLE_DIR = DATA / "people"
YUNET = "models/face/face_detection_yunet_2023mar.onnx"
SFACE = "models/face/face_recognition_sface_2021dec.onnx"
DOWNLOAD_URL = "https://github.com/opencv/opencv_zoo"
# Tested on GMDCSA24 (4 people, 720p, enrolled from one video, tested on others): this pair
# named 41/61 faces with 2 wrong per single look, vs 4 wrong without the margin. Names are
# only locked after 2 agreeing looks (engine.Person.vote), which removes most of the rest.
MATCH_COS = 0.40          # best person's similarity must be at least this (SFace paper: 0.363)
MATCH_MARGIN = 0.08       # ... and this much above the second-best person
MIN_FACE_PX = 36          # faces smaller than this (in the camera picture) are too blurry to trust
MIN_ENROLL_PX = 60        # registration photos need a bigger face


def models_present() -> bool:
    return (ROOT / YUNET).exists() and (ROOT / SFACE).exists()


class FaceModels:
    """YuNet + SFace. Not thread-safe: one instance per thread."""

    def __init__(self):
        self.det = cv2.FaceDetectorYN.create(str(ROOT / YUNET), "", (320, 320), 0.75, 0.3, 50)
        self.rec = cv2.FaceRecognizerSF.create(str(ROOT / SFACE), "")

    def faces(self, img) -> np.ndarray:
        """(N, 15) rows: x, y, w, h, 5 landmarks (x, y), score - biggest first."""
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, f = self.det.detect(img)
        if f is None:
            return np.zeros((0, 15), np.float32)
        return f[np.argsort(-(f[:, 2] * f[:, 3]))]

    def align(self, img, face) -> np.ndarray:
        return self.rec.alignCrop(img, face)          # 112x112 BGR

    def embed(self, aligned) -> np.ndarray:
        v = self.rec.feature(aligned).reshape(-1).astype(np.float32)
        return v / max(np.linalg.norm(v), 1e-6)


# =========================================================================== people register
@dataclass
class PersonRecord:
    name: str
    photos: list[str] = field(default_factory=list)    # file names in data/people/<id>/
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


class PeopleDB:
    """data/people/people.json + data/people/<id>/<photo>.jpg + embeddings.npz."""

    def __init__(self, root: Path = PEOPLE_DIR):
        self.root = root
        self.lock = threading.RLock()
        self.version = 0                  # bumps on every change (the worker reloads)
        self.people: list[PersonRecord] = []
        f = root / "people.json"
        if f.exists():
            for d in json.loads(f.read_text(encoding="utf-8")):
                self.people.append(PersonRecord(**d))

    def _save(self):
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / "people.tmp"
        tmp.write_text(json.dumps([asdict(p) for p in self.people], indent=2), encoding="utf-8")
        tmp.replace(self.root / "people.json")
        self.version += 1

    def get(self, pid: str) -> PersonRecord | None:
        with self.lock:
            return next((p for p in self.people if p.id == pid), None)

    def photo_path(self, p: PersonRecord, photo: str) -> Path:
        return self.root / p.id / photo

    def upsert(self, rec: PersonRecord):
        with self.lock:
            for i, p in enumerate(self.people):
                if p.id == rec.id:
                    self.people[i] = rec
                    break
            else:
                self.people.append(rec)
            self._save()

    def remove(self, pid: str):
        with self.lock:
            self.people = [p for p in self.people if p.id != pid]
            shutil.rmtree(self.root / pid, ignore_errors=True)
            self._save()

    def add_photo(self, pid: str, aligned: np.ndarray, emb: np.ndarray) -> str:
        with self.lock:
            p = self.get(pid)
            d = self.root / pid
            d.mkdir(parents=True, exist_ok=True)
            name = f"{uuid.uuid4().hex[:8]}.jpg"
            cv2.imwrite(str(d / name), aligned)
            p.photos.append(name)
            embs = self._embs(pid)
            embs[name] = emb
            self._save_embs(pid, embs)
            self._save()
            return name

    def remove_photo(self, pid: str, photo: str):
        with self.lock:
            p = self.get(pid)
            if p is None or photo not in p.photos:
                return
            p.photos.remove(photo)
            (self.root / pid / photo).unlink(missing_ok=True)
            embs = self._embs(pid)
            embs.pop(photo, None)
            self._save_embs(pid, embs)
            self._save()

    def _embs(self, pid: str) -> dict:
        """{photo file name: 128-d unit vector} - plain arrays, no pickle."""
        f = self.root / pid / "embeddings.npz"
        if f.exists():
            with np.load(f) as z:
                return {k: z[k] for k in z.files}
        return {}

    def _save_embs(self, pid: str, embs: dict):
        f = self.root / pid / "embeddings.npz"
        if embs:
            np.savez(f, **embs)
        else:
            f.unlink(missing_ok=True)

    def gallery(self) -> tuple[list[str], np.ndarray]:
        """(names per row, (N, 128) unit vectors) over all photos of all people."""
        with self.lock:
            names, vecs = [], []
            for p in self.people:
                embs = self._embs(p.id)
                for ph in p.photos:
                    if ph in embs:
                        names.append(p.name)
                        vecs.append(embs[ph])
            return names, (np.stack(vecs) if vecs else np.zeros((0, 128), np.float32))


def enroll_from_image(models: FaceModels, img) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Biggest face in a photo -> (aligned crop, embedding, message)."""
    f = models.faces(img)
    if not len(f):
        return None, None, "No face found. Ask the person to look at the camera, in good light."
    if f[0, 2] < MIN_ENROLL_PX:
        return None, None, "The face is too small. Move closer to the camera, or use a closer photo."
    al = models.align(img, f[0])
    return al, models.embed(al), "Photo added." + ("" if len(f) == 1 else " (Several faces - the biggest was used.)")


def match(names: list[str], gallery: np.ndarray, emb: np.ndarray) -> tuple[str | None, float]:
    """(name or None, best similarity). Needs MATCH_COS and a MATCH_MARGIN lead."""
    if not names:
        return None, 0.0
    sims = gallery @ emb
    per: dict[str, float] = {}
    for n, s in zip(names, sims):
        per[n] = max(per.get(n, -1.0), float(s))
    ranked = sorted(per.items(), key=lambda kv: -kv[1])
    best, score = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    if score >= MATCH_COS and score - second >= MATCH_MARGIN:
        return best, score
    return None, score


# =========================================================================== worker
class FaceWorker:
    """Takes (cam_id, track_id, crop) jobs, returns (cam_id, track_id, name | None, score)."""

    def __init__(self, db: PeopleDB):
        self.db = db
        self.jobs: queue.Queue = queue.Queue(maxsize=6)
        self.results: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._version = -1
        self._names: list[str] = []
        self._gal = np.zeros((0, 128), np.float32)
        self.error = ""
        self.thread = threading.Thread(target=self._run, name="faces", daemon=True)
        self.thread.start()

    @property
    def has_people(self) -> bool:
        return len(self._names) > 0

    def submit(self, cam_id: str, tid: int, crop) -> bool:
        try:
            self.jobs.put_nowait((cam_id, tid, crop))
            return True
        except queue.Full:
            return False

    def stop(self):
        self._stop.set()

    def _reload(self):
        if self.db.version != self._version:
            self._version = self.db.version
            self._names, self._gal = self.db.gallery()

    def _run(self):
        try:
            models = FaceModels()
        except Exception as e:
            self.error = f"Face models could not be loaded: {e}"
            return
        self._reload()
        while not self._stop.is_set():
            try:
                cam_id, tid, crop = self.jobs.get(timeout=0.5)
            except queue.Empty:
                self._reload()
                continue
            self._reload()
            if not self._names:
                continue
            try:
                f = models.faces(crop)
                if not len(f) or f[0, 2] < MIN_FACE_PX:
                    continue
                emb = models.embed(models.align(crop, f[0]))
                name, score = match(self._names, self._gal, emb)
                self.results.put((cam_id, tid, name, score))
            except Exception:
                continue
