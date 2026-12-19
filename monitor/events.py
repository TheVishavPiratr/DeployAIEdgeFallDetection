"""Alert history: SQLite (data/alerts.db) + a snapshot and a clip per alert under data/alerts/."""

from __future__ import annotations

import shutil
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2

from .config import DATA

ALERTS_DIR = DATA / "alerts"
FALSE_ALARMS_DIR = DATA / "false_alarms"   # clips marked "False alarm" - material for retraining

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT NOT NULL,            -- ISO local time
    camera_id TEXT, camera TEXT, room TEXT,
    person TEXT,                   -- name once recognition exists, else NULL (= unknown)
    score REAL,
    snapshot TEXT, clip TEXT,
    status TEXT NOT NULL DEFAULT 'new',   -- new | handled | false_alarm
    handled_time TEXT
)"""


@dataclass
class Alert:
    id: int
    time: str
    camera_id: str
    camera: str
    room: str
    person: str | None
    score: float
    snapshot: str
    clip: str
    status: str
    handled_time: str | None

    @property
    def when(self) -> datetime:
        return datetime.fromisoformat(self.time)

    @property
    def who(self) -> str:
        return self.person or "Someone"


class AlertStore:
    def __init__(self, path: Path = DATA / "alerts.db"):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute(SCHEMA)
        self.db.commit()

    def add(self, camera_id, camera, room, person, score, snapshot, clip) -> Alert:
        now = datetime.now().isoformat(timespec="seconds")
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO alerts (time, camera_id, camera, room, person, score, snapshot, clip)"
                " VALUES (?,?,?,?,?,?,?,?)", (now, camera_id, camera, room, person, score, snapshot, clip))
            self.db.commit()
            return self.get(cur.lastrowid)

    def get(self, alert_id: int) -> Alert | None:
        with self.lock:
            row = self.db.execute("SELECT * FROM alerts WHERE id=?", (alert_id,)).fetchone()
        return Alert(*row) if row else None

    def recent(self, limit: int = 200) -> list[Alert]:
        with self.lock:
            rows = self.db.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [Alert(*r) for r in rows]

    def open_alerts(self) -> list[Alert]:
        with self.lock:
            rows = self.db.execute("SELECT * FROM alerts WHERE status='new' ORDER BY id").fetchall()
        return [Alert(*r) for r in rows]

    def set_person_if_unknown(self, alert_id: int, person: str) -> Alert | None:
        """Name an alert whose person was recognised only after it fired (within 2 min)."""
        with self.lock:
            a = self.get(alert_id)
            if a is None or a.person or (datetime.now() - a.when).total_seconds() > 120:
                return None
            self.db.execute("UPDATE alerts SET person=? WHERE id=?", (person, alert_id))
            self.db.commit()
            return self.get(alert_id)

    def set_status(self, alert_id: int, status: str):
        with self.lock:
            self.db.execute("UPDATE alerts SET status=?, handled_time=? WHERE id=?",
                            (status, datetime.now().isoformat(timespec="seconds"), alert_id))
            self.db.commit()
        if status == "false_alarm":
            a = self.get(alert_id)
            if a and a.clip and Path(a.clip).exists():
                FALSE_ALARMS_DIR.mkdir(parents=True, exist_ok=True)
                shutil.copy2(a.clip, FALSE_ALARMS_DIR / Path(a.clip).name)


def alert_paths(room: str) -> tuple[Path, Path]:
    """(snapshot.jpg, clip.mp4) for a new alert, in data/alerts/YYYY-MM-DD/."""
    now = datetime.now()
    d = ALERTS_DIR / f"{now:%Y-%m-%d}"
    d.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() else "_" for ch in room)[:30] or "room"
    stem = f"{now:%H%M%S}_{safe}"
    return d / f"{stem}.jpg", d / f"{stem}.mp4"


class ClipWriter:
    """Pre-alarm frames (JPEG bytes) + the next `post_frames` frames into one mp4."""

    def __init__(self, path: Path, jpeg_frames: list, fps: float, post_frames: int):
        self.path = path
        self.w = None
        self.fps = max(1.0, min(fps, 60.0))
        self.left = post_frames
        for b in jpeg_frames:
            self._write(cv2.imdecode(b, cv2.IMREAD_COLOR))

    def _write(self, f):
        if self.w is None:
            h, w = f.shape[:2]
            self.w = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            self.size = (w, h)
        if (f.shape[1], f.shape[0]) != self.size:
            f = cv2.resize(f, self.size)
        self.w.write(f)

    def write(self, frame) -> bool:
        """False once finished (file closed)."""
        self._write(frame)
        self.left -= 1
        if self.left <= 0:
            self.close()
            return False
        return True

    def close(self):
        if self.w is not None:
            self.w.release()
            self.w = None
