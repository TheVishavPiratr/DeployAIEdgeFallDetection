"""Home Monitor - the simple app (PySide6). No graphs, no numbers: rooms, alerts, cameras.

Screens (left menu)
  Rooms     one tile per camera: live picture, room name, "All good · 1 person" / "Empty" /
            "Camera offline" / "Fall detected". Click a tile for the big live view.
  Alerts    history of falls with photo and clip; mark "I'm on it" or "False alarm".
  Cameras   add / edit / remove cameras, pick their room, test the connection.
  Settings  sensitivity (Low / Normal / High), alarm sound, saving clips.

A fall covers the whole window with an alert card (photo, clip, live view) and a repeating
sound until someone presses "I'm on it" or "False alarm".
"""

from __future__ import annotations

import math
import struct
import threading
import time
import wave
from datetime import datetime
from pathlib import Path

import cv2
from PySide6.QtCore import QPoint, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QFontDatabase, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QPushButton, QScrollArea, QSizePolicy,
    QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from live_fall_detection import is_stream

from . import models as mdl
from .camera import CameraReader, describe_source
from .faces import (DOWNLOAD_URL, MIN_ENROLL_PX, FaceModels, PersonRecord, enroll_from_image,
                    models_present)
from .config import DATA, MOUNTS, ROOT, ROTATIONS, SENSITIVITY_LABELS, Camera, Config
from .engine import Monitor
from .events import Alert, AlertStore

# ------------------------------------------------------------------ design tokens
CANVAS, CARD, CARD2 = "#09090B", "#121216", "#1A1A20"
BORDER = "rgba(255, 255, 255, 0.08)"
TEXT, MUTED, DIM = "#ECECEF", "#8B8B96", "#55555E"
SAFE, ALERT, ACCENT, WARN = "#34A37F", "#D45A6E", "#6F73D2", "#C9A14E"
TINT = {"safe": "#11221C", "alert": "#2B1418", "warn": "#272011", "idle": "#16161B"}
TONE = {"safe": SAFE, "alert": "#F0A3AF", "warn": WARN, "idle": MUTED}
UI_FONT, MONO_FONT = "Segoe UI", "Consolas"


def load_fonts():
    global UI_FONT, MONO_FONT
    fams = set()
    for f in (ROOT / "assets" / "fonts").glob("*.ttf"):
        fams.update(QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFont(str(f))))
    if "Inter" in fams:
        UI_FONT = "Inter"
    if "JetBrains Mono" in fams:
        MONO_FONT = "JetBrains Mono"


def stylesheet() -> str:
    return f"""
    QWidget {{ background: {CANVAS}; color: {TEXT}; font-family: "{UI_FONT}"; font-size: 13px; }}
    QLabel {{ background: transparent; }}
    QLabel#h1 {{ font-size: 22px; font-weight: 600; }}
    QLabel#h2 {{ font-size: 15px; font-weight: 600; }}
    QLabel#muted {{ color: {MUTED}; }}
    QLabel#dim {{ color: {DIM}; font-size: 12px; }}
    QLabel#brand {{ font-size: 15px; font-weight: 600; padding: 4px 12px 14px 12px; }}
    QFrame#card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 4px; }}
    QFrame#sidebar {{ background: {CARD}; border-right: 1px solid {BORDER}; }}
    QFrame#sidebar QLabel, QFrame#card QLabel, QFrame#card QCheckBox {{ background: transparent; }}
    QPushButton {{ background: {CARD2}; border: 1px solid {BORDER}; border-radius: 3px;
                   padding: 8px 14px; color: {TEXT}; }}
    QPushButton:hover {{ border-color: rgba(255,255,255,0.20); }}
    QPushButton:disabled {{ color: {DIM}; }}
    QPushButton#primary {{ background: {ACCENT}; border: 1px solid {ACCENT}; color: #FFFFFF; font-weight: 600; }}
    QPushButton#primary:hover {{ background: #7C80DA; }}
    QPushButton#danger {{ background: {ALERT}; border: 1px solid {ALERT}; color: #FFFFFF; font-weight: 600; }}
    QPushButton#nav {{ background: transparent; border: none; text-align: left; padding: 10px 12px;
                       color: {MUTED}; border-radius: 3px; font-size: 14px; }}
    QPushButton#nav:checked {{ background: {CARD2}; color: {TEXT}; }}
    QPushButton#nav:hover {{ color: {TEXT}; }}
    QPushButton#seg {{ border-radius: 2px; padding: 7px 14px; color: {MUTED}; }}
    QPushButton#seg:checked {{ background: #1E1F33; border: 1px solid {ACCENT}; color: {TEXT}; }}
    QPushButton#link {{ background: transparent; border: none; color: {MUTED}; padding: 4px 0; text-align: left; }}
    QPushButton#link:hover {{ color: {TEXT}; }}
    QLineEdit, QComboBox, QSpinBox {{ background: {CARD2}; border: 1px solid {BORDER}; border-radius: 3px;
                                     padding: 7px 9px; selection-background-color: {ACCENT}; }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{ border-color: {ACCENT}; }}
    QComboBox QAbstractItemView {{ background: {CARD2}; border: 1px solid {BORDER}; selection-background-color: #26273A; }}
    QListWidget {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 4px; padding: 4px; outline: none; }}
    QListWidget::item {{ padding: 8px; border-radius: 3px; margin: 1px 0; }}
    QListWidget::item:selected {{ background: {CARD2}; color: {TEXT}; }}
    QListWidget::item:hover {{ background: #16161B; }}
    QCheckBox {{ spacing: 10px; }}
    QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 2px; border: 1px solid rgba(255,255,255,0.25);
                            background: {CARD2}; }}
    QCheckBox::indicator:checked {{ background: {SAFE}; border-color: {SAFE}; }}
    QScrollArea {{ border: none; }}
    QScrollBar:vertical {{ background: transparent; width: 8px; }}
    QScrollBar::handle:vertical {{ background: #2A2A31; border-radius: 2px; min-height: 30px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
    """


def label(text="", obj=None, wrap=False) -> QLabel:
    w = QLabel(text)
    if obj:
        w.setObjectName(obj)
    w.setWordWrap(wrap)
    return w


def button(text, obj=None, cb=None) -> QPushButton:
    b = QPushButton(text)
    if obj:
        b.setObjectName(obj)
    b.setCursor(Qt.PointingHandCursor)
    if cb:
        b.clicked.connect(cb)
    return b


def card() -> QFrame:
    f = QFrame()
    f.setObjectName("card")
    return f


def status_html(tone: str, text: str) -> str:
    col = TONE[tone]
    return (f'<span style="color:{col}; font-size:11px;">&#9632;</span>'
            f'&nbsp;&nbsp;<span style="color:{col if tone != "idle" else MUTED};">{text}</span>')


def nice_time(t: datetime) -> str:
    today = datetime.now().date()
    if t.date() == today:
        return f"Today {t:%H:%M}"
    if (today - t.date()).days == 1:
        return f"Yesterday {t:%H:%M}"
    return f"{t:%d %b %Y, %H:%M}"


# ------------------------------------------------------------------ video box
class VideoBox(QLabel):
    """Shows a BGR frame scaled to fit, a still image file, or plays an mp4 clip."""

    clip_finished = Signal()

    def __init__(self, placeholder: str = ""):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(160, 90)
        self.setStyleSheet(f"background: #050506; border-radius: 3px; color: {DIM};")
        self._cap = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._next_clip_frame)

    def show_bgr(self, img):
        if img is None:
            return
        w, h = max(self.width(), 2), max(self.height(), 2)
        ih, iw = img.shape[:2]
        s = min(w / iw, h / ih)
        nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        q = QImage(small.data, nw, nh, small.strides[0], QImage.Format_BGR888).copy()
        self.setPixmap(QPixmap.fromImage(q))

    def show_file(self, path: str):
        img = cv2.imread(path) if path and Path(path).exists() else None
        if img is None:
            self.show_text("Photo not available")
        else:
            self.show_bgr(img)

    def show_text(self, text: str):
        self.stop_clip()
        self.clear()
        self.setText(text)

    def play(self, path: str) -> bool:
        self.stop_clip()
        cap = cv2.VideoCapture(path) if path and Path(path).exists() else None
        if cap is None or not cap.isOpened() or not cap.read()[0]:
            if cap is not None:
                cap.release()
            return False
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS) or 15
        self._timer.start(int(1000 / max(1.0, min(fps, 60))))
        return True

    @property
    def playing(self) -> bool:
        return self._cap is not None

    def stop_clip(self):
        self._timer.stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _next_clip_frame(self):
        ok, f = self._cap.read() if self._cap else (False, None)
        if not ok:
            self.stop_clip()
            self.clip_finished.emit()
            return
        self.show_bgr(f)


# ------------------------------------------------------------------ sound
class AlarmSound:
    def __init__(self):
        self.effect = None
        try:
            from PySide6.QtMultimedia import QSoundEffect
            path = DATA / "alarm.wav"
            if not path.exists():
                _write_chime(path)
            self.effect = QSoundEffect()
            self.effect.setSource(QUrl.fromLocalFile(str(path)))
            self.effect.setLoopCount(QSoundEffect.Infinite)
            self.effect.setVolume(0.8)
        except Exception:
            self.effect = None

    def start(self):
        if self.effect is not None and not self.effect.isPlaying():
            self.effect.play()

    def stop(self):
        if self.effect is not None:
            self.effect.stop()


def _write_chime(path: Path, rate=22050):
    """Two soft tones then a pause (1.6 s, loops)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = bytearray()
    for freq, dur in ((880, 0.22), (660, 0.32), (0, 1.06)):
        n = int(rate * dur)
        for i in range(n):
            env = min(1.0, i / 300, (n - i) / 600) if freq else 0.0
            v = int(12000 * env * math.sin(2 * math.pi * freq * i / rate))
            frames += struct.pack("<h", v)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))


# ------------------------------------------------------------------ rooms page
def describe_status(st: dict, has_alert: bool) -> tuple[str, str]:
    link = st.get("link")
    if has_alert or st.get("falling"):
        return "alert", "Fall detected"
    if link == "off":
        return "idle", "Turned off"
    if link == "connecting":
        return "idle", "Connecting…"
    if link == "reconnecting":
        return "warn", "Reconnecting…"
    if link == "offline":
        return "warn", "Camera offline"
    if link == "error":
        return "warn", "Camera login failed"
    if link == "model_error":
        return "warn", "Model problem - see Cameras"
    n = st.get("people", 0)
    if n == 0:
        return "idle", "No one seen"
    return "safe", f"All good · {who_text(st.get('names', []), st.get('unknown', n))}"


def who_text(names: list[str], unknown: int) -> str:
    """['Ravi'], 1 -> 'Ravi + 1 other';  [], 2 -> '2 people'."""
    if not names:
        return f"{unknown} {'person' if unknown == 1 else 'people'}"
    text = ", ".join(names[:2]) + (f" + {len(names) - 2}" if len(names) > 2 else "")
    if unknown:
        text += f" + {unknown} other{'s' if unknown > 1 else ''}"
    return text


class RoomTile(QFrame):
    clicked = Signal(str)

    def __init__(self, cam: Camera):
        super().__init__()
        self.cam_id = cam.id
        self.setObjectName("card")
        self.setCursor(Qt.PointingHandCursor)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 10)
        lay.setSpacing(8)
        self.video = VideoBox("Connecting…")
        self.video.setMinimumSize(240, 135)
        lay.addWidget(self.video, 1)
        row = QHBoxLayout()
        row.setContentsMargins(4, 0, 4, 0)
        self.title = label("", "h2")
        self.sub = label("", "dim")
        col = QVBoxLayout()
        col.setSpacing(1)
        col.addWidget(self.title)
        col.addWidget(self.sub)
        row.addLayout(col, 1)
        self.status = label()
        self.status.setTextFormat(Qt.RichText)
        row.addWidget(self.status, 0, Qt.AlignRight | Qt.AlignVCenter)
        lay.addLayout(row)
        self._tone = None
        self.set_cam(cam, False)

    def set_cam(self, cam: Camera, show_cam_name: bool):
        self.title.setText(cam.room)
        self.sub.setText(cam.name if show_cam_name else "")
        self.sub.setVisible(show_cam_name)

    def set_status(self, tone: str, text: str):
        self.status.setText(status_html(tone, text))
        if tone != self._tone:
            self._tone = tone
            border = ALERT if tone == "alert" else BORDER
            bg = TINT["alert"] if tone == "alert" else CARD
            self.setStyleSheet(f"QFrame#card {{ background: {bg}; border: 1px solid {border}; border-radius: 4px; }}")

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit(self.cam_id)


class RoomsPage(QWidget):
    open_room = Signal(str)
    add_camera = Signal()

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(16)
        head = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(4)
        col.addWidget(label("Rooms", "h1"))
        self.summary = label("", "muted")
        self.summary.setTextFormat(Qt.RichText)
        col.addWidget(self.summary)
        head.addLayout(col, 1)
        lay.addLayout(head)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(14)
        self.scroll.setWidget(self.grid_host)
        lay.addWidget(self.scroll, 1)

        self.empty = card()
        el = QVBoxLayout(self.empty)
        el.setContentsMargins(32, 32, 32, 32)
        el.addWidget(label("No cameras yet", "h2"))
        el.addWidget(label("Add a camera for each room you want to watch. A webcam, an IP camera "
                           "on your network, or a video file all work.", "muted", wrap=True))
        b = button("Add a camera", "primary", lambda: self.add_camera.emit())
        el.addWidget(b, 0, Qt.AlignLeft)
        lay.addWidget(self.empty)
        lay.addStretch(0)
        self.tiles: dict[str, RoomTile] = {}

    def rebuild(self, cams: list[Camera]):
        for t in self.tiles.values():
            t.setParent(None)
            t.deleteLater()
        self.tiles = {}
        cams = sorted(cams, key=lambda c: (c.room.lower(), c.name.lower()))
        per_room: dict[str, int] = {}
        for c in cams:
            per_room[c.room] = per_room.get(c.room, 0) + 1
        n = len(cams)
        cols = 1 if n <= 1 else 2 if n <= 4 else 3 if n <= 9 else 4
        for i, c in enumerate(cams):
            t = RoomTile(c)
            t.set_cam(c, per_room[c.room] > 1)
            t.clicked.connect(self.open_room.emit)
            self.grid.addWidget(t, i // cols, i % cols)
            self.tiles[c.id] = t
        for r in range(self.grid.rowCount()):
            self.grid.setRowStretch(r, 1 if r < math.ceil(n / cols) else 0)
            self.grid.setRowMinimumHeight(r, 230 if r < math.ceil(n / cols) else 0)
        for cidx in range(4):
            self.grid.setColumnStretch(cidx, 1 if cidx < cols else 0)
        self.scroll.setVisible(n > 0)
        self.empty.setVisible(n == 0)


class RoomView(QWidget):
    back = Signal()

    def __init__(self):
        super().__init__()
        self.cam_id = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 20, 28, 24)
        lay.setSpacing(14)
        lay.addWidget(button("←  All rooms", "link", lambda: self.back.emit()), 0, Qt.AlignLeft)
        head = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(2)
        self.title = label("", "h1")
        self.sub = label("", "muted")
        col.addWidget(self.title)
        col.addWidget(self.sub)
        head.addLayout(col, 1)
        self.status = label()
        self.status.setTextFormat(Qt.RichText)
        self.status.setStyleSheet("font-size: 15px;")
        head.addWidget(self.status, 0, Qt.AlignRight | Qt.AlignBottom)
        lay.addLayout(head)
        self.video = VideoBox("Connecting…")
        lay.addWidget(self.video, 1)

    def set_cam(self, cam: Camera):
        self.cam_id = cam.id
        self.title.setText(cam.room)
        self.sub.setText(f"{cam.name}  ·  {describe_source(cam.source)}  ·  {mdl.label_of(cam.model)}")
        self.video.show_text("Connecting…")


# ------------------------------------------------------------------ alert overlay
class AlertOverlay(QWidget):
    """Covers the window while there are unanswered falls."""

    resolved = Signal(int, str)   # alert id, "handled" | "false_alarm"

    def __init__(self, parent, monitor: Monitor):
        super().__init__(parent)
        self.monitor = monitor
        self.queue: list[Alert] = []
        self.mode = "photo"
        self.hide()
        self.box = QFrame(self)   # placed by _place(), centred
        self.box.setObjectName("card")
        self.box.setStyleSheet(f"QFrame#card {{ background: {CARD}; border: 1px solid {ALERT};"
                               f" border-top: 3px solid {ALERT}; border-radius: 4px; }}")
        lay = QVBoxLayout(self.box)
        lay.setContentsMargins(26, 22, 26, 22)
        lay.setSpacing(12)
        top = QHBoxLayout()
        tag = label("FALL ALERT")
        tag.setStyleSheet(f"color: {ALERT}; font-weight: 700; letter-spacing: 1px; font-size: 12px;")
        top.addWidget(tag)
        top.addStretch(1)
        self.counter = label("", "muted")
        top.addWidget(self.counter)
        lay.addLayout(top)
        self.title = label("", "h1")
        self.sub = label("", "muted")
        lay.addWidget(self.title)
        lay.addWidget(self.sub)
        self.video = VideoBox()
        self.video.clip_finished.connect(lambda: self.set_mode("photo"))
        lay.addWidget(self.video)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.seg = QButtonGroup(self)
        for key, text in (("photo", "Photo"), ("clip", "Play clip"), ("live", "Live view")):
            b = button(text, "seg", lambda _=False, k=key: self.set_mode(k))
            b.setCheckable(True)
            b.setProperty("mode", key)
            self.seg.addButton(b)
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(button("False alarm", None, lambda: self._resolve("false_alarm")))
        row.addWidget(button("I'm on it", "danger", lambda: self._resolve("handled")))
        lay.addLayout(row)
        self.note = label("", "dim")
        lay.addWidget(self.note)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0, 185))

    def push(self, alert: Alert):
        self.queue.append(alert)
        if len(self.queue) == 1:
            self._show_current()
        else:
            self._update_counter()

    def update_alert(self, a: Alert):
        """The person was recognised after the alert fired: show the name."""
        for i, q in enumerate(self.queue):
            if q.id == a.id:
                self.queue[i] = a
                if i == 0:
                    self.title.setText(f"{a.who} may have fallen")

    def _update_counter(self):
        self.counter.setText(f"1 of {len(self.queue)}" if len(self.queue) > 1 else "")

    def _show_current(self):
        a = self.queue[0]
        self.title.setText(f"{a.who} may have fallen")
        self.sub.setText(f"{a.room}  ·  {a.camera}  ·  {a.when:%H:%M:%S}")
        self._update_counter()
        self.setGeometry(self.parent().rect())
        self.show()
        self.raise_()
        self._place()
        self.set_mode("live")
        self.timer.start(80)

    def set_mode(self, mode: str):
        a = self.queue[0] if self.queue else None
        if a is None:
            return
        self.video.stop_clip()
        self.note.setText("")
        if mode == "clip":
            if not self.video.play(a.clip):
                self.note.setText("The clip is still being saved - try again in a few seconds."
                                  if a.clip else "Clips are turned off in Settings.")
                mode = "photo"
        if mode == "photo":
            self.video.show_file(a.snapshot)
        self.mode = mode
        for b in self.seg.buttons():
            b.setChecked(b.property("mode") == mode)

    def _tick(self):
        if self.mode == "live" and self.queue:
            _, img = self.monitor.view(self.queue[0].camera_id)
            if img is None:
                self.video.show_text("Live view not available")
            else:
                self.video.show_bgr(img)

    def _resolve(self, status: str):
        if not self.queue:
            return
        a = self.queue.pop(0)
        self.video.stop_clip()
        self.resolved.emit(a.id, status)
        if self.queue:
            self._show_current()
        else:
            self.timer.stop()
            self.hide()

    def _place(self):
        w = min(800, max(420, self.width() - 80))
        vid_h = int(max(180, min(w * 9 / 16, self.height() - 300)))
        self.video.setFixedSize(w - 52, vid_h)
        lay = self.box.layout()
        lay.invalidate()
        lay.activate()
        h = lay.sizeHint().height()
        self.box.setGeometry((self.width() - w) // 2, max(10, (self.height() - h) // 2), w, h)
        lay.setGeometry(self.box.rect())

    def resizeEvent(self, e):
        self._place()


# ------------------------------------------------------------------ alerts page
STATUS_TEXT = {"new": ("alert", "Needs attention"), "handled": ("safe", "Handled"),
               "false_alarm": ("idle", "False alarm")}


class AlertsPage(QWidget):
    changed = Signal()

    def __init__(self, store: AlertStore):
        super().__init__()
        self.store = store
        self.alerts: list[Alert] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(16)
        lay.addWidget(label("Alerts", "h1"))
        body = QHBoxLayout()
        body.setSpacing(16)
        self.list = QListWidget()
        self.list.setIconSize(QSize(96, 54))
        self.list.setFixedWidth(380)
        self.list.currentRowChanged.connect(self._select)
        body.addWidget(self.list)

        self.detail = card()
        dl = QVBoxLayout(self.detail)
        dl.setContentsMargins(20, 18, 20, 18)
        dl.setSpacing(10)
        self.d_title = label("", "h2")
        self.d_sub = label("", "muted")
        self.d_status = label()
        self.d_status.setTextFormat(Qt.RichText)
        dl.addWidget(self.d_title)
        dl.addWidget(self.d_sub)
        dl.addWidget(self.d_status)
        self.video = VideoBox()
        self.video.clip_finished.connect(self._show_photo)
        dl.addWidget(self.video, 1)
        row = QHBoxLayout()
        self.b_photo = button("Photo", None, self._show_photo)
        self.b_clip = button("Play clip", None, self._play)
        row.addWidget(self.b_photo)
        row.addWidget(self.b_clip)
        row.addStretch(1)
        self.b_false = button("False alarm", None, lambda: self._mark("false_alarm"))
        self.b_ok = button("I'm on it", "danger", lambda: self._mark("handled"))
        row.addWidget(self.b_false)
        row.addWidget(self.b_ok)
        dl.addLayout(row)
        self.d_note = label("", "dim")
        dl.addWidget(self.d_note)
        body.addWidget(self.detail, 1)

        self.empty = label("No alerts so far. Falls will show up here with a photo and a short clip.", "muted")
        lay.addLayout(body, 1)
        lay.addWidget(self.empty)

    def refresh(self):
        cur = self.alerts[self.list.currentRow()].id if 0 <= self.list.currentRow() < len(self.alerts) else None
        self.alerts = self.store.recent()
        self.list.blockSignals(True)
        self.list.clear()
        sel = 0
        for i, a in enumerate(self.alerts):
            tone, st = STATUS_TEXT.get(a.status, ("idle", a.status))
            it = QListWidgetItem(f"{a.room} — {a.who} may have fallen\n{nice_time(a.when)}  ·  {st}")
            if a.status == "new":
                it.setForeground(QColor(TONE["alert"]))
            img = cv2.imread(a.snapshot) if a.snapshot and Path(a.snapshot).exists() else None
            if img is not None:
                th = cv2.resize(img, (96, int(96 * img.shape[0] / img.shape[1])))
                q = QImage(th.data, th.shape[1], th.shape[0], th.strides[0], QImage.Format_BGR888).copy()
                it.setIcon(QIcon(QPixmap.fromImage(q)))
            self.list.addItem(it)
            if a.id == cur:
                sel = i
        self.list.blockSignals(False)
        has = bool(self.alerts)
        self.list.setVisible(has)
        self.detail.setVisible(has)
        self.empty.setVisible(not has)
        if has:
            self.list.setCurrentRow(sel)
            self._select(sel)

    def current(self) -> Alert | None:
        i = self.list.currentRow()
        return self.alerts[i] if 0 <= i < len(self.alerts) else None

    def _select(self, _i):
        a = self.current()
        if a is None:
            return
        self.d_title.setText(f"{a.who} may have fallen in the {a.room}")
        self.d_sub.setText(f"{a.camera}  ·  {a.when:%A %d %B %Y, %H:%M:%S}")
        tone, st = STATUS_TEXT.get(a.status, ("idle", a.status))
        extra = f" at {datetime.fromisoformat(a.handled_time):%H:%M}" if a.handled_time else ""
        self.d_status.setText(status_html(tone, st + extra))
        self.b_ok.setVisible(a.status == "new")
        self.b_false.setVisible(a.status == "new")
        self.b_clip.setEnabled(bool(a.clip))
        self._show_photo()

    def _show_photo(self):
        a = self.current()
        self.d_note.setText("")
        if a:
            self.video.stop_clip()
            QTimer.singleShot(0, lambda: self.video.show_file(a.snapshot))

    def _play(self):
        a = self.current()
        if a and not self.video.play(a.clip):
            self.d_note.setText("The clip is still being saved, or was deleted.")

    def _mark(self, status):
        a = self.current()
        if a:
            self.store.set_status(a.id, status)
            self.refresh()
            self.changed.emit()


# ------------------------------------------------------------------ cameras page
class CamerasPage(QWidget):
    saved = Signal()

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.editing: Camera | None = None
        self.test_reader: CameraReader | None = None
        self.test_t0 = 0.0
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(16)
        lay.addWidget(label("Cameras", "h1"))
        body = QHBoxLayout()
        body.setSpacing(16)

        left = QVBoxLayout()
        self.list = QListWidget()
        self.list.setFixedWidth(320)
        self.list.currentRowChanged.connect(self._select)
        left.addWidget(self.list, 1)
        left.addWidget(button("+  Add camera", "primary", self.new_camera))
        body.addLayout(left)

        self.form = card()
        f = QVBoxLayout(self.form)
        f.setContentsMargins(22, 20, 22, 20)
        f.setSpacing(8)
        self.f_title = label("", "h2")
        f.addWidget(self.f_title)
        f.addSpacing(6)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)
        r = 0
        grid.addWidget(label("Room", "muted"), r, 0)
        self.room = QComboBox()
        self.room.setEditable(True)
        self.room.lineEdit().setPlaceholderText("e.g. Kitchen, Bedroom, Living room")
        grid.addWidget(self.room, r, 1)
        r += 1
        grid.addWidget(label("Camera name", "muted"), r, 0)
        self.name = QLineEdit()
        self.name.setPlaceholderText("e.g. Kitchen corner")
        grid.addWidget(self.name, r, 1)
        r += 1
        grid.addWidget(label("Camera type", "muted"), r, 0)
        seg = QHBoxLayout()
        seg.setSpacing(6)
        self.kind = QButtonGroup(self)
        for key, text in (("webcam", "Webcam"), ("ip", "IP camera"), ("file", "Video file")):
            b = button(text, "seg", lambda _=False, k=key: self._set_kind(k))
            b.setCheckable(True)
            b.setProperty("kind", key)
            self.kind.addButton(b)
            seg.addWidget(b)
        seg.addStretch(1)
        grid.addLayout(seg, r, 1)
        r += 1
        self.src_label = label("", "muted")
        grid.addWidget(self.src_label, r, 0)
        self.src_stack = QStackedWidget()
        self.webcam_no = QSpinBox()
        self.webcam_no.setRange(0, 9)
        self.webcam_no.setPrefix("Webcam ")
        self.url = QLineEdit()
        self.url.setPlaceholderText("rtsp://user:password@192.168.1.20:554/stream1")
        fw = QWidget()
        fl = QHBoxLayout(fw)
        fl.setContentsMargins(0, 0, 0, 0)
        self.file = QLineEdit()
        fl.addWidget(self.file, 1)
        fl.addWidget(button("Browse…", None, self._browse))
        for w in (self.webcam_no, self.url, fw):
            self.src_stack.addWidget(w)
        grid.addWidget(self.src_stack, r, 1)
        r += 1
        grid.addWidget(label("Mounted", "muted"), r, 0)
        self.mount = QComboBox()
        for k, v in MOUNTS.items():
            self.mount.addItem(v, k)
        self.mount.currentIndexChanged.connect(self._model_note)
        grid.addWidget(self.mount, r, 1)
        r += 1
        grid.addWidget(label("Fall detection model", "muted"), r, 0)
        self.model = QComboBox()
        self.model.currentIndexChanged.connect(self._model_note)
        grid.addWidget(self.model, r, 1)
        r += 1
        self.model_note = label("", "dim", wrap=True)
        grid.addWidget(self.model_note, r, 1)
        r += 1
        grid.addWidget(label("Rotate picture", "muted"), r, 0)
        self.rotate = QComboBox()
        for k, v in ROTATIONS.items():
            self.rotate.addItem(v, k)
        grid.addWidget(self.rotate, r, 1)
        r += 1
        self.enabled = QCheckBox("Watch this camera")
        grid.addWidget(self.enabled, r, 1)
        grid.setColumnStretch(1, 1)
        f.addLayout(grid)

        self.preview = VideoBox("Press “Test camera” to check the picture")
        self.preview.setMinimumHeight(200)
        f.addWidget(self.preview, 1)
        self.msg = label("", "muted", wrap=True)
        f.addWidget(self.msg)
        row = QHBoxLayout()
        self.b_test = button("Test camera", None, self._test)
        row.addWidget(self.b_test)
        self.b_remove = button("Remove", None, self._remove)
        row.addWidget(self.b_remove)
        row.addStretch(1)
        row.addWidget(button("Save", "primary", self._save))
        f.addLayout(row)
        body.addWidget(self.form, 1)
        lay.addLayout(body, 1)

        self.test_timer = QTimer(self)
        self.test_timer.timeout.connect(self._poll_test)
        self.remove_armed = False
        self._fill_models()
        self.refresh()

    # models
    def _fill_models(self):
        self.choices = {c.key: c for c in mdl.discover()}
        self.model.blockSignals(True)
        self.model.clear()
        self.model.addItem("Automatic (recommended)", mdl.AUTO)
        for c in self.choices.values():
            self.model.addItem(c.label, c.key)
        self.model.blockSignals(False)

    def _auto_choice(self):
        s = self.config.settings
        rel = s.fall_model_high if self.mount.currentData() == "high" else s.fall_model_eye
        return self.choices.get(Path(rel).as_posix())

    def _model_note(self, *_):
        key = self.model.currentData()
        if key == mdl.AUTO:
            c = self._auto_choice()
            self.model_note.setText(f"Picks the model for where the camera is mounted - now "
                                    f"{c.label if c else 'not found'}. " + (c.note if c else ""))
        else:
            c = self.choices.get(key)
            self.model_note.setText(c.note if c else "This model file is missing - choose another one.")

    # list
    def refresh(self, select_id: str | None = None):
        with self.config.lock:
            cams = list(self.config.cameras)
        self.list.blockSignals(True)
        self.list.clear()
        sel = 0
        for i, c in enumerate(cams):
            off = "" if c.enabled else "  ·  off"
            self.list.addItem(QListWidgetItem(f"{c.room} — {c.name}\n{describe_source(c.source)}{off}\n"
                                              f"{mdl.label_of(c.model)}"))
            if c.id == select_id:
                sel = i
        self.list.blockSignals(False)
        self.room.clear()
        self.room.addItems(self.config.rooms())
        if cams:
            self.list.setCurrentRow(sel)
            self._select(sel)
        else:
            self.new_camera()

    def _select(self, i):
        with self.config.lock:
            cams = list(self.config.cameras)
        if 0 <= i < len(cams):
            self._load(cams[i], new=False)

    def new_camera(self):
        self.list.blockSignals(True)
        self.list.clearSelection()
        self.list.setCurrentRow(-1)
        self.list.blockSignals(False)
        self._load(Camera(name="", room="", source="0"), new=True)

    def _load(self, c: Camera, new: bool):
        self._stop_test()
        self.editing = c
        self.f_title.setText("New camera" if new else f"{c.room} — {c.name}")
        self.room.setEditText(c.room)
        self.name.setText(c.name)
        src = c.source.strip()
        if src.isdigit():
            self._set_kind("webcam")
            self.webcam_no.setValue(int(src))
        elif src and not src.startswith("gst:") and not is_stream(src):
            self._set_kind("file")
            self.file.setText(src)
        else:
            self._set_kind("ip")
            self.url.setText(src)
        self.mount.setCurrentIndex(max(0, self.mount.findData(c.mount)))
        self._fill_models()   # drops a "Missing: …" entry left by another camera
        i = self.model.findData(c.model or mdl.AUTO)
        if i < 0:   # saved model no longer in models/: keep it visible so the user sees why
            self.model.addItem(f"Missing: {Path(c.model).name}", c.model)
            i = self.model.count() - 1
        self.model.setCurrentIndex(i)
        self._model_note()
        self.rotate.setCurrentIndex(max(0, self.rotate.findData(c.rotate)))
        self.enabled.setChecked(c.enabled)
        self.b_remove.setVisible(not new)
        self.b_remove.setText("Remove")
        self.remove_armed = False
        self.msg.setText("")
        self.preview.show_text("Press “Test camera” to check the picture")

    def _set_kind(self, kind):
        idx = {"webcam": 0, "ip": 1, "file": 2}[kind]
        self.src_stack.setCurrentIndex(idx)
        self.src_label.setText({"webcam": "Which webcam", "ip": "Camera address", "file": "Video file"}[kind])
        for b in self.kind.buttons():
            b.setChecked(b.property("kind") == kind)

    def _browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "Choose a video", "", "Videos (*.mp4 *.avi *.mov *.mkv *.webm)")
        if p:
            self.file.setText(p)

    def _source(self) -> str:
        k = self.src_stack.currentIndex()
        return str(self.webcam_no.value()) if k == 0 else (self.url.text().strip() if k == 1 else self.file.text().strip())

    def _form_camera(self) -> Camera | None:
        room, name, src = self.room.currentText().strip(), self.name.text().strip(), self._source()
        if not room:
            self.msg.setText("Please enter the room this camera is in.")
            return None
        if not src:
            self.msg.setText("Please enter the camera address or choose a file.")
            return None
        base = self.editing or Camera("", "", "")
        return Camera(name=name or room, room=room, source=src, mount=self.mount.currentData(),
                      rotate=int(self.rotate.currentData()), enabled=self.enabled.isChecked(),
                      model=self.model.currentData() or mdl.AUTO, id=base.id)

    # actions
    def _save(self):
        c = self._form_camera()
        if c is None:
            return
        self.config.upsert(c)
        self.editing = c
        self.refresh(select_id=c.id)
        self.msg.setText("Saved.")
        self.saved.emit()

    def _remove(self):
        if not self.editing:
            return
        if not self.remove_armed:
            self.remove_armed = True
            self.b_remove.setText("Click again to remove")
            QTimer.singleShot(3000, self._disarm_remove)
            return
        self.config.remove(self.editing.id)
        self.refresh()
        self.saved.emit()

    def _disarm_remove(self):
        self.remove_armed = False
        self.b_remove.setText("Remove")

    def _test(self):
        c = self._form_camera()
        if c is None:
            return
        self._stop_test()
        self.msg.setText("Connecting…")
        self.preview.show_text("Connecting…")
        self.test_reader = CameraReader(Camera(c.name, c.room, c.source, id="test"))
        self.test_t0 = time.monotonic()
        self.test_timer.start(200)

    def _poll_test(self):
        r = self.test_reader
        if r is None:
            return
        seq, frame = r.latest()
        if frame is not None:
            rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
            k = int(self.rotate.currentData())
            self.preview.show_bgr(cv2.rotate(frame, rot[k]) if k in rot else frame)
            h, w = frame.shape[:2]
            self.msg.setText(f"Camera works ({w}×{h}). Press Save to start watching it.")
            if time.monotonic() - self.test_t0 > 8:
                self._stop_test()
            return
        if r.status in ("offline", "error") or time.monotonic() - self.test_t0 > 25:
            self.msg.setText("Could not get a picture. " + (r.message or "Check the address and that the camera is on."))
            self.preview.show_text("No picture")
            self._stop_test()

    def _stop_test(self):
        self.test_timer.stop()
        if self.test_reader is not None:
            self.test_reader.stop()
            self.test_reader = None

    def hideEvent(self, e):
        self._stop_test()


# ------------------------------------------------------------------ people page
def _bgr_icon(img, size=112) -> QIcon:
    th = cv2.resize(img, (size, size))
    q = QImage(th.data, size, size, th.strides[0], QImage.Format_BGR888).copy()
    return QIcon(QPixmap.fromImage(q))


def _imread_any(path: str):
    """cv2.imread that also works with non-ASCII Windows paths."""
    import numpy as np
    try:
        return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


class PeoplePage(QWidget):
    changed = Signal()

    def __init__(self, config: Config, monitor: Monitor):
        super().__init__()
        self.config, self.monitor, self.db = config, monitor, monitor.people
        self.editing: PersonRecord | None = None
        self._models: FaceModels | None = None
        self.remove_armed = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(16)
        lay.addWidget(label("People", "h1"))
        self.intro = label("Register the people who live here, so alerts can say who fell. "
                           "Face photos and fingerprints stay on this device.", "muted", wrap=True)
        lay.addWidget(self.intro)

        self.missing = card()
        ml = QVBoxLayout(self.missing)
        ml.setContentsMargins(22, 18, 22, 18)
        ml.addWidget(label("Face recognition models are missing", "h2"))
        self.missing_text = label("", "muted", wrap=True)
        self.missing_text.setTextFormat(Qt.RichText)
        self.missing_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ml.addWidget(self.missing_text)
        lay.addWidget(self.missing)

        body = QHBoxLayout()
        body.setSpacing(16)
        left = QVBoxLayout()
        self.list = QListWidget()
        self.list.setFixedWidth(320)
        self.list.setIconSize(QSize(44, 44))
        self.list.currentRowChanged.connect(self._select)
        left.addWidget(self.list, 1)
        self.b_add_person = button("+  Add person", "primary", self.new_person)
        left.addWidget(self.b_add_person)
        body.addLayout(left)

        self.form = card()
        f = QVBoxLayout(self.form)
        f.setContentsMargins(22, 20, 22, 20)
        f.setSpacing(10)
        self.f_title = label("", "h2")
        f.addWidget(self.f_title)
        row = QHBoxLayout()
        row.addWidget(label("Name", "muted"))
        self.name = QLineEdit()
        self.name.setPlaceholderText("e.g. Ravi")
        row.addWidget(self.name, 1)
        f.addLayout(row)

        f.addWidget(label("Photos", "muted"))
        self.photos = QListWidget()
        self.photos.setViewMode(QListWidget.IconMode)
        self.photos.setIconSize(QSize(96, 96))
        self.photos.setFlow(QListWidget.LeftToRight)
        self.photos.setWrapping(False)
        self.photos.setFixedHeight(128)
        self.photos.setMovement(QListWidget.Static)
        f.addWidget(self.photos)
        self.hint = label("Add 3–5 photos: looking straight at the camera, a little to the left and a "
                          "little to the right, in normal room light.", "dim", wrap=True)
        f.addWidget(self.hint)

        cap = QHBoxLayout()
        self.cam = QComboBox()
        self.cam.currentIndexChanged.connect(lambda _=0: self.preview.show_text("Waiting for the camera…"))
        cap.addWidget(self.cam, 1)
        self.b_snap = button("Take photo", None, self._snap)
        cap.addWidget(self.b_snap)
        self.b_files = button("Add from files…", None, self._from_files)
        cap.addWidget(self.b_files)
        f.addLayout(cap)
        self.preview = VideoBox("Choose a camera to take photos")
        self.preview.setMinimumHeight(200)
        f.addWidget(self.preview, 1)
        self.msg = label("", "muted", wrap=True)
        f.addWidget(self.msg)
        bottom = QHBoxLayout()
        self.b_rm_photo = button("Remove photo", None, self._remove_photo)
        bottom.addWidget(self.b_rm_photo)
        self.b_remove = button("Remove person", None, self._remove_person)
        bottom.addWidget(self.b_remove)
        bottom.addStretch(1)
        bottom.addWidget(button("Save", "primary", self._save))
        f.addLayout(bottom)
        body.addWidget(self.form, 1)
        self.body = QWidget()
        self.body.setLayout(body)
        lay.addWidget(self.body, 1)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.refresh()

    # ---------------------------------------------------------------- data
    def models(self) -> FaceModels | None:
        if self._models is None and models_present():
            try:
                self._models = FaceModels()
            except Exception as e:
                self.msg.setText(f"Face models could not be loaded: {e}")
        return self._models

    def refresh(self, select_id: str | None = None):
        ok = models_present()
        self.missing.setVisible(not ok)
        self.missing_text.setText(
            f"Download these two files and put them in <b>{(ROOT / 'models' / 'face')}</b>, then restart:<br>"
            f"• face_detection_yunet_2023mar.onnx<br>• face_recognition_sface_2021dec.onnx<br>"
            f"From {DOWNLOAD_URL} (folders models/face_detection_yunet and models/face_recognition_sface).")
        for w in (self.b_add_person, self.b_snap, self.b_files):
            w.setEnabled(ok)
        with self.db.lock:
            people = list(self.db.people)
        self.list.blockSignals(True)
        self.list.clear()
        sel = 0
        for i, p in enumerate(people):
            seen = self.monitor.last_seen.get(p.name)
            when = (f"Last seen: {seen[0]}, {nice_time(datetime.fromtimestamp(seen[1]))}"
                    if seen else "Not seen yet")
            it = QListWidgetItem(f"{p.name}\n{len(p.photos)} photo{'s' if len(p.photos) != 1 else ''}  ·  {when}")
            if p.photos:
                img = cv2.imread(str(self.db.photo_path(p, p.photos[0])))
                if img is not None:
                    it.setIcon(_bgr_icon(img, 44))
            self.list.addItem(it)
            if p.id == select_id:
                sel = i
        self.list.blockSignals(False)
        self.cam.blockSignals(True)
        cur = self.cam.currentData()
        self.cam.clear()
        for c in self.config.cameras:
            if c.enabled:
                self.cam.addItem(f"{c.room} — {c.name}", c.id)
        if cur:
            self.cam.setCurrentIndex(max(0, self.cam.findData(cur)))
        self.cam.blockSignals(False)
        if people:
            self.list.setCurrentRow(sel)
            self._select(sel)
        else:
            self.new_person()

    def _select(self, i):
        with self.db.lock:
            people = list(self.db.people)
        if 0 <= i < len(people):
            self._load(people[i], new=False)

    def new_person(self):
        self.list.blockSignals(True)
        self.list.setCurrentRow(-1)
        self.list.blockSignals(False)
        self._load(PersonRecord(name=""), new=True)

    def _load(self, p: PersonRecord, new: bool):
        self.editing = p
        self.is_new = new
        self.f_title.setText("New person" if new else p.name)
        self.name.setText(p.name)
        self.b_remove.setVisible(not new)
        self.b_remove.setText("Remove person")
        self.remove_armed = False
        self.msg.setText("Type the name, then add photos." if new else "")
        self._fill_photos()

    def _fill_photos(self):
        self.photos.clear()
        p = self.editing
        for ph in (p.photos if p else []):
            img = cv2.imread(str(self.db.photo_path(p, ph)))
            it = QListWidgetItem(_bgr_icon(img, 96) if img is not None else QIcon(), "")
            it.setData(Qt.UserRole, ph)
            self.photos.addItem(it)
        self.b_rm_photo.setEnabled(bool(p and p.photos))

    def _ensure_saved(self) -> PersonRecord | None:
        name = self.name.text().strip()
        if not name:
            self.msg.setText("Type the person's name first.")
            return None
        p = self.editing
        p.name = name
        if self.is_new or self.db.get(p.id) is None:
            self.db.upsert(p)
            self.is_new = False
            self.b_remove.setVisible(True)
        return p

    def _add(self, img) -> bool:
        m = self.models()
        if m is None or img is None:
            return False
        if not self.name.text().strip():
            self.msg.setText("Type the person's name first.")
            return False
        al, emb, text = enroll_from_image(m, img)
        self.msg.setText(text)
        if al is None:
            return False
        p = self._ensure_saved()   # the person is created only once a photo succeeds
        self.db.add_photo(p.id, al, emb)
        self._refresh_list(p.id)   # reloads the form (clears the message), so message after
        n = len(self.editing.photos)
        if n < 3:
            self.msg.setText(f"Photo added ({n}). Add {3 - n} more from slightly different angles.")
        else:
            self.msg.setText(f"Photo added ({n}). That's enough to recognise {p.name}.")
        return True

    def _refresh_list(self, pid):
        cur_new = self.is_new
        self.refresh(select_id=pid)
        self.is_new = cur_new

    # ---------------------------------------------------------------- actions
    def _snap(self):
        cid = self.cam.currentData()
        img = self.monitor.raw(cid) if cid else None
        if img is None:
            self.msg.setText("No picture from this camera yet.")
            return
        self._add(img)

    def _from_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Choose photos", "", "Images (*.jpg *.jpeg *.png *.bmp *.webp)")
        added = sum(self._add(_imread_any(p)) for p in paths)
        if paths and not added:
            self.msg.setText("No usable face found in the chosen photos.")

    def _remove_photo(self):
        it = self.photos.currentItem()
        if it is None or self.editing is None:
            self.msg.setText("Click a photo first, then Remove photo.")
            return
        self.db.remove_photo(self.editing.id, it.data(Qt.UserRole))
        self._refresh_list(self.editing.id)

    def _remove_person(self):
        if not self.editing:
            return
        if not self.remove_armed:
            self.remove_armed = True
            self.b_remove.setText("Click again to remove")
            QTimer.singleShot(3000, lambda: (setattr(self, "remove_armed", False),
                                             self.b_remove.setText("Remove person")))
            return
        self.db.remove(self.editing.id)
        self.refresh()
        self.changed.emit()

    def _save(self):
        p = self._ensure_saved()
        if p is None:
            return
        self.db.upsert(p)
        self._refresh_list(p.id)
        self.msg.setText("Saved." + ("" if len(p.photos) >= 3 else " Add a few photos so they can be recognised."))
        self.changed.emit()

    # ---------------------------------------------------------------- live preview
    def _tick(self):
        cid = self.cam.currentData()
        img = self.monitor.raw(cid) if cid else None
        if img is None:
            return
        m = self.models()
        if m is not None:
            s = min(1.0, 640 / img.shape[1])
            small = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img
            for x, y, w, h, *_ in m.faces(small):
                x, y, w, h = (int(v / s) for v in (x, y, w, h))
                ok = w >= MIN_ENROLL_PX
                col = (127, 163, 52) if ok else (78, 161, 201)
                cv2.rectangle(img, (x, y), (x + w, y + h), col, max(2, img.shape[1] // 400))
        self.preview.show_bgr(img)

    def showEvent(self, e):
        self.refresh(select_id=self.editing.id if self.editing and not self.is_new else None)
        self.timer.start(200)

    def hideEvent(self, e):
        self.timer.stop()


# ------------------------------------------------------------------ settings page
class SettingsPage(QWidget):
    def __init__(self, config: Config, monitor: Monitor):
        super().__init__()
        self.config = config
        self.monitor = monitor
        s = config.settings
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(16)
        lay.addWidget(label("Settings", "h1"))

        c1 = card()
        l1 = QVBoxLayout(c1)
        l1.setContentsMargins(22, 18, 22, 18)
        l1.setSpacing(10)
        l1.addWidget(label("How sensitive should fall detection be?", "h2"))
        row = QHBoxLayout()
        row.setSpacing(6)
        self.sens = QButtonGroup(self)
        for key in ("low", "normal", "high"):
            b = button(key.capitalize(), "seg", lambda _=False, k=key: self._set_sens(k))
            b.setCheckable(True)
            b.setProperty("key", key)
            self.sens.addButton(b)
            row.addWidget(b)
        row.addStretch(1)
        l1.addLayout(row)
        self.sens_note = label("", "muted", wrap=True)
        l1.addWidget(self.sens_note)
        lay.addWidget(c1)

        c2 = card()
        l2 = QVBoxLayout(c2)
        l2.setContentsMargins(22, 18, 22, 18)
        l2.setSpacing(12)
        l2.addWidget(label("When someone falls", "h2"))
        self.sound = QCheckBox("Play an alarm sound until someone responds")
        self.sound.setChecked(s.sound)
        self.sound.toggled.connect(lambda v: self._set("sound", v))
        self.clips = QCheckBox("Save a short video of each fall (5 s before and after)")
        self.clips.setChecked(s.save_clips)
        self.clips.toggled.connect(lambda v: self._set("save_clips", v))
        l2.addWidget(self.sound)
        l2.addWidget(self.clips)
        self.faces = QCheckBox("Recognise registered people by their face, so alerts say who fell")
        self.faces.setChecked(s.recognize_people)
        self.faces.toggled.connect(lambda v: self._set("recognize_people", v))
        l2.addWidget(self.faces)
        lay.addWidget(c2)

        c3 = card()
        l3 = QVBoxLayout(c3)
        l3.setContentsMargins(22, 18, 22, 18)
        l3.setSpacing(6)
        l3.addWidget(label("About this system", "h2"))
        self.about = label("", "muted", wrap=True)
        self.about.setTextFormat(Qt.RichText)
        l3.addWidget(self.about)
        lay.addWidget(c3)
        lay.addStretch(1)
        self._set_sens(s.sensitivity, save=False)

    def _set(self, key, value):
        with self.config.lock:
            setattr(self.config.settings, key, value)
        self.config.save()

    def _set_sens(self, key, save=True):
        notes = {"low": "Alerts only for clear, lasting falls. Fewer false alarms, but a slow or partly "
                        "hidden fall may be missed.",
                 "normal": "Balanced. Recommended for most homes.",
                 "high": "Alerts quickly, even for short or partly hidden falls. Expect some false alarms, "
                         "e.g. when someone lies down fast."}
        for b in self.sens.buttons():
            b.setChecked(b.property("key") == key)
        self.sens_note.setText(notes[key])
        if save:
            self._set("sensitivity", key)

    def refresh_about(self):
        i = self.monitor.info
        with self.config.lock:
            n = sum(c.enabled for c in self.config.cameras)
        if not i:
            self.about.setText("Starting…")
            return
        self.about.setText(
            f"Watching {n} camera{'s' if n != 1 else ''} on {i.get('device', '?')}.<br>"
            f"<span style='color:{DIM}'>Person / pose model {i.get('pose')}. Each camera uses the fall "
            f"model chosen for it on the Cameras screen.</span>")


# ------------------------------------------------------------------ main window
class MainWindow(QMainWindow):
    def __init__(self, config: Config, store: AlertStore, monitor: Monitor):
        super().__init__()
        self.config, self.store, self.monitor = config, store, monitor
        self.setWindowTitle("Home Monitor")
        self.resize(1360, 860)
        self.sound = AlarmSound()

        root = QWidget()
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(210)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(12, 20, 12, 16)
        sl.setSpacing(4)
        sl.addWidget(label("Home Monitor", "brand"))
        self.nav = QButtonGroup(self)
        self.nav_btn = {}
        for key, text in (("rooms", "Rooms"), ("alerts", "Alerts"), ("people", "People"),
                          ("cameras", "Cameras"), ("settings", "Settings")):
            b = button(text, "nav", lambda _=False, k=key: self.go(k))
            b.setCheckable(True)
            self.nav.addButton(b)
            self.nav_btn[key] = b
            sl.addWidget(b)
        sl.addStretch(1)
        self.sys_line = label("Starting…", "dim", wrap=True)
        sl.addWidget(self.sys_line)
        h.addWidget(side)

        self.stack = QStackedWidget()
        self.rooms = RoomsPage()
        self.room_view = RoomView()
        self.alerts = AlertsPage(store)
        self.cameras = CamerasPage(config)
        self.people = PeoplePage(config, monitor)
        self.settings = SettingsPage(config, monitor)
        for w in (self.rooms, self.room_view, self.alerts, self.people, self.cameras, self.settings):
            self.stack.addWidget(w)
        h.addWidget(self.stack, 1)
        self.setCentralWidget(root)

        self.overlay = AlertOverlay(root, monitor)
        self.overlay.resolved.connect(self._resolved)
        self.rooms.open_room.connect(self.open_room)
        self.rooms.add_camera.connect(lambda: (self.go("cameras"), self.cameras.new_camera()))
        self.room_view.back.connect(lambda: self.go("rooms"))
        self.cameras.saved.connect(self._cameras_changed)
        self.alerts.changed.connect(self._update_badges)

        self.ready = False
        self.error = ""
        self._open_cams: set[str] = set()
        self.rooms.rebuild(self._cams())
        self.alerts.refresh()
        self._update_badges()
        self.go("rooms")

        self.t_events = QTimer(self)
        self.t_events.timeout.connect(self._poll_events)
        self.t_events.start(100)
        self.t_tiles = QTimer(self)
        self.t_tiles.timeout.connect(self._update_tiles)
        self.t_tiles.start(200)
        self.t_view = QTimer(self)
        self.t_view.timeout.connect(self._update_view)
        self.t_view.start(50)

    def _cams(self) -> list[Camera]:
        with self.config.lock:
            return list(self.config.cameras)

    def start_engine(self):
        """Loads models on a worker thread; the window stays responsive."""
        def work():
            try:
                self.monitor.start()
                self.monitor.events.put(("ready", None))
            except Exception as e:
                self.monitor.events.put(("fatal", f"{type(e).__name__}: {e}"))
        threading.Thread(target=work, daemon=True).start()

    # navigation
    def go(self, key: str):
        page = {"rooms": self.rooms, "alerts": self.alerts, "people": self.people,
                "cameras": self.cameras, "settings": self.settings}[key]
        if key == "alerts":
            self.alerts.refresh()
        if key == "settings":
            self.settings.refresh_about()
        self.stack.setCurrentWidget(page)
        self.nav_btn[key].setChecked(True)

    def open_room(self, cam_id: str):
        c = self.config.camera(cam_id)
        if c:
            self.room_view.set_cam(c)
            self.stack.setCurrentWidget(self.room_view)

    def _cameras_changed(self):
        self.rooms.rebuild(self._cams())
        if self.ready:
            self.monitor.sync_cameras()

    # events
    def _poll_events(self):
        q = self.monitor.events
        while not q.empty():
            kind, data = q.get_nowait()
            if kind == "alert":
                self.overlay.push(data)
                if self.config.settings.sound:
                    self.sound.start()
                self.alerts.refresh() if self.stack.currentWidget() is self.alerts else None
                self._update_badges()
            elif kind == "alert_update":
                self.overlay.update_alert(data)
                if self.stack.currentWidget() is self.alerts:
                    self.alerts.refresh()
            elif kind == "ready":
                self.ready = True
                self.error = ""
            elif kind in ("error", "fatal"):
                self.error = data
        self._update_sys_line()

    def _resolved(self, alert_id: int, status: str):
        self.store.set_status(alert_id, status)
        if not self.overlay.queue:
            self.sound.stop()
        if self.stack.currentWidget() is self.alerts:
            self.alerts.refresh()
        self._update_badges()

    def _update_badges(self):
        open_ = self.store.open_alerts()
        self._open_cams = {a.camera_id for a in open_}
        n = len(open_)
        self.nav_btn["alerts"].setText(f"Alerts   ·   {n} new" if n else "Alerts")
        self.nav_btn["alerts"].setStyleSheet(f"color: {TONE['alert']};" if n else "")

    def _update_sys_line(self):
        if self.error and not self.ready:
            self.sys_line.setText(f"Could not start: {self.error[:160]}")
            self.sys_line.setStyleSheet(f"color: {TONE['alert']};")
            return
        if not self.ready:
            self.sys_line.setText("Starting… loading models")
            return
        n = sum(c.enabled for c in self._cams())
        self.sys_line.setStyleSheet("")
        self.sys_line.setText(f"Watching {n} camera{'s' if n != 1 else ''}" +
                              (f"\n{self.error[:120]}" if self.error else ""))

    # live pictures
    def _update_tiles(self):
        if self.stack.currentWidget() is not self.rooms:
            return
        alerts = falls = 0
        offline = 0
        for cid, tile in self.rooms.tiles.items():
            cam = self.config.camera(cid)
            st = self.monitor.status(cid) if cam and cam.enabled else dict(link="off")
            if not self.ready and cam and cam.enabled:
                st = dict(link="connecting")
            tone, text = describe_status(st, cid in self._open_cams)
            tile.set_status(tone, text)
            alerts += tone == "alert"
            offline += tone == "warn"
            _, img = self.monitor.view(cid)
            if img is not None and cam and cam.enabled:
                tile.video.show_bgr(img)
            elif not tile.video.pixmap() or tile.video.pixmap().isNull():
                tile.video.setText(text)
        n = len(self.rooms.tiles)
        if not n:
            self.rooms.summary.setText("")
        elif alerts:
            self.rooms.summary.setText(f"<span style='color:{TONE['alert']}'>"
                                       f"{alerts} room{'s' if alerts > 1 else ''} need{'' if alerts > 1 else 's'} attention</span>")
        elif offline:
            self.rooms.summary.setText(f"<span style='color:{WARN}'>{offline} camera{'s' if offline > 1 else ''} not connected</span>")
        else:
            self.rooms.summary.setText("Everything looks fine")

    def _update_view(self):
        if self.stack.currentWidget() is not self.room_view or not self.room_view.cam_id:
            return
        cid = self.room_view.cam_id
        st = self.monitor.status(cid)
        tone, text = describe_status(st, cid in self._open_cams)
        self.room_view.status.setText(status_html(tone, text))
        _, img = self.monitor.view(cid)
        if img is not None:
            self.room_view.video.show_bgr(img)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.overlay.isVisible():
            self.overlay.setGeometry(self.centralWidget().rect())

    def closeEvent(self, e):
        self.sound.stop()
        self.cameras._stop_test()
        self.monitor.stop()
        super().closeEvent(e)
