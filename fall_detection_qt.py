"""
Fall detection dashboard (PySide6) - live webcam / IP camera / video file on CUDA.

    python fall_detection_qt.py

Same engine, models, pose / ST-GCN / GRU inference, alarm logic and output files as
fall_detection_gui.py (the Tk version); this is the dashboard front end.

Spatial Bento layout
--------------------
Top bar  title, model selector (menu; full paths and test results in its tooltip),
         hardware badge, clock
Left     Source (segmented Webcam | File | Stream, Start / Stop), Thresholds,
         Preferences (toggle switches), quick actions - scrolls when needed
Centre   video with a HUD tag (LIVE · #id STATE · score), KPI strip (fall score,
         in view, FPS, inference, alarms), confidence-over-time area chart
Right    status (with hold timer + acknowledge), class confidence gauge, inspector
         (Session | System | Alarms | Activity)

Keys: Space = start / stop, A = acknowledge alarm.
Style: small corners (2-4 px, nothing pill-shaped or round), muted emerald / rose /
indigo on an obsidian canvas, no glow. Fonts: Inter + JetBrains Mono from
assets/fonts (falls back to Segoe UI / Consolas).
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction, QActionGroup, QColor, QFont, QFontDatabase, QImage, QKeySequence, QLinearGradient,
    QPainter, QPainterPath, QPen, QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractButton, QAbstractItemView, QApplication, QButtonGroup, QComboBox, QFileDialog, QFrame,
    QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QMainWindow, QMenu,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QStackedWidget,
    QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

import fall_detection_gui as core  # engine, model discovery, settings (creates no Tk window)
import live_fall_detection as live
import skeleton_models as sk

OUT = core.OUT
FONTS_DIR = core.ROOT / "assets" / "fonts"

# ------------------------------------------------------------------ design tokens
CANVAS = "#09090B"
CARD = "#121216"
CARD2 = "#1A1A20"        # inputs, tracks
BORDER = "rgba(255, 255, 255, 0.08)"
BORDER_C = QColor(255, 255, 255, 20)
TEXT = "#ECECEF"
MUTED = "#8B8B96"
DIM = "#55555E"
SAFE = "#34A37F"         # toned-down emerald
ALERT = "#D45A6E"        # toned-down coral-rose
ACCENT = "#6F73D2"       # toned-down indigo
WARN = "#C9A14E"
INFO = "#6683B3"
EXTRA = ["#9583B8", "#4F9C97", "#B08C6B", "#A2A06E", "#7F8794"]
TINT = {"safe": "#11221C", "alert": "#2B1418", "alert2": "#3B1A21", "warn": "#272011",
        "info": "#151A29", "idle": "#16161B"}
FG = {"safe": SAFE, "alert": "#F0A3AF", "warn": WARN, "info": "#9AB0D6", "idle": MUTED}
R_CARD, R_CTRL = 4, 3

UI_FONT, MONO_FONT = "Segoe UI", "Consolas"  # replaced by Inter / JetBrains Mono if present


def load_fonts():
    global UI_FONT, MONO_FONT
    fams = set()
    for f in FONTS_DIR.glob("*.ttf"):
        fams.update(QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFont(str(f))))
    if "Inter" in fams:
        UI_FONT = "Inter"
    if "JetBrains Mono" in fams:
        MONO_FONT = "JetBrains Mono"


def class_color(name: str, i: int) -> str:
    if core.is_fall_name(name):
        return ALERT
    key = name.lower().replace("-", "").replace("_", "").replace(" ", "")
    return {"sitting": WARN, "sitdown": WARN, "crouch": WARN, "standing": SAFE, "normal": SAFE,
            "nonfall": SAFE, "standup": SAFE, "person": INFO}.get(key, EXTRA[i % len(EXTRA)])


def qss() -> str:
    return f"""
* {{ outline: 0; }}
QWidget {{ color: {TEXT}; font-family: '{UI_FONT}', 'Segoe UI'; font-size: 10pt; background: transparent; }}
QMainWindow, QWidget#Root {{ background: {CANVAS}; }}
QFrame#TopBar {{ background: {CANVAS}; border-bottom: 1px solid {BORDER}; }}
QFrame#Card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: {R_CARD}px; }}
QLabel#CardTitle {{ color: {MUTED}; font-size: 8pt; font-weight: 600; }}
QLabel#Title {{ font-size: 10.5pt; font-weight: 600; }}
QLabel#Muted {{ color: {MUTED}; }}
QLabel#Small {{ color: {MUTED}; font-size: 9pt; }}
QLabel#Mono {{ font-family: '{MONO_FONT}'; font-size: 9.5pt; }}
QLabel#Clock {{ font-family: '{MONO_FONT}'; color: {MUTED}; font-size: 9.5pt; }}
QLabel#Badge {{ font-family: '{MONO_FONT}'; font-size: 9pt; background: {CARD2};
    border: 1px solid {BORDER}; border-radius: {R_CTRL}px; padding: 1px 7px; }}
QLabel#HwBadge {{ font-family: '{MONO_FONT}'; font-size: 9pt; background: {CARD};
    border: 1px solid {BORDER}; border-radius: {R_CTRL}px; padding: 5px 10px; }}
QLabel#KpiValue {{ font-family: '{MONO_FONT}'; font-size: 19pt; font-weight: 600; }}
QLabel#KpiLabel {{ color: {MUTED}; font-size: 7.5pt; font-weight: 600; }}
QLabel#Gauge {{ font-family: '{MONO_FONT}'; font-size: 17pt; font-weight: 600; }}

QToolButton#ModelPill {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: {R_CTRL}px;
    padding: 5px 12px; font-size: 9.5pt; }}
QToolButton#ModelPill:hover {{ background: #18181E; border-color: rgba(255, 255, 255, 0.18); }}
QToolButton#ModelPill:disabled {{ color: {DIM}; }}
QToolButton#ModelPill::menu-indicator {{ image: none; width: 0; }}

QPushButton {{ background: {CARD2}; border: 1px solid {BORDER}; border-radius: {R_CTRL}px; padding: 7px 12px; }}
QPushButton:hover {{ background: #22222A; border-color: rgba(255, 255, 255, 0.16); }}
QPushButton:pressed {{ background: #17171C; }}
QPushButton:disabled {{ color: {DIM}; }}
QPushButton#Primary {{ background: {TEXT}; color: #0B0B0E; border: none; font-weight: 600; padding: 10px; }}
QPushButton#Primary:hover {{ background: #FFFFFF; }}
QPushButton#Primary:disabled {{ background: #26262D; color: {DIM}; }}
QPushButton#Danger {{ background: {ALERT}; color: #FFFFFF; border: none; font-weight: 600; padding: 10px; }}
QPushButton#Danger:hover {{ background: #DD6A7D; }}

QFrame#Seg {{ background: {CARD2}; border: 1px solid {BORDER}; border-radius: {R_CARD}px; }}
QPushButton#SegBtn {{ background: transparent; border: none; border-radius: {R_CTRL}px; color: {MUTED}; padding: 5px 0; }}
QPushButton#SegBtn:hover {{ color: {TEXT}; background: transparent; }}
QPushButton#SegBtn:checked {{ background: #2A2A33; color: {TEXT}; }}

QComboBox, QLineEdit {{ background: {CARD2}; border: 1px solid {BORDER}; border-radius: {R_CTRL}px; padding: 5px 8px; }}
QComboBox:hover, QLineEdit:focus {{ border-color: {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {CARD2}; border: 1px solid {BORDER};
    selection-background-color: #282842; selection-color: {TEXT}; padding: 2px; }}

QMenu {{ background: {CARD}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 6px 18px 6px 24px; border-radius: {R_CTRL}px; }}
QMenu::item:selected {{ background: #23232B; }}
QMenu::item:disabled {{ color: {MUTED}; padding-top: 8px; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 6px; }}
QMenu::indicator {{ width: 8px; height: 8px; left: 9px; border-radius: 2px; }}
QMenu::indicator:checked {{ background: {ACCENT}; }}

QSlider::groove:horizontal {{ height: 4px; background: #24242B; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: #F2F2F5; width: 12px; height: 12px; margin: -4px 0; border-radius: {R_CTRL}px; }}

QProgressBar {{ background: #24242B; border: none; border-radius: 2px; max-height: 4px; min-height: 4px; }}
QProgressBar::chunk {{ background: {WARN}; border-radius: 2px; }}
QProgressBar#Seek::chunk {{ background: {ACCENT}; }}

QTableWidget {{ background: transparent; border: none; gridline-color: {BORDER};
    selection-background-color: #23232B; selection-color: {TEXT}; font-family: '{MONO_FONT}'; font-size: 9pt; }}
QHeaderView::section {{ background: transparent; color: {MUTED}; border: none;
    border-bottom: 1px solid {BORDER}; padding: 6px; font-size: 8pt; font-weight: 600; }}
QTableCornerButton::section {{ background: transparent; border: none; }}
QListWidget {{ background: transparent; border: none; font-family: '{MONO_FONT}'; font-size: 8.5pt; color: #C6C6CE; }}
QListWidget::item {{ padding: 3px 0; }}

QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 6px; margin: 0; }}
QScrollBar::handle:vertical {{ background: rgba(255, 255, 255, 0.12); border-radius: 3px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}

QToolTip {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER}; padding: 7px 9px; }}
QDialog, QMessageBox, QFileDialog {{ background: {CARD}; }}
"""


# ------------------------------------------------------------------ Windows frame
def style_native_window(w: QWidget, main: bool = False):
    """Windows 11 rounds windows by ~8 px; ask DWM for its small rounding instead, and
    give the main window a dark title bar in the canvas colour."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        hwnd = int(w.winId())

        def dwm(attr, value):
            v = ctypes.c_int(value)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(v), ctypes.sizeof(v))

        dwm(33, 3)  # DWMWA_WINDOW_CORNER_PREFERENCE = DWMWCP_ROUNDSMALL
        if main:
            dwm(20, 1)  # dark mode title bar
            c = QColor(CANVAS)
            dwm(35, c.red() | c.green() << 8 | c.blue() << 16)  # caption colour
            dwm(34, 0x2A2A2A)  # border colour
    except Exception:
        pass


class SmallCorners(QObject):
    """Applies style_native_window to every window as it is shown (dialogs, menus,
    drop-downs, tooltips)."""

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Type.Show and isinstance(obj, QWidget) and obj.isWindow():
            style_native_window(obj, main=isinstance(obj, QMainWindow))
        return False


# ------------------------------------------------------------------ building blocks
def spaced(label: QLabel, px: float) -> QLabel:
    f = label.font()
    f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, px)
    label.setFont(f)
    return label


def card(title: str | None = None, spacing: int = 10, right: QWidget | None = None):
    f = QFrame(objectName="Card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(18, 16, 18, 18)
    lay.setSpacing(spacing)
    if title:
        head = QHBoxLayout()
        head.addWidget(spaced(QLabel(title.upper(), objectName="CardTitle"), 1.2))
        head.addStretch(1)
        if right is not None:
            head.addWidget(right)
        lay.addLayout(head)
    return f, lay


class Dot(QLabel):
    """Small status square with softened corners."""

    def __init__(self, size: int = 7):
        super().__init__()
        self.setFixedSize(size, size)
        self.set(None)

    def set(self, color: str | None):
        self.setStyleSheet(f"background: {color or '#2C2C34'}; border-radius: 2px;")


class Toggle(QAbstractButton):
    """Switch with softly squared track and knob."""

    W, H = 34, 18

    def __init__(self, checked: bool = False):
        super().__init__()
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(self.W, self.H)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        on = self.isChecked()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(ACCENT if on else "#2A2A32"))
        p.drawRoundedRect(QRectF(0, 0, self.W, self.H), R_CTRL, R_CTRL)
        knob = self.H - 6
        x = self.W - 3 - knob if on else 3
        p.setBrush(QColor("#FFFFFF" if on else "#9A9AA5"))
        p.drawRoundedRect(QRectF(x, 3, knob, knob), 2, 2)


class ToggleRow(QWidget):
    toggled = Signal(bool)

    def __init__(self, text: str, checked: bool, tip: str = ""):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 3, 0, 3)
        self.label = QLabel(text)
        lay.addWidget(self.label, 1)
        self.switch = Toggle(checked)
        self.switch.toggled.connect(self.toggled)
        lay.addWidget(self.switch)
        self.setToolTip(tip)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, ev):
        self.switch.click()

    def isChecked(self) -> bool:
        return self.switch.isChecked()


class Segmented(QFrame):
    changed = Signal(int)

    def __init__(self, labels):
        super().__init__(objectName="Seg")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        self.group = QButtonGroup(self)
        for i, text in enumerate(labels):
            b = QPushButton(text, objectName="SegBtn", checkable=True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            self.group.addButton(b, i)
            lay.addWidget(b)
        self.group.button(0).setChecked(True)
        self.group.idClicked.connect(self.changed)

    def index(self) -> int:
        return self.group.checkedId()

    def set_index(self, i: int):
        self.group.button(i).setChecked(True)
        self.changed.emit(i)


class MiniBar(QWidget):
    """Compact class confidence row: name, thin bar, value."""

    def __init__(self, label: str, color: str):
        super().__init__()
        self.label, self.color = label, QColor(color)
        self.value, self.marker = 0.0, None
        self.setFixedHeight(19)

    def set(self, value: float, marker: float | None = None):
        if value != self.value or marker != self.marker:
            self.value, self.marker = value, marker
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        lw, vw = 74, 36
        p.setFont(QFont(UI_FONT, 9))
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(0, 0, lw - 6, h), Qt.AlignmentFlag.AlignVCenter, self.label)
        track = QRectF(lw, h / 2 - 2, max(10, w - lw - vw - 8), 4)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#24242B"))
        p.drawRoundedRect(track, 2, 2)
        v = max(0.0, min(1.0, self.value))
        if v > 0.003:
            p.setBrush(self.color)
            p.drawRoundedRect(QRectF(track.x(), track.y(), max(3, track.width() * v), track.height()), 2, 2)
        if self.marker is not None:
            x = track.x() + track.width() * self.marker
            p.fillRect(QRectF(x - 0.75, track.y() - 3, 1.5, track.height() + 6), QColor(TEXT))
        p.setFont(QFont(MONO_FONT, 8))
        p.setPen(QColor(TEXT if v > 0.005 else DIM))
        p.drawText(QRectF(w - vw, 0, vw, h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                   f"{self.value:.2f}")


class GaugeBar(QWidget):
    """The main fall-confidence bar with a threshold tick."""

    def __init__(self):
        super().__init__()
        self.value, self.thresh, self.color = 0.0, 0.5, QColor(SAFE)
        self.setFixedHeight(16)

    def set(self, value: float, thresh: float, color: str):
        self.value, self.thresh, self.color = value, thresh, QColor(color)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        track = QRectF(0, 4, w, 8)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#24242B"))
        p.drawRoundedRect(track, 2, 2)
        v = max(0.0, min(1.0, self.value))
        if v > 0.003:
            p.setBrush(self.color)
            p.drawRoundedRect(QRectF(0, 4, max(4, w * v), 8), 2, 2)
        x = w * self.thresh
        p.fillRect(QRectF(x - 1, 0, 2, 16), QColor(TEXT))


class Graph(QWidget):
    """Confidence over time: fall score as a soft area chart, a few other classes as thin
    lines, dashed threshold that turns rose while the score is above it."""

    def __init__(self, window_s: float = 30.0):
        super().__init__()
        self.window = window_s
        self.data: deque = deque()  # (t, scores, fall, state)
        self.series: list[tuple[str, str]] = []  # non-fall classes drawn as lines
        self.thresh = 0.5
        self.setMinimumHeight(140)

    def set_series(self, series):
        self.series = series
        self.clear()

    def add(self, t, scores, fall, state):
        self.data.append((t, dict(scores), fall, state))
        while self.data and self.data[0][0] < t - self.window:
            self.data.popleft()

    def clear(self):
        self.data.clear()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        small = QFont(MONO_FONT, 8)
        p.setFont(small)
        w, h = self.width(), self.height()
        l, r, top, bot = 42, 6, 26, 18
        pw, ph = w - l - r, h - top - bot
        if pw < 20 or ph < 20:
            return
        y = lambda v: top + ph * (1 - v)
        for v in (0, 0.25, 0.5, 0.75, 1.0):
            p.setPen(QPen(BORDER_C, 1))
            p.drawLine(QPointF(l, y(v)), QPointF(l + pw, y(v)))
            p.setPen(QColor(DIM))
            p.drawText(QRectF(0, y(v) - 7, l - 8, 14), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       f"{v:.2f}".rstrip("0").rstrip(".") if v else "0")
        p.drawText(QRectF(l, h - bot + 3, 60, 14), Qt.AlignmentFlag.AlignLeft, f"-{self.window:.0f}s")
        p.drawText(QRectF(l + pw - 60, h - bot + 3, 60, 14), Qt.AlignmentFlag.AlignRight, "now")

        above = bool(self.data) and self.data[-1][2] >= self.thresh
        main = QColor(ALERT if above else ACCENT)
        # legend
        p.setFont(QFont(UI_FONT, 8))
        legend = [("fall score", main.name())] + self.series
        x0 = l + pw
        for name, col in reversed(legend):
            tw = p.fontMetrics().horizontalAdvance(name)
            x0 -= tw + 24
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(col))
            p.drawRoundedRect(QRectF(x0, 8, 8, 8), 2, 2)
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(x0 + 12, 4, tw + 6, 16), Qt.AlignmentFlag.AlignVCenter, name)
        if not self.data:
            return
        t_end = self.data[-1][0]
        x = lambda t: l + pw * (1 - (t_end - t) / self.window)
        # alarm periods
        start = None
        for t, _, _, st in self.data:
            if st in ("FALL", "ALARM") and start is None:
                start = t
            elif st not in ("FALL", "ALARM") and start is not None:
                p.fillRect(QRectF(x(start), top, x(t) - x(start), ph), QColor(212, 90, 110, 22))
                start = None
        if start is not None:
            p.fillRect(QRectF(x(start), top, x(t_end) - x(start), ph), QColor(212, 90, 110, 22))
        # other classes: thin, muted
        for name, col in self.series:
            path = QPainterPath()
            for k, (t, sc, _, _) in enumerate(self.data):
                pt = QPointF(x(t), y(sc.get(name, 0.0)))
                path.moveTo(pt) if k == 0 else path.lineTo(pt)
            c = QColor(col)
            c.setAlpha(150)
            p.setPen(QPen(c, 1.2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        # fall score: area + line
        line = QPainterPath()
        for k, (t, _, f, _) in enumerate(self.data):
            pt = QPointF(x(t), y(f))
            line.moveTo(pt) if k == 0 else line.lineTo(pt)
        area = QPainterPath(line)
        area.lineTo(QPointF(x(self.data[-1][0]), y(0)))
        area.lineTo(QPointF(x(self.data[0][0]), y(0)))
        area.closeSubpath()
        grad = QLinearGradient(0, top, 0, top + ph)
        c1, c2 = QColor(main), QColor(main)
        c1.setAlpha(80)
        c2.setAlpha(0)
        grad.setColorAt(0, c1)
        grad.setColorAt(1, c2)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawPath(area)
        p.setPen(QPen(main, 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(line)
        # threshold
        p.setPen(QPen(QColor(ALERT if above else MUTED), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(l, y(self.thresh)), QPointF(l + pw, y(self.thresh)))
        p.setFont(small)
        p.drawText(QRectF(l + 6, y(self.thresh) - 17, 140, 14), Qt.AlignmentFlag.AlignLeft,
                   f"threshold {self.thresh:.2f}")


class VideoView(QWidget):
    """Newest frame, aspect-correct, in a softly cornered viewport with a HUD tag."""

    def __init__(self):
        super().__init__()
        self.image: QImage | None = None
        self.border: str | None = None
        self.hud: tuple[str, str] | None = None  # (text, dot colour)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 220)

    def set_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self.image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.update()

    def set_hud(self, text: str | None, color: str = SAFE):
        self.hud = (text, color) if text else None

    def set_border(self, color: str | None):
        if color != self.border:
            self.border = color
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect())
        clip = QPainterPath()
        clip.addRoundedRect(rect, R_CARD, R_CARD)
        p.setClipPath(clip)
        p.fillRect(rect, QColor("#050506"))
        if self.image is None:
            p.setPen(QColor(DIM))
            p.setFont(QFont(UI_FONT, 11))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Choose a source and press Start  ·  Space")
        else:
            W, H = self.width(), self.height()
            k = min(W / self.image.width(), H / self.image.height())
            w, h = self.image.width() * k, self.image.height() * k
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(QRectF((W - w) / 2, (H - h) / 2, w, h), self.image)
        if self.hud:
            text, col = self.hud
            f = QFont(MONO_FONT, 9)
            f.setWeight(QFont.Weight.DemiBold)
            p.setFont(f)
            tw = p.fontMetrics().horizontalAdvance(text)
            box = QRectF(14, 14, tw + 36, 28)
            p.setPen(QPen(QColor(255, 255, 255, 30), 1))
            p.setBrush(QColor(9, 9, 11, 190))
            p.drawRoundedRect(box, R_CTRL, R_CTRL)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(col))
            p.drawRoundedRect(QRectF(box.x() + 12, box.center().y() - 3.5, 7, 7), 1.5, 1.5)
            p.setPen(QColor(TEXT))
            p.drawText(QRectF(box.x() + 26, box.y(), tw + 6, box.height()), Qt.AlignmentFlag.AlignVCenter, text)
        if self.border:
            p.setClipping(False)
            p.setPen(QPen(QColor(self.border), 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect.adjusted(1.5, 1.5, -1.5, -1.5), R_CARD, R_CARD)


class Kpi(QFrame):
    def __init__(self, label: str, tip: str = ""):
        super().__init__(objectName="Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(2)
        self.value = QLabel("–", objectName="KpiValue")
        lay.addWidget(self.value)
        lay.addWidget(spaced(QLabel(label.upper(), objectName="KpiLabel"), 1))
        self.setToolTip(tip)

    def set(self, text: str, color: str = TEXT):
        self.value.setText(text)
        self.value.setStyleSheet(f"color: {color};")


def short_model_name(path: Path) -> str:
    """'melihuzunoglu__human-fall-detection/best.pt' -> 'human-fall-detection'."""
    p = Path(path)
    if p.stem in ("best", "last", "model"):
        return p.parent.name.split("__")[-1]
    return p.stem


# ------------------------------------------------------------------ main window
class Dashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fall Detection")
        self.resize(1600, 960)
        for d in ("snapshots", "clips"):
            (OUT / d).mkdir(parents=True, exist_ok=True)

        self.s = core.Settings()
        self.events: queue.Queue = queue.Queue()
        self.engine = core.Engine(self.s, self.events)
        self.gpu = core.GpuMonitor()
        self.model_ready = False
        self.last_seq = -1
        self.last_frame: dict | None = None
        self.alarm_active = False
        self.flash_on = False
        self.last_beep = 0.0
        self.n_alarms = 0
        self.started_at = None
        self.peak, self.flagged, self.prev_t, self.last_alarm = 0.0, 0.0, None, "–"
        self.event_rows: list[dict] = []
        self.models: dict[str, Path] = {}
        self.skeleton_labels: set[str] = set()
        self.pose_models: dict[str, Path] = {}
        self.model_label = ""
        self.pose_label = ""
        self.hidden_note = ""
        self.model_desc = ""
        self._thr_from_model = False
        self._cuda_warned = False

        root = QWidget(objectName="Root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_topbar())
        body = QHBoxLayout()
        body.setContentsMargins(12, 12, 12, 12)
        body.setSpacing(12)
        outer.addLayout(body, 1)
        body.addWidget(self._build_left())
        body.addLayout(self._build_centre(), 1)
        body.addWidget(self._build_right())

        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self.toggle)
        QShortcut(QKeySequence(Qt.Key.Key_A), self, self.acknowledge)

        self._timer(15, self.poll)
        self._timer(250, self.slow_poll)
        self._timer(450, self.flash)
        self._timer(1000, self._tick_clock)
        self._tick_clock()
        self.set_status("STARTING", "idle", "")
        self.refresh_models()
        QTimer.singleShot(0, self.load_selected_model)

    def _timer(self, ms, fn):
        t = QTimer(self)
        t.timeout.connect(fn)
        t.start(ms)
        return t

    def _tick_clock(self):
        self.clock.setText(datetime.now().strftime("%H:%M:%S"))

    # ---------------------------------------------------------------- layout
    def _build_topbar(self):
        bar = QFrame(objectName="TopBar")
        bar.setFixedHeight(56)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(18, 0, 18, 0)
        lay.setSpacing(14)
        lay.addWidget(spaced(QLabel("FALL DETECTION", objectName="Title"), 2.5))
        self.model_pill = QToolButton(objectName="ModelPill")
        self.model_pill.setText("Loading models…")
        self.model_pill.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.model_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.model_menu = QMenu(self.model_pill)
        self.model_pill.setMenu(self.model_menu)
        lay.addWidget(self.model_pill, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addStretch(1)
        self.hw_badge = QLabel("–", objectName="HwBadge")
        lay.addWidget(self.hw_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        self.clock = QLabel("", objectName="Clock")
        lay.addWidget(self.clock)
        return bar

    def _build_left(self):
        inner = QWidget()
        col = QVBoxLayout(inner)
        col.setContentsMargins(0, 0, 4, 0)
        col.setSpacing(12)

        # source
        f, lay = card("Source")
        self.src_seg = Segmented(["Webcam", "File", "Stream"])
        self.src_seg.changed.connect(lambda _: self._src_changed())
        lay.addWidget(self.src_seg)

        self.cam_row = QWidget()
        cr = QHBoxLayout(self.cam_row)
        cr.setContentsMargins(0, 0, 0, 0)
        self.cam_idx = QComboBox()
        self.cam_idx.addItems([f"Camera {i}" for i in range(5)])
        cr.addWidget(self.cam_idx, 1)
        self.cam_res = QComboBox()
        self.cam_res.addItems(["default", "640x480", "1280x720", "1920x1080"])
        self.cam_res.setCurrentText("1280x720")
        cr.addWidget(self.cam_res, 1)
        lay.addWidget(self.cam_row)

        self.path_row = QWidget()
        pr = QHBoxLayout(self.path_row)
        pr.setContentsMargins(0, 0, 0, 0)
        self.path_edit = QLineEdit()
        self.path_edit.returnPressed.connect(self.toggle)
        pr.addWidget(self.path_edit, 1)
        self.browse_btn = QPushButton("Browse")
        self.browse_btn.clicked.connect(self.browse)
        pr.addWidget(self.browse_btn)
        lay.addWidget(self.path_row)
        self.file_text, self.url_text = "", ""

        self.tr_row = QWidget()
        tr = QHBoxLayout(self.tr_row)
        tr.setContentsMargins(0, 0, 0, 0)
        tr.addWidget(QLabel("RTSP transport", objectName="Small"))
        self.transport = QComboBox()
        self.transport.addItems(["auto", "tcp", "udp"])
        tr.addWidget(self.transport, 1)
        lay.addWidget(self.tr_row)
        self.src_hint = QLabel("", objectName="Small", wordWrap=True)
        lay.addWidget(self.src_hint)

        self.start_btn = QPushButton("Loading model…", objectName="Primary")
        self.start_btn.setEnabled(False)
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.clicked.connect(self.toggle)
        lay.addSpacing(2)
        lay.addWidget(self.start_btn)
        self.seek = QProgressBar(objectName="Seek")
        self.seek.setRange(0, 1000)
        self.seek.setTextVisible(False)
        self.seek.hide()
        lay.addWidget(self.seek)
        col.addWidget(f)
        self._src_changed()

        # thresholds
        f, lay = card("Thresholds", spacing=4)
        self.sliders: dict[str, QSlider] = {}
        self._slider(lay, "thresh", "Fall threshold", 0.05, 0.95, 0.05)
        self._slider(lay, "hold", "Hold time (s)", 0.0, 3.0, 0.1)
        self._slider(lay, "cooldown", "Alarm cooldown (s)", 0, 60, 1)
        self._slider(lay, "show_conf", "Min detection confidence", 0.05, 0.9, 0.05)
        col.addWidget(f)

        # preferences
        f, lay = card("Preferences", spacing=2)
        self.toggles: dict[str, ToggleRow] = {}
        for key, text in (("half", "FP16 on GPU"), ("overlay", "Show skeletons"), ("mirror", "Mirror webcam"),
                          ("save_clips", "Save alarm clips"), ("realtime", "Play at real speed")):
            row = ToggleRow(text, getattr(self.s, key), core.TIPS[key])
            row.toggled.connect(lambda v, k=key: setattr(self.s, k, v))
            lay.addWidget(row)
            self.toggles[key] = row
        self.beep_row = ToggleRow("Sound alarm", True, core.TIPS["beep"])
        lay.addWidget(self.beep_row)
        self.repeat_row = ToggleRow("Repeat until acknowledged", True, core.TIPS["repeat"])
        lay.addWidget(self.repeat_row)
        lay.addSpacing(6)
        row = QHBoxLayout()
        row.addWidget(QLabel("Orientation"))
        self.portrait = QComboBox()
        self.portrait.addItems(list(core.PORTRAIT_MODES))
        self.portrait.setToolTip(core.TIPS["portrait"])
        self.portrait.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.portrait.setMinimumContentsLength(10)
        self.portrait.currentTextChanged.connect(self._portrait_changed)
        row.addWidget(self.portrait, 1)
        lay.addLayout(row)
        col.addWidget(f)

        # quick actions
        f, lay = card(None, spacing=8)
        row = QHBoxLayout()
        row.setSpacing(8)
        b = QPushButton("Snapshot")
        b.setToolTip("Save the current annotated frame to results/live/snapshots")
        b.clicked.connect(self.snapshot)
        row.addWidget(b)
        b = QPushButton("Output Folder")
        b.setToolTip(str(OUT))
        b.clicked.connect(lambda: os.startfile(OUT))
        row.addWidget(b)
        lay.addLayout(row)
        self.msg = QLabel("", objectName="Small", wordWrap=True)
        self.msg.hide()
        lay.addWidget(self.msg)
        col.addWidget(f)
        col.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(306)  # 300 px column + room for the thin scrollbar
        return scroll

    def _slider(self, lay, key, label, lo, hi, res):
        head = QHBoxLayout()
        name = QLabel(label)
        name.setToolTip(core.TIPS[key])
        head.addWidget(name)
        head.addStretch(1)
        fmt = "{:.2f}" if res < 0.1 else "{:.1f}" if res < 1 else "{:.0f}"
        badge = QLabel(fmt.format(getattr(self.s, key)), objectName="Badge")
        head.addWidget(badge)
        lay.addLayout(head)
        sl = QSlider(Qt.Orientation.Horizontal)
        sl.setRange(0, round((hi - lo) / res))
        sl.setValue(round((getattr(self.s, key) - lo) / res))
        sl.setToolTip(core.TIPS[key])
        sl.setCursor(Qt.CursorShape.PointingHandCursor)

        def changed(i, k=key):
            v = round(lo + i * res, 4)
            setattr(self.s, k, v)
            badge.setText(fmt.format(v))

        sl.valueChanged.connect(changed)
        sl.set_value = lambda v: sl.setValue(round((v - lo) / res))
        lay.addWidget(sl)
        lay.addSpacing(8)
        self.sliders[key] = sl

    def _build_centre(self):
        col = QVBoxLayout()
        col.setSpacing(12)
        self.video = VideoView()
        col.addWidget(self.video, 6)

        kpis = QHBoxLayout()
        kpis.setSpacing(12)
        self.kpi = {
            "fall": Kpi("Fall score", "Highest fall score in the current frame vs. the threshold"),
            "people": Kpi("In view", "People / detections in the current frame"),
            "fps": Kpi("Pipeline FPS", "Frames processed per second (capture + model + drawing)"),
            "inf": Kpi("Inference", "Model time per frame"),
            "alarms": Kpi("Alarms", "Alarms since Start"),
        }
        for k in self.kpi.values():
            kpis.addWidget(k, 1)
        col.addLayout(kpis)

        f, lay = card("Confidence over time  ·  last 30 s", spacing=4)
        self.graph = Graph()
        lay.addWidget(self.graph, 1)
        col.addWidget(f, 3)
        return col

    def _build_right(self):
        w = QWidget()
        w.setFixedWidth(320)
        col = QVBoxLayout(w)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(12)

        # hero status
        self.hero = QFrame(objectName="Card")
        hl = QVBoxLayout(self.hero)
        hl.setContentsMargins(18, 18, 18, 18)
        hl.setSpacing(8)
        self.status_title = spaced(QLabel(""), 2)
        f = QFont(UI_FONT, 18)
        f.setWeight(QFont.Weight.Bold)
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.5)
        self.status_title.setFont(f)
        hl.addWidget(self.status_title)
        self.status_sub = QLabel("", objectName="Mono", wordWrap=True)
        hl.addWidget(self.status_sub)
        hold = QHBoxLayout()
        hold.addWidget(QLabel("Hold", objectName="Small"))
        self.hold_bar = QProgressBar()
        self.hold_bar.setRange(0, 1000)
        self.hold_bar.setTextVisible(False)
        self.hold_bar.setToolTip(core.TIPS["hold"])
        hold.addWidget(self.hold_bar, 1)
        self.hold_val = QLabel("–", objectName="Mono")
        hold.addWidget(self.hold_val)
        hl.addLayout(hold)
        self.ack_btn = QPushButton("Acknowledge alarm  ·  A", objectName="Danger")
        self.ack_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ack_btn.clicked.connect(self.acknowledge)
        self.ack_btn.hide()
        hl.addWidget(self.ack_btn)
        col.addWidget(self.hero)

        # confidence gauge
        f, lay = card("Class confidence", spacing=6)
        head = QHBoxLayout()
        self.gauge_name = QLabel("fall", objectName="Muted")
        head.addWidget(self.gauge_name)
        head.addStretch(1)
        self.gauge_pct = QLabel("0%", objectName="Gauge")
        head.addWidget(self.gauge_pct)
        lay.addLayout(head)
        self.gauge = GaugeBar()
        lay.addWidget(self.gauge)
        lay.addSpacing(4)
        self.bars_box = QVBoxLayout()
        self.bars_box.setSpacing(0)
        lay.addLayout(self.bars_box)
        self.bars: dict[str, MiniBar] = {}
        self.fall_bars: set[str] = set()
        self.people_lbl = QLabel("In view: –", objectName="Small", wordWrap=True)
        lay.addWidget(self.people_lbl)
        col.addWidget(f)

        # inspector
        f, lay = card(None, spacing=10)
        self.tab_seg = Segmented(["Session", "System", "Alarms", "Activity"])
        lay.addWidget(self.tab_seg)
        self.pages = QStackedWidget()
        self.tab_seg.changed.connect(self.pages.setCurrentIndex)
        self.ind: dict[str, tuple[QLabel, Dot]] = {}
        self.pages.addWidget(self._kv_page([
            ("source", "Source"), ("link", "Link"), ("res", "Resolution"), ("frames", "Frames"),
            ("uptime", "Running for"), ("last", "Last alarm"), ("peak", "Peak fall score"),
            ("flagged", "Time flagged")]))
        self.pages.addWidget(self._kv_page([
            ("device", "GPU"), ("prec", "Precision"), ("util", "GPU load"), ("mem", "GPU memory"),
            ("temp", "Temperature"), ("power", "Power")]))

        a = QWidget()
        al = QVBoxLayout(a)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(8)
        self.log = QTableWidget(0, 4)
        self.log.setHorizontalHeaderLabels(["TIME", "VIDEO T", "SCORE", "CLIP"])
        self.log.verticalHeader().hide()
        self.log.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.log.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.log.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.log.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.log.setShowGrid(False)
        self.log.setToolTip("Double-click a row to open its snapshot")
        self.log.cellDoubleClicked.connect(lambda r, _: self.open_event(r))
        al.addWidget(self.log, 1)
        row = QHBoxLayout()
        row.setSpacing(6)
        for text, fn in (("Open clip", self.open_clip), ("events.csv", self.open_events_csv), ("Clear", self.clear_log)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        al.addLayout(row)
        self.pages.addWidget(a)

        self.activity = QListWidget()
        self.activity.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.activity.setWordWrap(True)
        self.pages.addWidget(self.activity)
        lay.addWidget(self.pages, 1)
        col.addWidget(f, 1)
        return w

    def _kv_page(self, rows):
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(2, 4, 2, 4)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(13)
        for r, (k, label) in enumerate(rows):
            g.addWidget(QLabel(label, objectName="Muted"), r, 0)
            v = QLabel("–", objectName="Mono")
            v.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            g.addWidget(v, r, 1)
            dot = Dot()
            g.addWidget(dot, r, 2, Qt.AlignmentFlag.AlignVCenter)
            self.ind[k] = (v, dot)
        g.setColumnStretch(1, 1)
        g.setRowStretch(len(rows), 1)
        return w

    # ---------------------------------------------------------------- helpers
    LEVEL = {"ok": SAFE, "warn": WARN, "bad": ALERT, None: None}

    def indicator(self, key, text, level=None):
        v, dot = self.ind[key]
        v.setText(text)
        dot.set(self.LEVEL[level])

    def set_status(self, text, kind, sub="", tint: str | None = None):
        self.status_title.setText(text)
        self.status_title.setStyleSheet(f"color: {FG[kind]}; font-size: 18pt; font-weight: 700;")
        self.hero.setStyleSheet(f"QFrame#Card {{ background: {tint or TINT[kind]}; "
                                f"border: 1px solid {BORDER}; border-radius: {R_CARD}px; }}")
        self.status_sub.setText(sub)

    def note(self, text: str):
        self.msg.setText(text)
        self.msg.show()
        self.activity.insertItem(0, f"{datetime.now():%H:%M:%S}  {text}")
        while self.activity.count() > 200:
            self.activity.takeItem(self.activity.count() - 1)

    def _src_type(self) -> str:
        return ("Webcam", "File", "Stream")[self.src_seg.index()]

    def _src_changed(self):
        prev = getattr(self, "_shown_src", None)
        if prev == "File":
            self.file_text = self.path_edit.text()
        elif prev == "Stream":
            self.url_text = self.path_edit.text()
        t = self._src_type()
        self._shown_src = t
        self.cam_row.setVisible(t == "Webcam")
        self.path_row.setVisible(t != "Webcam")
        self.tr_row.setVisible(t == "Stream")
        self.browse_btn.setVisible(t == "File")
        self.src_hint.setVisible(t == "Stream")
        if t == "File":
            self.path_edit.setText(self.file_text)
            self.path_edit.setPlaceholderText("Video file (.mp4 .avi .mov …)")
        elif t == "Stream":
            self.path_edit.setText(self.url_text)
            self.path_edit.setPlaceholderText("rtsp://user:pass@IP:554/path")
            self.src_hint.setText("Enter connects. Hikvision /Streaming/Channels/101 · "
                                  "Dahua /cam/realmonitor?channel=1&subtype=0")

    def browse(self):
        start = core.DATASETS_DIR if core.DATASETS_DIR.exists() else core.ROOT
        p, _ = QFileDialog.getOpenFileName(self, "Open video", str(start),
                                           "Video (*.mp4 *.avi *.mov *.mkv *.mpg *.wmv);;All files (*.*)",
                                           options=QFileDialog.Option.DontUseNativeDialog)
        if p:
            self.path_edit.setText(p)

    def _portrait_changed(self, text):
        self.s.rotate = core.PORTRAIT_MODES[text]
        self.note(f"Orientation: {text}" + (" – person tracks restarted" if self.engine.running else ""))

    # ---------------------------------------------------------------- models
    def refresh_models(self, note: bool = False):
        fall, skel, pose, hidden = core.discover_models()
        self.models = {f"{rel}  [YOLO detector]": p for rel, p in fall.items()}
        self.skeleton_labels = set()
        for rel, p in skel.items():
            stem = p.stem.lower()
            kind = "TSSTG" if "tsstg" in stem else "ST-GCN" if "stgcn" in stem else "GRU" if "gru" in stem else "skeleton"
            label = f"{rel}  [pose + {kind}]"
            self.skeleton_labels.add(label)
            self.models[label] = p
        self.pose_models = dict(pose)
        self.hidden_note = ", ".join(f"{why}: {n}" for why, n in hidden.items())
        if self.model_label not in self.models:
            self.model_label = next((k for k, v in self.models.items()
                                     if v.resolve() == Path(core.MODEL_PATH).resolve()),
                                    next(iter(self.models), ""))
        if self.pose_label not in self.pose_models and self.pose_models:
            pref = [k for k in self.pose_models if "yolo11s-pose" in k] or list(self.pose_models)
            self.pose_label = pref[0]
        self._build_model_menu()
        if note:
            self.note(f"Models rescanned: {len(fall)} detectors, {len(skel)} skeleton classifiers, "
                      f"{len(pose)} pose models" + (f" (not listed – {self.hidden_note})" if self.hidden_note else ""))

    def _build_model_menu(self):
        m = self.model_menu
        m.clear()
        group = QActionGroup(m)
        for title, labels in (("Fall detectors", [k for k in self.models if k not in self.skeleton_labels]),
                              ("Skeleton classifiers  ·  run on a pose model",
                               [k for k in self.models if k in self.skeleton_labels])):
            if not labels:
                continue
            if m.actions():
                m.addSeparator()
            head = m.addAction(title.upper())  # section heading (addSection draws nothing under QSS)
            head.setEnabled(False)
            f = head.font()
            f.setPointSizeF(7.5)
            f.setWeight(QFont.Weight.DemiBold)
            head.setFont(f)
            for label in labels:
                act = QAction(label, m, checkable=True)
                act.setChecked(label == self.model_label)
                act.triggered.connect(lambda _=False, l=label: self._pick_model(l))
                group.addAction(act)
                m.addAction(act)
        if self.pose_models:
            sub = m.addMenu("Pose model for skeleton classifiers")
            pg = QActionGroup(sub)
            for label in self.pose_models:
                act = QAction(label, sub, checkable=True)
                act.setChecked(label == self.pose_label)
                act.triggered.connect(lambda _=False, l=label: self._pick_pose(l))
                pg.addAction(act)
                sub.addAction(act)
        m.addSeparator()
        m.addAction("Rescan models/", lambda: self.refresh_models(note=True))
        if not self.models:
            self.model_pill.setText(f"No models in {core.MODELS_DIR.name}/  ▾")

    def _pick_model(self, label):
        if label != self.model_label:
            self.model_label = label
            self.load_selected_model()

    def _pick_pose(self, label):
        if label != self.pose_label:
            self.pose_label = label
            if self.model_label in self.skeleton_labels:
                self.load_selected_model()

    def load_selected_model(self):
        if self.engine.running:
            return
        path = self.models.get(self.model_label)
        if path is None:
            self.set_status("NO MODEL", "alert", "Put models in models/ and rescan.")
            return
        pose = None
        if self.model_label in self.skeleton_labels:
            pose = self.pose_models.get(self.pose_label)
            if pose is None:
                self.set_status("NO POSE MODEL", "alert", "Skeleton classifiers need a *-pose.pt in models/.")
                return
        self.model_ready = False
        self.model_pill.setEnabled(False)
        self.model_pill.setText(f"Loading {short_model_name(path)}…")
        self.start_btn.setText("Loading model…")
        self.start_btn.setEnabled(False)
        self.set_status("LOADING", "idle", path.name + (f" + {pose.name}" if pose else ""))
        threading.Thread(target=self._load_model, args=(path, pose), daemon=True).start()

    def _load_model(self, path, pose):
        try:
            self.engine.load(path, pose)
            self.events.put(("ready", None))
        except Exception as e:
            self.events.put(("fatal", f"{path.name}\n\n{type(e).__name__}: {e}"))

    def _model_loaded(self):
        e = self.engine
        e.colors = {n: class_color(n, i) for i, (_, n) in enumerate(e.display)}
        live.COLORS.update({n: core.hex_to_bgr(c) for n, c in e.colors.items()})
        while self.bars_box.count():
            self.bars_box.takeAt(0).widget().deleteLater()
        self.bars = {}
        self.fall_bars = {e.names[c] for c in e.fall_ids}
        for _, n in e.display:
            b = MiniBar(n[:12], e.colors[n])
            self.bars_box.addWidget(b)
            self.bars[n] = b
        self.gauge_name.setText(" + ".join(sorted(self.fall_bars)) if self.fall_bars else "no fall class")
        others = [n for _, n in e.display if n not in self.fall_bars][:3]
        self.graph.set_series([(n, e.colors[n]) for n in others])

        names = ", ".join(e.names.values()) if len(e.names) <= 6 else f"{len(e.names)} classes"
        if e.mode == "skeleton":
            c = e.clf
            cam = {"eye": "eye-level camera", "high": "high-mounted camera"}.get(c.group)
            mt = c.metrics or {}
            pill = f"{c.kind.upper()} {short_model_name(e.model_path)}  +  {short_model_name(e.pose_path)}"
            lines = [f"{c.kind.upper()} skeleton classifier on {e.pose_path.name}  ·  {names}",
                     f"Alarm: {' + '.join(c.fall_classes)} ≥ {c.thr:.2f} (tuned)  ·  "
                     f"warm-up {sk.WIN / c.window_fps:.1f} s per person"]
            if "f1" in mt:
                lines.append(f"Validation F1 {mt['f1']:.2f}, {mt['adl_fp_rate']:.0%} false alarms"
                             + (f"  ·  {cam}" if cam else ""))
            elif cam:
                lines.append(f"Trained for {cam}")
            self.sliders["thresh"].set_value(c.thr)
            self._thr_from_model = True
        else:
            if self._thr_from_model:
                self.sliders["thresh"].set_value(core.Settings().thresh)
                self._thr_from_model = False
            pill = f"YOLO  {short_model_name(e.model_path)}"
            size = e.model_path.stat().st_size / 2**20
            lines = [f"YOLO {e.task}, {size:.1f} MB  ·  {names}",
                     f"Alarm: {' / '.join(sorted(self.fall_bars))} ≥ threshold for the hold time"
                     if e.fall_ids else "No fall class – boxes only, alarms disabled"]
            ev = core.offline_eval(e.model_path)
            if ev:
                lines.append(f"Tested on {ev['n']} videos ({len(ev['datasets'])} datasets): F1 {ev['f1']:.2f}, "
                             f"{ev['recall']:.0%} of falls caught, {ev['fp'] / max(ev['n_adl'], 1):.0%} false alarms")
        paths = [f"Model: {e.model_path}"] + ([f"Pose:  {e.pose_path}"] if e.mode == "skeleton" else [])
        self.model_desc = "\n".join(lines)
        self.model_pill.setText(f"{pill}   ▾")
        self.model_pill.setToolTip("\n".join(lines + [""] + paths
                                             + ([f"\nNot listed – {self.hidden_note}"] if self.hidden_note else [])))
        self._build_model_menu()
        self.setWindowTitle(f"Fall Detection  –  {pill}")

    # ---------------------------------------------------------------- actions
    def toggle(self):
        if not self.model_ready:
            return
        if self.engine.running:
            self.engine.stop()
            return
        t = self._src_type()
        if t == "Webcam":
            src, res = str(self.cam_idx.currentIndex()), self.cam_res.currentText()
            res = None if res == "default" else res
        else:
            src, res = self.path_edit.text().strip(), None
            if not src:
                QMessageBox.warning(self, "Source", "Enter a file path or stream URL first.")
                return
            if t == "Stream" and not live.is_stream(src):
                QMessageBox.warning(self, "Stream", f"That doesn't look like a stream address:\n{src}\n\n"
                                                    "Example: rtsp://user:pass@192.168.1.20:554/stream1")
                return
        self.engine.start(src, res, self.transport.currentText())
        self.model_pill.setEnabled(False)
        self._set_start_btn("Cancel", "Danger")
        what = live.mask_url(live.normalize_stream_url(src)) if t == "Stream" else \
            (f"webcam {src}" if t == "Webcam" else Path(src).name)
        self.set_status("CONNECTING", "info", what[:60])
        self.indicator("source", what[:30])
        self.indicator("link", "connecting…", "warn")
        self.note(f"Connecting to {what}")

    def _set_start_btn(self, text, style, enabled=True):
        self.start_btn.setText(text)
        self.start_btn.setObjectName(style)
        self.start_btn.setEnabled(enabled)
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)

    def on_started(self, info):
        self.indicator("prec", self.engine.precision, "ok" if self.engine.precision == "FP16" else None)
        self.graph.clear()
        self.started_at = time.monotonic()
        self.n_alarms, self.peak, self.flagged, self.prev_t, self.last_alarm = 0, 0.0, 0.0, None, "–"
        self._set_start_btn("Stop  ·  Space", "Danger")
        if not info["live"] and info["n"]:
            self.seek.show()
        self.set_status("MONITORING", "safe", f"{info['info'][:46]}, {info['fps']:.0f} fps")
        self.note(f"Connected: {info['info']}")

    def snapshot(self):
        if self.engine.running:
            self.engine.snap_request.set()
        else:
            self.note("Start a source first – snapshots are taken from the live video.")

    def acknowledge(self):
        if not self.alarm_active:
            return
        self.alarm_active = False
        self.ack_btn.hide()
        self.video.set_border(None)
        self.note("Alarm acknowledged")

    def open_event(self, row):
        if 0 <= row < len(self.event_rows) and Path(self.event_rows[row]["snap"]).exists():
            os.startfile(self.event_rows[row]["snap"])

    def open_clip(self):
        row = self.log.currentRow()
        if row < 0:
            self.note("Select an alarm first.")
            return
        clip = self.event_rows[row]["clip"]
        if clip and Path(clip).exists():
            os.startfile(clip)
        else:
            self.note("No clip for this alarm (still recording, or clips disabled).")

    def open_events_csv(self):
        f = OUT / "events.csv"
        if f.exists():
            os.startfile(f)
        else:
            self.note("No alarms saved yet – events.csv does not exist.")

    def clear_log(self):
        self.log.setRowCount(0)
        self.event_rows.clear()
        self.tab_seg.group.button(2).setText("Alarms")

    # ---------------------------------------------------------------- loops
    def poll(self):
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
            self.show_frame(latest)

    def _state_word(self, d) -> tuple[str, str]:
        st = d["state"]
        if st in ("FALL", "ALARM"):
            return "FALL", ALERT
        if st == "suspect":
            return "CHECKING", WARN
        if d["people"] == 0:
            return "EMPTY", MUTED
        if self.engine.mode == "skeleton" and all("buffering" in x for x in d["detail"]):
            return "WARMING UP", INFO
        return "SAFE", SAFE

    def show_frame(self, d):
        self.last_frame = d
        sc, fall, state, detail = d["scores"], d["fall"], d["state"], d["detail"]
        thr = self.s.thresh

        word, col = self._state_word(d)
        src = "LIVE" if d["live"] else (f"FILE {d['frame_i'] / d['n_frames']:.0%}" if d["n_frames"] else "FILE")
        who = detail[0].split()[0] if detail and detail[0].startswith("#") else f"{d['people']} in view"
        self.video.set_hud(f"{src}  ·  {who} {word}  ·  {fall:.2f}", col)
        self.video.set_frame(d["frame"])

        for n, b in self.bars.items():
            b.set(sc.get(n, 0.0), marker=thr if n in self.fall_bars else None)
        gcol = ALERT if fall >= thr else WARN if fall >= thr * 0.6 else SAFE
        self.gauge.set(fall, thr, gcol)
        self.gauge_pct.setText(f"{fall * 100:.0f}%")
        self.gauge_pct.setStyleSheet(f"color: {gcol if fall >= thr * 0.6 else TEXT};")
        noun = "person" if d["people"] == 1 else "people"
        self.people_lbl.setText(f"In view: {d['people']} {noun}" + (f"  ·  {', '.join(detail)}" if detail else ""))

        self.hold_bar.setValue(int(d["progress"] * 1000))
        self.hold_val.setText(f"{d['progress'] * self.s.hold:.1f} / {self.s.hold:.1f} s"
                              if state in ("suspect", "FALL", "ALARM") else f"0.0 / {self.s.hold:.1f} s")
        self.graph.thresh = thr
        self.graph.add(d["t"], sc, fall, state)
        if d["n_frames"]:
            self.seek.setValue(int(1000 * d["frame_i"] / d["n_frames"]))
        self.peak = max(self.peak, fall)
        if self.prev_t is not None and state in ("suspect", "FALL", "ALARM"):
            self.flagged += max(0.0, d["t"] - self.prev_t)
        self.prev_t = d["t"]
        self.kpi["fall"].set(f"{fall:.2f}", ALERT if fall >= thr else WARN if fall >= thr * 0.6 else TEXT)
        self.kpi["people"].set(str(d["people"]))

        if self.alarm_active:
            return
        score = f"score {fall:.2f}  ·  threshold {thr:.2f}"
        if state in ("FALL", "ALARM"):
            self.set_status("FALL DETECTED", "alert", f"{score}\nno new alarm until the cooldown has passed")
        elif state == "suspect":
            self.set_status("POSSIBLE FALL", "warn", f"{score}\nconfirming… {d['progress'] * 100:.0f}%")
        elif not self.engine.fall_ids:
            self.set_status("MONITORING", "safe", "this model has no fall class – no alarms")
        elif word == "EMPTY":
            self.set_status("MONITORING", "safe", f"nobody in view\n{score}")
        elif word == "WARMING UP":
            self.set_status("WARMING UP", "info", f"collecting {sk.WIN / self.engine.clf.window_fps:.1f} s "
                                                  "of movement before the first score")
        else:
            self.set_status("MONITORING", "safe", score)

    def handle_event(self, kind, data):
        e = self.engine
        if kind == "ready":
            self.model_ready = True
            gpu = e.gpu_name.replace("NVIDIA ", "").replace("GeForce ", "").replace(" Laptop GPU", "")
            self.indicator("device", gpu[:24] if e.cuda else "CPU (no CUDA)", "ok" if e.cuda else "bad")
            self.indicator("prec", e.precision, "ok" if e.precision == "FP16" else None)
            self.hw_badge.setText(f"{gpu}  •  {e.precision}" if e.cuda else "CPU only  •  no CUDA")
            self.hw_badge.setToolTip(f"{e.gpu_name}, {e.device_str}")
            self._set_start_btn("Start  ·  Space", "Primary")
            self.model_pill.setEnabled(True)
            self._model_loaded()
            self.set_status("READY", "info", f"{e.model_path.name} on {e.device_str}"
                            + ("" if e.cuda else "  –  CUDA not available"))
            self.note(f"Model ready: {e.model_path.name}" + (f" + {e.pose_path.name}" if e.mode == "skeleton" else "")
                      + f" on {e.device_str} ({e.precision})")
            if not e.cuda and not self._cuda_warned:
                self._cuda_warned = True
                QMessageBox.warning(self, "CUDA", "CUDA is not available – running on CPU (slow).\n"
                                                  "Install the CUDA build of PyTorch, see requirements.txt.")
        elif kind == "fatal":
            self.model_pill.setEnabled(True)
            self.note("Model failed to load: " + data.splitlines()[0])
            if e.model is not None:  # the previous model is still usable
                self.model_ready = True
                self._set_start_btn("Start  ·  Space", "Primary")
                self.model_label = next((k for k, v in self.models.items() if v == e.model_path), self.model_label)
                self._model_loaded()
            else:
                self.model_pill.setText("Choose a model   ▾")
            self.set_status("ERROR", "alert", "model failed to load")
            QMessageBox.critical(self, "Model", data)
        elif kind == "alarm":
            self.n_alarms += 1
            self.last_alarm = data["time"]
            self.event_rows.insert(0, data)
            self.log.insertRow(0)
            for c, text in enumerate((data["time"], f"{data['t']:.1f}s", f"{data['conf']:.2f}",
                                      "saved" if data["clip"] else "off")):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.log.setItem(0, c, item)
            self.tab_seg.group.button(2).setText(f"Alarms {len(self.event_rows)}")
            self.tab_seg.set_index(2)
            self.alarm_active = True
            self.set_status("FALL DETECTED", "alert", f"at {data['time']}  ·  score {data['conf']:.2f}\n"
                                                      "acknowledge to clear")
            self.ack_btn.show()
            self.last_beep = 0.0
            self.note(f"ALARM at {data['time']} (score {data['conf']:.2f}) – saved {Path(data['snap']).name}")
            self.raise_()
            self.activateWindow()
        elif kind == "info":
            self.note(data)
        elif kind == "started":
            self.on_started(data)
        elif kind == "open_failed":
            self._set_start_btn("Start  ·  Space", "Primary")
            self.model_pill.setEnabled(True)
            self.set_status("NOT CONNECTED", "alert", "could not open the source")
            self.indicator("link", "failed", "bad")
            self.note("Could not open source – see message.")
            QMessageBox.critical(self, "Could not open source", data)
        elif kind == "stopped":
            self._set_start_btn("Start  ·  Space", "Primary")
            self.model_pill.setEnabled(True)
            self.seek.hide()
            if not self.alarm_active:
                self.set_status("STOPPED", "idle", data)
            self.video.set_hud(None)
            self.video.update()
            self.note(f"Stopped: {data}")
            self.kpi["fps"].set("–")
            self.kpi["inf"].set("–")
            self.indicator("link", data[:30], None)
            if data.startswith("error"):
                QMessageBox.critical(self, "Stopped", data)

    def slow_poll(self):
        d = self.last_frame if self.engine.running else None
        if d:
            fps, inf = d["fps"], d["inf_ms"]
            self.kpi["fps"].set(f"{fps:.1f}", SAFE if fps >= 15 else WARN if fps >= 8 else ALERT)
            self.kpi["inf"].set(f"{inf:.0f}ms", SAFE if inf < 30 else WARN if inf < 80 else ALERT)
            h, w = d["frame"].shape[:2]
            self.indicator("res", f"{w}×{h}", "ok")
            n = d["n_frames"]
            self.indicator("frames", f"{d['frame_i']}" + (f" / {n}" if n else ""), "ok")
            up = int(time.monotonic() - self.started_at) if self.started_at else 0
            self.indicator("uptime", f"{up // 3600:02d}:{up % 3600 // 60:02d}:{up % 60:02d}", "ok")
            self.indicator("peak", f"{self.peak:.2f}", "bad" if self.peak >= self.s.thresh else "ok")
            self.indicator("flagged", f"{self.flagged:.1f} s", "warn" if self.flagged else "ok")
        link = self.engine.link_status() if self.engine.running else None
        if link is not None:
            ok = link.startswith("connected")
            self.indicator("link", link[:30], "ok" if ok else "bad")
            if not ok:
                self.kpi["fps"].set("stall", ALERT)
                if not self.alarm_active:
                    self.set_status("RECONNECTING", "warn", "stream lost – retrying automatically")
        elif self.engine.running and self.engine.reader is not None:
            self.indicator("link", "file", "ok")
        self.kpi["alarms"].set(str(self.n_alarms), ALERT if self.n_alarms else TEXT)
        self.indicator("last", self.last_alarm, "bad" if self.last_alarm != "–" else None)
        g = self.gpu.read()
        if g:
            self.indicator("util", f"{g['util']}%", "ok" if g["util"] < 85 else "warn")
            self.indicator("mem", f"{g['mem_used'] / 1024:.1f} / {g['mem_total'] / 1024:.1f} GB",
                           "ok" if g["mem_used"] / g["mem_total"] < 0.85 else "warn")
            self.indicator("temp", f"{g['temp']} °C", "ok" if g["temp"] < 80 else "warn" if g["temp"] < 90 else "bad")
            self.indicator("power", f"{g['power']:.0f} W" if g["power"] is not None else "n/a")
        else:
            self.indicator("util", "n/a")
        self.graph.thresh = self.s.thresh
        self.graph.update()

    def flash(self):
        """Alarm pulse: hero card and video border alternate between two rose tints."""
        if not self.alarm_active:
            return
        self.flash_on = not self.flash_on
        self.hero.setStyleSheet(f"QFrame#Card {{ background: {TINT['alert2'] if self.flash_on else TINT['alert']}; "
                                f"border: 1px solid {ALERT if self.flash_on else BORDER}; border-radius: {R_CARD}px; }}")
        self.video.set_border(ALERT if self.flash_on else "#5A2630")
        now = time.monotonic()
        if self.beep_row.isChecked() and (self.last_beep == 0.0 or
                                          (self.repeat_row.isChecked() and now - self.last_beep > 2.5)):
            live.beep()
            self.last_beep = now

    def closeEvent(self, ev):
        self.engine.stop(wait=True)
        super().closeEvent(ev)


def create_app(argv=None) -> QApplication:
    app = QApplication(argv or sys.argv)
    app.setStyle("Fusion")
    load_fonts()
    app.setFont(QFont(UI_FONT, 10))
    app.setStyleSheet(qss())
    app._corners = SmallCorners(app)
    app.installEventFilter(app._corners)
    return app


def main():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("falldetection.dashboard")
        except Exception:
            pass
    app = create_app()
    w = Dashboard()
    w.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
