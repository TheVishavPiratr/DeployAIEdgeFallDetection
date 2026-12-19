"""One background reader per camera: connects, reconnects, and always holds the newest frame.

Sources
  "0", "1" ...          webcam (DirectShow on Windows, V4L2 on Linux / Jetson)
  rtsp://... http://... IP camera. On a Jetson whose OpenCV has GStreamer, RTSP is decoded
                        by the hardware decoder (nvv4l2decoder) - much cheaper with many cameras.
                        Otherwise FFmpeg (CPU) via live_fall_detection.open_stream.
  "gst:<pipeline>"      any GStreamer pipeline ending in appsink (advanced)
  path/to/video.mp4     a video file, played at its own speed and looped (demo / testing)
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2

import live_fall_detection as live

from .config import Camera, is_jetson

_OPEN_LOCK = threading.Lock()  # open_stream sets a process-wide FFmpeg env var
_GST = None


def gstreamer_available() -> bool:
    global _GST
    if _GST is None:
        info = cv2.getBuildInformation()
        _GST = any("GStreamer" in ln and "YES" in ln for ln in info.splitlines())
    return _GST


def jetson_rtsp_pipeline(url: str, latency_ms: int = 200) -> str:
    # decodebin picks nvv4l2decoder (H.264/H.265) on Jetson; nvvidconv converts on the VIC.
    return (f'rtspsrc location="{url}" latency={latency_ms} protocols=tcp ! decodebin ! '
            "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! "
            "appsink drop=true max-buffers=1 sync=false")


def _open_gst(pipeline: str):
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    ok, frame = cap.read() if cap.isOpened() else (False, None)
    if not ok or frame is None:
        cap.release()
        raise RuntimeError("GStreamer pipeline gave no video")
    return cap, frame


class CameraReader:
    """status: connecting | online | reconnecting | offline | error (wrong login: not retried)."""

    RETRY_S = 5.0

    def __init__(self, cam: Camera):
        self.cam = cam
        self.status = "connecting"
        self.message = ""
        self.fps = 0.0
        self._frame = None
        self._seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._reader = None
        self._thread = threading.Thread(target=self._run, name=f"cam-{cam.id}", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ public
    def latest(self):
        """(seq, frame) - seq increases with every new frame."""
        with self._lock:
            return self._seq, self._frame

    def stop(self):
        self._stop.set()
        r = self._reader
        if isinstance(r, live.LiveCapture):
            r.release()

    # ------------------------------------------------------------------ internals
    def _push(self, frame):
        with self._lock:
            self._frame = frame
            self._seq += 1

    def _open(self):
        src = self.cam.source.strip().strip('"').strip("'")
        if src.startswith("gst:"):
            pipe = src[4:].strip()
            cap, frame = _open_gst(pipe)
            return live.LiveCapture(cap, frame, reopen=lambda: _open_gst(pipe)), True, 25.0
        if live.is_stream(src) and is_jetson() and gstreamer_available():
            url = live.normalize_stream_url(src)  # bare "ip:port/path" becomes rtsp://
            if not url.startswith("rtsp"):
                url = None  # http / rtmp: FFmpeg handles those
        else:
            url = None
        if url:
            try:
                pipe = jetson_rtsp_pipeline(url)
                cap, frame = _open_gst(pipe)
                return live.LiveCapture(cap, frame, reopen=lambda: _open_gst(pipe)), True, 25.0
            except Exception:
                pass  # fall back to FFmpeg below (gives better error messages too)
        with _OPEN_LOCK:
            reader, is_live, fps, _n, _info = live.open_source(src)
        return reader, is_live, fps

    def _wait(self, s: float):
        self._stop.wait(s)

    def _run(self):
        while not self._stop.is_set():
            self.status = "connecting"
            try:
                reader, is_live, fps = self._open()
            except live.StreamAuthError as e:
                self.status, self.message = "error", str(e)
                return  # wrong user/password: retrying could lock the camera account
            except Exception as e:
                self.status, self.message = "offline", str(e).splitlines()[0][:200]
                self._wait(self.RETRY_S)
                continue
            self._reader = reader
            self.status, self.message, self.fps = "online", "", fps
            try:
                if is_live:
                    self._read_live(reader)
                else:
                    self._read_file(reader, fps)
            finally:
                try:
                    reader.release()
                except Exception:
                    pass
                self._reader = None
            if isinstance(reader, live.LiveCapture) and reader.error:
                self.status, self.message = "error", reader.error
                return
            if not self._stop.is_set():
                self.status = "offline"
                self._wait(self.RETRY_S)

    def _read_live(self, reader):
        while not self._stop.is_set():
            ok, frame = reader.read()
            if not ok:
                return
            if frame is None:
                self.status = "reconnecting" if reader.status.startswith("reconnect") else "online"
                continue
            self.status = "online"
            self._push(frame)

    def _read_file(self, cap, fps):
        """Plays the file at its own speed, looping, like a live camera would."""
        dt = 1.0 / max(fps, 1.0)
        nxt = time.monotonic()
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok:
                    return
            self._push(frame)
            nxt += dt
            lag = nxt - time.monotonic()
            if lag > 0:
                self._wait(lag)
            else:
                nxt = time.monotonic()


def describe_source(src: str) -> str:
    s = src.strip()
    if s.isdigit():
        return f"Webcam {s}"
    if s.startswith("gst:"):
        return "GStreamer pipeline"
    if live.is_stream(s):
        return live.mask_url(s)
    return Path(s).name
