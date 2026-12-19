"""
Live fall detection with melihuzunoglu/human-fall-detection (YOLO: fallen / sitting / standing).

Reads a webcam, IP camera (RTSP/HTTP) or video file, draws detections, and raises a FALL
alarm when a "fallen" person is seen with confidence >= --thresh for --hold seconds.
On every alarm it beeps, writes a row to events.csv, saves a snapshot and a short clip
(--pre seconds before + --post seconds after the alarm) into --out.

Usage
-----
    python live_fall_detection.py                          # default webcam (0)
    python live_fall_detection.py --source 1               # second webcam
    python live_fall_detection.py --source rtsp://user:pass@192.168.1.20:554/stream
    python live_fall_detection.py --source 192.168.1.20:554/stream1 --transport udp
      (RTSP: TCP first then UDP, 8 s timeouts, auto-reconnect; special chars in passwords are fine)
    python live_fall_detection.py --source path/to/video.avi          # test on a file
    python live_fall_detection.py --source video.avi --no-show --save out.mp4   # headless

Keys in the window:  q / Esc = quit,  s = save snapshot,  p = pause (files only)
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit
import socket

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "melihuzunoglu__human-fall-detection" / "best.pt"
COLORS = {"fallen": (0, 0, 255), "sitting": (0, 200, 255), "standing": (0, 200, 0)}


# --------------------------------------------------------------------------- sources
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".wmv", ".flv", ".webm", ".m4v", ".ts"}


def is_stream(src: str) -> bool:
    s = src.strip().strip('"').strip("'")
    if "://" in s:
        return True
    if "/" not in s and ":" not in s and Path(s).suffix.lower() in VIDEO_EXT:
        return False  # "video.avi" is a (missing) file, not host "video.avi"
    # bare "192.168.1.20:554/stream" or "cam.local/live" -> treated as RTSP
    return bool(re.match(r"^(\d{1,3}(\.\d{1,3}){3}|[\w-]+(\.[\w-]+)+)(:\d+)?(/.*)?$", s)) and not Path(s).exists()


def normalize_stream_url(url: str) -> str:
    """Trim quotes/spaces, default to rtsp://, and percent-encode the username/password
    so passwords containing @ : / # ? % don't break the URL."""
    url = url.strip().strip('"').strip("'").strip()
    if "://" not in url:
        url = "rtsp://" + url
    scheme, rest = url.split("://", 1)
    if "@" in rest:
        cred, hostpart = rest.rsplit("@", 1)
        if ":" in cred:
            user, pwd = cred.split(":", 1)
        else:
            user, pwd = cred, None
        enc = lambda s: quote(unquote(s), safe="")
        cred = enc(user) + (":" + enc(pwd) if pwd is not None else "")
        rest = f"{cred}@{hostpart}"
    return f"{scheme.lower()}://{rest}"


def mask_url(url: str) -> str:
    """rtsp://admin:secret@1.2.3.4/x -> rtsp://admin:***@1.2.3.4/x (for logs / UI)."""
    if not is_stream(url):
        return url
    url = normalize_stream_url(url)  # encodes '@' etc. in the password so the mask covers all of it
    return re.sub(r"(://[^:/@]+:)[^@]*@", r"\1***@", url)


DEFAULT_PORTS = {"rtsp": 554, "rtsps": 322, "http": 80, "https": 443, "rtmp": 1935}


def check_reachable(url: str, timeout: float = 3.0):
    """Fast TCP check of host:port (RTSP signalling is TCP even in UDP mode), so a wrong
    IP/port fails in ~3 s with a clear reason instead of two long FFmpeg timeouts."""
    p = urlsplit(url)
    if p.scheme not in DEFAULT_PORTS or not p.hostname:
        return
    port = p.port or DEFAULT_PORTS[p.scheme]
    try:
        socket.create_connection((p.hostname, port), timeout=timeout).close()
    except socket.gaierror:
        raise RuntimeError(f"Unknown host '{p.hostname}' - check the camera address.")
    except ConnectionRefusedError:
        raise RuntimeError(f"{p.hostname} refused the connection on port {port}.\n"
                           f"Wrong port, or RTSP is disabled on the camera (common ports: 554, 8554).")
    except OSError:
        raise RuntimeError(f"Cannot reach {p.hostname}:{port} (timed out after {timeout:.0f}s).\n"
                           f"Is the camera on, on the same network, and is the IP correct?")


class StreamAuthError(RuntimeError):
    """Definitive camera answer (bad credentials / path). Never retried: Dahua/CP PLUS/
    Hikvision lock the account after a few failed logins."""


VENDOR_HINTS = [
    # (match on realm/server, vendor name, main-stream path)
    (r"^Login to ", "Dahua / CP PLUS / Amcrest / Imou", "/cam/realmonitor?channel=1&subtype=0"),
    (r"hikvision|IP Camera\(", "Hikvision / Hiwatch / Ezviz", "/Streaming/Channels/101"),
    (r"TP-?Link|Tapo", "TP-Link Tapo", "/stream1"),
    (r"reolink", "Reolink", "/h264Preview_01_main"),
]


def _vendor(realm: str, server: str):
    for pat, name, path in VENDOR_HINTS:
        if re.search(pat, realm or "", re.I) or re.search(pat, server or "", re.I):
            return name, path
    return None, None


def _rtsp_exchange(host, port, use_tls, method, uri, user=None, pwd=None, timeout=5.0):
    """One RTSP request (with Digest/Basic auth retry). Returns (status, headers dict) or raises OSError."""
    import hashlib
    import ssl

    def send(auth_header=""):
        raw = socket.create_connection((host, port), timeout=timeout)
        if use_tls:
            ctx = ssl.create_default_context()
            ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE  # cameras use self-signed certs
            raw = ctx.wrap_socket(raw, server_hostname=host)
        try:
            raw.sendall((f"{method} {uri} RTSP/1.0\r\nCSeq: 2\r\nUser-Agent: FallDetection\r\n"
                         f"Accept: application/sdp\r\n{auth_header}\r\n").encode())
            data = b""
            while b"\r\n\r\n" not in data and len(data) < 65536:
                chunk = raw.recv(4096)
                if not chunk:
                    break
                data += chunk
        finally:
            raw.close()
        if not data:
            raise ConnectionResetError("empty reply")
        lines = data.decode(errors="replace").split("\r\n\r\n")[0].split("\r\n")
        parts = lines[0].split(" ", 2)
        if len(parts) < 2 or not parts[0].startswith("RTSP/"):
            raise ConnectionError(f"not an RTSP reply: {lines[0][:60]!r}")
        hdrs = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                hdrs.setdefault(k.strip().lower(), v.strip())
        return int(parts[1]), hdrs

    status, hdrs = send()
    if status == 401 and user is not None:
        www = hdrs.get("www-authenticate", "")
        f = dict(re.findall(r'(\w+)="?([^",]*)"?', www))
        if www.lower().startswith("digest"):
            md5 = lambda s: hashlib.md5(s.encode()).hexdigest()
            ha1, ha2 = md5(f"{user}:{f.get('realm', '')}:{pwd or ''}"), md5(f"{method}:{uri}")
            if "auth" in f.get("qop", ""):
                cnonce, nc = os.urandom(8).hex(), "00000001"
                resp = md5(f"{ha1}:{f['nonce']}:{nc}:{cnonce}:auth:{ha2}")
                extra = f', qop=auth, nc={nc}, cnonce="{cnonce}"'
            else:
                resp, extra = md5(f"{ha1}:{f.get('nonce', '')}:{ha2}"), ""
            auth = (f'Authorization: Digest username="{user}", realm="{f.get("realm", "")}", '
                    f'nonce="{f.get("nonce", "")}", uri="{uri}", response="{resp}"{extra}\r\n')
        else:
            import base64
            auth = "Authorization: Basic " + base64.b64encode(f"{user}:{pwd or ''}".encode()).decode() + "\r\n"
        status2, hdrs2 = send(auth)
        hdrs2.setdefault("x-realm", f.get("realm", ""))
        return status2, hdrs2
    hdrs.setdefault("x-realm", dict(re.findall(r'(\w+)="?([^",]*)"?', hdrs.get("www-authenticate", ""))).get("realm", ""))
    return status, hdrs


def _speaks_tls(host, port, timeout=4.0) -> bool:
    import ssl
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
        with ctx.wrap_socket(socket.create_connection((host, port), timeout=timeout), server_hostname=host):
            return True
    except (OSError, ssl.SSLError):
        return False


def probe_rtsp(url: str) -> str:
    """Talk RTSP to the camera ourselves (OpenCV hides the real error) and return the URL to use.
    - rtsp:// port that only speaks TLS ("RTSP over TLS" enabled)  -> switches to rtsps://
    - 401 with credentials -> StreamAuthError (wrong user/password), 404 -> StreamAuthError (wrong path)
    Inconclusive probes return the URL unchanged and let FFmpeg try."""
    p = urlsplit(url)
    if p.scheme not in ("rtsp", "rtsps") or not p.hostname:
        return url
    port = p.port or DEFAULT_PORTS[p.scheme]
    user = unquote(p.username) if p.username is not None else None
    pwd = unquote(p.password) if p.password is not None else None
    use_tls = p.scheme == "rtsps"

    def bare(scheme):  # URL without credentials, as sent on the RTSP request line
        q = f"?{p.query}" if p.query else ""
        return f"{scheme}://{p.hostname}:{port}{p.path or '/'}{q}"

    try:
        status, hdrs = _rtsp_exchange(p.hostname, port, use_tls, "DESCRIBE", bare(p.scheme), user, pwd)
    except (OSError, ConnectionError):
        if use_tls or not _speaks_tls(p.hostname, port):
            return url  # inconclusive
        use_tls = True  # plain RTSP rejected but the port speaks TLS -> RTSP over TLS
        url = "rtsps://" + url.split("://", 1)[1]
        try:
            status, hdrs = _rtsp_exchange(p.hostname, port, True, "DESCRIBE", bare("rtsps"), user, pwd)
        except (OSError, ConnectionError):
            return url

    vendor, vpath = _vendor(hdrs.get("x-realm", ""), hdrs.get("server", ""))
    who = f" ({vendor} camera)" if vendor else ""
    tls_note = "\n(The camera has 'RTSP over TLS' enabled - using rtsps:// automatically.)" if use_tls and p.scheme == "rtsp" else ""
    if status == 401:
        if user is None:
            raise StreamAuthError(f"The camera{who} requires a login. Use rtsp://USER:PASSWORD@{p.hostname}:{port}"
                                  f"{vpath or p.path}" + tls_note)
        raise StreamAuthError(
            f"Wrong username or password for {p.hostname}{who} (401 Unauthorized).{tls_note}\n"
            "Use the camera's web-login account. Don't retry many times: these cameras lock the "
            "account for ~30 min after 5 failed logins.")
    if status == 403:
        raise StreamAuthError(f"Access forbidden (403) for user '{user}'{who}. The account may be locked "
                              f"or lack 'live view' permission.{tls_note}")
    if status == 404 or status == 400:
        hint = f"\nFor this camera use the path:  {vpath}" if vpath else \
            "\nCommon paths: /cam/realmonitor?channel=1&subtype=0 (Dahua/CP PLUS), /Streaming/Channels/101 (Hikvision), /stream1"
        raise StreamAuthError(f"Login OK, but stream path '{p.path}{'?' + p.query if p.query else ''}' was not found ({status}){who}."
                              + hint + tls_note)
    return url


def _ffmpeg_open(url: str, transport: str | None, open_timeout: float, read_timeout: float):
    opts = []
    if transport:
        opts.append(f"rtsp_transport;{transport}")
    # read by OpenCV's FFmpeg backend on every open()
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "|".join(opts)
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(open_timeout * 1000),
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(read_timeout * 1000),
    ])
    return cap


def open_stream(url: str, open_timeout: float = 8.0, read_timeout: float = 8.0,
                transport: str = "auto"):
    """Open an RTSP/HTTP/RTMP stream and make sure it actually delivers a frame.
    RTSP tries TCP first (works through NAT/Wi-Fi, no packet loss), then UDP.
    Returns (cap, first_frame, transport_used). Raises RuntimeError with a useful message."""
    url = normalize_stream_url(url)
    check_reachable(url)
    url = probe_rtsp(url)  # may switch to rtsps://, raises StreamAuthError on bad login/path
    scheme = url.split("://", 1)[0]
    if scheme == "rtsps":
        transports = ["tcp"]  # RTSP over TLS is always interleaved over the TLS/TCP connection
    elif scheme == "rtsp":
        transports = ["tcp", "udp"] if transport == "auto" else [transport]
    else:
        transports = [None]
    errors = []
    for tr in transports:
        t0 = time.monotonic()
        cap = _ffmpeg_open(url, tr, open_timeout, read_timeout)
        if not cap.isOpened():
            errors.append(f"{tr or scheme}: could not connect ({time.monotonic() - t0:.0f}s)")
            cap.release()
            continue
        ok, frame = cap.read()
        if ok and frame is not None:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap, frame, (tr + (" over TLS" if scheme == "rtsps" else "")) if tr else scheme, url
        errors.append(f"{tr or scheme}: connected but no video frames")
        cap.release()
    raise RuntimeError(
        f"Could not open stream {mask_url(url)}\n  " + "\n  ".join(errors) +
        "\nCheck: camera IP/port reachable (ping), user/password, stream path "
        "(e.g. Hikvision /Streaming/Channels/101, Dahua /cam/realmonitor?channel=1&subtype=0, "
        "many others /stream1 or /live), and that RTSP is enabled on the camera.")


class LiveCapture:
    """Grabs frames on a background thread and keeps only the newest one, so slow
    inference never builds up lag on a webcam / IP camera. If `reopen` is given, a lost
    stream is reconnected automatically (with back-off) instead of ending the session.

    read() -> (True, frame)  new frame
              (True, None)   no new frame yet (stalled / reconnecting) - call again
              (False, None)  source is gone for good"""

    def __init__(self, cap: cv2.VideoCapture, first_frame=None, reopen=None, stall_timeout: float = 10.0):
        self.cap = cap
        self.reopen = reopen
        self.stall_timeout = stall_timeout
        self.frame = first_frame
        self.fresh = first_frame is not None
        self.alive = True
        self.status = "connected"
        self.error = None
        self.reconnects = 0
        self.lock = threading.Lock()
        self.new = threading.Event()
        if self.fresh:
            self.new.set()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        # Only this thread touches self.cap: releasing it from another thread while
        # read() is blocked inside FFmpeg crashes OpenCV.
        try:
            while self.alive:
                try:
                    ok, f = self.cap.read()
                except cv2.error:
                    ok, f = False, None
                if ok and f is not None:
                    with self.lock:
                        self.frame, self.fresh = f, True
                    self.new.set()
                    continue
                if not self.alive:
                    break
                if self.reopen is None:
                    self.alive = False
                    break
                self._reconnect()
        finally:
            try:
                self.cap.release()
            except Exception:
                pass
            self.new.set()

    def _reconnect(self):
        self.cap.release()
        delay = 1.0
        attempt = 0
        while self.alive:
            attempt += 1
            self.status = f"reconnecting #{attempt}"
            try:
                cap, frame = self.reopen()
                if not self.alive:
                    cap.release()
                    return
                self.cap = cap
                with self.lock:
                    self.frame, self.fresh = frame, True
                self.reconnects += 1
                self.status = "connected"
                self.new.set()
                return
            except StreamAuthError as e:
                # password changed / account locked: retrying would only lock it (longer)
                self.status = "login rejected - stopped"
                self.error = str(e)
                self.alive = False
                return
            except Exception:
                end = time.monotonic() + delay
                while self.alive and time.monotonic() < end:
                    time.sleep(0.1)
                delay = min(delay * 2, 15.0)

    def read(self, timeout: float = 0.5):
        self.new.wait(timeout=timeout)
        self.new.clear()
        with self.lock:
            if self.fresh:
                self.fresh = False
                return True, self.frame
        return (self.alive, None)

    def release(self):
        """Ask the reader thread to stop; it releases the capture itself (within read timeout)."""
        self.alive = False
        self.new.set()


def open_source(src: str, width: int | None = None, height: int | None = None,
                transport: str = "auto", reconnect: bool = True):
    """Webcam index, stream URL or file. Returns (reader, is_live, fps, n_frames, info).
    Raises RuntimeError on failure (never blocks forever: streams have open/read timeouts)."""
    src = src.strip().strip('"').strip("'")
    if src.isdigit():
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY

        def open_cam():
            cap = cv2.VideoCapture(int(src), backend)
            if width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            if not ok or frame is None:
                cap.release()
                raise RuntimeError(f"Could not open webcam {src} (in use by another app, or wrong index?)")
            return cap, frame

        cap, frame = open_cam()
        fps = cap.get(cv2.CAP_PROP_FPS)
        reader = LiveCapture(cap, frame, reopen=open_cam if reconnect else None)
        return reader, True, (fps if fps and 1 < fps < 240 else 30.0), 0, f"webcam {src}"

    if is_stream(src):
        url = normalize_stream_url(src)
        cap, frame, used, url = open_stream(url, transport=transport)  # url may now be rtsps://
        fps = cap.get(cv2.CAP_PROP_FPS)
        tr = used.split()[0]
        reopen = (lambda: open_stream(url, transport=tr if tr in ("tcp", "udp") else "auto")[:2]) \
            if reconnect else None
        reader = LiveCapture(cap, frame, reopen=reopen)
        return reader, True, (fps if fps and 1 < fps < 120 else 25.0), 0, f"{mask_url(url)} via {used}"

    if not Path(src).exists():
        raise RuntimeError(f"File not found: {src}")
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, False, (fps if fps and 1 < fps < 240 else 30.0), n, Path(src).name


# --------------------------------------------------------------------------- alarm logic
class FallDetector:
    """Fall is confirmed when fallen-confidence stays >= thresh for `hold` seconds.
    After an alarm, a new one can only fire after `cooldown` s *and* once the person
    has been out of the fallen state for `reset` s (so one fall = one alarm)."""

    def __init__(self, thresh: float, hold: float, cooldown: float, reset: float):
        self.thresh, self.hold, self.cooldown, self.reset = thresh, hold, cooldown, reset
        self.above_since = None
        self.below_since = None
        self.last_alarm = -1e9
        self.armed = True

    def update(self, t: float, score: float) -> tuple[str, float]:
        """Returns (state, progress) where state in {ok, suspect, FALL}."""
        if score >= self.thresh:
            self.below_since = None
            if self.above_since is None:
                self.above_since = t
            held = t - self.above_since
            if held >= self.hold:
                if self.armed and t - self.last_alarm >= self.cooldown:
                    self.armed = False
                    self.last_alarm = t
                    return "ALARM", 1.0
                return "FALL", 1.0
            return "suspect", held / self.hold if self.hold else 1.0
        self.above_since = None
        if self.below_since is None:
            self.below_since = t
        if t - self.below_since >= self.reset:
            self.armed = True
        return "ok", 0.0


class ClipWriter:
    """Writes pre-buffered frames + the next `post` seconds into an mp4."""

    def __init__(self, path: Path, frames: list, fps: float, post: float):
        h, w = frames[0].shape[:2]
        self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in frames:
            self.w.write(f)
        self.left = int(post * fps)

    def write(self, f) -> bool:
        self.w.write(f)
        self.left -= 1
        if self.left <= 0:
            self.w.release()
            return False
        return True


def beep():
    if sys.platform == "win32":
        import winsound
        threading.Thread(target=winsound.Beep, args=(1500, 600), daemon=True).start()
    else:
        print("\a", end="", flush=True)


# --------------------------------------------------------------------------- drawing
def draw(frame, result, names, state, progress, fps_now, score, args):
    for box, c, conf in zip(result.boxes.xyxy.cpu().numpy().astype(int),
                            result.boxes.cls.cpu().numpy().astype(int),
                            result.boxes.conf.cpu().numpy()):
        name = names[c]
        if conf < args.show_conf:
            continue
        col = COLORS.get(name, (255, 255, 255))
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        label = f"{name} {conf:.2f}"
        fs = max(0.4, min(0.8, frame.shape[1] / 1100))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), col, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1)

    h, w = frame.shape[:2]
    if state in ("FALL", "ALARM"):
        banner, col = "FALL DETECTED", (0, 0, 255)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), col, 8)
    elif state == "suspect":
        banner, col = f"possible fall... {progress * 100:.0f}%", (0, 165, 255)
    else:
        banner, col = "monitoring", (60, 160, 60)
    s = max(0.4, min(1.2, w / 800))  # text scale follows frame size
    bh = int(40 * s)
    cv2.rectangle(frame, (0, 0), (w, bh), col, -1)
    cv2.putText(frame, banner, (8, int(bh * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, (255, 255, 255), 2)
    info = f"fallen {score:.2f} | thr {args.thresh} | {fps_now:.1f} fps"
    (tw, th), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, 1)
    cv2.rectangle(frame, (0, h - th - 10), (tw + 12, h), (0, 0, 0), -1)
    cv2.putText(frame, info, (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (255, 255, 255), 1)
    return frame


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="Webcam index, RTSP/HTTP URL or video file")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--device", default=None, help="0 (GPU) or cpu; default auto")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.05, help="Min box confidence from YOLO")
    ap.add_argument("--show-conf", type=float, default=0.30, help="Min confidence to draw a box")
    ap.add_argument("--thresh", type=float, default=0.5, help="Fallen confidence that counts as fallen")
    ap.add_argument("--hold", type=float, default=0.5, help="Seconds fallen must persist to alarm")
    ap.add_argument("--cooldown", type=float, default=10.0, help="Min seconds between alarms")
    ap.add_argument("--reset", type=float, default=2.0, help="Seconds not-fallen before re-arming")
    ap.add_argument("--pre", type=float, default=5.0, help="Seconds of video kept before an alarm")
    ap.add_argument("--post", type=float, default=5.0, help="Seconds of video saved after an alarm")
    ap.add_argument("--out", default=str(ROOT / "results" / "live"), help="Folder for events/snapshots/clips")
    ap.add_argument("--save", help="Also record the whole annotated stream to this mp4")
    ap.add_argument("--no-show", action="store_true", help="Headless: no window")
    ap.add_argument("--no-beep", action="store_true")
    ap.add_argument("--no-clips", action="store_true", help="Don't save alarm clips")
    ap.add_argument("--realtime", action="store_true", help="Play files at their real speed")
    ap.add_argument("--transport", default="auto", choices=["auto", "tcp", "udp"],
                    help="RTSP transport (auto = try TCP, then UDP)")
    ap.add_argument("--no-reconnect", action="store_true", help="Stop instead of reconnecting a lost stream")
    ap.add_argument("--width", type=int, help="Webcam capture width")
    ap.add_argument("--height", type=int, help="Webcam capture height")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    names = model.names
    fallen_id = {n: c for c, n in names.items()}.get("fallen")
    if fallen_id is None:
        sys.exit(f"Model has no 'fallen' class: {names}")

    try:
        reader, live, src_fps, _, src_info = open_source(args.source, args.width, args.height,
                                                         transport=args.transport,
                                                         reconnect=not args.no_reconnect)
    except RuntimeError as e:
        sys.exit(str(e))
    src_name = mask_url(args.source)
    out = Path(args.out)
    (out / "snapshots").mkdir(parents=True, exist_ok=True)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    events_csv = out / "events.csv"
    new_csv = not events_csv.exists()
    ev_f = open(events_csv, "a", newline="", encoding="utf-8")
    ev = csv.writer(ev_f)
    if new_csv:
        ev.writerow(["wall_time", "source", "stream_time_s", "fallen_conf", "snapshot", "clip"])

    det = FallDetector(args.thresh, args.hold, args.cooldown, args.reset)
    buf = deque(maxlen=max(1, int(args.pre * src_fps)))
    clips: list[ClipWriter] = []
    recorder = None
    t_start, frame_i, n_alarms = time.monotonic(), 0, 0
    fps_now, last_tick = 0.0, time.monotonic()
    paused = False
    win = "Fall detection  (q = quit, s = snapshot)"
    print(f"Source: {src_info}  ({'live' if live else 'file'}, {src_fps:.0f} fps)  ->  {out}")

    try:
        while True:
            if paused:
                key = cv2.waitKey(50) & 0xFF
                if key == ord("p"):
                    paused = False
                elif key in (ord("q"), 27):
                    break
                continue

            ok, frame = reader.read()
            if not ok:
                break
            if frame is None:  # live stream stalled / reconnecting
                if not args.no_show and (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
                continue
            frame_i += 1
            # stream time: wall clock for live sources, frame clock for files
            t = time.monotonic() - t_start if live else frame_i / src_fps

            r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
            cls = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            score = float(confs[cls == fallen_id].max()) if (cls == fallen_id).any() else 0.0
            state, progress = det.update(t, score)

            now = time.monotonic()
            fps_now = 0.9 * fps_now + 0.1 * (1.0 / max(now - last_tick, 1e-6))
            last_tick = now
            vis = draw(frame.copy(), r, names, state, progress, fps_now, score, args)

            if state == "ALARM":
                n_alarms += 1
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                snap = out / "snapshots" / f"fall_{stamp}.jpg"
                cv2.imwrite(str(snap), vis)
                clip = ""
                if not args.no_clips:
                    clip_path = out / "clips" / f"fall_{stamp}.mp4"
                    clips.append(ClipWriter(clip_path, list(buf) + [vis], src_fps, args.post))
                    clip = str(clip_path)
                ev.writerow([datetime.now().isoformat(timespec="seconds"), src_name,
                             f"{t:.2f}", f"{score:.3f}", str(snap), clip])
                ev_f.flush()
                print(f"[{datetime.now():%H:%M:%S}] FALL DETECTED  t={t:.1f}s  conf={score:.2f}  -> {snap.name}")
                if not args.no_beep:
                    beep()
            else:
                clips = [c for c in clips if c.write(vis)]
            buf.append(vis)

            if args.save:
                if recorder is None:
                    h, w = vis.shape[:2]
                    recorder = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
                recorder.write(vis)

            if not args.no_show:
                cv2.imshow(win, vis)
                delay = max(1, int(1000 / src_fps - (time.monotonic() - now) * 1000)) \
                    if (args.realtime and not live) else 1
                key = cv2.waitKey(delay) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    p = out / "snapshots" / f"manual_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                    cv2.imwrite(str(p), vis)
                    print(f"Saved {p}")
                if key == ord("p") and not live:
                    paused = True
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        for c in clips:
            c.w.release()
        if recorder is not None:
            recorder.release()
        reader.release()
        ev_f.close()
        cv2.destroyAllWindows()

    print(f"Stopped after {frame_i} frames, {n_alarms} fall alarm(s). Events: {events_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
