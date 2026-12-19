"""
Skeleton-sequence fall classifiers (pose model -> 2 s keypoint window -> GRU / ST-GCN).

The checkpoints in models/trained/app2b_*.pt and app3_*.pt only contain weights, and
models/pretrained/tsstg/tsstg-model.pth is the TSSTG two-stream ST-GCN from
"Human-Falling-Detect-Tracks". The networks and the input normalisation below were
rebuilt from the weight shapes and checked against the labelled training windows in
datasets_completed/_combined_training_windows (see verify() at the bottom).

Input of the app2b / app3 models: (N, 3, 30, 17) - channels (x, y, conf), 30 frames
sampled at 15 fps (2 s), 17 COCO joints. x/y are centred on the mean hip position over
the window and divided by the median person-box size; joints with conf < 0.2 are 0.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WIN = 30            # frames per window
WIN_FPS = 15.0      # sampling rate of the training windows
CONF_MIN = 0.2      # joints below this confidence were zeroed in training
COCO_HIPS = (11, 12)


# =========================================================================== app2b / app3
class GRUNet(nn.Module):
    def __init__(self, n_out: int, inp: int = 51, hid: int = 128, layers: int = 2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(inp, hid), nn.LayerNorm(hid), nn.GELU())
        self.gru = nn.GRU(hid, hid, layers, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.0), nn.Linear(hid, n_out))

    def forward(self, x):  # x (N, 3, T, V)
        n, c, t, v = x.shape
        x = x.permute(0, 2, 1, 3).reshape(n, t, c * v)  # per frame: x*17, y*17, conf*17
        h, _ = self.gru(self.inp(x))
        return self.head(h[:, -1])


class STBlock(nn.Module):
    def __init__(self, cin, cout, A, stride=1, residual=True):
        super().__init__()
        self.register_buffer("A", A.clone())
        self.gcn = nn.Conv2d(cin, cout, 1)
        self.tcn = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.Conv2d(cout, cout, (9, 1), (stride, 1), (4, 0)),
                                 nn.BatchNorm2d(cout), nn.Dropout(0.0))
        if not residual:
            self.res = None
        elif cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))

    def forward(self, x):
        r = 0 if self.res is None else self.res(x)
        x = torch.einsum("nctv,vw->nctw", self.gcn(x), self.A)
        return F.relu(self.tcn(x) + r)


class STGCNNet(nn.Module):
    def __init__(self, n_out: int, state: dict):
        super().__init__()
        self.bn = nn.BatchNorm1d(51)
        blocks, i = [], 0
        while f"blocks.{i}.gcn.weight" in state:
            w = state[f"blocks.{i}.gcn.weight"]
            cout, cin = w.shape[:2]
            has_res = f"blocks.{i}.res.0.weight" in state
            stride = 2 if has_res and i > 0 else 1
            blocks.append(STBlock(cin, cout, state[f"blocks.{i}.A"], stride, residual=has_res or cin == cout))
            i += 1
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Sequential(nn.Dropout(0.0), nn.Linear(blocks[-1].gcn.out_channels, n_out))

    def forward(self, x):  # (N, 3, T, V)
        n, c, t, v = x.shape
        x = x.permute(0, 1, 3, 2).reshape(n, c * v, t)
        x = self.bn(x).reshape(n, c, v, t).permute(0, 1, 3, 2)
        for b in self.blocks:
            x = b(x)
        return self.head(x.mean((2, 3)))


def normalize_window(kpts: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """kpts (T, 17, 3) pixel x/y + conf, boxes (T, 4) xyxy  ->  (3, T, 17) model input."""
    k = kpts.astype(np.float32).copy()
    valid = k[..., 2] >= CONF_MIN
    hips = k[:, COCO_HIPS, :2][valid[:, COCO_HIPS]]
    if len(hips):
        centre = hips.mean(0)
    elif valid.any():
        centre = k[..., :2][valid].mean(0)
    else:
        centre = np.zeros(2, np.float32)
    size = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    scale = float(np.median(size)) if len(size) else 1.0
    k[..., :2] = (k[..., :2] - centre) / max(scale, 1e-3)
    k[..., :2][~valid] = 0.0
    return k.transpose(2, 0, 1)


# =========================================================================== TSSTG
TSSTG_CLASSES = ["Standing", "Walking", "Sitting", "Lying Down", "Stand up", "Sit down", "Fall Down"]
TSSTG_JOINTS = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]  # COCO -> 13 joints (+ neck added)


class _GraphConv(nn.Module):
    def __init__(self, cin, cout, k):
        super().__init__()
        self.k = k
        self.conv = nn.Conv2d(cin, cout * k, 1)

    def forward(self, x, A):
        x = self.conv(x)
        n, kc, t, v = x.shape
        x = x.view(n, self.k, kc // self.k, t, v)
        return torch.einsum("nkctv,kvw->nctw", x, A).contiguous()


class _STGCNLayer(nn.Module):
    def __init__(self, cin, cout, k, stride=1, residual=True):
        super().__init__()
        self.gcn = _GraphConv(cin, cout, k)
        self.tcn = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.Conv2d(cout, cout, (9, 1), (stride, 1), (4, 0)),
                                 nn.BatchNorm2d(cout), nn.Dropout(0.0))
        if not residual:
            self.residual = None
        elif cin == cout and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))

    def forward(self, x, A):
        r = 0 if self.residual is None else self.residual(x)
        return F.relu(self.tcn(self.gcn(x, A)) + r)


class _Stream(nn.Module):
    def __init__(self, cin, A):
        super().__init__()
        self.register_buffer("A", A.clone())
        k, v = A.shape[:2]
        self.data_bn = nn.BatchNorm1d(cin * v)
        cfg = [(cin, 64, 1, False), (64, 64, 1, True), (64, 64, 1, True), (64, 64, 1, True),
               (64, 128, 2, True), (128, 128, 1, True), (128, 128, 1, True),
               (128, 256, 2, True), (256, 256, 1, True), (256, 256, 1, True)]
        self.st_gcn_networks = nn.ModuleList(_STGCNLayer(a, b, k, s, r) for a, b, s, r in cfg)
        self.edge_importance = nn.ParameterList(nn.Parameter(torch.ones_like(A)) for _ in cfg)

    def forward(self, x):
        n, c, t, v = x.shape
        x = self.data_bn(x.permute(0, 3, 1, 2).reshape(n, v * c, t))
        x = x.view(n, v, c, t).permute(0, 2, 3, 1).contiguous()
        for layer, imp in zip(self.st_gcn_networks, self.edge_importance):
            x = layer(x, self.A * imp)
        return x.mean((2, 3))


class TSSTGNet(nn.Module):
    def __init__(self, state: dict):
        super().__init__()
        self.pts_stream = _Stream(3, state["pts_stream.A"])
        self.mot_stream = _Stream(2, state["mot_stream.A"])
        self.fcn = nn.Linear(512, state["fcn.weight"].shape[0])

    def forward(self, pts, mot):
        return torch.sigmoid(self.fcn(torch.cat([self.pts_stream(pts), self.mot_stream(mot)], -1)))


def tsstg_input(kpts: np.ndarray, width: int, height: int):
    """kpts (T, 17, 3) COCO pixels -> (pts (1,3,T,14), mot (1,2,T-1,14)) as in TSSTG.predict."""
    p = kpts[:, TSSTG_JOINTS].astype(np.float32).copy()
    p[..., 0] /= width
    p[..., 1] /= height
    xy = p[..., :2]
    lo, hi = xy.min(1, keepdims=True), xy.max(1, keepdims=True)
    p[..., :2] = (xy - lo) / np.maximum(hi - lo, 1e-6) * 2 - 1
    p = np.concatenate([p, (p[:, 1:2] + p[:, 2:3]) / 2], 1)  # neck = shoulder centre
    pts = torch.from_numpy(p).permute(2, 0, 1)[None]
    mot = pts[:, :2, 1:] - pts[:, :2, :-1]
    return pts, mot


# =========================================================================== loading
class SkeletonClassifier:
    """Uniform wrapper: .classes, .fall_classes, .thr, .predict(windows) -> probs (N, C)."""

    def __init__(self, path: Path, device):
        self.path = Path(path)
        self.device = device
        ck = torch.load(self.path, map_location="cpu", weights_only=False)
        if "arch" in ck:  # app2b / app3
            state = ck["state"]
            self.kind = ck["arch"]
            self.classes = list(ck.get("classes") or ["fall"])
            n = len(self.classes)
            self.binary = "classes" not in ck
            self.net = GRUNet(n) if ck["arch"] == "gru" else STGCNNet(n, state)
            self.thr = float(ck.get("thr", (ck.get("sm") or {}).get("thr_fall", 0.5)))
            self.fall_classes = ["fall"] if self.binary else [c for c in self.classes if c in ("fall", "fallen")]
            self.group = ck.get("group")
            self.metrics = ck.get("val_video")
        else:  # TSSTG plain state dict
            state = ck
            self.kind = "tsstg"
            self.classes = list(TSSTG_CLASSES)
            self.binary = False
            self.net = TSSTGNet(state)
            self.thr = 0.4
            self.fall_classes = ["Fall Down"]
            self.group, self.metrics = None, None
        # app2b/app3 were trained on 2 s windows at 15 fps; TSSTG on 30 consecutive frames
        # of ~25 fps video (Le2i), i.e. ~1.2 s.
        self.window_fps = 25.0 if self.kind == "tsstg" else WIN_FPS
        self.net.load_state_dict(state)
        self.net.eval().to(device)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, mot: torch.Tensor | None = None) -> np.ndarray:
        x = x.to(self.device, torch.float32)
        if self.kind == "tsstg":
            return self.net(x, mot.to(self.device, torch.float32)).cpu().numpy()
        out = self.net(x)
        p = torch.sigmoid(out) if self.binary else torch.softmax(out, -1)
        return p.cpu().numpy()

    def fall_score(self, probs: np.ndarray) -> float:
        idx = [self.classes.index(c) for c in self.fall_classes]
        return float(probs[idx].sum()) if len(idx) > 1 else float(probs[idx[0]])


def is_skeleton_checkpoint(path: Path) -> bool:
    """True for the app2b/app3 dicts and the TSSTG state dict (not for Ultralytics models)."""
    import zipfile
    try:
        with zipfile.ZipFile(path) as z:
            pkl = next((n for n in z.namelist() if n.endswith("data.pkl")), None)
            data = z.read(pkl) if pkl else b""
        if b"ultralytics" in data:
            return False
        return (b"arch" in data and b"state" in data) or b"pts_stream" in data
    except zipfile.BadZipFile:  # legacy (non-zip) torch file, e.g. tsstg-model.pth
        try:
            ck = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            return False
        return isinstance(ck, dict) and ("pts_stream.A" in ck or ("arch" in ck and "state" in ck))
    except Exception:
        return False


# =========================================================================== live tracking
def _iou(a, b):
    x1, y1 = np.maximum(a[0], b[0]), np.maximum(a[1], b[1])
    x2, y2 = np.minimum(a[2], b[2]), np.minimum(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class PoseSequencer:
    """Tracks people across frames (greedy IoU) and keeps a 15 fps keypoint history per
    track, so a 2 s window can be classified for each person."""

    def __init__(self, fps: float = WIN_FPS, max_age: float = 1.0, max_tracks: int = 8):
        self.dt = 1.0 / fps
        self.max_age = max_age
        self.max_tracks = max_tracks
        self.tracks: dict[int, dict] = {}
        self.next_id = 1

    def reset(self):
        self.tracks.clear()

    def update(self, t: float, boxes: np.ndarray, kpts: np.ndarray, scores: np.ndarray):
        """Returns list of (track_id, detection_index) for this frame's detections."""
        out, used = [], set()
        order = np.argsort(-scores)
        for i in order:
            b = boxes[i]
            best, best_iou = None, 0.3
            for tid, tr in self.tracks.items():
                if tid in used:
                    continue
                o = _iou(b, tr["box"])
                if o > best_iou:
                    best, best_iou = tid, o
            if best is None:
                if len(self.tracks) >= self.max_tracks:
                    continue
                best = self.next_id
                self.next_id += 1
                self.tracks[best] = dict(box=b, seen=t, last_sample=-1e9,
                                         k=deque(maxlen=WIN), b=deque(maxlen=WIN), probs=None)
            tr = self.tracks[best]
            used.add(best)
            tr["box"], tr["seen"] = b, t
            if t - tr["last_sample"] >= self.dt * 0.999:
                tr["k"].append(kpts[i])
                tr["b"].append(b)
                tr["last_sample"] = t if t - tr["last_sample"] > 2 * self.dt else tr["last_sample"] + self.dt
                tr["fresh"] = True
            out.append((best, int(i)))
        for tid in [k for k, v in self.tracks.items() if t - v["seen"] > self.max_age]:
            del self.tracks[tid]
        return out

    def ready(self):
        """Tracks with a full window and a new sample since the last classification."""
        return [(tid, tr) for tid, tr in self.tracks.items() if len(tr["k"]) == WIN and tr.pop("fresh", False)]


# =========================================================================== verification
def verify(device="cpu"):
    """Accuracy of the rebuilt networks on the saved validation windows."""
    import pandas as pd
    root = Path(__file__).resolve().parent
    wdir = root / "datasets_completed" / "_combined_training_windows"
    sets = {"app2b": (wdir / "windows_X.npy", wdir / "windows_y.npy", wdir / "windows_meta.csv"),
            "eye": (wdir / "app3" / "eye_X.npy", wdir / "app3" / "eye_y.npy", wdir / "app3" / "eye_meta.csv"),
            "high": (wdir / "app3" / "high_X.npy", wdir / "app3" / "high_y.npy", wdir / "app3" / "high_meta.csv")}
    for p in sorted((root / "models" / "trained").glob("app[23]*.pt")):
        m = SkeletonClassifier(p, device)
        X, y, meta = sets["app2b" if m.binary else m.group]
        role = pd.read_csv(meta)["role"].to_numpy()
        X, y = np.load(X)[role == "val"], np.load(y)[role == "val"]
        probs = np.concatenate([m.predict(torch.from_numpy(X[i:i + 512].astype(np.float32)))
                                for i in range(0, len(X), 512)])
        if m.binary:
            pred = (probs[:, 0] >= m.thr).astype(int)
            tp, fp, fn = ((pred == 1) & (y == 1)).sum(), ((pred == 1) & (y == 0)).sum(), ((pred == 0) & (y == 1)).sum()
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            print(f"{p.name:22s} window F1 {f1:.3f}  (checkpoint says {torch.load(p, weights_only=False)['val_window_f1']:.3f})")
        else:
            acc = (probs.argmax(1) == y).mean()
            print(f"{p.name:22s} window acc {acc:.3f}  (checkpoint says {torch.load(p, weights_only=False)['val_win_acc']:.3f})")


if __name__ == "__main__":
    verify("cuda" if torch.cuda.is_available() else "cpu")
