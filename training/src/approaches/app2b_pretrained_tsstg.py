"""Backup for Approach 2B: pretrained TSSTG (two-stream ST-GCN) from GajuuzZ/Human-Falling-Detect-Tracks.

Weights: models/pretrained/tsstg/tsstg-model.pth (HF mirror Luanneee/TSSTG,
sha256 1cac9a6d...a149), loaded with torch.load(weights_only=True) -> tensors only, no code.
Architecture re-implemented here from the original repo (st-gcn, 'coco_cut' 14-node graph, spatial strategy).

Classes: Standing, Walking, Sitting, Lying Down, Stand up, Sit down, Fall Down.
Input: 30 frames x 13 COCO joints (nose, shoulders, elbows, wrists, hips, knees, ankles) + neck.
Original training: Le2i (Coffee room, Home) at 25 fps with AlphaPose keypoints -> Le2i test is
probably LEAKED for this model; URFD is the fair test.

    python src/approaches/app2b_pretrained_tsstg.py eval
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "approaches"))
from app1_bbox_tracker import metrics  # noqa: E402
from app2b_pose_stgcn import MAX_GAP_S, TRACKS, score_videos, video_table  # noqa: E402

WEIGHTS = ROOT / "models" / "pretrained" / "tsstg" / "tsstg-model.pth"
CLASSES = ["Standing", "Walking", "Sitting", "Lying Down", "Stand up", "Sit down", "Fall Down"]
FALL, LYING = 6, 3
T = 30
COCO13 = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]  # COCO-17 minus eyes/ears


# ------------------------------------------------------------------ graph (coco_cut)
def graph_A():
    """Exact port of Actionsrecognition/Utils.py Graph(layout='coco_cut', strategy='spatial', max_hop=1)."""
    n, center, max_hop = 14, 13, 1
    edges = [(i, i) for i in range(n)] + [(6, 4), (4, 2), (2, 13), (13, 1), (5, 3), (3, 1), (12, 10),
                                         (10, 8), (8, 2), (11, 9), (9, 7), (7, 1), (13, 0)]
    adj = np.zeros((n, n))
    for i, j in edges:
        adj[j, i] = adj[i, j] = 1
    hop = np.full((n, n), np.inf)
    arrive = np.stack([np.linalg.matrix_power(adj, d) for d in range(max_hop + 1)]) > 0
    for d in range(max_hop, -1, -1):
        hop[arrive[d]] = d
    a = np.zeros((n, n))
    for h in range(max_hop + 1):
        a[hop == h] = 1
    dl = a.sum(0)
    norm = a @ np.diag(np.where(dl > 0, 1.0 / np.where(dl > 0, dl, 1), 0))
    A = []
    for h in range(max_hop + 1):
        root, close, far = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if hop[j, i] == h:
                    if hop[j, center] == hop[i, center]:
                        root[j, i] = norm[j, i]
                    elif hop[j, center] > hop[i, center]:
                        close[j, i] = norm[j, i]
                    else:
                        far[j, i] = norm[j, i]
        A += [root] if h == 0 else [root + close, far]
    return np.stack(A).astype(np.float32)


class GraphConv(nn.Module):
    def __init__(self, cin, cout, k):
        super().__init__()
        self.k = k
        self.conv = nn.Conv2d(cin, cout * k, kernel_size=(1, 1))

    def forward(self, x, A):
        x = self.conv(x)
        n, kc, t, v = x.size()
        return torch.einsum("nkctv,kvw->nctw", x.view(n, self.k, kc // self.k, t, v), A).contiguous()


class STGCNUnit(nn.Module):
    def __init__(self, cin, cout, k, stride=1, residual=True):
        super().__init__()
        self.gcn = GraphConv(cin, cout, k)
        self.tcn = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout, (9, 1), (stride, 1), (4, 0)),
                                 nn.BatchNorm2d(cout), nn.Dropout(0, inplace=True))
        if not residual:
            self.residual = lambda x: 0
        elif cin == cout and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, A):
        return self.relu(self.tcn(self.gcn(x, A)) + self.residual(x))


class Stream(nn.Module):
    def __init__(self, cin):
        super().__init__()
        A = torch.tensor(graph_A())
        self.register_buffer("A", A)
        k = A.size(0)
        self.data_bn = nn.BatchNorm1d(cin * A.size(1))
        cfg = [(cin, 64, 1, False), (64, 64, 1, True), (64, 64, 1, True), (64, 64, 1, True), (64, 128, 2, True),
               (128, 128, 1, True), (128, 128, 1, True), (128, 256, 2, True), (256, 256, 1, True), (256, 256, 1, True)]
        self.st_gcn_networks = nn.ModuleList(STGCNUnit(a, b, k, s, r) for a, b, s, r in cfg)
        self.edge_importance = nn.ParameterList(nn.Parameter(torch.ones(A.size())) for _ in cfg)

    def forward(self, x):
        n, c, t, v = x.size()
        x = self.data_bn(x.permute(0, 3, 1, 2).reshape(n, v * c, t)).view(n, v, c, t).permute(0, 2, 3, 1)
        x = x.contiguous()
        for g, imp in zip(self.st_gcn_networks, self.edge_importance):
            x = g(x, self.A * imp)
        return F.avg_pool2d(x, x.size()[2:]).view(n, -1)


class TSSTG(nn.Module):
    def __init__(self):
        super().__init__()
        self.pts_stream, self.mot_stream = Stream(3), Stream(2)
        self.fcn = nn.Linear(512, len(CLASSES))

    def forward(self, pts, mot):
        return torch.sigmoid(self.fcn(torch.cat([self.pts_stream(pts), self.mot_stream(mot)], -1)))


def load_tsstg(device="cuda"):
    sd = torch.load(WEIGHTS, map_location=device, weights_only=True)  # SAFE MODE: tensors only
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    m = TSSTG().to(device)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith(".A")]  # graph buffer is rebuilt, not learned
    if missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    if "pts_stream.A" in sd:  # sanity check: our rebuilt graph must equal the stored one
        assert torch.allclose(sd["pts_stream.A"].float().cpu(), m.pts_stream.A.cpu(), atol=1e-5), "graph mismatch"
    return m.eval()


# ------------------------------------------------------------------ preprocessing
def prep(k17):
    """k17: (N, T, 17, 3) pixels -> pts (N,3,T,14), mot (N,2,T-1,14), as in the original predict()."""
    p = k17[:, :, COCO13].astype(np.float32).copy()
    xy = p[..., :2]
    mn, mx = xy.min(2, keepdims=True), xy.max(2, keepdims=True)
    p[..., :2] = (xy - mn) / np.maximum(mx - mn, 1e-6) * 2 - 1  # per-frame min-max to [-1, 1]
    p = np.concatenate([p, (p[:, :, 1:2] + p[:, :, 2:3]) / 2], 2)  # neck = mid-shoulders
    pts = torch.from_numpy(p).permute(0, 3, 1, 2)
    return pts, pts[:, :2, 1:] - pts[:, :2, :-1]


def segments(z, fps):
    """Track keypoints resampled to an exact `fps` grid (like app2b.track_segments but any fps)."""
    fsrc = float(z["fps_src"])
    for tid in np.unique(z["tid"]):
        m = z["tid"] == tid
        o = np.argsort(z["frame"][m])
        t, k = (z["frame"][m][o] - 1) / fsrc, z["kpts"][m][o]
        for s in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > MAX_GAP_S) + 1):
            if len(s) < 2 or t[s[-1]] - t[s[0]] < (T - 1) / fps:
                continue
            grid = np.arange(t[s[0]], t[s[-1]] + 1e-6, 1 / fps)
            kk = np.stack([np.stack([np.interp(grid, t[s], k[s, j, c]) for c in range(3)], -1)
                           for j in range(17)], 1)
            yield grid, kk


@torch.no_grad()
def video_class_probs(model, video_id, fps, bs=1024):
    """Stride-1 windows -> list of (t_end, probs(7,))."""
    z = np.load(TRACKS / f"{video_id}.npz")
    out = []
    for grid, kk in segments(z, fps):
        idx = np.arange(0, len(grid) - T + 1)
        W = np.stack([kk[i:i + T] for i in idx])
        P = []
        for b in range(0, len(W), bs):
            pts, mot = prep(W[b:b + bs])
            P.append(model(pts.cuda(), mot.cuda()).float().cpu().numpy())
        P = np.concatenate(P)
        out += [(grid[i + T - 1], p) for i, p in zip(idx, P)]
    return out


SCORES = {
    "argmax_fall": lambda p: float(p.argmax() == FALL),       # original repo rule
    "p_fall": lambda p: float(p[FALL]),
    "p_fall_rel": lambda p: float(p[FALL] / max(p.sum(), 1e-6)),
}


def to_score(cp, name):
    return {v: [(t, SCORES[name](p)) for t, p in lst] for v, lst in cp.items()}


def tune(vids, probs):
    best = None
    for thr in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        for k in [1, 3, 5, 8, 12]:
            m = metrics(score_videos(vids, probs, thr, k))
            key = (m["f1"], -m["adl_fp_rate"])
            if best is None or key > best[0]:
                best = (key, thr, k, m)
    return best[1:]


def evaluate():
    model = load_tsstg()
    print(f"loaded {WEIGHTS.name} in safe mode (weights_only=True), "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params")
    vids = video_table()
    has = np.array([(TRACKS / f"{v}.npz").exists() for v in vids["video_id"]])
    val, test = vids[(vids.role == "val") & has], vids[(vids.role == "test") & has]
    rows, best_cfg = [], None
    for fps in (15.0, 25.0):
        t0 = time.perf_counter()
        cp_val = {v: video_class_probs(model, v, fps) for v in val["video_id"]}
        cp_test = {v: video_class_probs(model, v, fps) for v in test["video_id"]}
        print(f"fps {fps:.0f}: inference on {len(val) + len(test)} videos in {time.perf_counter() - t0:.0f}s")
        for name in SCORES:
            pv = to_score(cp_val, name)
            if name == "argmax_fall":
                thr, k, mv = 0.5, 1, metrics(score_videos(val, pv, 0.5, 1))  # untuned original behaviour
                cfgs = [("original", thr, k, mv)]
            else:
                cfgs = []
            thr, k, mv = tune(val, pv)
            cfgs.append(("tuned_on_val", thr, k, mv))
            pt = to_score(cp_test, name)
            for how, thr, k, mv in cfgs:
                df = score_videos(test, pt, thr, k)
                for n, s in [("le2i_test(leak?)", df[df.dataset == "le2i"]), ("urfd", df[df.dataset == "urfd"])]:
                    rows.append({"model": "tsstg", "fps": fps, "score": name, "rule": how, "thr": thr, "k": k,
                                 "val_f1": mv["f1"], "eval_set": n, **metrics(s)})
                if best_cfg is None or (mv["f1"], -mv["adl_fp_rate"]) > best_cfg[0]:
                    best_cfg = ((mv["f1"], -mv["adl_fp_rate"]), dict(fps=fps, score=name, thr=thr, k=k))
    res = pd.DataFrame(rows)
    out = ROOT / "results" / "app2b_tsstg_summary.csv"
    res.to_csv(out, index=False)
    cols = ["fps", "score", "rule", "thr", "k", "val_f1", "eval_set", "TP", "FN", "FP", "precision", "recall", "f1",
            "adl_fp_rate", "mean_delay_s"]
    print(res[cols].to_string(index=False))
    print("best on VAL ->", best_cfg[1])
    import json
    (ROOT / "configs" / "app2b_tsstg.json").write_text(json.dumps(best_cfg[1], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval"])
    ap.parse_args()
    evaluate()
