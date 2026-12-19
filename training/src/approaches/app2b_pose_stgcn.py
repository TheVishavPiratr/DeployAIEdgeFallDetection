"""Approach 2B: pose keypoint windows (3, 30, 17) -> GRU or ST-GCN fall classifier.

Data (keypoints cached at 15 fps by src/data_prep/extract_skeletons.py):
    train : Le2i train + MCF/CAUCAFall train + GMDCSA ADL (train subjects)
    val   : MCF/CAUCAFall/GMDCSA val scenarios/subjects  -> checkpoint + alert threshold
    test  : Le2i test + URFD (never used before the final `eval`)
Window labels: 1 if the window contains the annotated fall onset, 0 if it is before
the onset or from an ADL video; windows of post-fall lying are excluded from training.

    python src/approaches/app2b_pose_stgcn.py build             # windows -> data/processed/keypoints_npy/
    python src/approaches/app2b_pose_stgcn.py train --arch gru  # or stgcn
    python src/approaches/app2b_pose_stgcn.py eval              # test sets, best arch from val
"""
import argparse
import os
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "approaches"))
from app1_bbox_tracker import EARLY_TOL_S, load_videos, metrics  # noqa: E402

KP = ROOT / "data" / "processed" / "keypoints_npy"
# FALL_POSE=y26 -> YOLO26 pose tracks in tracks_y26/ (unset = original yolov8n-pose tracks)
POSE_TAG = os.environ.get("FALL_POSE", "")
TRACKS = KP / ("tracks" + (f"_{POSE_TAG}" if POSE_TAG else ""))
MODEL_DIR = ROOT / "models" / "trained"
OUT = ROOT / "results" / "app2b"
FPS, T, V = 15.0, 30, 17
TRAIN_STRIDE = 3          # window step for training samples (0.2 s)
MAX_GAP_S = 0.5           # longer gaps split a track into separate segments
ONSET_MARGIN_S = 0.3      # window must extend >= 0.3 s past the onset to be positive
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]  # COCO left<->right
EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11),
         (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


# ------------------------------------------------------------------ video table
LE2I_VAL_FRAC = 0.2  # share of Le2i TRAIN videos held out as 2B validation (Le2i TEST untouched)


def video_table() -> pd.DataFrame:
    base = load_videos(("train", "test"))  # Le2i train/test + URFD test (with gt in source frames)
    base["role"] = base["split"].map({"train": "train", "test": "test"})
    # Hold out 20% of Le2i TRAIN videos (stratified by label, fixed seed) as validation, so the
    # val set has Le2i-style ADL videos for measuring false alarms.
    tr = base[(base["dataset"] == "le2i") & (base["role"] == "train")]
    rng = np.random.RandomState(42)
    for _, g in tr.groupby("label"):
        ids = sorted(g["video_id"])
        rng.shuffle(ids)
        base.loc[base["video_id"].isin(ids[: round(len(ids) * LE2I_VAL_FRAC)]), "role"] = "val"
    ex = pd.read_csv(ROOT / "data" / "splits" / "extra_split.csv")
    ex["role"] = ex["split"]
    cols = ["video_id", "dataset", "role", "label", "gt_start", "gt_end"]
    return pd.concat([base[cols], ex[cols]], ignore_index=True)


# --------------------------------------------------------------- track -> grid
def track_segments(z):
    """Per track: resample keypoints/boxes to an exact 15 fps grid. Yields (tid, t, kpts(n,17,3), box(n,4))."""
    fps_src = float(z["fps_src"])
    for tid in np.unique(z["tid"]):
        m = z["tid"] == tid
        o = np.argsort(z["frame"][m])
        t = (z["frame"][m][o] - 1) / fps_src
        k, b = z["kpts"][m][o], z["box"][m][o]
        cuts = np.flatnonzero(np.diff(t) > MAX_GAP_S) + 1
        for s in np.split(np.arange(len(t)), cuts):
            if len(s) < 2 or t[s[-1]] - t[s[0]] < (T - 1) / FPS:
                continue
            grid = np.arange(t[s[0]], t[s[-1]] + 1e-6, 1 / FPS)
            kk = np.stack([np.stack([np.interp(grid, t[s], k[s, j, c]) for c in range(3)], -1)
                           for j in range(V)], 1)
            bb = np.stack([np.interp(grid, t[s], b[s, c]) for c in range(4)], -1)
            yield int(tid), grid, kk.astype(np.float32), bb.astype(np.float32)


def normalise(k, b):
    """k: (T,17,3) pixels, b: (T,4) -> (3,T,17): centred on mean mid-hip, scaled by body length."""
    k = k.copy()
    vis = k[..., 2] >= 0.2
    hip = k[:, [11, 12], :2]
    hv = vis[:, [11, 12]]
    centre = (hip * hv[..., None]).sum((0, 1)) / max(hv.sum(), 1) if hv.any() else \
        np.array([(b[:, 0] + b[:, 2]).mean() / 2, (b[:, 1] + b[:, 3]).mean() / 2])
    scale = np.median(np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]))  # ~body length in any pose
    k[..., :2] = (k[..., :2] - centre) / max(scale, 1.0)
    k[~vis, :2] = 0.0
    return k.transpose(2, 0, 1)  # (3, T, 17)


def windows_for_video(video_id, stride, with_tid=False):
    """Yields (window(3,T,17), t_start, t_end[, tid])."""
    z = np.load(TRACKS / f"{video_id}.npz")
    for tid, grid, k, b in track_segments(z):
        for i in range(0, len(grid) - T + 1, stride):
            w = (normalise(k[i:i + T], b[i:i + T]), grid[i], grid[i + T - 1])
            yield (*w, tid) if with_tid else w


def falling_track(video_id, onset):
    """Track id that actually falls: the largest torso-angle increase in [onset-0.5, onset+2] s."""
    from app2a_pose_kinematic import track_features

    z = np.load(TRACKS / f"{video_id}.npz")
    fps_src = float(z["fps_src"])
    best, best_tid = -np.inf, None
    for tid in np.unique(z["tid"]):
        m = z["tid"] == tid
        o = np.argsort(z["frame"][m])
        t = (z["frame"][m][o] - 1) / fps_src
        w = (t >= onset - 0.5) & (t <= onset + 2.0)
        if w.sum() < 3:
            continue
        ang = np.nan_to_num(track_features(t, z["kpts"][m][o])[0], nan=0.0)[w]
        change = ang.max() - ang[: max(1, len(ang) // 3)].min()
        if change > best:
            best, best_tid = change, int(tid)
    return best_tid


def fps_src_of(video_id):
    return float(np.load(TRACKS / f"{video_id}.npz")["fps_src"])


# ------------------------------------------------------------------------ build
def estimate_onset(video_id, min_change_deg=30.0):
    """Fall onset (s) for a video with only a video-level 'fall' label: on the longest
    track, the moment the torso tilts fastest (max angle increase over 0.5 s), minus
    0.25 s. Returns None if no clear tilt (< min_change_deg), so the video is skipped."""
    from app2a_pose_kinematic import load_track_feats

    tracks, _ = load_track_feats(video_id)
    if not tracks:
        return None
    t, (ang, _hip, _scale, _drop) = max(tracks, key=lambda tf: len(tf[0]))
    a = np.nan_to_num(ang, nan=0.0)
    j = np.searchsorted(t, t - 0.5, side="right") - 1
    ok = j >= 0
    change = np.full(len(t), -np.inf)
    change[ok] = a[ok] - a[j[ok]]
    i = int(np.argmax(change))
    if change[i] < min_change_deg:
        return None
    return max(float(t[j[i]]) + 0.1, 0.0)  # calibrated on Le2i TRAIN onsets (median error ~0)


def build() -> None:
    vids = video_table()
    vids = vids[vids["role"].isin(["train", "val"])]
    X, Y, meta = [], [], []
    skipped = n_pseudo = n_unlabelled = 0
    for v in vids.itertuples():
        if not (TRACKS / f"{v.video_id}.npz").exists():
            skipped += 1
            continue
        has_t = v.label == "fall" and not pd.isna(v.gt_start)
        fsrc = fps_src_of(v.video_id)
        onset = (v.gt_start - 1) / fsrc if has_t else None
        if v.label == "fall" and not has_t:
            # GMDCSA falls have only a video-level label. For TRAIN subjects, estimate the
            # onset from the keypoints; VAL-subject falls stay video-level only.
            onset = estimate_onset(v.video_id) if v.role == "train" else None
            if onset is None:
                n_unlabelled += 1
                continue
            n_pseudo += 1
        faller = falling_track(v.video_id, onset) if onset is not None else None
        for w, t0, t1, tid in windows_for_video(v.video_id, TRAIN_STRIDE, with_tid=True):
            if onset is None:
                y = 0
            elif t0 <= onset and t1 >= onset + ONSET_MARGIN_S:
                if tid != faller:
                    continue  # another track (bystander / false detection / ID switch) at the onset
                y = 1
            elif t1 < onset:
                y = 0
            else:
                continue  # straddles the edge or post-fall lying: excluded
            X.append(w), Y.append(y), meta.append((v.video_id, v.dataset, v.role, t0))
    X = np.stack(X).astype(np.float16)
    Y = np.array(Y, np.int8)
    m = pd.DataFrame(meta, columns=["video_id", "dataset", "role", "t0"])
    KP.mkdir(parents=True, exist_ok=True)
    np.save(KP / "windows_X.npy", X)
    np.save(KP / "windows_y.npy", Y)
    m.to_csv(KP / "windows_meta.csv", index=False)
    m["y"] = Y
    print(f"windows: {X.shape} ({X.nbytes / 2**20:.0f} MB), videos missing keypoints: {skipped}, "
          f"GMDCSA train falls with estimated onset: {n_pseudo}, falls without timing (skipped): {n_unlabelled}")
    print(m.groupby(["role", "dataset"])["y"].agg(["count", "sum"]).rename(columns={"sum": "falls"}))


# ----------------------------------------------------------------------- models
class GRUNet(nn.Module):
    def __init__(self, hidden=128, layers=2, drop=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(3 * V, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(drop))
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True, dropout=drop)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden, 1))

    def forward(self, x):  # x: (N,3,T,V)
        n, c, t, v = x.shape
        h, _ = self.gru(self.inp(x.permute(0, 2, 1, 3).reshape(n, t, c * v)))
        return self.head(h[:, -1]).squeeze(1)


def adjacency():
    A = np.eye(V, dtype=np.float32)
    for i, j in EDGES:
        A[i, j] = A[j, i] = 1
    d = A.sum(1) ** -0.5
    return torch.tensor(d[:, None] * A * d[None])


class STGCNBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, drop=0.2):
        super().__init__()
        self.register_buffer("A", adjacency())
        self.gcn = nn.Conv2d(cin, cout, 1)
        self.tcn = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.Conv2d(cout, cout, (9, 1), (stride, 1), (4, 0)),
                                 nn.BatchNorm2d(cout), nn.Dropout(drop))
        self.res = nn.Identity() if cin == cout and stride == 1 else \
            nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))
        self.relu = nn.ReLU()

    def forward(self, x):
        y = torch.einsum("nctv,vw->nctw", self.gcn(x), self.A)
        return self.relu(self.tcn(y) + self.res(x))


class STGCN(nn.Module):
    def __init__(self, drop=0.3):
        super().__init__()
        self.bn = nn.BatchNorm1d(3 * V)
        self.blocks = nn.Sequential(STGCNBlock(3, 32), STGCNBlock(32, 32), STGCNBlock(32, 64, 2),
                                    STGCNBlock(64, 64), STGCNBlock(64, 128, 2))
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(128, 1))

    def forward(self, x):
        n, c, t, v = x.shape
        x = self.bn(x.permute(0, 1, 3, 2).reshape(n, c * v, t)).reshape(n, c, v, t).permute(0, 1, 3, 2)
        return self.head(self.blocks(x).mean((2, 3))).squeeze(1)


ARCHS = {"gru": GRUNet, "stgcn": STGCN}


# ------------------------------------------------------------------ augmentation
def augment(x):
    """x: (N,3,T,V) torch on GPU. Random view/scale/rotation/flip/jitter, incl. camera-height squash."""
    n = x.shape[0]
    xy, conf = x[:, :2].clone(), x[:, 2:]
    vis = (conf > 0.2).float()
    flip = torch.rand(n, device=x.device) < 0.5
    xy[flip] = xy[flip][..., FLIP]
    xy[flip, 0] *= -1
    vis = torch.where(flip[:, None, None, None], vis[..., FLIP], vis)
    conf = torch.where(flip[:, None, None, None], conf[..., FLIP], conf)
    th = (torch.rand(n, device=x.device) - 0.5) * math.radians(30)   # +-15 deg roll
    sx = 0.8 + 0.4 * torch.rand(n, device=x.device)                  # 0.8-1.2 width
    sy = sx * (0.6 + 0.5 * torch.rand(n, device=x.device))            # squash/stretch height ~ camera elevation
    c, s = torch.cos(th), torch.sin(th)
    X, Y = xy[:, 0], xy[:, 1]
    X, Y = c[:, None, None] * X - s[:, None, None] * Y, s[:, None, None] * X + c[:, None, None] * Y
    X, Y = X * sx[:, None, None], Y * sy[:, None, None]
    xy = torch.stack([X, Y], 1) + 0.01 * torch.randn_like(xy)
    drop = (torch.rand_like(vis) < 0.05).float()                     # randomly hide 5% of joints
    vis = vis * (1 - drop)
    return torch.cat([xy * vis, conf * vis], 1)


# ------------------------------------------------------------------------ train
def predict_windows(model, X, bs=2048, device="cuda"):
    model.eval()
    out = []
    with torch.no_grad(), torch.amp.autocast("cuda"):
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(torch.as_tensor(X[i:i + bs], device=device).float())).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


def video_probs(model, video_id):
    """Sliding windows with stride 1 (every 1/15 s). Returns list of (t_end, prob) per track segment."""
    ws = list(windows_for_video(video_id, 1))
    if not ws:
        return []
    p = predict_windows(model, np.stack([w for w, _, _ in ws]))
    return [(t1, pi) for (_, _, t1), pi in zip(ws, p)]


class VideoBank:
    """Stride-1 windows of a set of videos, built once, so video-level metrics can be
    recomputed every epoch with a single batched forward pass."""

    def __init__(self, vids):
        self.vids, X, self.slices, self.t1 = vids, [], {}, {}
        n = 0
        for v in vids["video_id"]:
            ws = list(windows_for_video(v, 1))
            self.slices[v] = slice(n, n + len(ws))
            self.t1[v] = [t1 for _, _, t1 in ws]
            X += [w for w, _, _ in ws]
            n += len(ws)
        self.X = np.stack(X).astype(np.float16)

    def probs(self, model):
        p = predict_windows(model, self.X)
        return {v: list(zip(self.t1[v], p[s])) for v, s in self.slices.items()}


def video_alerts(probs, thr, k):
    """Alert at the first time `k` consecutive windows (per stream order) have prob >= thr."""
    alerts, run = [], 0
    last_t = None
    for t1, p in probs:
        if last_t is not None and t1 <= last_t:  # new track segment restarts the count
            run = 0
        last_t = t1
        run = run + 1 if p >= thr else 0
        if run == k:
            alerts.append(t1)
    return sorted(alerts)


def score_videos(vids, probs_by_vid, thr, k) -> pd.DataFrame:
    rows = []
    for v in vids.itertuples():
        fsrc = fps_src_of(v.video_id)
        al = video_alerts(probs_by_vid[v.video_id], thr, k)
        al_frames = [a * fsrc + 1 for a in al]
        if v.label != "fall":
            pred, correct, delay = bool(al), False, np.nan
        elif pd.isna(v.gt_start):  # GMDCSA: video-level label only
            pred, correct, delay = bool(al), bool(al), np.nan
        else:
            ok = [a for a in al_frames if a >= v.gt_start - EARLY_TOL_S * fsrc]
            pred, correct = bool(al), bool(ok)
            delay = (ok[0] - v.gt_start) / fsrc if ok else np.nan
        rows.append({"video_id": v.video_id, "dataset": v.dataset, "label": v.label, "pred": pred,
                     "correct": correct, "delay_s": delay})
    return pd.DataFrame(rows)


def tune_alert(vids, probs_by_vid):
    best = None
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        for k in [1, 3, 5, 8]:
            m = metrics(score_videos(vids, probs_by_vid, thr, k))
            key = (m["f1"], -m["adl_fp_rate"] if not np.isnan(m["adl_fp_rate"]) else 0)
            if best is None or key > best[0]:
                best = (key, thr, k, m)
    return best[1], best[2], best[3]


def train(arch: str, epochs=40, bs=256, lr=1e-3, seed=42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = np.load(KP / "windows_X.npy")
    Y = np.load(KP / "windows_y.npy").astype(np.float32)
    meta = pd.read_csv(KP / "windows_meta.csv")
    tr, va = (meta["role"] == "train").values, (meta["role"] == "val").values
    Xtr, Ytr = torch.tensor(X[tr]).cuda(), torch.tensor(Y[tr]).cuda()  # small enough to live on the GPU
    Xva, Yva = X[va], Y[va]
    model = ARCHS[arch]().cuda()
    pos_w = torch.tensor((1 - Ytr.mean()) / Ytr.mean().clamp(min=1e-3)).cuda()
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * math.ceil(tr.sum() / bs))
    scaler = torch.amp.GradScaler("cuda")
    print(f"[{arch}] train windows {tr.sum()} (falls {int(Ytr.sum())}), val windows {va.sum()} "
          f"(falls {int(Yva.sum())}), params {sum(p.numel() for p in model.parameters()) / 1e3:.0f}k")
    vids = video_table()
    vval = vids[(vids["role"] == "val") & np.array([(TRACKS / f"{v}.npz").exists() for v in vids["video_id"]])]
    bank = VideoBank(vval)
    print(f"  val videos {len(vval)} ({(vval.label == 'fall').sum()} fall / {(vval.label != 'fall').sum()} ADL), "
          f"{len(bank.X)} stride-1 windows")
    best_key, best, best_state, patience, bad = None, None, None, 12, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device="cuda")
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            with torch.amp.autocast("cuda"):
                loss = lossf(model(augment(Xtr[idx].float())), Ytr[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(idx)
        p = predict_windows(model, Xva)
        pred = p >= 0.5
        tp, fp, fn = (pred & (Yva == 1)).sum(), (pred & (Yva == 0)).sum(), (~pred & (Yva == 1)).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        # model selection = video-level F1 on VAL videos (alert threshold/k tuned on VAL as well)
        thr, k, m = tune_alert(vval, bank.probs(model))
        key = (m["f1"], -m["adl_fp_rate"])
        print(f"  ep {ep + 1:2d} loss {tot / len(perm):.4f}  win F1 {f1:.3f} | VAL video F1 {m['f1']:.3f} "
              f"(TP {m['TP']} FN {m['FN']} FP {m['FP']}, ADL FP {m['adl_fp_rate']:.2f}) thr={thr} k={k}", flush=True)
        if best_key is None or key > best_key:
            best_key, best, bad = key, (thr, k, m, f1), 0
            best_state = {kk: vv.detach().clone() for kk, vv in model.state_dict().items()}
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({"arch": arch, "state": best_state, "thr": thr, "k": k, "val_window_f1": f1,
                        "val_video": m, "epoch": ep + 1}, MODEL_DIR / f"app2b_{arch}.pt")
        else:
            bad += 1
            if bad >= patience:
                print("  early stop")
                break
    thr, k, m, f1 = best
    print(f"[{arch}] best epoch -> VAL video-level thr={thr} k={k}: {m}")


# ------------------------------------------------------------------------- eval
def load_model(arch):
    ck = torch.load(MODEL_DIR / f"app2b_{arch}.pt", map_location="cuda", weights_only=False)
    model = ARCHS[ck["arch"]]().cuda()
    model.load_state_dict(ck["state"])
    return model.eval(), ck


def evaluate() -> None:
    cks = {a: torch.load(MODEL_DIR / f"app2b_{a}.pt", weights_only=False) for a in ARCHS
           if (MODEL_DIR / f"app2b_{a}.pt").exists()}
    arch = max(cks, key=lambda a: (cks[a]["val_video"]["f1"], cks[a]["val_window_f1"]))
    print("val (model selection):", {a: (c["val_video"]["f1"], round(c["val_window_f1"], 3)) for a, c in cks.items()},
          "-> using", arch)
    model, ck = load_model(arch)
    vids = video_table()
    test = vids[(vids["role"] == "test") & np.array([(TRACKS / f"{v}.npz").exists() for v in vids["video_id"]])]
    t = time.perf_counter()
    probs = {v: video_probs(model, v) for v in test["video_id"]}
    df = score_videos(test, probs, ck["thr"], ck["k"])
    df["model"] = f"app2b_{arch}"
    rows = [{"model": f"app2b_{arch}", "eval_set": n, **metrics(s), "thr": ck["thr"], "k": ck["k"]}
            for n, s in [("le2i_test", df[df.dataset == "le2i"]), ("urfd", df[df.dataset == "urfd"]), ("all_test", df)]]
    # classifier latency for one window (the pose model cost is shared with 2A)
    x = torch.zeros(1, 3, T, V, device="cuda")
    with torch.no_grad():
        for _ in range(20):
            model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            model(x)
        torch.cuda.synchronize()
    for r in rows:
        r["classifier_ms"] = round((time.perf_counter() - t0) / 200 * 1000, 3)
    s = pd.DataFrame(rows)
    s.to_csv(ROOT / "results" / "app2b_summary.csv", index=False)
    df.to_csv(ROOT / "results" / "app2b_per_video.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train", "eval"])
    ap.add_argument("--arch", choices=list(ARCHS), default="gru")
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"build": build, "train": lambda: train(a.arch, a.epochs), "eval": evaluate}[a.cmd]()
