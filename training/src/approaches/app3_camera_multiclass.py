"""Approach 3: camera-angle-specific multi-class pose models + fall state machine.

Two INDEPENDENT models (user choice), same architecture family as 2B (GRU / ST-GCN on
(3, 30, 17) keypoint windows at 15 fps), each trained only on its own camera group:
    high : Le2i (incl. Lecture_room/Office), MCF, CAUCAFall        -> test: Le2i test (26)
    eye  : GMDCSA-24, NTU RGB+D 60 (2D HRNet), UP-Fall (if present) -> test: URFD cam0 (70)
Classes (OmniFall's 16 dense labels merged to 9):
    normal(walk/standing/other/jump/crawl) fall fallen sit_down sitting lie_down lying stand_up crouch
Alarm = state machine on per-track class probabilities (tuned on the group's VAL split only):
    suspect : P(fall) >= thr_fall for k consecutive steps
    confirm : within `confirm_s` after the suspect, mean P(fallen)+P(lying) over 1 s >= thr_down
              (confirm=None -> alarm at the suspect). lie_down -> lying without a fall never alarms.
Test sets are touched only by `eval`.

    python src/approaches/app3_camera_multiclass.py build --group high|eye
    python src/approaches/app3_camera_multiclass.py train --group high --arch gru|stgcn
    python src/approaches/app3_camera_multiclass.py eval  --group high
"""
import argparse
import itertools
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "approaches"))
from app1_bbox_tracker import EARLY_TOL_S, metrics  # noqa: E402
from app2b_pose_stgcn import (FPS, GRUNet, POSE_TAG, STGCN, T, TRACKS, augment, estimate_onset, normalise,  # noqa: E402
                              track_segments, video_table)

OMNI = ROOT / "data" / "raw" / "omnifall" / "labels"
SUF = f"_{POSE_TAG}" if POSE_TAG else ""  # FALL_POSE=y26 -> separate windows / models / results
KP = ROOT / "data" / "processed" / "keypoints_npy" / f"app3{SUF}"
MODEL_DIR = ROOT / "models" / "trained"
CLASSES = ["normal", "fall", "fallen", "sit_down", "sitting", "lie_down", "lying", "stand_up", "crouch"]
C = len(CLASSES)
FALL, FALLEN, LYING, STAND_UP = 1, 2, 6, 7
# OmniFall id -> our class
OMNI_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 0, 9: 0, 10: 8, 11: 8, 12: 8, 13: 8, 14: 0, 15: 0}
GROUP_DATASETS = {"high": ["le2i", "mcf", "caucafall"], "eye": ["gmdcsa24", "ntu", "upfall", "urfd"]}
TRAIN_STRIDE = 3
FALL_WIN_S, FALL_MIN_OVERLAP_S = 0.6, 0.2
# Options (set from the CLI). Only used in FALL_POSE mode: URFD is split by sequence (urfd_split.csv)
# instead of being test-only; eye VAL excludes NTU so with/without-NTU models are compared on the same videos.
OPT = {"no_ntu": False, "cam1": False}
URFD_LAB = ROOT / "data" / "raw" / "urfd" / "labels"


def run_name(group):
    return group + ("_nontu" if group == "eye" and OPT["no_ntu"] else "") + ("_cam1" if OPT["cam1"] else "")


def urfd_segments():
    """URFD per-frame labels (-1 upright, 0 transition, 1 lying; 30 fps) -> {seq: [(start_s, end_s, cls)]}.
    fall seqs: upright->normal, transition->fall, lying->fallen.
    ADL seqs : upright->normal, transition before lying->lie_down, lying->lying, transition after->stand_up."""
    out = {}
    for f in ("urfall-cam0-falls.csv", "urfall-cam0-adls.csv"):
        d = pd.read_csv(URFD_LAB / f, header=None)
        for seq, g in d.groupby(0):
            fr, lab = g[1].to_numpy(), g[2].to_numpy()
            is_fall = seq.startswith("fall")
            segs, seen_lying = [], False
            for i in range(len(fr)):
                l = lab[i]
                if l == -1:
                    c = 0
                elif l == 1:
                    c, seen_lying = (FALLEN if is_fall else LYING), True
                else:
                    c = FALL if is_fall else (STAND_UP if seen_lying else 5)
                t0, t1 = (fr[i] - 1) / 30.0, fr[i] / 30.0
                if segs and segs[-1][2] == c and abs(segs[-1][1] - t0) < 1e-6:
                    segs[-1] = (segs[-1][0], t1, c)
                else:
                    segs.append((t0, t1, c))
            out[seq] = segs
    return out


# ------------------------------------------------------------------ labels
def _omni(name):
    d = pd.read_csv(OMNI / name)
    d["cls"] = d["label"].map(OMNI_MAP)
    return {p: list(zip(g["start"], g["end"], g["cls"])) for p, g in d.groupby("path")}


def _cauca_path(vid):
    s, act = re.match(r"cauca_s(\d+)_(.+)", vid).groups()
    s = int(s)
    m = {"fall_backwards": f"backwards/FallBackwardsS{s}", "fall_forward": f"forward/FallForwardS{s}",
         "fall_left": f"side/FallLeftS{s}", "fall_right": f"side/FallRightS{s}",
         "fall_sitting": f"side/FallSittingS{s}", "hop": f"adl/HopS{s}", "kneel": f"adl/KneelS{s}",
         "pick_up_object": f"adl/PickupobjectS{s}", "sit_down": f"adl/SitDownS{s}", "walk": f"adl/WalkS{s}"}
    return m.get(act)


def ntu_segments(vid, action, n_frames):
    end = n_frames / 30.0
    if action == 43:
        onset = estimate_onset(vid)
        if onset is None:
            return None
        return [(0.0, onset, 0), (onset, onset + 1.0, FALL), (onset + 1.0, end, FALLEN)]
    return [(0.0, end, {8: 3, 9: STAND_UP}.get(action, 0))]


def registry() -> pd.DataFrame:
    """All usable videos: video_id, dataset, group, role, label (fall/adl), gt_start_s, segments."""
    rows = []
    base = video_table()  # Le2i train/val/test + URFD test + extra (MCF/CAUCA/GMDCSA) roles
    le2i_o, mcf_o, cau_o, gm_o = _omni("le2i.csv"), _omni("mcfd.csv"), _omni("caucafall.csv"), _omni("GMDCSA24.csv")
    fps_le2i = {}
    for v in base.itertuples():
        seg, path = None, None
        if v.dataset == "le2i":
            sc, n = re.match(r"le2i_(.+)_(\d+)$", v.video_id).groups()
            path = f"{sc}/video_{int(n)}"
            seg = le2i_o.get(path)
        elif v.dataset == "mcf":
            c, cam = re.match(r"mcf_c(\d+)_cam(\d+)", v.video_id).groups()
            seg = mcf_o.get(f"chute{int(c):02d}/cam{cam}")
        elif v.dataset == "caucafall":
            seg = cau_o.get(_cauca_path(v.video_id))
        elif v.dataset == "gmdcsa24":
            s, kind, n = re.match(r"gmdcsa_s(\d+)_(adl|fall)_(\d+)", v.video_id).groups()
            seg = gm_o.get(f"Subject_{s}/{'ADL' if kind == 'adl' else 'Fall'}/{n}")
        gt = None
        if v.dataset in ("le2i", "urfd") and v.label == "fall" and not pd.isna(v.gt_start):
            z = TRACKS / f"{v.video_id}.npz"
            fsrc = float(np.load(z)["fps_src"]) if z.exists() else 25.0
            gt = (v.gt_start - 1) / fsrc
        elif seg:
            fs = [s for s, e, c in seg if c == FALL]
            gt = min(fs) if fs else None
        label = v.label if v.dataset in ("le2i", "urfd") else ("fall" if gt is not None else "adl")
        rows.append(dict(video_id=v.video_id, dataset=v.dataset, role=v.role, label=label, gt_start_s=gt,
                         segments=seg))
    # Le2i Lecture_room / Office (no original labels, OmniFall has them) -> train only
    sp = pd.read_csv(ROOT / "data" / "splits" / "le2i_split.csv")
    for v in sp[sp.split == "unlabeled"].itertuples():
        sc, n = re.match(r"le2i_(.+)_(\d+)$", v.video_id).groups()
        seg = le2i_o.get(f"{sc}/video_{int(n)}")
        if seg:
            fs = [s for s, e, c in seg if c == FALL]
            rows.append(dict(video_id=v.video_id, dataset="le2i", role="train", label="fall" if fs else "adl",
                             gt_start_s=min(fs) if fs else None, segments=seg))
    # NTU RGB+D 60 (official cross-subject split)
    ntu = ROOT / "data" / "splits" / "ntu_split.csv"
    if ntu.exists():
        for v in pd.read_csv(ntu).itertuples():
            rows.append(dict(video_id=v.video_id, dataset="ntu", role=v.split, label="fall" if v.action == 43 else "adl",
                             gt_start_s=None, segments=("ntu", int(v.action), int(v.frames))))
    # UP-Fall (OmniFall labels; subjects 15-17 -> val)
    up_o = _omni("up_fall.csv")
    for z in sorted(TRACKS.glob("upfall_*.npz")):
        s, a, t, c = map(int, re.match(r"upfall_s(\d+)_a(\d+)_t(\d+)_c(\d+)", z.stem).groups())
        seg = up_o.get(f"Subject{s}/Activity{a}/Trial{t}/Subject{s}Activity{a}Trial{t}Camera{c}")
        if seg:
            fs = [x for x, e, k in seg if k == FALL]
            rows.append(dict(video_id=z.stem, dataset="upfall", role="val" if s >= 15 else "train",
                             label="fall" if fs else "adl", gt_start_s=min(fs) if fs else None, segments=seg))
    if POSE_TAG:
        sp = pd.read_csv(ROOT / "data" / "splits" / "urfd_split.csv").set_index("video_id")
        us = urfd_segments()
        for r in rows:
            if r["dataset"] == "urfd":
                r["role"] = sp.loc[r["video_id"], "role"]
                r["segments"] = us.get(sp.loc[r["video_id"], "seq"])
        if OPT["cam1"]:  # ceiling view of the same falls; same role as its cam0 sequence
            for r in [r for r in rows if r["dataset"] == "urfd" and r["label"] == "fall" and r["role"] != "test"]:
                rows.append(dict(r, video_id=r["video_id"] + "_cam1"))
    df = pd.DataFrame(rows)
    if OPT["no_ntu"]:
        df = df[df.dataset != "ntu"]
    df["group"] = df["dataset"].map({d: g for g, ds in GROUP_DATASETS.items() for d in ds})
    df = df[[(TRACKS / f"{v}.npz").exists() for v in df["video_id"]]]
    return df.reset_index(drop=True)


def resolve_segments(v):
    seg = v.segments
    if isinstance(seg, tuple) and seg and seg[0] == "ntu":
        seg = ntu_segments(v.video_id, seg[1], seg[2])
        return seg
    return seg


def window_label(seg, t1):
    for s, e, c in seg:  # a fall overlapping the last 0.6 s dominates
        if c == FALL and min(e, t1) - max(s, t1 - FALL_WIN_S) >= min(FALL_MIN_OVERLAP_S, e - s):
            return FALL
    for s, e, c in seg:
        if s <= t1 < e:
            return c
    return -1


def main_track(z):
    tids, counts = np.unique(z["tid"], return_counts=True)
    return int(tids[np.argmax(counts)])


# ------------------------------------------------------------------ build
def build(group):
    reg = registry()
    reg = reg[(reg.group == group) & reg.role.isin(["train", "val"])]
    X, Y, meta = [], [], []
    skipped = 0
    for v in reg.itertuples():
        seg = resolve_segments(v)
        if not seg:
            skipped += 1
            continue
        z = np.load(TRACKS / f"{v.video_id}.npz")
        mt = main_track(z)
        for tid, grid, kk, bb in track_segments(z):
            if tid != mt:
                continue
            for i in range(0, len(grid) - T + 1, TRAIN_STRIDE):
                y = window_label(seg, grid[i + T - 1])
                if y < 0:
                    continue
                X.append(normalise(kk[i:i + T], bb[i:i + T]))
                Y.append(y)
                meta.append((v.video_id, v.dataset, v.role))
    X = np.stack(X).astype(np.float16)
    Y = np.array(Y, np.int8)
    m = pd.DataFrame(meta, columns=["video_id", "dataset", "role"])
    KP.mkdir(parents=True, exist_ok=True)
    np.save(KP / f"{run_name(group)}_X.npy", X)
    np.save(KP / f"{run_name(group)}_y.npy", Y)
    m.to_csv(KP / f"{run_name(group)}_meta.csv", index=False)
    m["cls"] = [CLASSES[i] for i in Y]
    print(f"[{run_name(group)}] windows {X.shape} ({X.nbytes / 2 ** 20:.0f} MB), videos without labels skipped: {skipped}")
    print(pd.crosstab([m.role, m.dataset], m.cls).to_string())


# ------------------------------------------------------------------ models
class GRUc(GRUNet):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, C))


class STGCNc(STGCN):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, C))


ARCHS = {"gru": GRUc, "stgcn": STGCNc}


@torch.no_grad()
def predict(model, X, bs=4096):
    model.eval()
    out = []
    with torch.amp.autocast("cuda"):
        for i in range(0, len(X), bs):
            out.append(torch.softmax(model(torch.as_tensor(X[i:i + bs], device="cuda").float()).float(), 1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, C), np.float32)


class Bank:
    """Stride-1 windows of ALL tracks of a set of videos (as at inference time)."""

    def __init__(self, vids):
        self.vids = vids
        X, self.parts = [], {}
        n = 0
        for v in vids["video_id"]:
            z = np.load(TRACKS / f"{v}.npz")
            segs = []
            for tid, grid, kk, bb in track_segments(z):
                k = len(grid) - T + 1
                if k <= 0:
                    continue
                X += [normalise(kk[i:i + T], bb[i:i + T]) for i in range(k)]
                segs.append((grid[T - 1:], slice(n, n + k)))
                n += k
            self.parts[v] = segs
        self.X = np.stack(X).astype(np.float16) if X else np.zeros((0, 3, T, 17), np.float16)

    def probs(self, model):
        P = predict(model, self.X)
        return {v: [(t, P[s]) for t, s in segs] for v, segs in self.parts.items()}


# ------------------------------------------------------------------ state machine
SM_GRID = dict(thr_fall=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8], k=[1, 3, 5],
               confirm=[None, (2.0, 0.4), (3.0, 0.3), (3.0, 0.5)])


def alarms(t, P, thr_fall, k, confirm):
    """t (n,), P (n, C) for one track segment -> list of alarm times."""
    hit = P[:, FALL] >= thr_fall
    run = np.zeros(len(hit), int)
    c = 0
    for i, h in enumerate(hit):
        c = c + 1 if h else 0
        run[i] = c
    sus = np.flatnonzero(run == k)
    if confirm is None:
        return t[sus].tolist()
    win_s, thr_down = confirm
    down = P[:, FALLEN] + P[:, LYING]
    cs = np.concatenate([[0], np.cumsum(down)])
    w = int(FPS)  # 1 s rolling mean
    idx = np.arange(len(down))
    roll = (cs[idx + 1] - cs[np.maximum(idx + 1 - w, 0)]) / np.minimum(idx + 1, w)
    out = []
    for i in sus:
        j = np.flatnonzero((t >= t[i]) & (t <= t[i] + win_s) & (roll >= thr_down))
        if len(j):
            out.append(float(t[j[0]]))
    return out


def score(vids, probs, p):
    rows = []
    for v in vids.itertuples():
        al = sorted(a for t, P in probs[v.video_id] for a in alarms(t, P, **p))
        if v.label != "fall":
            pred, correct, delay = bool(al), False, np.nan
        elif v.gt_start_s is None or pd.isna(v.gt_start_s):
            pred, correct, delay = bool(al), bool(al), np.nan
        else:
            ok = [a for a in al if a >= v.gt_start_s - EARLY_TOL_S]
            pred, correct = bool(al), bool(ok)
            delay = ok[0] - v.gt_start_s if ok else np.nan
        rows.append(dict(video_id=v.video_id, dataset=v.dataset, label=v.label, pred=pred, correct=correct,
                         delay_s=delay))
    return pd.DataFrame(rows)


def tune_sm(vids, probs):
    best = None
    for combo in itertools.product(*SM_GRID.values()):
        p = dict(zip(SM_GRID, combo))
        m = metrics(score(vids, probs, p))
        key = (m["f1"], -m["adl_fp_rate"] if not np.isnan(m["adl_fp_rate"]) else 0)
        if best is None or key > best[0]:
            best = (key, p, m)
    return best[1], best[2]


# ------------------------------------------------------------------ train
def train(group, arch, epochs=40, bs=256, lr=1e-3, seed=42, patience=10):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = np.load(KP / f"{run_name(group)}_X.npy")
    Y = np.load(KP / f"{run_name(group)}_y.npy").astype(np.int64)
    meta = pd.read_csv(KP / f"{run_name(group)}_meta.csv")
    tr = (meta.role == "train").values
    Xtr, Ytr = torch.tensor(X[tr]).cuda(), torch.tensor(Y[tr]).cuda()
    freq = np.bincount(Y[tr], minlength=C).astype(float) + 1
    w = (freq.sum() / freq) ** 0.5
    w = torch.tensor(w / w.mean(), dtype=torch.float32).cuda()
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    model = ARCHS[arch]().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * math.ceil(tr.sum() / bs))
    scaler = torch.amp.GradScaler("cuda")
    reg = registry()
    vval = reg[(reg.group == group) & (reg.role == "val")]
    if POSE_TAG:
        vval = vval[vval.dataset != "ntu"]
    bank = Bank(vval)
    print(f"[{group}/{arch}] train windows {tr.sum()} per class {np.bincount(Y[tr], minlength=C).tolist()}, "
          f"val videos {len(vval)} ({(vval.label == 'fall').sum()} fall), {len(bank.X)} stride-1 windows", flush=True)
    best_key, bad = None, 0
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
        Pv = predict(model, X[~tr])
        acc = float((Pv.argmax(1) == Y[~tr]).mean())
        p, m = tune_sm(vval, bank.probs(model))
        key = (m["f1"], -m["adl_fp_rate"])
        print(f"  ep {ep + 1:2d} loss {tot / len(perm):.3f} val win-acc {acc:.3f} | VAL video F1 {m['f1']:.3f} "
              f"(TP {m['TP']} FN {m['FN']} FP {m['FP']}, ADL FP {m['adl_fp_rate']:.2f}) {p}", flush=True)
        if best_key is None or key > best_key:
            best_key, bad = key, 0
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({"arch": arch, "group": group, "classes": CLASSES, "sm": p, "val_video": m, "val_win_acc": acc,
                        "epoch": ep + 1, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}},
                       MODEL_DIR / f"app3_{run_name(group)}_{arch}{SUF}.pt")
        else:
            bad += 1
            if bad >= patience:
                print("  early stop")
                break
    ck = torch.load(MODEL_DIR / f"app3_{run_name(group)}_{arch}{SUF}.pt", weights_only=False)
    print(f"[{group}/{arch}] best epoch {ck['epoch']}: VAL {ck['val_video']} sm={ck['sm']}")


def load(group, arch=None):
    f = lambda a: MODEL_DIR / f"app3_{run_name(group)}_{a}{SUF}.pt"  # noqa: E731
    cks = {a: f(a) for a in ARCHS if f(a).exists()}
    if arch is None:
        arch = max(cks, key=lambda a: (lambda c: (c["val_video"]["f1"], -c["val_video"]["adl_fp_rate"]))(
            torch.load(cks[a], weights_only=False)))
    ck = torch.load(cks[arch], map_location="cuda", weights_only=False)
    model = ARCHS[arch]().cuda()
    model.load_state_dict(ck["state"])
    return model.eval(), ck


def evaluate(group):
    model, ck = load(group)
    reg = registry()
    test = reg[(reg.group == group) & (reg.role == "test")]
    probs = Bank(test).probs(model)
    df = score(test, probs, ck["sm"])
    rows = [{"model": f"app3_{run_name(group)}_{ck['arch']}{SUF}", "eval_set": n, **metrics(s), "sm": json.dumps(ck["sm"])}
            for n, s in df.groupby("dataset")]
    out = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    out.to_csv(ROOT / "results" / f"app3_{run_name(group)}{SUF}_summary.csv", index=False)
    df.to_csv(ROOT / "results" / f"app3_{run_name(group)}{SUF}_per_video.csv", index=False)
    with open(ROOT / "results" / f"app3_{run_name(group)}{SUF}_probs.json", "w") as f:  # for fusion / analysis
        json.dump({v: [(t.tolist(), P.round(4).tolist()) for t, P in segs] for v, segs in probs.items()}, f)
    print(f"val selection: arch={ck['arch']} epoch={ck['epoch']} VAL F1={ck['val_video']['f1']} sm={ck['sm']}")
    print(out.drop(columns=["sm"]).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train", "eval", "registry"])
    ap.add_argument("--group", choices=["high", "eye"], required=True)
    ap.add_argument("--arch", choices=list(ARCHS), default="gru")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--no-ntu", action="store_true", help="eye group without NTU60 (FALL_POSE mode)")
    ap.add_argument("--cam1", action="store_true", help="add URFD cam1 (ceiling) falls to train/val (FALL_POSE mode)")
    a = ap.parse_args()
    OPT.update(no_ntu=a.no_ntu, cam1=a.cam1)
    if a.cmd == "registry":
        r = registry()
        r = r[r.group == a.group]
        print(r.groupby(["dataset", "role", "label"]).size().to_string())
        print("missing segments:", r.segments.isna().sum())
    else:
        {"build": lambda: build(a.group), "train": lambda: train(a.group, a.arch, a.epochs),
         "eval": lambda: evaluate(a.group)}[a.cmd]()
