"""Approach 2A: yolov8n-pose keypoints + kinematic rules (no training).

Per track (keypoints cached by src/data_prep/extract_skeletons.py at 15 fps):
    torso angle  : mid-hip -> mid-shoulder vs. vertical (0 = upright, 90 = horizontal)
    body scale   : median torso length over the previous 2 s (shrinks when lying, so use past)
    hip drop     : downward hip motion over 0.5 s / body scale
    stillness    : hip-centre displacement range over the lying window / body scale
Alert when the torso stays >= angle_thr for persist_s, optionally preceded by a hip
drop >= drop_thr (within 2 s before the lying run) and with stillness <= still_thr.

    python src/approaches/app2a_pose_kinematic.py tune    # Le2i TRAIN only
    python src/approaches/app2a_pose_kinematic.py eval    # Le2i TEST + URFD -> results/app2a_*.csv
"""
import argparse
import itertools
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "approaches"))
from app1_bbox_tracker import EARLY_TOL_S, load_videos, metrics  # noqa: E402  (same scoring as App 1)

TRACKS = ROOT / "data" / "processed" / "keypoints_npy" / "tracks"
RULES_FILE = ROOT / "configs" / "app2a_rules.json"
OUT = ROOT / "results" / "app2a"
L_SH, R_SH, L_HIP, R_HIP = 5, 6, 11, 12
KP_CONF = 0.3


@dataclass(frozen=True)
class Rules:
    angle_thr: float = 55.0   # degrees from vertical
    persist_s: float = 1.0    # lying must last this long
    drop_thr: float = 0.0     # hip drop in body-lengths per 0.5 s (0 = off)
    still_thr: float = 0.0    # max hip movement while lying, body-lengths (0 = off)
    max_gap_s: float = 0.5    # missed frames tolerated inside a lying run


def _mid(k, a, b):
    """Midpoint of two keypoints, falling back to whichever is visible."""
    va, vb = k[:, a, 2] >= KP_CONF, k[:, b, 2] >= KP_CONF
    p = np.full((len(k), 2), np.nan, np.float32)
    both, oa, ob = va & vb, va & ~vb, vb & ~va
    p[both] = (k[both, a, :2] + k[both, b, :2]) / 2
    p[oa], p[ob] = k[oa, a, :2], k[ob, b, :2]
    return p


def track_features(t, k):
    """t: (N,) seconds, k: (N,17,3) for one track sorted by time."""
    sh, hip = _mid(k, L_SH, R_SH), _mid(k, L_HIP, R_HIP)
    v = sh - hip
    ang = np.degrees(np.arctan2(np.abs(v[:, 0]), -v[:, 1]))  # image y points down
    length = np.hypot(v[:, 0], v[:, 1])
    scale = np.full(len(t), np.nan, np.float32)
    for i in range(len(t)):  # median torso length over the previous 2 s (incl. now)
        w = length[(t >= t[i] - 2.0) & (t <= t[i])]
        w = w[~np.isnan(w)]
        scale[i] = np.median(w) if len(w) else np.nan
    j = np.searchsorted(t, t - 0.5, side="right") - 1
    drop = np.full(len(t), np.nan, np.float32)
    ok = j >= 0
    drop[ok] = (hip[ok, 1] - hip[j[ok], 1]) / np.maximum(scale[j[ok]], 1)
    return ang, hip, scale, drop


def track_alerts(t, feats, p: Rules) -> list:
    ang, hip, scale, drop = feats
    lying = np.nan_to_num(ang, nan=0) >= p.angle_thr
    if not lying.any():
        return []
    idx = np.flatnonzero(lying)
    breaks = np.flatnonzero(np.diff(t[idx]) > p.max_gap_s) + 1
    alerts = []
    for run in np.split(idx, breaks):
        t0 = t[run[0]]
        reached = run[t[run] - t0 >= p.persist_s - 1e-6]
        for a in reached:  # first moment in the run where all conditions hold
            if p.drop_thr > 0:
                w = (t >= t0 - 2.0) & (t <= t[a])
                if not (np.nan_to_num(drop[w], nan=0) >= p.drop_thr).any():
                    break  # no drop before this run -> the run can't alert
            if p.still_thr > 0:
                w = (t >= t[a] - p.persist_s) & (t <= t[a]) & lying
                h, s = hip[w], np.nanmedian(scale[w]) if w.any() else np.nan
                h = h[~np.isnan(h).any(1)]
                if len(h) < 2 or np.isnan(s) or np.ptp(h, axis=0).max() / max(s, 1) > p.still_thr:
                    continue
            alerts.append(float(t[a]))
            break
    return alerts


def load_track_feats(video_id):
    z = np.load(TRACKS / f"{video_id}.npz")
    fps_src = float(z["fps_src"])
    out = []
    for tid in np.unique(z["tid"]):
        m = z["tid"] == tid
        o = np.argsort(z["frame"][m])
        fr = z["frame"][m][o]
        t = (fr - 1) / fps_src
        if len(t) >= 3:
            out.append((t, track_features(t, z["kpts"][m][o])))
    return out, fps_src


def run_rules(vids, p: Rules, cache) -> pd.DataFrame:
    rows = []
    for v in vids.itertuples():
        tracks, fps_src = cache[v.video_id]
        al = sorted(a for t, f in tracks for a in track_alerts(t, f, p))
        al_frames = [a * fps_src + 1 for a in al]
        if v.label != "fall":
            pred, correct, delay = bool(al), False, np.nan
        else:
            ok = [a for a in al_frames if a >= v.gt_start - EARLY_TOL_S * fps_src]
            pred, correct = bool(al), bool(ok)
            delay = (ok[0] - v.gt_start) / fps_src if ok else np.nan
        rows.append({"video_id": v.video_id, "dataset": v.dataset, "split": v.split, "label": v.label,
                     "pred": pred, "correct": correct, "delay_s": delay,
                     "first_alert_frame": al_frames[0] if al_frames else np.nan})
    return pd.DataFrame(rows)


GRID = {
    "angle_thr": [40, 50, 55, 60, 65, 70, 75, 80],
    "persist_s": [0.0, 0.15, 0.3, 0.6, 1.0, 1.5],
    "drop_thr": [0.0, 0.2, 0.4, 0.7],
    "still_thr": [0.0, 0.3, 0.6],
    "max_gap_s": [0.3, 0.5, 1.0],
}


def tune() -> Rules:
    vids = load_videos(("train",))
    vids = vids[vids["dataset"] == "le2i"]
    cache = {v: load_track_feats(v) for v in vids["video_id"]}
    res = []
    for combo in itertools.product(*GRID.values()):
        p = Rules(**dict(zip(GRID, combo)))
        res.append({**asdict(p), **metrics(run_rules(vids, p, cache))})
    res = pd.DataFrame(res).sort_values(["f1", "adl_fp_rate", "mean_delay_s"], ascending=[False, True, True])
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "tune.csv", index=False)
    best = Rules(**{k: float(res.iloc[0][k]) for k in GRID})
    RULES_FILE.write_text(json.dumps(asdict(best), indent=2))
    print(f"{len(res)} rule sets on {len(vids)} Le2i TRAIN videos. Top 5:")
    print(res.head(5).to_string(index=False))
    return best


def evaluate() -> None:
    p = Rules(**json.loads(RULES_FILE.read_text()))
    test = load_videos(("test",))
    test = test[[(TRACKS / f"{v}.npz").exists() for v in test["video_id"]]]
    cache = {v: load_track_feats(v) for v in test["video_id"]}
    df = run_rules(test, p, cache)
    summ = [{"model": "app2a", "eval_set": n, **metrics(s), "rules": json.dumps(asdict(p))}
            for n, s in [("le2i_test", df[df.dataset == "le2i"]), ("urfd", df[df.dataset == "urfd"]), ("all_test", df)]
            if len(s)]
    s = pd.DataFrame(summ)
    s.to_csv(ROOT / "results" / "app2a_summary.csv", index=False)
    df.to_csv(ROOT / "results" / "app2a_per_video.csv", index=False)
    print(s.drop(columns=["rules"]).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "eval"])
    a = ap.parse_args()
    {"tune": tune, "eval": evaluate}[a.cmd]()
