"""Eye-level system = App 1 (HF YOLO fall detector + box rules) fused with the App 3 eye model.

Rule (tuned on eye VAL videos only: GMDCSA val subject, UP-Fall val subjects and URFD val sequences when present):
    an App 1 alarm at time a is kept if the App 3 eye model's P(fall) on any track reaches
    `veto_thr` within [a - win_s, a + 1 s]  (veto_thr = 0 -> plain App 1);
    optionally the App 3 model alone also alarms when P(fall) >= `solo_thr` for k=1 step.
Test (URFD cam0) is evaluated once with the selected rule.

    python src/approaches/app3_eye_fusion.py extract   # App 1 boxes for eye VAL videos (GPU)
    python src/approaches/app3_eye_fusion.py run       # tune on VAL, evaluate on URFD
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "approaches"))
from app1_bbox_tracker import (CACHE, EARLY_TOL_S, MODELS, Rules, batched_tracks, fall_class_ids,  # noqa: E402
                               iter_frames, metrics, video_alerts)
import app3_camera_multiclass as a3  # noqa: E402

RULES1 = Rules(**json.loads((ROOT / "configs" / "app1_rules_hf.json").read_text()))
GRID = dict(veto_thr=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], win_s=[2.0, 3.0, 4.0], solo_thr=[None, 0.8, 0.9])


def sources():
    ex = pd.read_csv(ROOT / "data" / "splits" / "extra_split.csv").set_index("video_id")["source"].to_dict()
    up = ROOT / "data" / "raw" / "upfall"
    for z in a3.TRACKS.glob("upfall_*.npz"):
        s, a, t, c = z.stem.split("_")[1:]
        ex[z.stem] = str(up / f"Subject{int(s[1:])}" / f"Activity{int(a[1:])}" / f"Trial{int(t[1:])}" / f"Camera{int(c[1:])}")
    return ex


def eye_val():
    reg = a3.registry()
    return reg[(reg.group == "eye") & (reg.role == "val") & reg.dataset.isin(["gmdcsa24", "upfall", "urfd"])]


def extract():
    from ultralytics import YOLO
    model = YOLO(str(MODELS["hf"]))
    out = CACHE / "hf"
    src = sources()
    for v in eye_val().itertuples():
        f = out / f"{v.video_id}.npz"
        if f.exists():
            continue
        frames, fps = iter_frames(ROOT / src[v.video_id])
        if v.dataset == "upfall":
            fps = float(np.load(a3.TRACKS / f"{v.video_id}.npz")["fps_src"])
        rows, n = [], 0
        for k, tracks in enumerate(batched_tracks(model, frames, fps)):
            n += 1
            for x1, y1, x2, y2, tid, score, c, _ in tracks:
                rows.append([k + 1, tid, c, score, x1, y1, x2, y2])
        np.savez_compressed(f, det=np.array(rows, np.float32).reshape(-1, 8), fps=fps, n_frames=n)
        print(v.video_id, n, "frames", flush=True)


def app1_times(vid, fall_ids):
    z = dict(np.load(CACHE / "hf" / f"{vid}.npz"))
    fps = float(z["fps"])
    return [(a - 1) / fps for a in video_alerts(z, fall_ids, RULES1)]


def fused_alarms(a1, probs, veto_thr, win_s, solo_thr):
    out = []
    for a in a1:
        if veto_thr <= 0:
            out.append(a)
            continue
        for t, P in probs:
            m = (t >= a - win_s) & (t <= a + 1.0)
            if m.any() and P[m, a3.FALL].max() >= veto_thr:
                out.append(a)
                break
    if solo_thr is not None:
        for t, P in probs:
            hit = np.flatnonzero(P[:, a3.FALL] >= solo_thr)
            if len(hit):
                out.append(float(t[hit[0]]))
    return sorted(out)


def score(vids, a1, probs, p):
    rows = []
    for v in vids.itertuples():
        al = fused_alarms(a1[v.video_id], probs[v.video_id], **p)
        if v.label != "fall":
            pred, correct, delay = bool(al), False, np.nan
        elif v.gt_start_s is None or pd.isna(v.gt_start_s):
            pred, correct, delay = bool(al), bool(al), np.nan
        else:
            ok = [a for a in al if a >= v.gt_start_s - EARLY_TOL_S]
            pred, correct, delay = bool(al), bool(ok), (ok[0] - v.gt_start_s if ok else np.nan)
        rows.append(dict(video_id=v.video_id, dataset=v.dataset, label=v.label, pred=pred, correct=correct,
                         delay_s=delay))
    return pd.DataFrame(rows)


def run():
    meta = json.loads((CACHE / "hf" / "_meta.json").read_text())
    fall_ids = meta["fall_ids"]
    model, ck = a3.load("eye")
    val = eye_val()
    val = val[[(CACHE / "hf" / f"{v}.npz").exists() for v in val.video_id]]
    reg = a3.registry()
    test = reg[(reg.group == "eye") & (reg.role == "test")]
    pv, pt = a3.Bank(val).probs(model), a3.Bank(test).probs(model)
    a1v = {v: app1_times(v, fall_ids) for v in val.video_id}
    a1t = {v: app1_times(v, fall_ids) for v in test.video_id}
    res = []
    for combo in itertools.product(*GRID.values()):
        p = dict(zip(GRID, combo))
        m = metrics(score(val, a1v, pv, p))
        res.append((m["f1"], -m["adl_fp_rate"], m["recall"], p, m))
    res.sort(key=lambda r: r[:3], reverse=True)
    best = res[0][3]
    base = dict(veto_thr=0.0, win_s=2.0, solo_thr=None)
    print(f"VAL videos {len(val)} ({(val.label == 'fall').sum()} fall) | App1 alone: "
          f"{metrics(score(val, a1v, pv, base))}\n  best fused {best}: {res[0][4]}")
    rows = []
    for name, p in [("app1_alone", base), ("app1+app3eye_fused", best)]:
        df = score(test, a1t, pt, p)
        rows.append({"model": name, "eval_set": "urfd", **metrics(df), "rule": json.dumps(p)})
        df.to_csv(ROOT / "results" / f"eye_{name}_urfd_per_video{a3.SUF}.csv", index=False)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / f"eye_fusion_summary{a3.SUF}.csv", index=False)
    (ROOT / "configs" / f"eye_fusion_rule{a3.SUF}.json").write_text(json.dumps(best, indent=2))
    print(out.drop(columns=["rule"]).to_string(index=False))


if __name__ == "__main__":
    {"extract": extract, "run": run}[sys.argv[1]]()
