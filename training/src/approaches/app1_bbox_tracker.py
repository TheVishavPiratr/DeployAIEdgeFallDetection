"""Approach 1: YOLO bounding box + ByteTrack + per-track fall rules.

A track raises a FALL alert when it is "lying" for `persist_s` seconds in a row,
optionally preceded by a sudden downward centroid drop. A frame of a track
counts as "lying" when (by `mode`):
    det : the detector says fall-class with conf >= c_min
    ar  : box aspect ratio w/h >= ar_thr
    or  : either of the above
Drop = (cy_t - cy_{t-0.5s}) / h_{t-0.5s}  (normalised downward centroid velocity),
required >= drop_thr somewhere in the 2 s before the lying run starts (if drop_thr>0).

Subcommands (run from the project root with the venv active):
    extract --model hf|ft   run detector+ByteTrack on Le2i (labelled) + URFD, cache tracks
    tune    --model hf|ft   grid-search rule params on the Le2i TRAIN split only
    eval                    score tuned models on Le2i TEST + URFD -> results/app1_*.csv
    speed   --model hf|ft   FPS / latency / peak GPU memory on one Le2i video
    demo    --model ft --source <video|0>   live / offline demo with alerts drawn
"""
import argparse
import itertools
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data" / "splits"
CACHE = ROOT / "results" / "app1" / "tracks"
RESULTS = ROOT / "results"
TRACKER = ROOT / "configs" / "bytetrack_custom.yaml"
MODELS = {
    "hf": ROOT / "models" / "pretrained" / "hf_fall" / "best.pt",
    "ft": ROOT / "models" / "trained" / "app1_yolo11n_fall.pt",
}
FALL_NAMES = {"fall", "fallen", "fall-detected"}
EARLY_TOL_S = 1.0  # an alert up to 1 s before the annotated fall start still counts


# --------------------------------------------------------------------------- data
def load_videos(splits=("train", "test")) -> pd.DataFrame:
    """Le2i labelled videos + URFD sequences with fps-independent ground truth."""
    le2i = pd.read_csv(SPLITS / "le2i_split.csv")
    le2i = le2i[le2i["split"].isin(splits)].copy()
    le2i["dataset"] = "le2i"
    le2i["source"] = le2i["video_path"].map(lambda p: str(ROOT / p))
    le2i["gt_start"] = le2i["fall_start"].where(le2i["label"] == "fall")
    le2i["gt_end"] = le2i["fall_end"].where(le2i["label"] == "fall")

    urfd = pd.read_csv(SPLITS / "urfd_test.csv")
    urfd["dataset"] = "urfd"
    urfd["source"] = urfd["frames_dir"].map(lambda p: str(ROOT / p))
    lab = pd.read_csv(ROOT / "data/raw/urfd/labels/urfall-cam0-falls.csv", header=None,
                      usecols=[0, 1, 2], names=["seq", "frame", "state"])
    falling = lab[lab["state"] >= 0].groupby("seq")["frame"].agg(["min", "max"])
    urfd["seq"] = urfd["video_id"].str.replace("urfd_", "").str.replace("_", "-")
    urfd["gt_start"] = urfd["seq"].map(falling["min"])
    urfd["gt_end"] = urfd["seq"].map(falling["max"])
    cols = ["video_id", "dataset", "split", "label", "source", "gt_start", "gt_end"]
    return pd.concat([le2i[cols], urfd[cols]], ignore_index=True)


def fall_class_ids(names: dict) -> list:
    return [i for i, n in names.items() if n.lower() in FALL_NAMES]


def iter_frames(source):
    """Yield (frames, fps) from a video file, a folder of images, or a camera index.

    Videos are decoded with Windows Media Foundation (CAP_MSMF): OpenCV 5.1's
    bundled FFmpeg backend crashes (access violation) on the Le2i .avi files.
    """
    import cv2

    p = Path(str(source))
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
        return (cv2.imread(str(f)) for f in files), 30.0
    if str(source).isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(str(p), cv2.CAP_MSMF)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    def gen():
        while True:
            ok, f = cap.read()
            if not ok:
                break
            yield f
        cap.release()

    return gen(), fps


def track_frames(model, frames):
    """Run ByteTrack frame by frame in the main thread; fresh tracker per source."""
    for k, f in enumerate(frames):
        yield model.track(f, persist=k > 0, tracker=str(TRACKER), imgsz=640, device=0,
                          half=True, verbose=False)[0]


def batched_tracks(model, frames, fps, batch=32):
    """Offline-equivalent of model.track: batched GPU detection, then the same
    ByteTrack (configs/bytetrack_custom.yaml) updated frame by frame on CPU.
    Yields an (N, 8) array per frame: x1,y1,x2,y2,track_id,score,cls,idx."""
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace

    tracker = BYTETracker(args=IterableSimpleNamespace(**YAML.load(TRACKER)))  # same as model.track
    buf = []

    def flush():
        for r in model.predict(buf, imgsz=640, conf=0.1, device=0, half=True, batch=batch, verbose=False):
            yield tracker.update(r.boxes.cpu().numpy(), r.orig_img)
        buf.clear()

    for f in frames:
        buf.append(f)
        if len(buf) == batch:
            yield from flush()
    if buf:
        yield from flush()


# ------------------------------------------------------------------------ extract
def extract(model_key: str) -> None:
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(MODELS[model_key]))
    out = CACHE / model_key
    out.mkdir(parents=True, exist_ok=True)
    vids = load_videos()
    meta = {"names": model.names, "fall_ids": fall_class_ids(model.names)}
    (out / "_meta.json").write_text(json.dumps(meta))
    t_all, n_all = time.perf_counter(), 0
    for i, v in enumerate(vids.itertuples(), 1):
        f = out / f"{v.video_id}.npz"
        if f.exists():
            continue
        frames, fps = iter_frames(v.source)
        rows = []
        n = 0
        for k, tracks in enumerate(batched_tracks(model, frames, fps)):
            n += 1
            for x1, y1, x2, y2, tid, score, c, _ in tracks:
                rows.append([k + 1, tid, c, score, x1, y1, x2, y2])
        arr = np.array(rows, dtype=np.float32).reshape(-1, 8)
        np.savez_compressed(f, det=arr, fps=fps, n_frames=n)
        n_all += n
        print(f"[{model_key}] {i}/{len(vids)} {v.video_id}: {n} frames, {len(arr)} tracked boxes")
    dt = time.perf_counter() - t_all
    if n_all:
        print(f"[{model_key}] extracted {n_all} frames in {dt:.0f}s ({n_all / dt:.1f} FPS incl. decode)")


# -------------------------------------------------------------------------- rules
@dataclass(frozen=True)
class Rules:
    mode: str = "or"        # det | ar | or
    c_min: float = 0.5      # min conf for a fall-class detection
    ar_thr: float = 1.2     # w/h threshold for "lying" box
    persist_s: float = 1.0  # lying must last this long
    drop_thr: float = 0.0   # 0 disables the drop requirement
    max_gap_s: float = 0.12 # missed-detection gap still counted as the same lying run


def track_alerts(det: np.ndarray, fps: float, fall_ids, p: Rules) -> list:
    """Alert frames for one track. det rows: frame,tid,cls,conf,x1,y1,x2,y2 (sorted by frame)."""
    fr = det[:, 0]
    w, h = det[:, 6] - det[:, 4], det[:, 7] - det[:, 5]
    cy = (det[:, 5] + det[:, 7]) / 2
    is_fall = np.isin(det[:, 2], fall_ids) & (det[:, 3] >= p.c_min)
    is_ar = (w / np.maximum(h, 1)) >= p.ar_thr
    lying = {"det": is_fall, "ar": is_ar, "or": is_fall | is_ar}[p.mode]
    if not lying.any():
        return []
    if p.drop_thr > 0:
        k = max(1, int(round(0.5 * fps)))
        j = np.searchsorted(fr, fr - k, side="right") - 1
        ok = j >= 0
        drop = np.zeros_like(cy)
        drop[ok] = (cy[ok] - cy[j[ok]]) / np.maximum(h[j[ok]], 1)
    need = max(1, int(round(p.persist_s * fps)))
    alerts = []
    idx = np.flatnonzero(lying)
    # split lying frames into runs (allowing small frame gaps from missed detections)
    breaks = np.flatnonzero(np.diff(fr[idx]) > max(1, round(p.max_gap_s * fps))) + 1
    for run in np.split(idx, breaks):
        start = fr[run[0]]
        reached = run[fr[run] - start >= need - 1]
        if len(reached) == 0:
            continue
        a = reached[0]
        if p.drop_thr > 0:
            win = (fr >= start - 2 * fps) & (fr <= fr[a])
            if not (drop[win] >= p.drop_thr).any():
                continue
        alerts.append(float(fr[a]))
    return alerts


def video_alerts(npz, fall_ids, p: Rules) -> list:
    det, fps = npz["det"], float(npz["fps"])
    if len(det) == 0:
        return []
    out = []
    det = det[np.lexsort((det[:, 0], det[:, 1]))]
    for tid in np.unique(det[:, 1]):
        out += track_alerts(det[det[:, 1] == tid], fps, fall_ids, p)
    return sorted(out)


def score_video(alerts, fps, label, gt_start):
    """-> (pred_fall, correct_detection, delay_s)."""
    if label != "fall":
        return bool(alerts), False, np.nan
    ok = [a for a in alerts if a >= gt_start - EARLY_TOL_S * fps]
    return bool(alerts), bool(ok), (ok[0] - gt_start) / fps if ok else np.nan


def metrics(df: pd.DataFrame) -> dict:
    fall, adl = df[df["label"] == "fall"], df[df["label"] != "fall"]
    tp = int(fall["correct"].sum())
    fn = len(fall) - tp
    fp = int(adl["pred"].sum()) + int((fall["pred"] & ~fall["correct"]).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"videos": len(df), "falls": len(fall), "adl": len(adl), "TP": tp, "FN": fn, "FP": fp,
            "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
            "adl_fp_rate": round(float(adl["pred"].mean()), 3) if len(adl) else np.nan,
            "mean_delay_s": round(float(fall["delay_s"].mean()), 2) if tp else np.nan}


def run_rules(model_key, vids, p: Rules, cache=None) -> pd.DataFrame:
    meta = json.loads((CACHE / model_key / "_meta.json").read_text())
    rows = []
    for v in vids.itertuples():
        z = cache[v.video_id] if cache else dict(np.load(CACHE / model_key / f"{v.video_id}.npz"))
        al = video_alerts(z, meta["fall_ids"], p)
        pred, correct, delay = score_video(al, float(z["fps"]), v.label, v.gt_start)
        rows.append({"video_id": v.video_id, "dataset": v.dataset, "split": v.split, "label": v.label,
                     "pred": pred, "correct": correct, "delay_s": delay,
                     "first_alert_frame": al[0] if al else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- tune
GRID = {
    "mode": ["det", "ar", "or"],
    "c_min": [0.3, 0.5, 0.7],
    "ar_thr": [1.0, 1.2, 1.5, 2.0],
    "persist_s": [0.1, 0.2, 0.3, 0.6, 1.0, 1.5],
    "drop_thr": [0.0, 0.15, 0.3],
    "max_gap_s": [0.12, 0.5, 1.0],
}


def tune(model_key: str) -> Rules:
    vids = load_videos(("train",))
    vids = vids[vids["dataset"] == "le2i"]
    cache = {v: dict(np.load(CACHE / model_key / f"{v}.npz")) for v in vids["video_id"]}
    seen, results = set(), []
    for combo in itertools.product(*GRID.values()):
        p = Rules(**dict(zip(GRID, combo)))
        # drop irrelevant params so equivalent combos are evaluated once
        key = (p.mode, p.c_min if p.mode != "ar" else None, p.ar_thr if p.mode != "det" else None,
               p.persist_s, p.drop_thr, p.max_gap_s)
        if key in seen:
            continue
        seen.add(key)
        m = metrics(run_rules(model_key, vids, p, cache))
        results.append({**asdict(p), **m})
    res = pd.DataFrame(results).sort_values(
        ["f1", "adl_fp_rate", "mean_delay_s"], ascending=[False, True, True])
    out = ROOT / "results" / "app1"
    res.to_csv(out / f"tune_{model_key}.csv", index=False)
    best = Rules(**{k: res.iloc[0][k] for k in GRID})
    (ROOT / "configs" / f"app1_rules_{model_key}.json").write_text(json.dumps(asdict(best), indent=2))
    print(f"[{model_key}] {len(res)} rule sets tried on {len(vids)} Le2i TRAIN videos. Top 5:")
    print(res.head(5).to_string(index=False))
    return best


def load_rules(model_key) -> Rules:
    return Rules(**json.loads((ROOT / "configs" / f"app1_rules_{model_key}.json").read_text()))


# --------------------------------------------------------------------------- eval
def evaluate() -> None:
    vids = load_videos()
    test = vids[vids["split"] == "test"]
    summary, per_video = [], []
    for mk in MODELS:
        if not (ROOT / "configs" / f"app1_rules_{mk}.json").exists():
            continue
        p = load_rules(mk)
        df = run_rules(mk, test, p)
        df["model"] = mk
        per_video.append(df)
        for name, sub in [("le2i_test", df[df.dataset == "le2i"]), ("urfd", df[df.dataset == "urfd"]),
                          ("all_test", df)]:
            summary.append({"model": mk, "eval_set": name, **metrics(sub), "rules": json.dumps(asdict(p))})
    s = pd.DataFrame(summary)
    sp = ROOT / "results" / "app1" / "speed.json"
    if sp.exists():
        speed = json.loads(sp.read_text())
        for col in ("fps", "latency_ms", "peak_gpu_mb"):
            s[col] = s["model"].map(lambda m: speed.get(m, {}).get(col))
    s.to_csv(RESULTS / "app1_summary.csv", index=False)
    pd.concat(per_video).to_csv(RESULTS / "app1_per_video.csv", index=False)
    print(s.drop(columns=["rules"]).to_string(index=False))


# -------------------------------------------------------------------------- speed
def speed(model_key: str, n_warm=30) -> None:
    import torch
    from ultralytics import YOLO

    src = str(ROOT / "data/raw/le2i/Home_01/Home_01/Videos/video (1).avi")
    model = YOLO(str(MODELS[model_key]))
    torch.cuda.reset_peak_memory_stats()
    times = []
    frames, _ = iter_frames(src)
    for k, r in enumerate(track_frames(model, frames)):
        if k >= n_warm:
            times.append(sum(r.speed.values()))  # preprocess + inference + postprocess (ms)
    lat = float(np.mean(times))
    res = {"fps": round(1000 / lat, 1), "latency_ms": round(lat, 2),
           "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
           "frames_timed": len(times), "imgsz": 640, "half": True}
    sp = ROOT / "results" / "app1" / "speed.json"
    allres = json.loads(sp.read_text()) if sp.exists() else {}
    allres[model_key] = res
    sp.write_text(json.dumps(allres, indent=2))
    print(model_key, res)


# --------------------------------------------------------------------------- demo
def demo(model_key: str, source: str, save: bool = True) -> None:
    """Online version: same rules applied to each track's rolling history."""
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(MODELS[model_key]))
    p = load_rules(model_key)
    fall_ids = fall_class_ids(model.names)
    hist, alerted, writer = {}, set(), None
    frames, fps = iter_frames(source)
    for k, r in enumerate(track_frames(model, frames)):
        frame = r.orig_img.copy()
        if r.boxes is not None and r.boxes.id is not None:
            for (x1, y1, x2, y2), tid, c, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.cpu().numpy(),
                                                    r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                h = hist.setdefault(int(tid), [])
                h.append([k + 1, tid, c, cf, x1, y1, x2, y2])
                del h[: max(0, len(h) - int(6 * fps))]  # keep ~6 s per track
                if int(tid) not in alerted and track_alerts(np.array(h, np.float32), fps, fall_ids, p):
                    alerted.add(int(tid))
                    print(f"FALL ALERT  track {int(tid)}  frame {k + 1}")
                col = (0, 0, 255) if int(tid) in alerted else (0, 200, 0)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                cv2.putText(frame, f"{int(tid)} {model.names[int(c)]} {cf:.2f}", (int(x1), int(y1) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        if save:
            if writer is None:
                out = ROOT / "results" / "app1" / "demo.mp4"
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (frame.shape[1], frame.shape[0]))
            writer.write(frame)
    if writer:
        writer.release()
        print("saved ->", ROOT / "results" / "app1" / "demo.mp4")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "tune", "eval", "speed", "demo"])
    ap.add_argument("--model", choices=list(MODELS), default="ft")
    ap.add_argument("--source", default="")
    a = ap.parse_args()
    (ROOT / "results" / "app1").mkdir(parents=True, exist_ok=True)
    {"extract": lambda: extract(a.model), "tune": lambda: tune(a.model), "eval": evaluate,
     "speed": lambda: speed(a.model), "demo": lambda: demo(a.model, a.source)}[a.cmd]()
