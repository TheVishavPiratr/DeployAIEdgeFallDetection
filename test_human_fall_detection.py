"""
Evaluate melihuzunoglu/human-fall-detection (YOLOv11 detector: fallen / sitting / standing)
on the held-out videos in ./datasets_completed.

How it works
------------
1. Builds a manifest of test videos from the existing split files:
     le2i      -> le2i/splits/le2i_split.csv           (split == test)
     urfd      -> urfd/splits/urfd_test.csv            (all 70 videos)
     caucafall,
     gmdcsa24,
     mcf       -> mcf/splits/extra_split.csv           (split == val)
2. Runs the detector on every `--stride`-th frame and stores, per frame, the highest
   confidence of a "fallen" box (plus sitting/standing). Scores are cached in
   results/<model>/scores/ so re-running with different thresholds is instant.
3. Turns frame scores into a video decision: a video is a FALL if the fallen score stays
   >= --thresh for --min-frames consecutive sampled frames. The "sustained score"
   (max over the video of the rolling minimum over --min-frames frames) is used for AUC.
4. Reports per-dataset and overall accuracy / precision / recall / F1 / AUC, plus
   detection latency (alarm time - annotated fall start) for fall videos.

Usage
-----
    python test_human_fall_detection.py                       # full test set
    python test_human_fall_detection.py --limit 3             # quick smoke test (3 videos/dataset)
    python test_human_fall_detection.py --datasets le2i urfd --stride 1
    python test_human_fall_detection.py --thresh 0.4 --min-frames 5   # re-score from cache

Outputs (results/human-fall-detection/):
    per_video.csv   one row per video with label, score, prediction, latency
    summary.json    metrics per dataset + overall, and the settings used
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets_completed"
DEFAULT_MODEL = ROOT / "models" / "melihuzunoglu__human-fall-detection" / "best.pt"
ALL_DATASETS = ["le2i", "urfd", "caucafall", "gmdcsa24", "mcf"]
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


# --------------------------------------------------------------------------- manifest
def resolve(split_path: str) -> Path:
    """Split CSVs store paths like 'data\\raw\\le2i\\...'; map them to datasets_completed/le2i/raw/..."""
    parts = Path(split_path.replace("\\", "/")).parts
    if len(parts) >= 3 and parts[0] == "data" and parts[1] == "raw":
        return DATA / parts[2] / "raw" / Path(*parts[3:])
    return DATA / split_path


def urfd_fall_starts() -> dict[str, int]:
    """URFD label CSV: col0 = sequence, col1 = frame (1-based), col2 = -1 upright / 0 falling / 1 lying."""
    f = DATA / "urfd" / "raw" / "labels" / "urfall-cam0-falls.csv"
    if not f.exists():
        return {}
    df = pd.read_csv(f, header=None)
    starts = {}
    for seq, g in df.groupby(0):
        falling = g[g[2] >= 0]
        if len(falling):
            starts[f"urfd_fall_{int(str(seq).split('-')[1]):02d}"] = int(falling[1].min()) - 1
    return starts


def build_manifest(datasets: list[str]) -> pd.DataFrame:
    rows = []
    if "le2i" in datasets:
        df = pd.read_csv(DATA / "le2i" / "splits" / "le2i_split.csv")
        for r in df[df.split == "test"].itertuples():
            rows.append(dict(video_id=r.video_id, dataset="le2i", label=r.label,
                             source=resolve(r.video_path),
                             gt_start=r.fall_start - 1 if pd.notna(r.fall_start) else np.nan,
                             gt_end=r.fall_end - 1 if pd.notna(r.fall_end) else np.nan, fps=np.nan))
    if "urfd" in datasets:
        df = pd.read_csv(DATA / "urfd" / "splits" / "urfd_test.csv")
        starts = urfd_fall_starts()
        for r in df.itertuples():
            rows.append(dict(video_id=r.video_id, dataset="urfd", label=r.label,
                             source=resolve(r.frames_dir), gt_start=starts.get(r.video_id, np.nan),
                             gt_end=np.nan, fps=30.0))
    extra = [d for d in datasets if d in ("caucafall", "gmdcsa24", "mcf")]
    if extra:
        df = pd.read_csv(DATA / "mcf" / "splits" / "extra_split.csv")
        df = df[(df.split == "val") & df.dataset.isin(extra)]
        for r in df.itertuples():
            rows.append(dict(video_id=r.video_id, dataset=r.dataset, label=r.label,
                             source=resolve(r.source), gt_start=r.gt_start, gt_end=r.gt_end, fps=r.fps))
    m = pd.DataFrame(rows)
    missing = ~m.source.map(Path.exists)
    if missing.any():
        print(f"WARNING: {missing.sum()} sources not found, skipping, e.g. {m[missing].source.iloc[0]}")
        m = m[~missing]
    return m.reset_index(drop=True)


# --------------------------------------------------------------------------- frames
def iter_frames(source: Path, stride: int):
    """Yields (frame_index, BGR image) from a video file or a directory of images."""
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in IMG_EXT)
        for i in range(0, len(files), stride):
            img = cv2.imread(str(files[i]))
            if img is not None:
                yield i, img
        return
    cap = cv2.VideoCapture(str(source))
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % stride == 0:
            ok, img = cap.retrieve()
            if ok:
                yield i, img
        i += 1
    cap.release()


def video_fps(source: Path) -> float:
    if source.is_dir():
        return np.nan
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps and fps > 0 else np.nan


# --------------------------------------------------------------------------- inference
def score_video(model, source: Path, args, class_ids: dict[str, int]) -> dict:
    """Per sampled frame: max confidence for each class (0 when absent)."""
    idx, scores, batch, bidx = [], [], [], []

    def flush():
        extra = {"half": True} if args.half else {}
        results = model.predict(batch, imgsz=args.imgsz, conf=args.conf, device=args.device,
                                verbose=False, **extra)
        for fi, r in zip(bidx, results):
            cls = r.boxes.cls.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy()
            row = [conf[cls == c].max() if (cls == c).any() else 0.0 for c in class_ids.values()]
            idx.append(fi)
            scores.append(row)
        batch.clear()
        bidx.clear()

    for fi, img in iter_frames(source, args.stride):
        batch.append(img)
        bidx.append(fi)
        if len(batch) == args.batch:
            flush()
    if batch:
        flush()
    return {"frame_idx": np.array(idx, dtype=np.int32),
            "scores": np.array(scores, dtype=np.float32).reshape(-1, len(class_ids)),
            "classes": np.array(list(class_ids))}


# --------------------------------------------------------------------------- decision / metrics
def sustained(scores: np.ndarray, k: int) -> np.ndarray:
    """Rolling minimum over k consecutive sampled frames (value at window end)."""
    if len(scores) < k:
        return np.zeros(0, dtype=np.float32)
    return np.lib.stride_tricks.sliding_window_view(scores, k).min(axis=1)


def evaluate_video(cache: dict, row, args) -> dict:
    classes = list(cache["classes"])
    fall = cache["scores"][:, classes.index(args.fall_class)] if len(cache["scores"]) else np.zeros(0)
    s = sustained(fall, args.min_frames)
    score = float(s.max()) if len(s) else 0.0
    pred = score >= args.thresh
    out = dict(video_score=score, max_frame_score=float(fall.max()) if len(fall) else 0.0,
               pred="fall" if pred else "adl", n_sampled=len(fall), alarm_frame=np.nan, latency_s=np.nan)
    if pred:
        alarm = int(cache["frame_idx"][np.argmax(s >= args.thresh) + args.min_frames - 1])
        out["alarm_frame"] = alarm
        fps = row.fps if pd.notna(row.fps) else 25.0
        if row.label == "fall" and pd.notna(row.gt_start):
            out["latency_s"] = (alarm - row.gt_start) / fps
    return out


def metrics(df: pd.DataFrame) -> dict:
    y = (df.label == "fall").to_numpy()
    p = (df.pred == "fall").to_numpy()
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    fn, tn = int((y & ~p).sum()), int((~y & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    lat = df.latency_s.dropna()
    return dict(
        n=len(df), n_fall=int(y.sum()), n_adl=int((~y).sum()), tp=tp, fp=fp, fn=fn, tn=tn,
        accuracy=(tp + tn) / len(df) if len(df) else 0.0,
        precision=prec, recall=rec, specificity=tn / (tn + fp) if tn + fp else 0.0,
        f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        auc=float(roc_auc_score(y, df.video_score)) if 0 < y.sum() < len(y) else None,
        latency_median_s=float(lat.median()) if len(lat) else None,
        early_alarms=int((lat < 0).sum()),
    )


def best_threshold(df: pd.DataFrame) -> tuple[float, float]:
    """Oracle threshold maximising F1 on this set (diagnostic only - it is tuned on test data)."""
    y = (df.label == "fall").to_numpy()
    best = (0.0, 0.0)
    for t in np.unique(df.video_score):
        p = df.video_score.to_numpy() >= t
        tp, fp, fn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum()
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best[1]:
            best = (float(t), float(f1))
    return best


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--datasets", nargs="+", default=ALL_DATASETS, choices=ALL_DATASETS)
    ap.add_argument("--limit", type=int, help="Max videos per dataset (balanced fall/adl) for a smoke test")
    ap.add_argument("--stride", type=int, default=2, help="Run on every N-th frame")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.05, help="Min box confidence kept by YOLO")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="e.g. 0 or cpu (default: auto)")
    ap.add_argument("--half", action="store_true", help="FP16 inference (CUDA only)")
    ap.add_argument("--fall-class", default="fallen")
    ap.add_argument("--thresh", type=float, default=0.5, help="Fallen confidence for an alarm")
    ap.add_argument("--min-frames", type=int, default=3, help="Consecutive sampled frames above thresh")
    ap.add_argument("--out", default=str(ROOT / "results" / "human-fall-detection"))
    ap.add_argument("--no-cache", action="store_true", help="Recompute frame scores")
    args = ap.parse_args()

    out = Path(args.out)
    cache_dir = out / "scores" / f"stride{args.stride}_img{args.imgsz}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest(args.datasets)
    if args.limit:
        manifest = manifest.groupby(["dataset", "label"]).head(max(1, args.limit // 2)).reset_index(drop=True)
    print(f"{len(manifest)} videos:", manifest.groupby(["dataset", "label"]).size().to_dict())

    model = None
    rows = []
    t0 = time.time()
    for i, row in enumerate(manifest.itertuples(), 1):
        cf = cache_dir / f"{row.video_id}.npz"
        if cf.exists() and not args.no_cache:
            cache = dict(np.load(cf))
        else:
            if model is None:
                from ultralytics import YOLO
                model = YOLO(args.model)
                class_ids = {n: c for c, n in model.names.items()}
                if args.fall_class not in class_ids:
                    sys.exit(f"Class '{args.fall_class}' not in model classes {model.names}")
            ts = time.time()
            cache = score_video(model, row.source, args, class_ids)
            np.savez_compressed(cf, **cache)
            print(f"  [{i}/{len(manifest)}] {row.video_id:32s} {len(cache['frame_idx']):5d} frames "
                  f"{time.time() - ts:5.1f}s  max {args.fall_class}="
                  f"{cache['scores'][:, class_ids[args.fall_class]].max() if len(cache['scores']) else 0:.2f}")
        if pd.isna(row.fps):
            row = row._replace(fps=video_fps(row.source))
        rows.append({**row._asdict(), **evaluate_video(cache, row, args)})
    print(f"Inference done in {time.time() - t0:.0f}s")

    df = pd.DataFrame(rows).drop(columns=["Index"])
    df["correct"] = df.label == df.pred
    df.to_csv(out / "per_video.csv", index=False)

    summary = {"settings": {k: v for k, v in vars(args).items()},
               "per_dataset": {d: metrics(g) for d, g in df.groupby("dataset")},
               "overall": metrics(df)}
    summary["oracle_threshold"] = dict(zip(["thresh", "f1"], best_threshold(df)))
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    table = pd.DataFrame({**summary["per_dataset"], "OVERALL": summary["overall"]}).T
    cols = ["n", "n_fall", "n_adl", "accuracy", "precision", "recall", "specificity", "f1", "auc",
            "latency_median_s", "early_alarms"]
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 160):
        print(f"\nthresh={args.thresh}  min_frames={args.min_frames}  stride={args.stride}")
        print(table[cols].to_string())
    ot = summary["oracle_threshold"]
    print(f"\nOracle best-F1 threshold on this set: {ot['thresh']:.3f} (F1={ot['f1']:.3f}) - tuned on test, diagnostic only")
    print(f"Saved: {out / 'per_video.csv'}\n       {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
