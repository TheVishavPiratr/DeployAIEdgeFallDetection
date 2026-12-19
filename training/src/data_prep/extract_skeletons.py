"""Run yolov8n-pose + ByteTrack on every video and cache per-track keypoints.

All sources are resampled to TARGET_FPS (15) so every dataset (20-30 fps) and the
live demo share the same timing. 30-frame windows (= 2 s) are built later from
these caches by the 2A / 2B scripts.

Output per video: data/processed/keypoints_npy/tracks/<video_id>.npz
    frame (N,)      original 1-based frame number (to compare with fall labels)
    tid   (N,)      track id
    box   (N,4)     x1,y1,x2,y2 (pixels)
    conf  (N,)      person detection confidence
    kpts  (N,17,3)  COCO-17 keypoints: x, y (pixels), visibility confidence
    fps_src, fps, width, height

Usage: python src/data_prep/extract_skeletons.py [--datasets le2i urfd caucafall gmdcsa24 mcf]
Already-extracted videos are skipped, so it can be stopped and resumed.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "approaches"))
from app1_bbox_tracker import TRACKER, iter_frames  # noqa: E402  (MSMF decoding, same tracker cfg)

# FALL_POSE=y26 -> yolo26n-pose, output tracks_y26/ (unset = original yolov8n-pose -> tracks/)
POSE_TAG = os.environ.get("FALL_POSE", "")
OUT = ROOT / "data" / "processed" / "keypoints_npy" / ("tracks" + (f"_{POSE_TAG}" if POSE_TAG else ""))
POSE_MODEL = ROOT / "models" / "pretrained" / {"": "yolov8n-pose.pt", "y26": "yolo26n-pose.pt"}[POSE_TAG]
TARGET_FPS = 15.0
ORDER = ["le2i", "urfd", "caucafall", "gmdcsa24", "mcf"]


def all_videos() -> pd.DataFrame:
    sp = ROOT / "data" / "splits"
    le2i = pd.read_csv(sp / "le2i_split.csv")
    le2i = le2i[le2i["split"] != "unlabeled"].assign(dataset="le2i", source=lambda d: d["video_path"])
    urfd = pd.read_csv(sp / "urfd_test.csv").assign(dataset="urfd", source=lambda d: d["frames_dir"])
    extra = pd.read_csv(sp / "extra_split.csv")
    cols = ["video_id", "dataset", "source", "fps_hint"]
    le2i["fps_hint"], urfd["fps_hint"] = None, 30.0
    extra["fps_hint"] = extra["fps"]
    return pd.concat([le2i[cols], urfd[cols], extra[cols]], ignore_index=True)


def resample(frames, fps_src):
    """Keep frames so the effective rate is ~TARGET_FPS. Yields (1-based frame no., image)."""
    step = fps_src / TARGET_FPS
    next_keep = 0.0
    for k, f in enumerate(frames):
        if step <= 1 or k + 1e-6 >= next_keep:
            next_keep += max(step, 1.0)
            yield k + 1, f


def pose_tracks(model, frames, batch=32):
    """Batched pose inference + ByteTrack (same as model.track). Yields (frame_no, img_shape, tracks, kpts)."""
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace

    tracker = BYTETracker(args=IterableSimpleNamespace(**YAML.load(TRACKER)))
    buf = []

    def flush():
        nums = [n for n, _ in buf]
        res = model.predict([f for _, f in buf], imgsz=640, conf=0.1, device=0, half=True,
                            batch=batch, verbose=False)
        for n, r in zip(nums, res):
            tr = tracker.update(r.boxes.cpu().numpy(), r.orig_img)
            kp = r.keypoints.data.cpu().numpy() if r.keypoints is not None else np.zeros((0, 17, 3))
            yield n, r.orig_shape, tr, kp
        buf.clear()

    for item in frames:
        buf.append(item)
        if len(buf) == batch:
            yield from flush()
    if buf:
        yield from flush()


def extract_video(model, source: str, fps_hint) -> dict:
    frames, fps_src = iter_frames(ROOT / source)
    if fps_hint and not np.isnan(fps_hint):
        fps_src = float(fps_hint)  # e.g. MCF header says 120 fps but content is 30
    F, T, B, C, K = [], [], [], [], []
    hw = (0, 0)
    for n, shape, tr, kp in pose_tracks(model, resample(frames, fps_src)):
        hw = shape
        for x1, y1, x2, y2, tid, score, _cls, idx in tr:
            F.append(n), T.append(tid), B.append((x1, y1, x2, y2)), C.append(score)
            K.append(kp[int(idx)] if len(kp) > int(idx) else np.zeros((17, 3)))
    return {"frame": np.array(F, np.int32), "tid": np.array(T, np.int32),
            "box": np.array(B, np.float32).reshape(-1, 4), "conf": np.array(C, np.float32),
            "kpts": np.array(K, np.float32).reshape(-1, 17, 3),
            "fps_src": fps_src, "fps": min(TARGET_FPS, fps_src), "height": hw[0], "width": hw[1]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=ORDER)
    ap.add_argument("--list", default="", help="CSV with video_id,source,fps_hint (extra videos, e.g. UP-Fall)")
    args = ap.parse_args()
    from ultralytics import YOLO

    model = YOLO(str(POSE_MODEL))
    OUT.mkdir(parents=True, exist_ok=True)
    if args.list:
        vids = pd.read_csv(args.list)
    else:
        vids = all_videos()
        vids = vids[vids["dataset"].isin(args.datasets)]
        vids = vids.assign(o=vids["dataset"].map(ORDER.index)).sort_values(["o", "video_id"])
    t0, n_done = time.perf_counter(), 0
    for i, v in enumerate(vids.itertuples(), 1):
        out = OUT / f"{v.video_id}.npz"
        if out.exists():
            continue
        t = time.perf_counter()
        d = extract_video(model, v.source, v.fps_hint)
        np.savez_compressed(out, **d)
        n_done += 1
        print(f"{i}/{len(vids)} {v.video_id}: {len(d['frame'])} person-frames, "
              f"{len(np.unique(d['tid']))} tracks, {time.perf_counter() - t:.1f}s", flush=True)
    print(f"done: {n_done} videos in {(time.perf_counter() - t0) / 60:.1f} min -> {OUT}")


if __name__ == "__main__":
    main()
