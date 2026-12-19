"""
Build a TensorRT engine of the pose model - run this ON THE JETSON (engines are tied to the
GPU and TensorRT version they were built on; one built on a PC will not load on the Jetson).

    python tools/export_tensorrt.py                       # yolo11s-pose, FP16, batch up to 8
    python tools/export_tensorrt.py --batch 12            # more cameras
    python tools/export_tensorrt.py --model models/ultralytics__yolo11-pose/yolo11m-pose.pt

The engine is written next to the .pt (yolo11s-pose.engine). The monitor picks it up
automatically the next time it starts (config.model_path prefers .engine over .pt).
Takes 5-15 minutes on a Jetson AGX Orin.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/ultralytics__yolo11-pose/yolo11s-pose.pt")
    ap.add_argument("--batch", type=int, default=8, help="Max cameras analysed in one GPU pass")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workspace", type=float, default=4.0, help="TensorRT workspace (GiB)")
    args = ap.parse_args()

    from ultralytics import YOLO
    src = Path(args.model)
    src = src if src.is_absolute() else ROOT / src
    model = YOLO(str(src))
    t0 = time.time()
    common = dict(format="engine", dynamic=True, batch=args.batch, imgsz=args.imgsz,
                  workspace=args.workspace, device=0)
    try:
        out = model.export(quantize="fp16", **common)      # Ultralytics >= 8.4
    except (SyntaxError, TypeError, KeyError):
        out = model.export(half=True, **common)            # older Ultralytics
    print(f"Engine written: {out}  ({time.time() - t0:.0f}s)")

    # quick check: a batch of `batch` frames must work
    import numpy as np
    eng = YOLO(str(out), task="pose")
    frames = [np.zeros((480, 640, 3), np.uint8)] * args.batch
    for _ in range(3):
        eng.predict(frames, imgsz=args.imgsz, verbose=False)
    t = time.perf_counter()
    for _ in range(10):
        eng.predict(frames, imgsz=args.imgsz, verbose=False)
    ms = (time.perf_counter() - t) / 10 * 1000
    print(f"Batch of {args.batch}: {ms:.1f} ms  ->  about {int(1000 / ms * args.batch / 15)} cameras at 15 fps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
