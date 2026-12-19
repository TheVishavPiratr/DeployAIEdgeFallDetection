"""Approach 1: fine-tune yolo11n on the Roboflow Fall/NonFall dataset.

python src/approaches/app1_train.py
Output: runs/app1/yolo11n_roboflow/weights/best.pt  (copied to models/trained/app1_yolo11n_fall.pt)
"""
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw" / "roboflow_fall" / "data.yaml"


def main() -> None:
    from ultralytics import YOLO

    os.chdir(ROOT / "models" / "pretrained")  # ultralytics downloads helper weights to CWD
    model = YOLO(str(ROOT / "models" / "pretrained" / "yolo11n.pt"))
    model.train(
        data=str(DATA),
        epochs=100,
        patience=15,          # early stop when val mAP stalls
        imgsz=640,
        batch=16,
        amp=True,
        device=0,
        workers=4,
        cache="ram",
        seed=42,
        project=str(ROOT / "runs" / "app1"),
        name="yolo11n_roboflow",
        exist_ok=True,
        plots=True,
    )
    best = ROOT / "runs" / "app1" / "yolo11n_roboflow" / "weights" / "best.pt"
    dst = ROOT / "models" / "trained" / "app1_yolo11n_fall.pt"
    shutil.copy2(best, dst)
    print("best weights ->", dst)

    metrics = YOLO(str(dst)).val(
        data=str(DATA), split="test", imgsz=640, batch=16, device=0,
        project=str(ROOT / "runs" / "app1"), name="yolo11n_test", exist_ok=True,
    )
    print(f"Roboflow TEST  mAP50={metrics.box.map50:.3f}  mAP50-95={metrics.box.map:.3f}")


if __name__ == "__main__":  # required on Windows (dataloader workers re-import this file)
    main()
