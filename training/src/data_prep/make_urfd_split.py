"""URFD sequence-level split (used only by the YOLO26 / FALL_POSE=y26 runs) + cam1 extraction list.

Each URFD sequence (fall-XX / adl-XX) goes to exactly one role, and its cam1 view (falls only)
follows its cam0 view, so the same fall is never in train and test.
    falls: 15 train / 5 val / 10 test     ADLs: 20 train / 7 val / 13 test     (seed 42)

Writes
    data/splits/urfd_split.csv          seq, video_id, kind, role
    data/splits/urfd_cam1_extract.csv   video_id, source, fps_hint   (for extract_skeletons.py --list)

Usage: .venv/Scripts/python.exe src/data_prep/make_urfd_split.py [--urfd D:/URFD]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data" / "splits"
COUNTS = {"fall": (15, 5, 10), "adl": (20, 7, 13)}  # train, val, test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--urfd", default="D:/URFD", help="full URFD download (with cam1_rgb)")
    a = ap.parse_args()
    rng = np.random.RandomState(42)
    rows = []
    for kind, (ntr, nva, nte) in COUNTS.items():
        n = ntr + nva + nte
        ids = np.arange(1, n + 1)
        rng.shuffle(ids)
        roles = ["train"] * ntr + ["val"] * nva + ["test"] * nte
        for i, r in zip(ids, roles):
            rows.append(dict(seq=f"{kind}-{i:02d}", video_id=f"urfd_{kind}_{i:02d}", kind=kind, role=r))
    sp = pd.DataFrame(rows).sort_values("video_id")
    sp.to_csv(SPLITS / "urfd_split.csv", index=False)
    print(sp.groupby(["kind", "role"]).size().to_string())

    cam1 = Path(a.urfd) / "UR_fall_detection_dataset_cam1_rgb"
    lst = [dict(video_id=f"urfd_fall_{i:02d}_cam1", source=str(cam1 / f"fall-{i:02d}-cam1-rgb"), fps_hint=30.0)
           for i in range(1, 31) if (cam1 / f"fall-{i:02d}-cam1-rgb").is_dir()]
    pd.DataFrame(lst).to_csv(SPLITS / "urfd_cam1_extract.csv", index=False)
    print(f"cam1 sequences: {len(lst)}")


if __name__ == "__main__":
    main()
