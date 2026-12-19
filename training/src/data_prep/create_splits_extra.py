"""Lock train/val splits for the EXTRA training datasets (used for Approach 2B).

Splits are by scenario / subject (never by video or camera) to avoid leakage:
    MCF        : by scenario (chute). All 8 cameras of a scenario share one side.
    CAUCAFall  : by subject (8 train / 2 val).
    GMDCSA-24  : by subject (3 train / 1 val).
'val' here is for model selection only. Final reporting stays on Le2i TEST + URFD,
which are never used for training or tuning (see create_splits.py).

Output: data/splits/extra_split.csv  (+ extra_split_info.json). Refuses to overwrite without --force.
Columns: video_id, dataset, group, label, gt_start, gt_end, fps, source, split
gt_start/gt_end are 1-based frame numbers of the fall; NaN for ADL, and NaN for
GMDCSA falls (video-level label only -> 'weak' fall timing).
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "splits"
SEED = 42


def video_fps(path: Path, default: float) -> float:
    import cv2

    cap = cv2.VideoCapture(str(path), cv2.CAP_MSMF)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps) if fps and fps > 1 else default


def build_mcf() -> pd.DataFrame:
    base = RAW / "mcf" / "dataset" / "dataset"
    lab = pd.read_csv(RAW / "mcf" / "data_tuple3.csv")
    falls = lab[lab["label"] == 1].groupby(["chute", "cam"]).agg(s=("start", "min"), e=("end", "max"))
    rows = []
    for avi in sorted(base.glob("chute*/cam*.avi")):
        chute = int(re.search(r"chute(\d+)", avi.parent.name).group(1))
        cam = int(re.search(r"cam(\d+)", avi.stem).group(1))
        key = (float(chute), float(cam))
        is_fall = key in falls.index
        rows.append({
            "video_id": f"mcf_c{chute:02d}_cam{cam}", "dataset": "mcf", "group": f"mcf_c{chute:02d}",
            "label": "fall" if is_fall else "adl",
            "gt_start": falls.loc[key, "s"] if is_fall else None,
            "gt_end": falls.loc[key, "e"] if is_fall else None,
            # AVI header says 120 fps, but the content is ~30 fps (a fall spans ~20 frames,
            # matching the 30-frame label windows) -> use 30.
            "fps": 30.0, "source": str(avi.relative_to(ROOT)),
        })
    return pd.DataFrame(rows)


def build_caucafall() -> pd.DataFrame:
    base = RAW / "caucafall" / "Dataset CAUCAFall" / "CAUCAFall"
    rows = []
    for act in sorted(p for p in base.glob("Subject.*/*") if p.is_dir()):
        subj = int(act.parent.name.split(".")[1])
        # per-frame YOLO txt: class 1 = fall, 0 = no fall (classes.txt is not a frame)
        fall_frames = []
        for t in sorted(act.glob("*.txt")):
            m = re.search(r"(\d{5})\.txt$", t.name)  # cfs1-00001.txt / cas200001.txt
            if not m:
                continue
            first = t.read_text().split()
            if first and first[0] == "1":
                fall_frames.append(int(m.group(1)))
        is_fall = act.name.lower().startswith("fall")
        slug = re.sub(r"\W+", "_", act.name.lower()).strip("_")
        rows.append({
            "video_id": f"cauca_s{subj:02d}_{slug}", "dataset": "caucafall", "group": f"cauca_s{subj:02d}",
            "label": "fall" if is_fall else "adl",
            "gt_start": min(fall_frames) if is_fall and fall_frames else None,
            "gt_end": max(fall_frames) if is_fall and fall_frames else None,
            "fps": 23.0,  # frames are PNGs; dataset videos are ~23 fps (checked from avi below if present)
            "source": str(act.relative_to(ROOT)),
        })
        avis = list(act.glob("*.avi"))
        if avis:
            rows[-1]["fps"] = video_fps(avis[0], 23.0)
    return pd.DataFrame(rows)


def build_gmdcsa() -> pd.DataFrame:
    base = next((RAW / "gmdcsa24").glob("*GMDCSA24*"))
    rows = []
    for mp4 in sorted(base.glob("Subject */*/*.mp4")):
        subj = int(mp4.parts[-3].split()[-1])
        kind = mp4.parent.name.lower()  # 'adl' or 'fall'
        rows.append({
            "video_id": f"gmdcsa_s{subj}_{kind}_{mp4.stem}", "dataset": "gmdcsa24", "group": f"gmdcsa_s{subj}",
            "label": "fall" if kind == "fall" else "adl", "gt_start": None, "gt_end": None,
            "fps": video_fps(mp4, 30.0), "source": str(mp4.relative_to(ROOT)),
        })
    return pd.DataFrame(rows)


def split_groups(df: pd.DataFrame, n_val: int, force_train=()) -> pd.DataFrame:
    groups = sorted(set(df["group"]) - set(force_train))
    random.Random(SEED).shuffle(groups)
    val = set(groups[:n_val])
    df["split"] = df["group"].map(lambda g: "val" if g in val else "train")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_csv = OUT / "extra_split.csv"
    if out_csv.exists() and not args.force:
        raise SystemExit(f"Extra split already locked ({out_csv}). Use --force only if you really mean it.")

    mcf = split_groups(build_mcf(), n_val=5, force_train=("mcf_c24",))  # c24 = ADL-only, keep as negatives
    cauca = split_groups(build_caucafall(), n_val=2)
    gmd = split_groups(build_gmdcsa(), n_val=1)
    df = pd.concat([mcf, cauca, gmd], ignore_index=True)
    assert df["video_id"].is_unique
    df.to_csv(out_csv, index=False)

    h = hashlib.sha256("".join(sorted(df["video_id"] + ":" + df["split"])).encode()).hexdigest()[:16]
    info = {"seed": SEED, "hash": h,
            "val_groups": sorted(df.loc[df.split == "val", "group"].unique()),
            "counts": df.groupby(["dataset", "split", "label"]).size().rename("n").reset_index()
                        .astype(str).to_dict("records"),
            "fall_without_timing": int((df.label.eq("fall") & df.gt_start.isna()).sum())}
    (OUT / "extra_split_info.json").write_text(json.dumps(info, indent=2))
    print(pd.crosstab(df["dataset"], [df["split"], df["label"]]))
    print("\nval groups:", info["val_groups"])
    print("falls without frame timing:", df[df.label.eq("fall") & df.gt_start.isna()]
          .groupby("dataset").size().to_dict())
    print("fps by dataset:", df.groupby("dataset")["fps"].median().round(1).to_dict())
    print(f"locked -> {out_csv} (hash {h})")


if __name__ == "__main__":
    main()
