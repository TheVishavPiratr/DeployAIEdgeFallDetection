"""Lock the train/test split BY VIDEO ID, before any feature extraction.

Outputs (in data/splits/):
    le2i_split.csv     one row per Le2i video: split in {train, test, unlabeled}
    urfd_test.csv      all 70 URFD sequences -> held-out shared test set
    roboflow_split.csv Roboflow keeps its own train/valid/test (image level)
    split_info.json    seed, counts, and a hash of the split for reproducibility

Le2i split: 80/20, stratified by (scene, label) so each scene and both classes
appear on both sides. Lecture_room / Office have no annotations -> 'unlabeled'
(never used for training or metrics).

Refuses to overwrite an existing split unless --force (the split must stay fixed).
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "splits"
SEED = 42
TEST_FRAC = 0.20


def natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def parse_le2i_annotation(txt: Path):
    """Return (fall_start, fall_end, has_header). 0/0 means no fall."""
    lines = [l.strip() for l in txt.read_text(errors="ignore").splitlines() if l.strip()]
    if len(lines) >= 2 and lines[0].isdigit() and lines[1].isdigit():
        return int(lines[0]), int(lines[1]), True
    return 0, 0, False  # header missing: no fall interval given


def build_le2i() -> pd.DataFrame:
    le2i = RAW / "le2i"
    rows = []
    for avi in sorted(le2i.rglob("*.avi"), key=lambda p: natural_key(str(p))):
        scene = avi.relative_to(le2i).parts[0]
        vid_num = re.search(r"\((\d+)\)", avi.stem).group(1)
        # annotation folder is 'Annotation_files' or 'Annotations_files'
        ann = None
        for d in ("Annotation_files", "Annotations_files"):
            cand = avi.parent.parent / d / f"{avi.stem}.txt"
            if cand.exists():
                ann = cand
                break
        if ann is None:
            start = end = None
            label, has_header = None, False
        else:
            start, end, has_header = parse_le2i_annotation(ann)
            label = "fall" if start > 0 else "adl"
        rows.append({
            "video_id": f"le2i_{scene}_{int(vid_num):03d}",
            "scene": scene,
            "label": label,
            "fall_start": start,
            "fall_end": end,
            "annotation_header": has_header,
            "video_path": str(avi.relative_to(ROOT)),
            "annotation_path": str(ann.relative_to(ROOT)) if ann else "",
        })
    df = pd.DataFrame(rows)
    assert df["video_id"].is_unique, "duplicate Le2i video ids"

    labeled = df[df["label"].notna()].copy()
    strata = labeled["scene"] + "_" + labeled["label"]
    # strata with <2 videos can't be split; merge them into the largest
    # stratum with the same label
    counts = strata.value_counts()
    small = strata.map(counts) < 2
    for idx in strata[small].index:
        lab = labeled.at[idx, "label"]
        big = counts[[s for s in counts.index if s.endswith("_" + lab) and counts[s] >= 2]]
        strata[idx] = big.idxmax()
    train_ids, test_ids = train_test_split(
        labeled["video_id"], test_size=TEST_FRAC, random_state=SEED, stratify=strata
    )
    df["split"] = "unlabeled"
    df.loc[df["video_id"].isin(train_ids), "split"] = "train"
    df.loc[df["video_id"].isin(test_ids), "split"] = "test"
    return df


def build_urfd() -> pd.DataFrame:
    base = RAW / "urfd" / "UR_fall_detection_dataset_cam0_rgb"
    rows = []
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        kind, num = d.name.split("-")[:2]  # e.g. fall-01-cam0-rgb
        rows.append({
            "video_id": f"urfd_{kind}_{num}",
            "label": "fall" if kind == "fall" else "adl",
            "n_frames": sum(1 for _ in d.glob("*.png")),
            "frames_dir": str(d.relative_to(ROOT)),
            "split": "test",
        })
    return pd.DataFrame(rows)


def build_roboflow() -> pd.DataFrame:
    base = RAW / "roboflow_fall"
    rows = []
    for split in ("train", "valid", "test"):
        for img in sorted((base / split / "images").iterdir()):
            rows.append({
                "image": str(img.relative_to(ROOT)),
                "label_file": str((base / split / "labels" / f"{img.stem}.txt").relative_to(ROOT)),
                "split": split,
            })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing locked split")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / "split_info.json"
    if lock.exists() and not args.force:
        raise SystemExit(f"Split already locked ({lock}). Use --force only if you really mean it.")

    le2i, urfd, rf = build_le2i(), build_urfd(), build_roboflow()
    le2i.to_csv(OUT / "le2i_split.csv", index=False)
    urfd.to_csv(OUT / "urfd_test.csv", index=False)
    rf.to_csv(OUT / "roboflow_split.csv", index=False)

    split_hash = hashlib.sha256(
        "".join(sorted(le2i["video_id"] + ":" + le2i["split"])).encode()
    ).hexdigest()[:16]
    info = {
        "seed": SEED,
        "test_frac": TEST_FRAC,
        "le2i_split_hash": split_hash,
        "le2i": le2i.groupby(["split", "label"], dropna=False).size().rename("n")
                    .reset_index().astype(str).to_dict("records"),
        "le2i_no_header_videos": le2i.loc[
            le2i["label"].notna() & ~le2i["annotation_header"], "video_id"].tolist(),
        "urfd": urfd["label"].value_counts().to_dict(),
        "roboflow": rf["split"].value_counts().to_dict(),
    }
    lock.write_text(json.dumps(info, indent=2))

    print("Le2i (split x label):")
    print(pd.crosstab(le2i["scene"], [le2i["split"], le2i["label"].fillna("none")]))
    print("\nURFD test:", info["urfd"])
    print("Roboflow:", info["roboflow"])
    print("No-header Le2i videos (treated as adl):", info["le2i_no_header_videos"])
    print(f"\nSplit locked -> {OUT}  (hash {split_hash})")


if __name__ == "__main__":
    main()
