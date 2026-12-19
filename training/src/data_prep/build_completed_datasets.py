"""Build datasets_completed/: one folder per COMPLETE dataset with its raw data, processed data and splits.

No data is copied (E: has no room for a second 43 GB copy):
  raw/        = NTFS directory junction -> data/raw/<name>        (same files, 0 extra bytes)
  processed/  = NTFS hard links to data/processed/... files       (same files, 0 extra bytes)
  splits/     = hard links to the split CSVs that cover this dataset
Original paths under data/ keep working. Incomplete datasets (UP-Fall) are left out.
Deleting datasets_completed/ is safe (removes only the links), but do NOT delete files inside raw/ - they are the originals.

Usage: .venv/Scripts/python.exe src/data_prep/build_completed_datasets.py
"""
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "datasets_completed"
TRACKS = DATA / "processed" / "keypoints_npy" / "tracks"
KP = DATA / "processed" / "keypoints_npy"

# name -> (track-file prefix or None, split files)
DATASETS = {
    "le2i": ("le2i_", ["le2i_split.csv", "extract_le2i_extra.csv", "split_info.json"]),
    "urfd": ("urfd_", ["urfd_test.csv", "split_info.json"]),
    "mcf": ("mcf_", ["extra_split.csv", "extra_split_info.json"]),
    "caucafall": ("cauca_", ["extra_split.csv", "extra_split_info.json"]),
    "gmdcsa24": ("gmdcsa_", ["extra_split.csv", "extra_split_info.json"]),
    "ntu60": ("ntu_", ["ntu_split.csv"]),
    "roboflow_fall": (None, ["roboflow_split.csv", "split_info.json"]),
    "omnifall": (None, []),
}
EXCLUDED = {"upfall": "partial download (27% of fall activities) - not complete"}


def junction(link: Path, target: Path):
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)


def hardlink(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.link(src, dst)


def remove_tree_safely(p: Path):
    """Remove OUT without ever following junctions into data/raw."""
    for d in p.iterdir():
        sub = d / "raw"
        if os.path.lexists(sub):
            os.rmdir(sub)  # removes the junction itself only
    shutil.rmtree(p)


def main():
    if OUT.exists():
        remove_tree_safely(OUT)
    OUT.mkdir()
    rows = []
    for name, (prefix, splits) in DATASETS.items():
        d = OUT / name
        d.mkdir()
        junction(d / "raw", DATA / "raw" / name)
        n = 0
        if prefix:
            for f in TRACKS.glob(f"{prefix}*.npz"):
                hardlink(f, d / "processed" / "tracks" / f.name)
                n += 1
        for s in splits:
            hardlink(DATA / "splits" / s, d / "splits" / s)
        rows.append((name, n, ", ".join(splits) or "-"))

    # training windows mix several datasets -> one shared folder
    shared = OUT / "_combined_training_windows"
    for f in list(KP.glob("windows_*")) + list((KP / "app3").glob("*")):
        hardlink(f, shared / ("app3" if f.parent.name == "app3" else ".") / f.name)

    lines = ["# Completed datasets", "",
             "One folder per complete dataset: `raw/` (original files), `processed/tracks/` (pose tracks, `.npz`), "
             "`splits/` (split files that cover it).", "",
             "**No data is duplicated.** `raw/` is an NTFS junction to `data/raw/<name>` and the processed/split files "
             "are hard links, so this folder uses no extra disk space and the original `data/` paths still work. "
             "Deleting `datasets_completed/` only removes the links; deleting files *inside* `raw/` deletes the originals.",
             "", "| Dataset | Pose tracks | Split files |", "|---|---|---|"]
    lines += [f"| {n} | {k} | {s} |" for n, k, s in rows]
    lines += ["", "`_combined_training_windows/` holds the model-ready window arrays (`windows_*`, `app3/eye_*`, `app3/high_*`); "
              "they mix several datasets, see `dataset_report/DATASETS.md`.", "",
              "Notes: `roboflow_fall` has no pose tracks (its images are used directly by App 1; they are URFD depth frames, see MODEL_PROBLEMS_REPORT.md). `omnifall` is a label "
              "source (frame-wise labels for Le2i/MCF/CAUCAFall/GMDCSA-24/UP-Fall) and includes an unused 9 GB synthetic "
              "video tar. MCF, CAUCAFall and GMDCSA-24 share `extra_split.csv`.", "", "## Not included (incomplete)"]
    lines += [f"- **{k}** - {v}" for k, v in EXCLUDED.items()]
    lines += ["", "To share a single dataset as real files, copy its folder (Windows Explorer and robocopy copy the "
              "junction's contents) or zip it. Rebuild with `src/data_prep/build_completed_datasets.py`."]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
