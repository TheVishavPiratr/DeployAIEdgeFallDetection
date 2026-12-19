"""Build a portable dataset report (Markdown + CSVs + copies of split/label files) and zip it.

Usage:  .venv/Scripts/python.exe src/data_prep/build_dataset_report.py
Output: dataset_report/  and  dataset_report.zip  (project root)
Only metadata is packaged, never the raw videos/images themselves.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW, PROC, SPLITS = DATA / "raw", DATA / "processed", DATA / "splits"
OUT = ROOT / "dataset_report"
CSV = OUT / "csv"

APP3_CLASSES = ["normal", "fall", "fallen", "sit_down", "sitting", "lie_down", "lying", "stand_up", "crouch"]
TRACK_PREFIX = {"le2i": "le2i", "urfd": "urfd", "mcf": "mcf", "cauca": "caucafall", "gmdcsa": "gmdcsa24", "ntu": "ntu60", "upfall": "upfall"}

# Static facts per raw dataset (source / role in project).
RAW_INFO = {
    "le2i": dict(name="Le2i (ImVia) Fall Detection", source="Kaggle tuyenldvn/falldataset-imvia",
                 modality="RGB video (.avi) + per-video annotation .txt (fall start/end frame, bbox)",
                 camera="High (ceiling/corner)", role="Train/val (Coffee_room, Home) + held-out TEST (26 videos); Lecture_room/Office unlabeled -> labels from OmniFall",
                 license="Research / non-commercial - verify with original authors"),
    "urfd": dict(name="UR Fall Detection (URFD)", source="Kaggle shahliza27/ur-fall-detection-dataset",
                 modality="RGB frame sequences (.png), cam0; labels CSV", camera="Eye level (~1 m, side)",
                 role="TEST ONLY (30 falls + 40 ADL) - never used for training/tuning",
                 license="Research / non-commercial - verify with original authors"),
    "mcf": dict(name="Multiple Cameras Fall (MCF / chute)", source="Kaggle soumicksarker/multiple-cameras-fall-dataset",
                modality="RGB video (.avi), 24 scenarios x 8 cameras", camera="High (8 ceiling cams)",
                role="Train/val (grouped by scenario)", license="Research / non-commercial - verify with original authors"),
    "caucafall": dict(name="CAUCAFall", source="Kaggle tuyenldvn/caucafall",
                      modality="RGB video (.avi) + frames (.png) + YOLO-style .txt labels", camera="High-ish (room corner)",
                      role="Train/val (grouped by subject)", license="Research / academic - verify with original authors"),
    "gmdcsa24": dict(name="GMDCSA-24", source="Kaggle ambatipallisahasra/gmdcsa24 (GitHub ekramalam/GMDCSA24)",
                     modality="RGB video (.mp4) + CSV annotations", camera="Eye level / low",
                     role="Train/val (grouped by subject); only real eye-level training video data",
                     license="See LICENSE in dataset folder"),
    "ntu60": dict(name="NTU RGB+D 60 (2D skeletons, HRNet)", source="Kaggle hungkhoi/skeleton-data-of-ntu-rgbd-60-dataset",
                  modality="Pre-extracted COCO-17 2D skeletons (single .pkl, no video)", camera="Eye level (Kinect, 3 angles)",
                  role="Eye-level model train/val (A43 falling + daily actions)", license="NTU ROSE Lab research licence (request-based) - verify"),
    "upfall": dict(name="UP-Fall Detection", source="Hugging Face hanhutdev/UP_fall_dataset",
                   modality="RGB frames (.jpg) per Subject/Activity/Trial/Camera + metadata.csv", camera="Eye level (1.82 m, lateral + frontal)",
                   role="Eye-level train (subjects 1-14) / val (15-17); fall activities 1-5 only (ADL 6-11 not downloaded)", license="Research / non-commercial - verify with original authors"),
    "omnifall": dict(name="OmniFall (labels/splits repo)", source="Hugging Face simplexsigil2/omnifall",
                     modality="Unified frame-wise label CSVs + parquet split configs; synthetic AV1 video tar (unextracted)",
                     camera="Mixed", role="Source of 16-class temporal labels for Le2i/MCF/CAUCAFall/GMDCSA; synthetic data NOT used",
                     license="See README in folder"),
    "roboflow_fall": dict(name="Roboflow fall_detection v2", source="Roboflow Universe adaqqe/fall_detection-r08in v2",
                          modality="Images (.jpg) + YOLO bbox labels (.txt); classes Fall / NonFall", camera="Mixed",
                          role="App 1 YOLO fall/non-fall detector training", license="CC BY 4.0"),
}


def human(n: float) -> str:
    for u in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} PB"


def scan_raw():
    summary, types = [], []
    for d in sorted(p for p in RAW.iterdir() if p.is_dir()):
        cnt, size = Counter(), Counter()
        for dp, dn, fn in os.walk(d):
            if ".cache" in Path(dp).parts:
                continue
            for f in fn:
                ext = Path(f).suffix.lower().lstrip(".") or "(none)"
                cnt[ext] += 1
                try:
                    size[ext] += os.path.getsize(os.path.join(dp, f))
                except OSError:
                    pass
        info = RAW_INFO.get(d.name, {})
        summary.append(dict(folder=f"data/raw/{d.name}", dataset=info.get("name", d.name), files=sum(cnt.values()),
                            size_bytes=sum(size.values()), size=human(sum(size.values())),
                            main_types=", ".join(f"{k}:{v}" for k, v in cnt.most_common(4)), **{k: info.get(k, "") for k in
                            ["source", "modality", "camera", "role", "license"]}))
        types += [dict(folder=d.name, extension=k, files=v, size_bytes=size[k], size=human(size[k])) for k, v in cnt.most_common()]
    return pd.DataFrame(summary), pd.DataFrame(types)


def dir_tree(base: Path, max_depth=3, max_children=6) -> str:
    lines = []

    def walk(p: Path, depth: int, prefix: str):
        try:
            kids = sorted((k for k in p.iterdir() if k.name != ".cache"), key=lambda k: (k.is_file(), k.name))
        except OSError:
            return
        dirs, files = [k for k in kids if k.is_dir()], [k for k in kids if k.is_file()]
        shown = dirs[:max_children]
        for k in shown:
            lines.append(f"{prefix}{k.name}/")
            if depth < max_depth:
                walk(k, depth + 1, prefix + "    ")
        if len(dirs) > len(shown):
            lines.append(f"{prefix}... (+{len(dirs) - len(shown)} more folders)")
        exts = Counter(f.suffix.lower() or f.name for f in files)
        if exts:
            lines.append(prefix + "[files] " + ", ".join(f"{v} x {k}" for k, v in exts.most_common(5)))

    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        lines.append(f"{d.name}/")
        walk(d, 1, "    ")
    return "\n".join(lines)


def scan_tracks():
    rows = []
    for p in sorted(glob.glob(str(PROC / "keypoints_npy/tracks/*.npz"))):
        vid = Path(p).stem
        z = np.load(p, allow_pickle=False)
        fr = z["frame"]
        rows.append(dict(video_id=vid, dataset=TRACK_PREFIX.get(vid.split("_")[0], vid.split("_")[0]),
                         n_pose_frames=len(fr), first_frame=int(fr.min()) if len(fr) else -1,
                         last_frame=int(fr.max()) if len(fr) else -1, approx_duration_s=round((fr.max() + 1) / float(z["fps"]), 2) if len(fr) else 0,
                         fps_src=float(z["fps_src"]), fps=float(z["fps"]), width=int(z["width"]), height=int(z["height"]),
                         n_track_ids=len(np.unique(z["tid"])), mean_det_conf=round(float(z["conf"].mean()), 3) if len(fr) else 0,
                         mean_kpt_conf=round(float(z["kpts"][..., 2].mean()), 3) if len(fr) else 0,
                         file_bytes=os.path.getsize(p)))
    return pd.DataFrame(rows)


def scan_arrays():
    arrays, dists = [], []
    sets = [("windows", PROC / "keypoints_npy", "windows", ["no_fall", "fall"]),
            ("app3_eye", PROC / "keypoints_npy/app3", "eye", APP3_CLASSES),
            ("app3_high", PROC / "keypoints_npy/app3", "high", APP3_CLASSES)]
    for name, d, stem, classes in sets:
        X = np.load(d / f"{stem}_X.npy", mmap_mode="r")
        y = np.load(d / f"{stem}_y.npy")
        m = pd.read_csv(d / f"{stem}_meta.csv")
        for f, a in [(f"{stem}_X.npy", X), (f"{stem}_y.npy", y)]:
            arrays.append(dict(set=name, file=str((d / f).relative_to(ROOT)).replace("\\", "/"), shape=str(tuple(a.shape)),
                               dtype=str(a.dtype), size=human(os.path.getsize(d / f))))
        arrays.append(dict(set=name, file=str((d / f"{stem}_meta.csv").relative_to(ROOT)).replace("\\", "/"),
                           shape=f"({len(m)} rows)", dtype="columns: " + ", ".join(m.columns), size=human(os.path.getsize(d / f"{stem}_meta.csv"))))
        m["label"] = [classes[i] for i in y]
        g = m.groupby(["dataset", "role", "label"]).size().reset_index(name="windows")
        g.insert(0, "set", name)
        dists.append(g)
    return pd.DataFrame(arrays), pd.concat(dists, ignore_index=True)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |")
    return "\n".join(out)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    CSV.mkdir(parents=True)
    (OUT / "splits").mkdir()
    (OUT / "labels").mkdir()
    (OUT / "processed_meta").mkdir()

    raw_sum, raw_types = scan_raw()
    tracks = scan_tracks()
    arrays, dists = scan_arrays()

    raw_sum.to_csv(CSV / "raw_datasets_summary.csv", index=False)
    raw_types.to_csv(CSV / "raw_file_types.csv", index=False)
    tracks.to_csv(CSV / "processed_tracks_inventory.csv", index=False)
    arrays.to_csv(CSV / "processed_arrays.csv", index=False)
    dists.to_csv(CSV / "processed_window_label_distribution.csv", index=False)

    # video-level split tables
    le2i = pd.read_csv(SPLITS / "le2i_split.csv")
    extra = pd.read_csv(SPLITS / "extra_split.csv")
    urfd = pd.read_csv(SPLITS / "urfd_test.csv")
    ntu = pd.read_csv(SPLITS / "ntu_split.csv")
    robo = pd.read_csv(SPLITS / "roboflow_split.csv")
    upf = pd.read_csv(SPLITS / "upfall_extract.csv") if (SPLITS / "upfall_extract.csv").exists() else pd.DataFrame(columns=["subject"])
    vid = pd.concat([
        le2i.assign(dataset="le2i", label=le2i["label"].fillna("unlabeled")).groupby(["dataset", "split", "label"]).size(),
        extra.groupby(["dataset", "split", "label"]).size(),
        urfd.assign(dataset="urfd").groupby(["dataset", "split", "label"]).size(),
        ntu.assign(dataset="ntu60", label=np.where(ntu["action"] == 43, "fall(A43)", "adl")).groupby(["dataset", "split", "label"]).size(),
        robo.assign(dataset="roboflow_fall(images)", label="images").groupby(["dataset", "split", "label"]).size(),
        upf.assign(dataset="upfall", split=np.where(upf["subject"] >= 15, "val", "train"), label="fall").groupby(["dataset", "split", "label"]).size(),
    ]).reset_index(name="count")
    vid.to_csv(CSV / "splits_video_counts.csv", index=False)
    ntu.groupby(["action", "split"]).size().unstack(fill_value=0).reset_index().to_csv(CSV / "ntu60_action_counts.csv", index=False)

    # copy small metadata files
    for f in SPLITS.iterdir():
        shutil.copy2(f, OUT / "splits" / f.name)
    for f in (RAW / "omnifall/labels").glob("*.csv"):
        shutil.copy2(f, OUT / "labels" / f"omnifall_{f.name}")
    for f in (RAW / "urfd/labels").glob("*.csv"):
        shutil.copy2(f, OUT / "labels" / f"urfd_{f.name}")
    for f in (RAW / "gmdcsa24").rglob("*.csv"):
        shutil.copy2(f, OUT / "labels" / f"gmdcsa24_{f.parent.name.replace(' ', '')}_{f.name}")
    for f in (RAW / "mcf").rglob("*.csv"):
        shutil.copy2(f, OUT / "labels" / f"mcf_{f.name}")
    for f in (RAW / "caucafall").rglob("*.xlsx"):
        shutil.copy2(f, OUT / "labels" / f"caucafall_{f.name.replace(' ', '_')}")
    shutil.copy2(RAW / "roboflow_fall/data.yaml", OUT / "labels" / "roboflow_data.yaml")
    for f in list((PROC / "keypoints_npy").glob("*_meta.csv")) + list((PROC / "keypoints_npy/app3").glob("*_meta.csv")):
        pref = "app3_" if f.parent.name == "app3" else ""
        shutil.copy2(f, OUT / "processed_meta" / f"{pref}{f.name}")

    tree_raw = dir_tree(RAW)
    (OUT / "folder_tree_raw.txt").write_text(tree_raw, encoding="utf-8")

    # ---------- Markdown ----------
    tot_raw = raw_sum["size_bytes"].sum()
    trk = tracks.groupby("dataset").agg(videos=("video_id", "count"), pose_frames=("n_pose_frames", "sum"),
                                        src_fps=("fps_src", lambda s: f"{s.min():g}" if s.min() == s.max() else (", ".join(f"{v:g}" for v in sorted(s.unique())) if s.nunique() <= 3 else f"{s.min():.2f}-{s.max():.2f}")),
                                        resolutions=("width", lambda s: ", ".join(sorted({f"{w}x{h}" for w, h in zip(s, tracks.loc[s.index, 'height'])}))),
                                        mean_duration_s=("approx_duration_s", lambda s: round(s.mean(), 1)),
                                        mean_kpt_conf=("mean_kpt_conf", lambda s: round(s.mean(), 3))).reset_index()
    def pv(sub):
        t = sub.pivot_table(index=["set", "dataset", "role"], columns="label", values="windows", aggfunc="sum", fill_value=0)
        t["total"] = t.sum(axis=1)
        return t.reset_index()
    piv_bin = pv(dists[dists.set == "windows"])
    piv_mc = pv(dists[dists.set != "windows"])
    piv_mc = piv_mc[["set", "dataset", "role"] + [c for c in APP3_CLASSES if c in piv_mc.columns] + ["total"]]

    md = f"""# Dataset Report — Fall Detection Project

_Generated automatically by `src/data_prep/build_dataset_report.py` on {pd.Timestamp.now():%Y-%m-%d}._
Academic, non-commercial coursework. **All data are public datasets**; this package contains only
metadata (summaries, splits, labels) — not the raw videos/images. Get those from the sources listed below.

## 1. Overview
| Item | Value |
|---|---|
| Raw datasets | {len(raw_sum)} folders, {raw_sum['files'].sum():,} files, {human(tot_raw)} |
| Processed skeleton tracks | {len(tracks):,} `.npz` files ({human(tracks['file_bytes'].sum())}) |
| Training window sets | 3 (`windows`, `app3/eye`, `app3/high`) |
| Common frame rate | all data resampled to **15 fps** |
| Pose format | COCO-17 keypoints `(x, y, conf)` from YOLO11-pose (NTU: HRNet 2D) |
| Model input window | `(3, 30, 17)` = channels x 30 frames (2 s) x 17 joints, float16 |

Pipeline: `data/raw` → `download_datasets.py` → `create_splits*.py` → `data/splits` →
`extract_skeletons.py` / `convert_ntu60.py` → `data/processed/keypoints_npy/tracks/*.npz` → window builders
(`app2b_pose_stgcn.py`, `app3_camera_multiclass.py`) → `windows_*.npy`, `app3/{{eye,high}}_*.npy`.

## 2. Raw datasets (`data/raw/`)
{md_table(raw_sum[['folder', 'dataset', 'files', 'size', 'main_types', 'camera']])}

### Source, modality, role, licence
{md_table(raw_sum[['folder', 'source', 'modality', 'role', 'license']])}

Notes:
- **Le2i**: 190 videos. 130 labeled (Coffee_room_01/02, Home_01/02) → 104 train / 26 **test**; 60 Lecture_room/Office videos have no annotation files (labels from OmniFall). 3 videos have annotation files without header.
- **URFD** and **Le2i test** are strictly held-out test sets.
- **UP-Fall**: {raw_sum.loc[raw_sum.folder=='data/raw/upfall','files'].iloc[0]:,} files on disk (repo has 89,769 for activities 1-5); {int((tracks.dataset=='upfall').sum())} camera folders converted to tracks (`data/splits/upfall_extract.csv`). Download with `download_upfall.py` (resumable).
- **GMDCSA-24** falls have only video-level labels: App 2B estimates the onset for train subjects only, so its val subject (s3) has 0 binary fall windows by design (evaluated video-level). App 3 uses OmniFall timings and does include them.
- **OmniFall** `data_files/omnifall-synthetic_av1.tar` (~9 GB) is synthetic video, kept but unused (real data only).
- File-type breakdown per folder: `csv/raw_file_types.csv`; folder tree: `folder_tree_raw.txt`.

## 3. Splits (`data/splits/`) — video-level counts
{md_table(vid)}

Split rules: seed 42; grouped by subject/scenario so the same person/scene never appears in train and val
(val groups: {', '.join(json.load(open(SPLITS / 'extra_split_info.json'))['val_groups'])}). NTU: per-action counts in `csv/ntu60_action_counts.csv`.

| File | Content |
|---|---|
| `le2i_split.csv` | video_id, scene, label, fall_start/end (frames), annotation paths, split |
| `extra_split.csv` | MCF / CAUCAFall / GMDCSA-24 videos: group, label, gt_start/end, fps, source, split |
| `extract_le2i_extra.csv` | the 60 unlabeled Le2i Lecture_room/Office videos |
| `urfd_test.csv` | 70 URFD sequences (label, n_frames, frames_dir) — test only |
| `ntu_split.csv` | 6,714 NTU clips: action id, split, frames, persons |
| `roboflow_split.csv` | 4,492 images + YOLO label file, split |
| `upfall_extract.csv` | UP-Fall camera folders: subject, activity, trial, camera, frames, fps |
| `split_info.json`, `extra_split_info.json` | seeds, hashes, val groups, counts |

## 4. Processed data (`data/processed/keypoints_npy/`)

### 4.1 Skeleton tracks — `tracks/<video_id>.npz` (one per video)
Keys: `frame` (N,) int32 frame index at 15 fps · `tid` (N,) track id · `box` (N,4) xyxy px · `conf` (N,) detection conf ·
`kpts` (N,17,3) x, y, keypoint conf · `fps_src`, `fps`, `width`, `height` scalars.

{md_table(trk)}

Per-video details: `csv/processed_tracks_inventory.csv`.

### 4.2 Window arrays
{md_table(arrays)}

- `windows_*` — binary (0 = no_fall, 1 = fall) for App 2B (GRU / ST-GCN). Meta cols: video_id, dataset, role, t0 (s).
- `app3/high_*` — high-camera multi-class (Le2i, MCF, CAUCAFall). `app3/eye_*` — eye-level multi-class (GMDCSA-24, NTU60, UP-Fall once its tracks exist).
- App 3 classes (index): {', '.join(f'{i}={c}' for i, c in enumerate(APP3_CLASSES))} (crouch currently empty).
- OmniFall label ids (16): see `labels/omnifall_label2id.csv`.

### 4.3 Window label distribution (dataset x role)
Binary windows (App 2B):

{md_table(piv_bin)}

Multi-class windows (App 3):

{md_table(piv_mc)}

Le2i **test** and **URFD** are never windowed for training; they are evaluated video-by-video from their tracks.
Windows: 2 s (30 frames @ 15 fps), stride 0.2 s; `role` = train / val after the group split.

## 5. Package contents
| Path | Description |
|---|---|
| `DATASETS.md` | this file |
| `csv/raw_datasets_summary.csv` | one row per raw dataset (size, files, source, licence, role) |
| `csv/raw_file_types.csv` | file count/size per extension per dataset |
| `csv/splits_video_counts.csv` | videos per dataset x split x label |
| `csv/ntu60_action_counts.csv` | NTU clips per action x split |
| `csv/processed_tracks_inventory.csv` | every `.npz` track: frames, fps, resolution, confidences |
| `csv/processed_arrays.csv` | shapes/dtypes of all `.npy` arrays |
| `csv/processed_window_label_distribution.csv` | windows per set x dataset x role x label |
| `splits/` | exact copies of all split files |
| `labels/` | OmniFall, URFD, GMDCSA-24, MCF label CSVs, CAUCAFall details xlsx, Roboflow data.yaml |
| `processed_meta/` | window meta CSVs (row i ↔ X[i], y[i]) |
| `folder_tree_raw.txt` | folder structure of `data/raw` |

## 6. Rebuilding the data
1. `python src/data_prep/download_datasets.py <le2i|urfd|mcf|caucafall|gmdcsa24|roboflow>` (needs Kaggle / Roboflow keys in `.env`); NTU60 pkl from Kaggle, UP-Fall and OmniFall from Hugging Face.
2. `python src/data_prep/create_splits.py` and `create_splits_extra.py`
3. `python src/data_prep/extract_skeletons.py` and `convert_ntu60.py`
4. Windows are built by the training scripts in `src/approaches/`.
"""
    (OUT / "DATASETS.md").write_text(md, encoding="utf-8")

    zip_path = shutil.make_archive(str(ROOT / "dataset_report"), "zip", root_dir=ROOT, base_dir="dataset_report")
    print("wrote", OUT, "and", zip_path, human(os.path.getsize(zip_path)))


if __name__ == "__main__":
    main()
