"""Download project datasets into data/raw/ (everything stays on E:).

Credentials come from <ROOT>/.env (never printed):
    KAGGLE_API_TOKEN=KGAT_...      (or KAGGLE_USERNAME + KAGGLE_KEY)
    ROBOFLOW_API_KEY=...

Usage:
    python src/data_prep/download_datasets.py le2i
    python src/data_prep/download_datasets.py urfd
    python src/data_prep/download_datasets.py roboflow
    python src/data_prep/download_datasets.py all
Already-downloaded datasets are skipped (delete the folder to re-download).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

# Keep every cache/temp on E: even when not launched from an activated venv.
_CACHE = ROOT / ".cache"
for var, sub in {
    "KAGGLE_CONFIG_DIR": "kaggle", "TEMP": "tmp", "TMP": "tmp",
    "HF_HOME": "hf", "TORCH_HOME": "torch", "YOLO_CONFIG_DIR": "ultralytics",
}.items():
    os.environ.setdefault(var, str(_CACHE / sub))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)

KAGGLE_DATASETS = {
    # name -> (kaggle ref, target folder)
    "le2i": ("tuyenldvn/falldataset-imvia", RAW / "le2i"),
    "urfd": ("shahliza27/ur-fall-detection-dataset", RAW / "urfd"),
    # extra TRAINING data for 2B (split by video/subject; never mixed into the Le2i test / URFD test)
    "mcf": ("soumicksarker/multiple-cameras-fall-dataset", RAW / "mcf"),
    "caucafall": ("tuyenldvn/caucafall", RAW / "caucafall"),
    "gmdcsa24": ("ambatipallisahasra/gmdcsa24", RAW / "gmdcsa24"),
}


def download_kaggle(name: str) -> None:
    ref, target = KAGGLE_DATASETS[name]
    done_flag = target / ".download_complete"
    if done_flag.exists():
        print(f"[{name}] already downloaded -> {target}")
        return
    if not (os.getenv("KAGGLE_API_TOKEN") or os.getenv("KAGGLE_KEY")):
        sys.exit("Missing Kaggle credentials in .env (KAGGLE_API_TOKEN).")

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    target.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] downloading {ref} -> {target} (unzip, zip removed after)")
    api.dataset_download_files(ref, path=str(target), unzip=True, quiet=False)
    n_files = sum(1 for p in target.rglob("*") if p.is_file())
    done_flag.write_text(ref)
    print(f"[{name}] done: {n_files} files in {target}")


ROBOFLOW_DATASETS = {
    # name -> (workspace, project, version, export format, target folder)
    # 4,492 imgs, classes Fall / NonFall, split train 3144 / valid 899 / test 449
    "roboflow": ("adaqqe", "fall_detection-r08in", 2, "yolov8", RAW / "roboflow_fall"),
}


def download_roboflow(name: str) -> None:
    """Export via Roboflow REST API (avoids the `roboflow` pip package, which
    pulls in opencv-python-headless and would clash with opencv-python)."""
    import time
    import zipfile

    import requests

    ws, proj, ver, fmt, target = ROBOFLOW_DATASETS[name]
    done_flag = target / ".download_complete"
    if done_flag.exists():
        print(f"[{name}] already downloaded -> {target}")
        return
    key = os.getenv("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("Missing ROBOFLOW_API_KEY in .env.")

    url = f"https://api.roboflow.com/{ws}/{proj}/{ver}/{fmt}"
    for _ in range(60):  # export may need to be generated first
        r = requests.get(url, params={"api_key": key}, timeout=60)
        r.raise_for_status()
        link = r.json().get("export", {}).get("link")
        if link:
            break
        print(f"[{name}] waiting for Roboflow to prepare export...")
        time.sleep(10)
    else:
        sys.exit(f"[{name}] export not ready after 10 min.")

    target.mkdir(parents=True, exist_ok=True)
    zip_path = target / f"{proj}_v{ver}.zip"
    print(f"[{name}] downloading {ws}/{proj} v{ver} ({fmt}) -> {target}")
    with requests.get(link, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_content(1 << 20):
                f.write(chunk)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(target)
    zip_path.unlink()
    n_files = sum(1 for p in target.rglob("*") if p.is_file())
    done_flag.write_text(f"{ws}/{proj}/{ver}/{fmt}")
    print(f"[{name}] done: {n_files} files in {target}")


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "le2i"
    all_names = list(KAGGLE_DATASETS) + list(ROBOFLOW_DATASETS)
    names = all_names if which == "all" else [which]
    for n in names:
        if n in KAGGLE_DATASETS:
            download_kaggle(n)
        elif n in ROBOFLOW_DATASETS:
            download_roboflow(n)
        else:
            sys.exit(f"Unknown dataset '{n}'. Choose: {', '.join(all_names)}, all")


if __name__ == "__main__":
    main()
