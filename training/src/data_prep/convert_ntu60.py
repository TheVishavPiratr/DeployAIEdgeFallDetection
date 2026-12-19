"""Convert NTU RGB+D 60 2D keypoints (PYSKL ntu60_hrnet.pkl, HRNet COCO-17, 30 fps, 1920x1080)
into the per-video track files used everywhere else (data/processed/keypoints_npy/tracks/ntu_*.npz).

The pickle is loaded through an allow-list unpickler (numpy arrays only).
Kept samples (single-person actions only; A50-A60 are two-person interactions):
    A43 falling down (all)  A8 sit down  A9 stand up  A6 pick up  A27 jump up  (all)
    + a fixed random subset of the remaining single-person actions as 'normal' negatives.
Writes data/splits/ntu_split.csv (video_id, action, split from the official cross-subject split).

    python src/data_prep/convert_ntu60.py
"""
import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PKL = ROOT / "data" / "raw" / "ntu60" / "ntu60_hrnet.pkl"
OUT = ROOT / "data" / "processed" / "keypoints_npy" / "tracks"
KEEP_ALL = {43, 8, 9, 6, 27}          # 1-based NTU action ids
N_OTHER = 2000                        # random negatives from the other single-person actions
SEED = 42


class _NumpyOnly(pickle.Unpickler):
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode"),
               ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        if module.startswith("numpy._core"):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                module = module.replace("numpy._core", "numpy.core")
        return super().find_class(module, name)


def main():
    data = _NumpyOnly(io.BytesIO(PKL.read_bytes())).load()
    split = {name: set(v) for name, v in data["split"].items()}
    ann = data["annotations"]
    rng = np.random.RandomState(SEED)
    single = [a for a in ann if a["label"] + 1 <= 49]
    others = [a for a in single if a["label"] + 1 not in KEEP_ALL]
    pick = {id(a) for a in single if a["label"] + 1 in KEEP_ALL}
    pick |= {id(others[i]) for i in rng.choice(len(others), N_OTHER, replace=False)}
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for a in single:
        if id(a) not in pick:
            continue
        fd = a["frame_dir"]
        vid = f"ntu_{fd}"
        kp, sc = a["keypoint"], a["keypoint_score"]          # (M, T, 17, 2), (M, T, 17)
        M, T = kp.shape[:2]
        F, TID, B, C, K = [], [], [], [], []
        for m in range(M):
            for t in range(T):
                s = sc[m, t]
                if s.max() < 0.05:
                    continue
                vis = s > 0.2
                pts = kp[m, t][vis] if vis.sum() >= 2 else kp[m, t]
                F.append(t + 1), TID.append(m + 1)
                B.append((pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()))
                C.append(float(s.mean()))
                K.append(np.concatenate([kp[m, t], s[:, None]], 1))
        h, w = a.get("img_shape", (1080, 1920))
        np.savez_compressed(OUT / f"{vid}.npz", frame=np.array(F, np.int32), tid=np.array(TID, np.int32),
                            box=np.array(B, np.float32).reshape(-1, 4), conf=np.array(C, np.float32),
                            kpts=np.array(K, np.float32).reshape(-1, 17, 3), fps_src=30.0, fps=15.0,
                            height=h, width=w)
        sp = "train" if fd in split.get("xsub_train", ()) else "val" if fd in split.get("xsub_val", ()) else "?"
        rows.append((vid, a["label"] + 1, sp, T, M))
    df = pd.DataFrame(rows, columns=["video_id", "action", "split", "frames", "persons"])
    df.to_csv(ROOT / "data" / "splits" / "ntu_split.csv", index=False)
    print(df.groupby(["split"]).size().to_dict(), "| falls:", df[df.action == 43].groupby("split").size().to_dict())


if __name__ == "__main__":
    main()
