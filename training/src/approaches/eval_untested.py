"""Test the trained models that lost model selection on VAL (so they were never run on the test sets).

Report only, for comparison: the deployed choice stays the VAL winner. Picking a model because of these
test numbers would leak the test set.
    app2b_stgcn            -> Le2i test + URFD   (threshold/k from its own VAL tuning)
    app3_high_gru          -> Le2i test          (state machine from its own VAL tuning)
    app3_eye_gru           -> URFD
Writes results/untested_models_summary.csv and results/untested_models_per_video.csv (existing summaries untouched).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "approaches"))
import app2b_pose_stgcn as b  # noqa: E402
import app3_camera_multiclass as a3  # noqa: E402
from app1_bbox_tracker import metrics  # noqa: E402


def main():
    rows, per = [], []
    # 2B ST-GCN
    model, ck = b.load_model("stgcn")
    vids = b.video_table()
    test = vids[(vids.role == "test") & np.array([(b.TRACKS / f"{v}.npz").exists() for v in vids.video_id])]
    df = b.score_videos(test, {v: b.video_probs(model, v) for v in test.video_id}, ck["thr"], ck["k"])
    df["model"] = "app2b_stgcn"
    per.append(df)
    for n, s in [("le2i_test", df[df.dataset == "le2i"]), ("urfd", df[df.dataset == "urfd"]), ("all_test", df)]:
        rows.append({"model": "app2b_stgcn", "eval_set": n, **metrics(s), "val_f1": ck["val_video"]["f1"],
                     "params": json.dumps({"thr": ck["thr"], "k": ck["k"]})})
    # App 3 GRUs
    reg = a3.registry()
    for group in ["high", "eye"]:
        model, ck = a3.load(group, "gru")
        test = reg[(reg.group == group) & (reg.role == "test")]
        df = a3.score(test, a3.Bank(test).probs(model), ck["sm"])
        df["model"] = f"app3_{group}_gru"
        per.append(df)
        for n, s in df.groupby("dataset"):
            rows.append({"model": f"app3_{group}_gru", "eval_set": n, **metrics(s), "val_f1": ck["val_video"]["f1"],
                         "params": json.dumps(ck["sm"])})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "untested_models_summary.csv", index=False)
    pd.concat(per, ignore_index=True).to_csv(ROOT / "results" / "untested_models_per_video.csv", index=False)
    print(out.drop(columns=["params"]).to_string(index=False))


if __name__ == "__main__":
    main()
