"""
Tree model (HistGradientBoosting): out-of-fold probabilities + feature-group trimming.

    python exp_trees.py features_full --task binary                     # saves results/probs_hgb_binary.parquet
    python exp_trees.py features_full --task binary --params features_full/results/best_params_binary.json
    python exp_trees.py features_full --task binary --mode trim         # drop one feature group at a time

'trim' answers: which groups can be removed with little loss? (smaller feature set = cheaper on the phone).
"""
import argparse
import json
import time
import numpy as np
from common import (G, FEATURE_SETS, feats_for, load_table, task_view, cv_predict, summarize, save_probs)

ap = argparse.ArgumentParser()
ap.add_argument("out_dir", nargs="?", default="features_full")
ap.add_argument("--task", default="binary", choices=["binary", "3class"])
ap.add_argument("--features", default="+head+upper_body", choices=[k for k in FEATURE_SETS if k != "blink_rate_only"])
ap.add_argument("--norm", default="z", choices=["raw", "z"])
ap.add_argument("--params", default=None, help="json file from exp_sweep.py")
ap.add_argument("--mode", default="cv", choices=["cv", "trim"])
a = ap.parse_args()

df, dt = load_table(a.out_dir)
d0, classes = task_view(df, a.task)
params = json.load(open(a.params))["params"] if a.params else None
feats = feats_for(a.features, a.norm, set(df.columns))
print(f"{len(feats)} features, task={a.task}, params={'default' if params is None else params}")

if a.mode == "cv":
    t0 = time.time()
    o = cv_predict(d0, feats, params)
    print(summarize(o, a.task, dt), f"({time.time() - t0:.0f}s)")
    print("saved", save_probs(a.out_dir, "hgb", a.task, o))
else:
    ref = summarize(cv_predict(d0, feats, params), a.task, dt)
    print(f"{'all features':28s} n={len(feats):3d}  macroF1={ref['macroF1']:.3f}  drowsyRecall={ref['drowsy_recall']:.3f}  "
          f"videoAcc={ref['video_acc']:.3f}  FA/hr={ref['false_alarms_per_hr']:.1f}")
    for g, cols in G.items():
        drop = set(cols) | {c + "_z" for c in cols}
        f2 = [c for c in feats if c not in drop]
        if len(f2) == len(feats):
            continue
        r = summarize(cv_predict(d0, f2, params), a.task, dt)
        print(f"{'without ' + g:28s} n={len(f2):3d}  macroF1={r['macroF1']:.3f} ({r['macroF1'] - ref['macroF1']:+.3f})  "
              f"drowsyRecall={r['drowsy_recall']:.3f}  videoAcc={r['video_acc']:.3f}  FA/hr={r['false_alarms_per_hr']:.1f}")
    print("\nA group whose removal changes macro-F1 by less than ~0.01 (check F1_fold_std) is a candidate to drop.")
