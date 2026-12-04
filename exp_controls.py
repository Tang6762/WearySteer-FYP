"""
Leakage / mistake controls. Each line re-runs the same CV with ONE thing changed, so you can show (with numbers)
why the final setup is built the way it is. These are sanity checks you run on purpose, not things to claim you did by accident.

    python exp_controls.py features_full --task binary

  PROPER                  the reference setup (subject-disjoint folds, calibration rows excluded, per-video weights)
  random row split        folds assigned at random per row -> same person in train and test (inflated)
  keep calibration rows   the alert video's baseline window stays in the test set (trivial 'alert' rows)
  subject-wide baseline   z-scores use the subject's WHOLE data (all 3 videos) -> label leaks into the baseline
  no video weighting      long videos (e.g. subject 49) dominate training
  + image size features   w, h, fps as features -> can the model detect the recording setup?
  raw, aspect FIXED       raw (non-z) features with the h/w correction   [reference for the next line]
  raw, aspect NOT fixed   same but with the portrait/landscape slump bug put back
  tuned on test folds     best of N configs picked by test score (optimistic; compare with PROPER)
Saves results/controls.csv.
"""
import argparse
import os
import numpy as np
import pandas as pd
from common import (feats_for, FEATURE_SETS, load_table, task_view, cv_predict, summarize)
from exp_sweep import sample_configs

ap = argparse.ArgumentParser()
ap.add_argument("out_dir", nargs="?", default="features_full")
ap.add_argument("--task", default="binary", choices=["binary", "3class"])
ap.add_argument("--features", default="+head+upper_body", choices=[k for k in FEATURE_SETS if k != "blink_rate_only"])
ap.add_argument("--n-tune", type=int, default=6)
a = ap.parse_args()

rows = []


def record(name, o, dt, note=""):
    r = summarize(o, a.task, dt)
    r.update(control=name, note=note)
    rows.append(r)
    print(f"{name:26s} macroF1={r['macroF1']:.3f}  drowsyRecall={r['drowsy_recall']:.3f}  videoAcc={r['video_acc']:.3f}  "
          f"FA/hr={r['false_alarms_per_hr']:.1f}  {note}")


df, dt = load_table(a.out_dir)
cols = set(df.columns)
zf = feats_for(a.features, "z", cols)
rf = feats_for(a.features, "raw", cols)
d0, _ = task_view(df, a.task)

record("PROPER", cv_predict(d0, zf), dt)

# random row split
rng = np.random.default_rng(0)
dr = d0.copy()
dr["fold"] = rng.integers(1, 6, len(dr))
record("random row split", cv_predict(dr, zf), dt, "<- same people in train and test")

# keep calibration rows
dfb, dtb = load_table(a.out_dir, keep_baseline=True)
db, _ = task_view(dfb, a.task)
record("keep calibration rows", cv_predict(db, zf), dtb, "<- trivial alert rows in test")

# subject-wide baseline (leaks label info into the normalisation)
dl = d0.copy()
zcols = [c for c in zf if c.endswith("_z")]
for c in zcols:
    base = c[:-2]
    g = dl.groupby("subject_id")[base]
    dl[c] = (dl[base] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
record("subject-wide baseline", cv_predict(dl, zf), dt, "<- baseline sees drowsy frames")

record("no video weighting", cv_predict(d0, zf, weighted=False), dt)

if {"w", "h"} <= cols:
    dz = d0.copy()
    dz["img_w"], dz["img_h"] = dz["w"].astype(float), dz["h"].astype(float)
    extra = ["img_w", "img_h"] + (["fps_est"] if "fps_est" in cols else [])
    record("+ image size features", cv_predict(dz, zf + extra), dt, "<- recording setup as a shortcut")

    record("raw, aspect FIXED", cv_predict(d0, rf), dt)
    du = d0.copy()
    ratio = (du["w"] / du["h"]).to_numpy()
    for c in ("shoulder_slump_norm", "shoulder_slump_norm_dev_60s", "shoulder_slump_norm_std_5s"):
        if c in du:
            du[c] = du[c] * ratio
    for c in ("shoulder_tilt_deg", "ear_line_tilt_deg"):
        if c in du:
            ang = np.radians(du[c].to_numpy(dtype=np.float64))
            du[c] = np.degrees(np.arctan2(np.sin(ang) * du["w"].to_numpy(), np.cos(ang) * du["h"].to_numpy()))
    record("raw, aspect NOT fixed", cv_predict(du, rf), dt, "<- the portrait/landscape bug")

# tuned on test folds (optimistic)
scores = []
for i, c in enumerate(sample_configs(a.n_tune, seed=1)):
    o = cv_predict(d0, zf, c)
    scores.append((summarize(o, a.task, dt)["macroF1"], c, o))
best = max(scores, key=lambda t: t[0])
med = float(np.median([s[0] for s in scores]))
record("tuned on test folds", best[2], dt, f"<- best of {a.n_tune} picked ON the test folds; median config {med:.3f}")

res = pd.DataFrame(rows)
os.makedirs(os.path.join(a.out_dir, "results"), exist_ok=True)
res.to_csv(os.path.join(a.out_dir, "results", "controls.csv"), index=False)
print("\nSaved results/controls.csv. Quote PROPER as the result; the others show how each shortcut changes the number.")
