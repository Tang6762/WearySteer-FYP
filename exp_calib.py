"""
exp_calib.py - how short can the per-person calibration be?   (item 11)

    python exp_calib.py features_full --task binary
    python exp_calib.py features_full --task binary --windows 30 60 120

The dataset z-scores use the first THIRD of each subject's alert video (~200 s). The app will calibrate for 30-60 s.
This script recomputes the per-subject z-scores from the first N seconds of the alert video and re-runs the same
subject-disjoint CV as exp_trees.py.

  * Evaluation rows are IDENTICAL in every setting (first-third rows stay excluded), so numbers are comparable.
  * 'third' = the dataset setting recomputed from the 0.2 s table. It should land within ~0.01 of the 0.838
    reference (small differences: the original baseline used every frame, this uses the 0.2 s rows).
  * Std floors (0.25 x median subject std) are recomputed per window length, because the app has to ship floors
    that match its calibration length. They are saved to results/calib_floors.json.
Writes results/calib_length.csv. Differences under ~0.04 macro-F1 are noise (fold std is 0.03-0.04).
"""
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
from common import find_table, load_table, task_view, cv_predict, summarize, feats_for
from build_training_table import NORM_COLS, STD_FLOOR_FRAC, BASELINE_FRACTION


def baseline_stats(alert, zbase, limit_s):
    mu, sd, n = {}, {}, {}
    for sid, g in alert.groupby("subject_id"):
        cut = g.time_s.max() * BASELINE_FRACTION if limit_s is None else limit_s
        b = g[(g.time_s <= cut) & (g.face_detected == 1)]
        mu[sid], sd[sid], n[sid] = b[zbase].mean(), b[zbase].std(), len(b)
    return pd.DataFrame(mu).T, pd.DataFrame(sd).T, pd.Series(n)


def apply_z(df, zbase, mu, sd, floor):
    ids = df.subject_id.to_numpy()
    m = mu.reindex(ids).to_numpy()
    s = sd.reindex(ids).to_numpy()
    den = np.maximum(s, floor.reindex(zbase).to_numpy()[None, :])
    den[den == 0] = np.nan
    z = (df[zbase].to_numpy(np.float64) - m) / den
    out = df.copy()
    out[[c + "_z" for c in zbase]] = z.astype(np.float32)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="features_full")
    ap.add_argument("--task", default="binary", choices=["binary", "3class"])
    ap.add_argument("--windows", nargs="+", type=float, default=[30, 60, 120])
    ap.add_argument("--params", default=None, help="optional best_params json (default: default params)")
    a = ap.parse_args()

    params = json.load(open(a.params))["params"] if a.params else None
    table = pd.read_parquet(find_table(a.out_dir))
    df, dt = load_table(a.out_dir)
    zbase = [c for c in NORM_COLS if c in df.columns and (c + "_z") in df.columns]
    alert = table[table.label == 0]
    print(f"{df.subject_id.nunique()} subjects | eval rows {len(df):,} | {len(zbase)} z-scored base features")

    settings = [("third", None)] + [(f"{int(w) if w == int(w) else w}s", w) for w in a.windows]
    rows, floors_out = [], {}
    for name, lim in settings:
        t0 = time.time()
        mu, sd, n = baseline_stats(alert, zbase, lim)
        floor = STD_FLOOR_FRAC * sd.median()
        floors_out[name] = {c: float(floor[c]) for c in zbase}
        exp_rows = (lim / 0.2) if lim else None
        low = n[n < 0.5 * exp_rows].index.tolist() if exp_rows else []
        if low:
            print(f"  WARN {name}: subjects with <50% of the expected calibration rows: {low}")
        d2 = apply_z(df, zbase, mu, sd, floor)
        d0, _ = task_view(d2, a.task)
        feats = feats_for("+head+upper_body", "z", set(d2.columns))
        o = cv_predict(d0, feats, params)
        r = summarize(o, a.task, dt)
        r.update(baseline=name, calib_rows_median=int(n.median()), n_feats=len(feats))
        rows.append(r)
        print(f"  [{a.task}] baseline={name:6s} calib rows (median) {int(n.median()):5d}  macroF1={r['macroF1']:.3f}"
              f" (+-{r['F1_fold_std']:.3f})  drowsyRecall={r['drowsy_recall']:.3f}  videoAcc={r['video_acc']:.3f}"
              f"  FA/hr={r['false_alarms_per_hr']:.1f}  ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    os.makedirs(os.path.join(a.out_dir, "results"), exist_ok=True)
    res.to_csv(os.path.join(a.out_dir, "results", "calib_length.csv"), index=False)
    json.dump(floors_out, open(os.path.join(a.out_dir, "results", "calib_floors.json"), "w"), indent=1)
    base = res.loc[res.baseline == "third", "macroF1"].iloc[0]
    print(f"\nChange vs 'third': " + ", ".join(f"{r.baseline} {r.macroF1 - base:+.3f}" for r in res.itertuples()
                                              if r.baseline != "third"))
    print("Reference from train_eval.py (every-frame baseline): binary 0.838.")
    print("Saved results/calib_length.csv and results/calib_floors.json")
