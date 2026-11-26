"""
Train + test on the UTA table with subject-disjoint folds, plus feature-group ablations and baselines.

    pip install scikit-learn            # (xgboost optional: --model xgb)
    python train_eval.py features_full
    python train_eval.py features_full --quick          # z-scores only, 3-class + binary, fewer experiments

How it is evaluated (the part that keeps the numbers honest)
  * Folds = the 5 original UTA folds (Fold1..Fold5, in the video name). Each person is in exactly one fold,
    so every test person is unseen during training. (--folds group uses GroupKFold on subject_id instead.)
  * Rows with in_baseline==1 (the calibration window of the alert video) and usable==0 are dropped.
  * Training uses 1 row per --train-every-s seconds (default 1.0 s) because 0.2 s rows are near-duplicates;
    testing uses ALL rows. Each training video gets equal total weight (so long videos / subject 49 don't dominate).
  * Baselines: majority class, and blink_rate_per_min alone.

Reported per experiment (pooled over all test folds):
  macroF1 (+/- std across folds), drowsy recall, drowsy precision, video-level accuracy (majority vote per video),
  false alarms per hour on ALERT videos (drowsy predictions smoothed over 10 s, rising edges counted).
Results are saved to <out_dir>/results/ablation_results.csv and best_predictions_<task>.parquet.
"""
import argparse
import os
import re
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, precision_score, confusion_matrix
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

# ----------------------------- feature groups -----------------------------
G = dict(
    face_inst=["ear", "ear_min", "mar", "mouth_open_norm", "iris_x_left", "iris_x_right", "brow_eye_dist_norm"],
    head_inst=["head_pitch", "head_yaw", "head_roll", "nose_eye_dist_norm"],
    pose_inst=["shoulder_slump_norm", "shoulder_tilt_deg", "ear_line_tilt_deg", "head_lateral_offset",
               "hand_nose_dist_norm", "wrists_visible"],
    eye_temporal=["ear_norm", "ear_vel", "ear_mean_5s", "ear_std_5s", "closure_run_s", "blink_count_60s",
                  "blink_rate_per_min", "blink_dur_mean_60s", "blink_dur_max_60s", "blink_amp_mean_60s",
                  "blink_vel_mean_60s", "last_blink_dur_s", "last_blink_amp", "last_blink_vel",
                  "time_since_last_blink_s", "blink_freq_cum", "microsleep_count_60s",
                  "perclos_r70_10s", "perclos_r70_30s", "perclos_r70_60s",
                  "perclos_fixed02_10s", "perclos_fixed02_30s", "perclos_fixed02_60s"],
    mouth_temporal=["mar_mean_5s", "mar_max_5s", "yawn_run_s", "yawn_count_180s"],
    head_temporal=["head_pitch_dev", "head_yaw_dev", "head_pitch_vel", "head_pitch_std_5s", "head_yaw_std_5s",
                   "head_off_neutral_frac_10s", "head_nod_count_30s", "gaze_x_std_5s"],
    pose_temporal=["shoulder_slump_norm_dev_60s", "shoulder_slump_norm_std_5s", "hand_near_face_frac_10s"],
)
FEATURE_SETS = {
    "blink_rate_only": ["blink_rate_per_min"],
    "eyes+mouth":      G["face_inst"] + G["eye_temporal"] + G["mouth_temporal"],
    "+head":           G["face_inst"] + G["eye_temporal"] + G["mouth_temporal"] + G["head_inst"] + G["head_temporal"],
    "+head+upper_body": sum(G.values(), []),
}


def feats_for(name, norm, cols):
    f = FEATURE_SETS[name]
    if norm == "z":
        f = [c + "_z" if (c + "_z") in cols else c for c in f]
    return [c for c in dict.fromkeys(f) if c in cols]


# ----------------------------- models -----------------------------
def make_model(name):
    if name == "majority":
        from sklearn.dummy import DummyClassifier
        return DummyClassifier(strategy="prior"), None
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=31,
                                              min_samples_leaf=100, l2_regularization=1.0,
                                              early_stopping=False, random_state=0), "sample_weight"
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(300, min_samples_leaf=50, n_jobs=-1, random_state=0)), \
            "randomforestclassifier__sample_weight"
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.8, n_jobs=-1, tree_method="hist", random_state=0), "sample_weight"
    raise ValueError(name)


# ----------------------------- metrics -----------------------------
def false_alarms_per_hour(d, drowsy_cls, dt, smooth_s=10.0):
    """Alert videos only. Drowsy predictions smoothed over smooth_s seconds; each rising edge = 1 alarm."""
    n_alarm, rows = 0, 0
    win = max(1, int(round(smooth_s / dt)))
    for _, v in d[d.y == 0].groupby("video"):
        flag = (v.sort_values("time_s").pred.to_numpy() == drowsy_cls).astype(float)
        sm = pd.Series(flag).rolling(win, min_periods=1).mean().to_numpy() > 0.5
        n_alarm += int(((sm[1:] == 1) & (sm[:-1] == 0)).sum() + (sm[0] if len(sm) else 0))
        rows += len(v)
    hours = rows * dt / 3600
    return n_alarm / hours if hours else np.nan


def evaluate(d, task, dt):
    drowsy = 2 if task == "3class" else 1
    labels = [0, 1, 2] if task == "3class" else [0, 1]
    fold_f1 = [f1_score(g.y, g.pred, average="macro", labels=labels) for _, g in d.groupby("fold")]
    vid = d.groupby("video").agg(y=("y", "first"), pred=("pred", lambda s: s.value_counts().idxmax()))
    return dict(
        macroF1=f1_score(d.y, d.pred, average="macro", labels=labels),
        F1_fold_std=float(np.std(fold_f1)),
        drowsy_recall=recall_score(d.y == drowsy, d.pred == drowsy),
        drowsy_precision=precision_score(d.y == drowsy, d.pred == drowsy, zero_division=0),
        video_acc=float((vid.y == vid.pred).mean()),
        false_alarms_per_hr=false_alarms_per_hour(d, drowsy, dt),
    )


# ----------------------------- main -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="features_full")
    ap.add_argument("--table", default=None, help="default: the train_table_*.parquet found in out_dir")
    ap.add_argument("--model", default="hgb", choices=["hgb", "rf", "xgb"])
    ap.add_argument("--folds", default="uta", choices=["uta", "group"])
    ap.add_argument("--tasks", nargs="+", default=["3class", "binary"], choices=["3class", "binary"])
    ap.add_argument("--norm", nargs="+", default=["raw", "z"], choices=["raw", "z"])
    ap.add_argument("--train-every-s", type=float, default=1.0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.norm = ["z"]

    path = a.table or next((os.path.join(a.out_dir, f) for f in sorted(os.listdir(a.out_dir))
                            if f.startswith("train_table_0p") and f.endswith(".parquet")), None)
    if not path:
        raise SystemExit("No train_table_*.parquet found. Run build_training_table.py first.")
    df = pd.read_parquet(path)
    n0 = len(df)
    df = df[(df.usable == 1) & (df.in_baseline == 0)].reset_index(drop=True)
    print(f"Loaded {path}: {n0:,} rows -> {len(df):,} after dropping unusable / baseline-window rows.")

    dt = float(np.median(np.diff(df.sort_values(["video", "time_s"]).time_s.to_numpy()[:2000]).clip(0.01)))
    dt = round(dt, 2) or 0.2

    # folds
    if a.folds == "uta":
        m = df.video.str.extract(r"Fold(\d+)")[0]
        if m.isna().any():
            print("WARN: cannot parse Fold from video names; falling back to GroupKFold")
            a.folds = "group"
        else:
            df["fold"] = m.astype(int)
    if a.folds == "group":
        df["fold"] = -1
        for i, (_, te) in enumerate(GroupKFold(5).split(df, groups=df.subject_id)):
            df.loc[df.index[te], "fold"] = i + 1
    leak = df.groupby("subject_id").fold.nunique()
    assert (leak == 1).all(), f"subjects in more than one fold: {leak[leak > 1].index.tolist()}"
    print("Subjects per fold:", df.groupby("fold").subject_id.nunique().to_dict(),
          "| rows per fold:", df.groupby("fold").size().to_dict())

    # training subsample + per-video equal weight
    tmask = ~(df.assign(b=np.floor(df.time_s / a.train_every_s)).duplicated(["video", "b"]))
    df["is_train_row"] = tmask.to_numpy()
    cols = set(df.columns)

    results, best_pred = [], {}
    for task in a.tasks:
        d0 = df if task == "3class" else df[df.label != 1].copy()
        d0 = d0.assign(y=(d0.label if task == "3class" else (d0.label == 2).astype(int)))
        exps = [("majority", "-", "-")]
        for fs in FEATURE_SETS:
            for nm in (["raw"] if fs == "blink_rate_only" else a.norm):
                exps.append((a.model, fs, nm))
        for mname, fs, nm in exps:
            t0 = time.time()
            feats = feats_for(fs, nm, cols) if fs != "-" else ["ear"]
            if not feats:
                continue
            preds = []
            for f in sorted(d0.fold.unique()):
                tr = d0[(d0.fold != f) & d0.is_train_row]
                te = d0[d0.fold == f]
                w = 1.0 / tr.groupby("video").video.transform("size")
                w = (w / w.mean()).to_numpy()
                model, wname = make_model(mname)
                if wname:
                    model.fit(tr[feats].to_numpy(np.float32), tr.y, **{wname: w})
                else:
                    model.fit(tr[feats].to_numpy(np.float32), tr.y)
                p = model.predict(te[feats].to_numpy(np.float32))
                preds.append(te[["video", "subject_id", "fold", "time_s", "y", "res_bucket", "orientation"]]
                             .assign(pred=p))
            d = pd.concat(preds)
            r = evaluate(d, task, dt)
            r.update(task=task, model=mname, features=fs, norm=nm, n_feats=len(feats), secs=round(time.time() - t0))
            results.append(r)
            if mname != "majority" and fs != "blink_rate_only":
                if task not in best_pred or r["macroF1"] > best_pred[task][0]:
                    best_pred[task] = (r["macroF1"], f"{fs}/{nm}", d)
            print(f"  [{task}] {mname:8s} {fs:18s} {nm:3s} feats={len(feats):3d}  macroF1={r['macroF1']:.3f}  "
                  f"drowsyRecall={r['drowsy_recall']:.3f}  videoAcc={r['video_acc']:.3f}  "
                  f"FA/hr={r['false_alarms_per_hr']:.1f}  ({r['secs']}s)")

    res = pd.DataFrame(results)[["task", "model", "features", "norm", "n_feats", "macroF1", "F1_fold_std",
                                 "drowsy_recall", "drowsy_precision", "video_acc", "false_alarms_per_hr", "secs"]]
    os.makedirs(os.path.join(a.out_dir, "results"), exist_ok=True)
    res.to_csv(os.path.join(a.out_dir, "results", "ablation_results.csv"), index=False)

    for task, (f1, name, d) in best_pred.items():
        d.to_parquet(os.path.join(a.out_dir, "results", f"best_predictions_{task}.parquet"), index=False)
        labels = [0, 1, 2] if task == "3class" else [0, 1]
        print(f"\n=== Best {task}: {name}  (macroF1 {f1:.3f}) ===")
        print("Confusion matrix (rows = true, cols = predicted):")
        print(pd.DataFrame(confusion_matrix(d.y, d.pred, labels=labels), index=labels, columns=labels).to_string())
        drowsy = 2 if task == "3class" else 1
        for col in ("res_bucket", "orientation"):
            g = d.groupby(col).apply(lambda x: pd.Series(dict(
                rows=len(x), macroF1=f1_score(x.y, x.pred, average="macro", labels=labels),
                drowsy_recall=recall_score(x.y == drowsy, x.pred == drowsy))), include_groups=False)
            print(f"By {col}:\n{g.round(3).to_string()}")
    print(f"\nSaved {os.path.join(a.out_dir, 'results', 'ablation_results.csv')}")


if __name__ == "__main__":
    main()
