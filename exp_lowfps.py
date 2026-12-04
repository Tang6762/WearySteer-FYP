"""
exp_lowfps.py - what happens to accuracy when the phone only delivers 3-8 frames per second?   (item 12)

Step 0 (1 minute, DO THIS FIRST): fidelity check of the whole approach
    python exp_lowfps.py features_full --check 2
  Recomputes the features of 2 videos from the saved raw landmarks at the NATIVE frame rate and compares them with the
  stored per_video features. Raw landmarks are stored as float16, so tiny differences are expected; large ones mean
  the recomputation is not trustworthy and the experiment below should not be run.

Step 1 (long, resumable, parallel): recompute features at lower frame rates from raw/*.npz (no video needed)
    python exp_lowfps.py features_full --fps 15 8 5 3 --workers 6
  Frames are chosen on a TIME grid (like a phone that analyses T frames per second). The first --fps value is the
  reference arm; the temporal features (blink, PERCLOS, windows) are recomputed with the same code as the extractor.
  Add --jitter to pick a random frame inside each time slot (irregular timing, closer to a real phone).
  Per-video results are cached in features_full/lowfps/fps<T>/ so a re-run only does the missing videos.
  --extract-only stops after this step.

Step 2 (same command): builds the same z-score table for each frame rate (same rules as build_training_table.py)
  and reports binary macro-F1 for three strategies, always on subject-disjoint folds, same rows rules as train_eval.py:
    matched    train and test at the same frame rate
    mismatched train on the REFERENCE frame rate, test at the lower one (= deploying the UTA model on a slow phone)
    augmented  train on all frame rates together, test at each (= the cheap fix if mismatched drops a lot)
  Output: results/lowfps.csv. Differences under ~0.04 are noise.
Note: the table uses time_s on a 0.2 s grid at most, so 3-5 fps arms are simply every frame the slot kept.
"""
import argparse
import glob
import os
import re
import time
import warnings
from collections import namedtuple
from multiprocessing import Pool, cpu_count
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from build_training_table import correct_aspect, NORM_COLS, DROP_COLS, STD_FLOOR_FRAC, BASELINE_FRACTION
from common import META, add_pred, fit_hgb, task_view, feats_for, summarize

Pt = namedtuple("Pt", "x y z")
PPt = namedtuple("PPt", "x y z visibility")


class FaceShim:
    """Looks like mediapipe's landmark list, backed by the saved subset of landmarks."""
    def __init__(self, arr, pos):
        self.a, self.pos = arr, pos

    def __getitem__(self, i):
        r = self.a[self.pos[int(i)]]
        return Pt(r[0], r[1], r[2])


class PoseShim:
    def __init__(self, arr):
        self.a = arr

    def __getitem__(self, i):
        r = self.a[int(i)]
        return PPt(r[0], r[1], r[2], r[3])


def _fx():
    import feature_extractor_full as fx   # heavy import (mediapipe); only needed when features are recomputed
    return fx


def select_frames(t, target, fps, jitter, rng):
    """Indices of the frames kept when analysing `target` frames per second (target<=0: keep all)."""
    if target <= 0 or target >= fps:
        return np.arange(len(t))
    b = np.floor(t * target).astype(np.int64)
    idx = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    if jitter:
        ends = np.r_[idx[1:], len(t)]
        idx = idx + (rng.random(len(idx)) * (ends - idx)).astype(np.int64)
    return idx


def process_task(task):
    npz_path, key, target, out_path, jitter, max_frames, seed = task
    if os.path.exists(out_path):
        return key, "cached"
    fx = _fx()
    z = np.load(npz_path)
    fidx = z["frame_idx"].astype(np.int64)
    n = min(len(fidx), max_frames) if max_frames else len(fidx)
    fidx = fidx[:n]
    face = z["face"][:n].astype(np.float64)
    pose = z["pose"][:n].astype(np.float64)
    fps = float(z["fps"]) or fx.FALLBACK_FPS
    w, h = [int(v) for v in z["image_wh"]]
    pos = {int(v): k for k, v in enumerate(z["face_landmark_ids"])}
    parts = key.split("__")
    subject, name = parts[-2], parts[-1]
    label = fx.label_of(name)
    t_all = fidx / fps
    keep = select_frames(t_all, target, fps, jitter, np.random.default_rng(seed))
    eff = fps if (target <= 0 or target >= fps) else float(target)
    temporal = fx.TemporalFeatures(eff)
    rows = []
    for i in keep:
        t = float(t_all[i])
        face_ok = not np.isnan(face[i, 0, 0])
        f = fx.face_features(FaceShim(face[i], pos), w, h) if face_ok else fx.nan_row(fx.FACE_KEYS)
        pose_ok = not np.isnan(pose[i, 0, 0])
        p = (fx.pose_features(PoseShim(pose[i]), w, h) if pose_ok
             else fx.nan_row(fx.POSE_KEYS, zeros=("shoulders_visible", "wrists_visible")))
        row = {"video": key, "subject_id": subject, "label": label, "frame_idx": int(fidx[i]), "time_s": t,
               "face_detected": int(face_ok), "pose_detected": int(pose_ok)}
        row.update(f)
        row.update(p)
        row.update(temporal.update(t, f, face_ok, p, pose_ok, True))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["w"], df["h"] = w, h
    num = df.select_dtypes("float64").columns.difference(["time_s"])
    df[num] = df[num].astype(np.float32)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)
    return key, f"{len(df)} frames"


def list_raw(out_dir, drop):
    keep = []
    for f in sorted(glob.glob(os.path.join(out_dir, "raw", "*.npz"))):
        key = os.path.basename(f)[:-4]
        sid = key.split("__")[-2]
        s = str(int(sid)) if sid.isdigit() else sid
        if s in drop:
            continue
        keep.append((f, key))
    return keep


# ----------------------------- step 0: fidelity check -----------------------------
def run_check(a, files):
    cols = ["ear", "mar", "head_pitch", "head_yaw", "head_roll", "shoulder_slump_norm", "ear_norm",
            "blink_rate_per_min", "blink_dur_mean_60s", "perclos_r70_30s", "head_pitch_dev"]
    step = max(1, len(files) // a.check)
    for f, key in files[::step][:a.check]:
        out = os.path.join(a.out_dir, "lowfps", "_check", key + ".parquet")
        if os.path.exists(out):
            os.remove(out)
        process_task((f, key, 0, out, False, 3000, 0))
        mine = pd.read_parquet(out)
        ref = pd.read_parquet(os.path.join(a.out_dir, "per_video", key + ".parquet"))
        m = mine.merge(ref, on="frame_idx", suffixes=("_new", "_ref"))
        print(f"\n{key}: {len(mine)} recomputed frames, {len(m)} matched to stored rows "
              f"(first 3000 frames, native rate)")
        print(f"{'feature':24s} {'median|diff|':>13s} {'p95|diff|':>11s} {'ref std':>9s} {'corr':>7s}")
        for c in cols:
            x, y = m[c + "_new"].astype(float), m[c + "_ref"].astype(float)
            ok = x.notna() & y.notna()
            if ok.sum() < 10:
                print(f"{c:24s}   (too few valid rows)")
                continue
            d = (x[ok] - y[ok]).abs()
            print(f"{c:24s} {d.median():13.5f} {d.quantile(.95):11.5f} {y[ok].std():9.4f} "
                  f"{np.corrcoef(x[ok], y[ok])[0, 1]:7.4f}")
    print("\nHealthy: correlations ~0.99+ and median|diff| far below 'ref std'. Blink/PERCLOS columns may differ a bit "
          "more (float16 coordinates shift thresholds). If ear/mar/head are badly off, STOP and send me this output.")


# ----------------------------- step 2: table building -----------------------------
def build_arm(dfs, tag):
    """Same rules as build_training_table.py, applied to freshly recomputed per-video frames."""
    dfs = [correct_aspect(d, int(d.w.iloc[0]), int(d.h.iloc[0])) for d in dfs]
    base = {}
    for d in dfs:
        if int(d.label.iloc[0]) != 0:
            continue
        cut = d.time_s.max() * BASELINE_FRACTION
        b = d[(d.time_s <= cut) & (d.face_detected == 1)]
        cols = [c for c in NORM_COLS if c in d]
        base[d.subject_id.iloc[0]] = dict(mu=b[cols].mean(), sd=b[cols].std(), cut=cut)
    floor = STD_FLOOR_FRAC * pd.DataFrame({s: v["sd"] for s, v in base.items()}).T.median()
    parts = []
    for d in dfs:
        sid = d.subject_id.iloc[0]
        if sid not in base:
            continue
        w, h = int(d.w.iloc[0]), int(d.h.iloc[0])
        cols = [c for c in NORM_COLS if c in d]
        d["usable"] = ((d.face_detected == 1) & (d.baseline_ready == 1)).astype(np.int8)
        d["in_baseline"] = ((d.time_s <= base[sid]["cut"]).astype(np.int8) if int(d.label.iloc[0]) == 0 else 0)
        mu, sd = base[sid]["mu"], base[sid]["sd"]
        den = np.maximum(sd, floor[cols]).replace(0, np.nan)
        for c in cols:
            d[c + "_z"] = ((d[c] - mu[c]) / den[c]).astype(np.float32)
        d["orientation"] = "portrait" if h > w else "landscape"
        short = min(w, h)
        d["res_bucket"] = "low" if short < 400 else ("mid" if short < 800 else "high")
        d = d.drop(columns=[c for c in DROP_COLS if c in d])
        d = d[~pd.Series(np.floor(d.time_s.to_numpy() / 0.2)).duplicated().to_numpy()]
        d = d.assign(video=d.video + "@" + tag)
        parts.append(d)
    t = pd.concat(parts, ignore_index=True)
    t = t[(t.usable == 1) & (t.in_baseline == 0)].sort_values(["video", "time_s"]).reset_index(drop=True)
    t["fold"] = t.video.str.extract(r"Fold(\d+)")[0].astype(int)
    t["is_train_row"] = ~t.assign(b=np.floor(t.time_s / 1.0)).duplicated(["video", "b"]).to_numpy()
    return t


def median_dt(t):
    d = t.groupby("video").time_s.diff().dropna()
    return round(float(d[d > 0].median()), 3)


def predict_frame(m, te, feats):
    P = m.predict_proba(te[feats].to_numpy(np.float32))
    o = te[META].copy()
    for k, c in enumerate(m.classes_):
        o[f"p{int(c)}"] = P[:, k]
    return o


def cv_matched(d0, feats):
    outs = []
    for f in sorted(d0.fold.unique()):
        m = fit_hgb(d0[(d0.fold != f) & d0.is_train_row], feats)
        outs.append(predict_frame(m, d0[d0.fold == f], feats))
    return add_pred(pd.concat(outs, ignore_index=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="features_full")
    ap.add_argument("--fps", nargs="+", type=float, default=[15, 8, 5, 3])
    ap.add_argument("--workers", type=int, default=max(1, min(6, cpu_count() - 1)))
    ap.add_argument("--jitter", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-subjects", nargs="*", default=["46"])
    ap.add_argument("--check", type=int, default=0, help="fidelity check on N videos, then exit")
    ap.add_argument("--extract-only", action="store_true")
    a = ap.parse_args()

    drop = {str(int(s)) if s.isdigit() else s for s in a.drop_subjects}
    files = list_raw(a.out_dir, drop)
    if not files:
        raise SystemExit(f"No raw/*.npz found in {a.out_dir}")
    if a.check:
        run_check(a, files)
        raise SystemExit(0)

    arms = list(a.fps)
    tag = lambda T: f"{T:g}"
    tasks = [(f, key, T, os.path.join(a.out_dir, "lowfps", f"fps{tag(T)}", key + ".parquet"),
              a.jitter, None, a.seed) for T in arms for f, key in files]
    todo = sum(not os.path.exists(t[3]) for t in tasks)
    print(f"{len(files)} videos x {len(arms)} frame rates {arms} | {todo} to compute | workers={a.workers} "
          f"| jitter={a.jitter}")
    t0 = time.time()
    if todo:
        if a.workers > 1:
            with Pool(a.workers) as pool:
                for i, (key, msg) in enumerate(pool.imap_unordered(process_task, tasks, chunksize=1), 1):
                    if i % 20 == 0 or i == len(tasks):
                        print(f"  {i}/{len(tasks)}  ({time.time() - t0:.0f}s)")
        else:
            for i, t in enumerate(tasks, 1):
                process_task(t)
                if i % 20 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)}  ({time.time() - t0:.0f}s)")
    if a.extract_only:
        raise SystemExit(0)

    tabs = []
    for T in arms:
        paths = sorted(glob.glob(os.path.join(a.out_dir, "lowfps", f"fps{tag(T)}", "*.parquet")))
        tb = build_arm([pd.read_parquet(p) for p in paths], tag(T))
        tb["arm"] = T
        tabs.append(tb)
        print(f"  arm {tag(T):>4s} fps: {len(paths)} videos, {len(tb):,} eval rows, dt~{median_dt(tb)} s")
    ALL = pd.concat(tabs, ignore_index=True)
    d0, _ = task_view(ALL, "binary")
    feats = feats_for("+head+upper_body", "z", set(ALL.columns))
    dts = {T: median_dt(d0[d0.arm == T]) for T in arms}
    ref = arms[0]
    print(f"{len(feats)} features | reference arm = {tag(ref)} fps\n")

    res = []

    def add(T, strat, o):
        r = summarize(o, "binary", dts[T])
        r.update(fps=T, strategy=strat)
        res.append(r)
        print(f"  {tag(T):>4s} fps  {strat:10s} macroF1={r['macroF1']:.3f} (+-{r['F1_fold_std']:.3f})  "
              f"drowsyRecall={r['drowsy_recall']:.3f}  videoAcc={r['video_acc']:.3f}  FA/hr={r['false_alarms_per_hr']:.1f}")

    t0 = time.time()
    for T in arms:
        add(T, "matched", cv_matched(d0[d0.arm == T], feats))
    for T in arms:
        if T == ref:
            continue
        outs = []
        for f in sorted(d0.fold.unique()):
            m = fit_hgb(d0[(d0.arm == ref) & (d0.fold != f) & d0.is_train_row], feats)
            outs.append(predict_frame(m, d0[(d0.arm == T) & (d0.fold == f)], feats))
        add(T, "mismatched", add_pred(pd.concat(outs, ignore_index=True)))
    aug = {T: [] for T in arms}
    for f in sorted(d0.fold.unique()):
        m = fit_hgb(d0[(d0.fold != f) & d0.is_train_row], feats)
        for T in arms:
            aug[T].append(predict_frame(m, d0[(d0.arm == T) & (d0.fold == f)], feats))
    for T in arms:
        add(T, "augmented", add_pred(pd.concat(aug[T], ignore_index=True)))
    print(f"({time.time() - t0:.0f}s)")

    r = pd.DataFrame(res)
    os.makedirs(os.path.join(a.out_dir, "results"), exist_ok=True)
    r.to_csv(os.path.join(a.out_dir, "results", "lowfps.csv"), index=False)
    print("\nmacro-F1 by frame rate (rows) and strategy (columns):")
    print(r.pivot(index="fps", columns="strategy", values="macroF1").sort_index(ascending=False).round(3).to_string())
    print("\nWhat the blink signal does as the rate drops (mean over eval rows; y=0 alert, 1 drowsy):")
    print(d0.groupby(["arm", "y"])[["blink_rate_per_min", "blink_dur_mean_60s", "perclos_r70_30s"]]
          .mean().round(3).to_string())
    print("\nSaved results/lowfps.csv. Read: matched = best case if the phone is slow and you retrain; "
          "mismatched = ship the UTA model unchanged; augmented = train on mixed rates.")
