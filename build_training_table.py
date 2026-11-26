"""
Build one clean training table from the extractor output (no re-extraction).

    python build_training_table.py features_full                # 0.2 s table  -> features_full/train_table_0p2s.parquet
    python build_training_table.py features_full --full         # also every-frame table (big: ~1 GB+)
    python build_training_table.py features_full --every-s 0.5  # different sampling interval

Needs features_full/video_wh.csv (run resolution_table.py first).

What it does, per video:
  1. Drops excluded subjects (default: 46, which has no alert video -> no baseline).
  2. Aspect-ratio correction using the video's real (w, h):
       shoulder_slump_norm, _dev_60s, _std_5s  *= h/w
       shoulder_tilt_deg, ear_line_tilt_deg     : tan(true) = tan(stored) * h/w   (done with atan2)
     Face features (EAR, MAR, head pose, ...) were already computed in pixels, so they need no fix.
  3. Drops columns that leak resolution or camera framing (face_*_px, shoulder_width, nose_x/y, ...).
  4. Per-subject normalisation: mean/std from the FIRST THIRD of that subject's ALERT video
     (face detected rows only) -> "<feat>_z" columns. A std floor stops near-constant features from exploding.
     Raw columns are kept too, so you can compare normalised vs. raw.
  5. Adds: session, part, fps_est, w, h, orientation, res_bucket, usable, in_baseline.
     NaNs are NOT filled: face-lost rows stay NaN and carry face_detected=0 / usable=0.
  6. Time-based subsampling (every --every-s seconds, so 12 fps and 30 fps videos are treated alike).
Also writes subject_baselines.csv (the per-subject calibration values).
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd

# ----------------------------- configuration -----------------------------
ASPECT_RATIO_COLS = ["shoulder_slump_norm", "shoulder_slump_norm_dev_60s", "shoulder_slump_norm_std_5s"]
TILT_COLS = ["shoulder_tilt_deg", "ear_line_tilt_deg"]
# leak resolution / camera framing -> dropped from the training table
DROP_COLS = ["face_height_px", "face_width_px", "shoulder_slump", "shoulder_width", "shoulder_mid_y",
             "nose_x", "nose_y"]
# instantaneous features that get a per-subject z-score (raw versions are kept)
NORM_COLS = ["ear", "ear_min", "mar", "mouth_open_norm", "head_pitch", "head_yaw", "head_roll",
             "nose_eye_dist_norm", "brow_eye_dist_norm", "iris_x_left", "iris_x_right",
             "shoulder_slump_norm", "shoulder_tilt_deg", "ear_line_tilt_deg", "head_lateral_offset",
             "hand_nose_dist_norm"]
BASELINE_FRACTION = 1 / 3          # first third of the alert video
MIN_BASELINE_ROWS = 300
STD_FLOOR_FRAC = 0.25              # floor = 25% of the median subject std for that feature


def parse_key(key):
    """'Fold5_part1__Fold5_part1__49__10_1' -> ('10_1', part=1). Single-part videos give part=0."""
    name = key.split("__")[-1]
    return name, (int(name.split("_")[1]) if "_" in name else 0)


def correct_aspect(df, w, h):
    r = h / w
    for c in ASPECT_RATIO_COLS:
        if c in df:
            df[c] = df[c] * r
    for c in TILT_COLS:
        if c in df:
            a = np.radians(df[c].to_numpy(dtype=np.float64))
            df[c] = np.degrees(np.arctan2(np.sin(a) * h, np.cos(a) * w))   # = atan(tan(a) * h/w), stable at 90 deg
    return df


def load_video(path, wh):
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    key = os.path.basename(path).rsplit(".", 1)[0]
    w, h = wh[key]
    df = correct_aspect(df, w, h)
    df["subject_id"] = df["subject_id"].astype(str)
    return key, df, w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="features_full")
    ap.add_argument("--drop-subjects", nargs="*", default=["46"])
    ap.add_argument("--every-s", type=float, default=0.2)
    ap.add_argument("--full", action="store_true", help="also write the every-frame table")
    a = ap.parse_args()

    wh_csv = os.path.join(a.out_dir, "video_wh.csv")
    if not os.path.exists(wh_csv):
        raise SystemExit(f"{wh_csv} not found. Run resolution_table.py first.")
    t = pd.read_csv(wh_csv, dtype={"subject_id": str})
    wh = {r.video: (int(r.w), int(r.h)) for r in t.itertuples()}

    drop = {str(int(s)) if s.isdigit() else s for s in a.drop_subjects}
    def norm_sid(s):
        return str(int(s)) if str(s).isdigit() else str(s)

    files = sorted(glob.glob(os.path.join(a.out_dir, "per_video", "*.parquet")) +
                   glob.glob(os.path.join(a.out_dir, "per_video", "*.csv")))
    files = [f for f in files if os.path.basename(f).rsplit(".", 1)[0] in wh]
    keep = []
    for f in files:
        sid = wh_subject = t.loc[t.video == os.path.basename(f).rsplit(".", 1)[0], "subject_id"].iloc[0]
        if norm_sid(sid) in drop:
            continue
        keep.append(f)
    print(f"{len(files)} videos found, {len(files) - len(keep)} dropped (subjects {sorted(drop)}), {len(keep)} kept.")

    # ---------------- pass 1: per-subject baselines from the alert video ----------------
    base = {}
    for f in keep:
        key, df, w, h = load_video(f, wh)
        if int(df["label"].iloc[0]) != 0:
            continue
        cut = df["time_s"].max() * BASELINE_FRACTION
        b = df[(df["time_s"] <= cut) & (df["face_detected"] == 1)]
        cols = [c for c in NORM_COLS if c in df]
        if len(b) < MIN_BASELINE_ROWS:
            print(f"  WARN {key}: only {len(b)} usable baseline rows")
        base[df["subject_id"].iloc[0]] = dict(
            mu=b[cols].mean(), sd=b[cols].std(), n=len(b), cut=cut, key=key)
    subjects_all = {pd.read_parquet(f, columns=["subject_id"]).iloc[0, 0] if f.endswith(".parquet")
                    else pd.read_csv(f, usecols=["subject_id"]).iloc[0, 0] for f in keep}
    missing = {str(s) for s in subjects_all} - set(base)
    if missing:
        print(f"  WARN subjects with no alert video (no z-scores; their z columns will be NaN): {sorted(missing)}")

    sd_tab = pd.DataFrame({s: v["sd"] for s, v in base.items()}).T
    floor = STD_FLOOR_FRAC * sd_tab.median()
    pd.concat({s: pd.DataFrame({"mu": v["mu"], "sd": v["sd"]}) for s, v in base.items()}).to_csv(
        os.path.join(a.out_dir, "subject_baselines.csv"))

    # ---------------- pass 2: correct, normalise, annotate, subsample ----------------
    parts_s, parts_f = [], []
    for i, f in enumerate(keep, 1):
        key, df, w, h = load_video(f, wh)
        sid = df["subject_id"].iloc[0]
        dur = df["time_s"].max()
        df["fps_est"] = len(df) / dur if dur else np.nan
        df["w"], df["h"] = w, h
        df["orientation"] = "portrait" if h > w else "landscape"
        short = min(w, h)
        df["res_bucket"] = "low" if short < 400 else ("mid" if short < 800 else "high")
        name, part = parse_key(key)
        df["session"], df["part"] = name, part
        df["usable"] = ((df["face_detected"] == 1) & (df.get("baseline_ready", 1) == 1)).astype(np.int8)
        df["in_baseline"] = 0
        if sid in base:
            cols = [c for c in NORM_COLS if c in df]
            if int(df["label"].iloc[0]) == 0:
                df["in_baseline"] = (df["time_s"] <= base[sid]["cut"]).astype(np.int8)
            mu, sd = base[sid]["mu"], base[sid]["sd"]
            den = np.maximum(sd, floor[cols]).replace(0, np.nan)
            for c in cols:
                df[c + "_z"] = (df[c] - mu[c]) / den[c]
        df = df.drop(columns=[c for c in DROP_COLS if c in df])
        num = df.select_dtypes(include="float64").columns.difference(["time_s"])
        df[num] = df[num].astype(np.float32)

        if a.full:
            parts_f.append(df)
        bins = np.floor(df["time_s"].to_numpy() / a.every_s)
        parts_s.append(df[~pd.Series(bins).duplicated().to_numpy()])
        if i % 20 == 0 or i == len(keep):
            print(f"  processed {i}/{len(keep)}")

    tag = f"{a.every_s:g}s".replace(".", "p")
    sub = pd.concat(parts_s, ignore_index=True)
    p = os.path.join(a.out_dir, f"train_table_{tag}.parquet")
    sub.to_parquet(p, index=False)
    print(f"\nSaved {p}: {len(sub):,} rows x {sub.shape[1]} cols")
    if a.full:
        full = pd.concat(parts_f, ignore_index=True)
        p2 = os.path.join(a.out_dir, "train_table_full.parquet")
        full.to_parquet(p2, index=False)
        print(f"Saved {p2}: {len(full):,} rows")

    # ---------------- summary ----------------
    s = sub.drop_duplicates("video")
    print(f"\nVideos: {s.video.nunique()}  Subjects: {s.subject_id.nunique()}  "
          f"(per-label videos: {s.label.value_counts().sort_index().to_dict()})")
    print("Rows per label:", sub.label.value_counts().sort_index().to_dict(),
          "| usable:", f"{sub.usable.mean():.1%}", "| in baseline window:", f"{sub.in_baseline.mean():.1%}")
    print("Multi-part sessions:", sorted(s[s.part > 0].session.unique()),
          "(videos:", int((s.part > 0).sum()), ")")
    print("Post-correction check, median shoulder_slump_norm by orientation (should now be close):")
    print(sub[sub.usable == 1].groupby("orientation")["shoulder_slump_norm"].median().round(3).to_string())
    print("\nNext: use GroupKFold on subject_id; exclude in_baseline==1 rows from evaluation;"
          " compare raw columns vs *_z columns.")


if __name__ == "__main__":
    main()
