"""
WearySteer - training-side helpers for the full feature table.

No mediapipe/opencv needed here. Typical use:

    from wearysteer_data_tools import *
    df = load_features("features_full", columns=columns_for(exclude=["upper_body"]))
    df = train_ready(df)                       # drop frames with no face / warm-up
    df = subsample_by_time(df, dt=0.2)         # optional: one row every 0.2 s
    df = add_subject_normalisation(df, columns_for(include=["blink", "perclos"]))

Ablation loop idea (train the same model on each variant, same subject-disjoint split):
    for name, cols in ablation_sets().items(): ...
"""
import glob
import os
import numpy as np
import pandas as pd

IDENTIFIERS = ["video", "subject_id", "label", "frame_idx", "time_s"]
QUALITY = ["face_detected", "pose_detected", "pose_age_frames", "baseline_ready", "shoulders_visible",
           "wrists_visible", "vis_l_shoulder", "vis_r_shoulder", "vis_nose"]

# Every feature column belongs to exactly one group, so groups can be dropped/added in ablations.
FEATURE_GROUPS = {
    "eye_instant": ["ear_left", "ear_right", "ear", "ear_min", "ear_norm", "ear_vel",
                    "ear_mean_5s", "ear_std_5s", "ear_open_baseline"],
    "blink": ["closure_run_s", "blink_count_60s", "blink_rate_per_min", "blink_dur_mean_60s",
              "blink_dur_max_60s", "blink_amp_mean_60s", "blink_vel_mean_60s", "last_blink_dur_s",
              "last_blink_amp", "last_blink_vel", "time_since_last_blink_s", "blink_freq_cum",
              "microsleep_count_60s"],
    "perclos": ["perclos_r70_10s", "perclos_r70_30s", "perclos_r70_60s",
                "perclos_fixed02_10s", "perclos_fixed02_30s", "perclos_fixed02_60s"],
    "mouth_yawn": ["mar", "mouth_open_norm", "mar_mean_5s", "mar_max_5s", "yawn_run_s", "yawn_count_180s"],
    "head_pose": ["head_pitch", "head_yaw", "head_roll", "head_pitch_dev", "head_yaw_dev", "head_pitch_vel",
                  "head_pitch_std_5s", "head_yaw_std_5s", "head_off_neutral_frac_10s", "head_nod_count_30s",
                  "nose_x", "nose_y", "nose_eye_dist_norm"],
    "gaze": ["iris_x_left", "iris_x_right", "gaze_x_std_5s"],
    "brow": ["brow_eye_dist_norm"],
    "face_geometry": ["face_height_px", "face_width_px"],
    "upper_body": ["shoulder_slump", "shoulder_slump_norm", "shoulder_width", "shoulder_mid_y",
                   "shoulder_tilt_deg", "head_lateral_offset", "ear_line_tilt_deg",
                   "shoulder_slump_norm_dev_60s", "shoulder_slump_norm_std_5s"],
    "hands": ["hand_nose_dist_norm", "hand_near_face_frac_10s"],
}
ORIGINAL_BASELINE = ["ear", "mar", "shoulder_slump"]      # what the first extractor produced


def columns_for(include=None, exclude=()):
    """Feature columns from the chosen groups (default: all), minus any excluded groups."""
    groups = list(FEATURE_GROUPS) if include is None else list(include)
    cols = []
    for g in groups:
        if g not in exclude:
            cols += FEATURE_GROUPS[g]
    return cols


def ablation_sets():
    """Ready-made column sets: the original 3 features, all features, and all-minus-one-group."""
    sets = {"original_3": ORIGINAL_BASELINE, "all": columns_for()}
    for g in FEATURE_GROUPS:
        sets[f"all_minus_{g}"] = columns_for(exclude=[g])
    return sets


def load_features(out_dir, columns=None):
    """Load per_video files (parquet or csv). Only the requested columns (plus identifiers and
    quality flags) are read, so you can work on the full dataset without loading everything."""
    files = sorted(glob.glob(os.path.join(out_dir, "per_video", "*.parquet")) +
                   glob.glob(os.path.join(out_dir, "per_video", "*.csv")))
    if not files:
        raise FileNotFoundError(f"no per_video files in {out_dir}")
    want = None if columns is None else list(dict.fromkeys(IDENTIFIERS + QUALITY + list(columns)))
    parts = []
    for f in files:
        parts.append(pd.read_parquet(f, columns=want) if f.endswith(".parquet")
                     else pd.read_csv(f, usecols=want))
    return pd.concat(parts, ignore_index=True)


def train_ready(df, require_pose=False):
    """Keep only usable rows: face found and the eye baseline warmed up (rolling features valid).
    Set require_pose=True to also require a detected pose / visible shoulders."""
    m = (df["face_detected"] == 1) & (df["baseline_ready"] == 1)
    if require_pose:
        m &= (df["pose_detected"] == 1) & (df["shoulders_visible"] == 1)
    return df[m].reset_index(drop=True)


def subsample_by_time(df, dt=0.2):
    """Keep one row per dt seconds per video (the first row in each bin). Works for any fps because it
    uses time_s, not frame counts. Temporal features were computed at full rate, so they stay valid."""
    b = np.floor(df["time_s"] / dt).astype(int)
    keep = ~pd.DataFrame({"v": df["video"], "b": b}).duplicated()
    return df[keep.values].reset_index(drop=True)


def add_subject_normalisation(df, cols, ref_label=0, ref_frac=1 / 3):
    """Per-subject z-scores (new columns '<col>_z'), like Ghoddoosian et al. 2019: mean/std come from the
    first `ref_frac` of that subject's `ref_label` (Alert) rows. Marks those rows in 'is_calibration';
    EXCLUDE them from evaluation, since they're the calibration period."""
    df = df.copy()
    df["is_calibration"] = 0
    for _, g in df.groupby("subject_id"):
        ref = g[g["label"] == ref_label].sort_values(["video", "time_s"])
        ref = ref.iloc[: max(int(len(ref) * ref_frac), 1)]
        if ref.empty:
            continue
        df.loc[ref.index, "is_calibration"] = 1
        mu, sd = ref[cols].mean(), ref[cols].std().replace(0, np.nan)
        z = (g[cols] - mu) / sd
        df.loc[g.index, [c + "_z" for c in cols]] = z.values
    return df
