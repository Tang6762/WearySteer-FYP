"""
Sanity-check the output of feature_extractor_full.py.

    python check_output.py features_full
    python check_output.py features_full --video-frames 18000   # optional: expected frame count

Prints one line per video plus WARN lines for anything suspicious. It cannot prove the features are
RIGHT, only that they are plausible. Always also eyeball a few rows and, ideally, one video's EAR curve.
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("out_dir", nargs="?", default="features_full")
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.out_dir, "per_video", "*.parquet")) +
               glob.glob(os.path.join(a.out_dir, "per_video", "*.csv")))
tmp = glob.glob(os.path.join(a.out_dir, "**", "*.tmp*"), recursive=True)
if not files:
    raise SystemExit(f"No per_video files in {a.out_dir}")
if tmp:
    print(f"NOTE: {len(tmp)} leftover .tmp file(s) (an interrupted write; safe to delete).")

warns = 0
def warn(msg):
    global warns
    warns += 1
    print("   WARN:", msg)

summary = []
for f in files:
    d = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f)
    key = os.path.basename(f).rsplit(".", 1)[0]
    n = len(d)
    dur = d["time_s"].max()
    fps_est = n / dur if dur else float("nan")
    face = d["face_detected"].mean()
    pose = d["pose_detected"].mean()
    ready = d["baseline_ready"].mean()
    r = d[(d["face_detected"] == 1) & (d["baseline_ready"] == 1)]
    br = r["blink_rate_per_min"].median() if len(r) else np.nan
    base = r["ear_open_baseline"].median() if len(r) else np.nan
    pc = r["perclos_r70_30s"].mean() if len(r) else np.nan
    bd = r["blink_dur_mean_60s"].median() if len(r) else np.nan
    print(f"{key[:48]:48s} label={int(d['label'].iloc[0])} rows={n:6d} dur={dur:6.0f}s fps~{fps_est:4.1f} "
          f"face={face:4.0%} pose={pose:4.0%} blinks/min={br:5.1f} EARbase={base:.3f} PERCLOS30={pc:.3f}")
    summary.append(dict(video=key, label=int(d["label"].iloc[0]), blink_rate=br, blink_dur=bd, perclos30=pc,
                        ear_base=base, face=face))
    print(f"      head angles median: pitch={r['head_pitch'].median():6.1f}  yaw={r['head_yaw'].median():6.1f}  roll={r['head_roll'].median():6.1f}   "
          f"wrists_visible {r['wrists_visible'].mean():.0%}  hand_near_face {r['hand_near_face_frac_10s'].mean():.0%}") if len(r) else None

    if not d["time_s"].is_monotonic_increasing:
        warn("time_s is not increasing (frames out of order?)")
    if d["frame_idx"].duplicated().any():
        warn("duplicate frame_idx")
    if face < 0.80:
        warn(f"face detected in only {face:.0%} of frames (framing/lighting? mirrored/rotated video?)")
    if len(r) == 0:
        warn("no usable rows (baseline never ready)")
        continue
    if not (0.15 <= base <= 0.45):
        warn(f"open-eye EAR baseline {base:.3f} outside the usual 0.15-0.45")
    if not (4 <= br <= 45):
        warn(f"blink rate {br:.1f}/min is implausible (tune BLINK_* thresholds or check EAR signal)")
    if fps_est < 5 or fps_est > 61:
        warn(f"effective fps {fps_est:.1f} looks wrong")
    # head angles should hover near 0 for a roughly frontal driver; a big constant offset means a pose bug
    for col in ("head_pitch", "head_yaw"):
        med = r[col].median()
        if abs(med) > 30:
            warn(f"median {col} = {med:.0f} deg; expected near 0 for a frontal face (bug, or the driver really is turned away)")
    for col in ("ear", "mar", "head_pitch", "head_yaw", "shoulder_slump_norm"):
        if col in r and r[col].isna().mean() > 0.5:
            warn(f"{col} is NaN in {r[col].isna().mean():.0%} of usable rows")
    raw = os.path.join(a.out_dir, "raw", key + ".npz")
    if os.path.exists(raw):
        z = np.load(raw)
        if len(z["frame_idx"]) != n:
            warn(f"raw landmarks rows ({len(z['frame_idx'])}) != feature rows ({n})")

s = pd.DataFrame(summary)
if s["label"].nunique() > 1:
    print("\nMean by class (expect drowsy to show e.g. higher PERCLOS / longer blinks than alert; if all classes "
          "look identical, the features or labels may be wrong):")
    print(s.groupby("label")[["blink_rate", "blink_dur", "perclos30", "ear_base", "face"]].mean().round(3).to_string())
print(f"\n{len(files)} video(s) checked, {warns} warning(s).")
