"""
Build the video -> (width, height) table from the raw .npz files and check resolution consistency.

    python resolution_table.py features_full

Writes <out_dir>/video_wh.csv (video, subject_id, label, w, h, h_over_w) and prints:
  - the distinct resolutions across all videos
  - subjects whose videos do NOT all share one resolution
No re-extraction needed: image_wh is stored in every raw .npz.
"""
import glob
import os
import sys
import numpy as np
import pandas as pd

out_dir = sys.argv[1] if len(sys.argv) > 1 else "features_full"
rows = []
for f in sorted(glob.glob(os.path.join(out_dir, "raw", "*.npz"))):
    key = os.path.basename(f)[:-4]
    w, h = [int(x) for x in np.load(f)["image_wh"]]
    meta = None
    for ext in (".parquet", ".csv"):
        p = os.path.join(out_dir, "per_video", key + ext)
        if os.path.exists(p):
            meta = (pd.read_parquet(p, columns=["subject_id", "label"]) if ext == ".parquet"
                    else pd.read_csv(p, usecols=["subject_id", "label"])).iloc[0]
            break
    if meta is None:
        print(f"WARN: no per_video file for {key}")
        continue
    rows.append(dict(video=key, subject_id=meta["subject_id"], label=int(meta["label"]),
                     w=w, h=h, h_over_w=h / w))

t = pd.DataFrame(rows)
if t.empty:
    raise SystemExit(f"No raw .npz files found in {out_dir}/raw (was extraction run with raw=True?)")
t.to_csv(os.path.join(out_dir, "video_wh.csv"), index=False)

print(f"{len(t)} videos. Distinct resolutions:")
print(t.groupby(["w", "h"]).agg(videos=("video", "count"), subjects=("subject_id", "nunique"),
                                 h_over_w=("h_over_w", "first")).round(3).to_string())

bad = t.groupby("subject_id").filter(lambda g: g[["w", "h"]].drop_duplicates().shape[0] > 1)
if bad.empty:
    print("\nEvery subject's videos share one resolution -> per-subject normalisation removes most of the aspect-ratio effect.")
else:
    print(f"\n{bad.subject_id.nunique()} subject(s) have videos with DIFFERENT resolutions "
          "(the h/w correction is needed for these):")
    print(bad.sort_values(["subject_id", "label"])[["subject_id", "video", "label", "w", "h"]].to_string(index=False))
print(f"\nSaved {os.path.join(out_dir, 'video_wh.csv')}")
