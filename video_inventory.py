"""
WearySteer - video inventory.  Reads only file metadata + ONE frame per file (no MediaPipe, fast), and writes
one CSV row per video FILE with its shape, orientation metadata, fps and length, plus a printed summary.

Uses the same naming rules as feature_extractor_full.py v3.1: 0 / 5 / 10, .m4v accepted, split recordings
(10_1, 10_2) are grouped as one logical video.

  python video_inventory.py --root E:\\FYP-Dataset\\UTA-RLDD --csv video_inventory.csv
  python video_inventory.py --root ... --out features_full        # also cross-check against the extractor's npz files

Columns
  key, subject, label_name, part, file
  stored_w/stored_h   : size of the first frame as OpenCV hands it over (this is what MediaPipe would see
                        WITHOUT the extractor's own rotation)
  shape               : "portrait" (h > w), "landscape" (w > h) or "square"
  rot_meta            : rotation flag stored in the file (0/90/180/270; 0 if OpenCV cannot read it)
  cv_auto_orient      : 1 if this OpenCV build applies that flag itself while decoding
  fps, frames, duration_s
  npz_w/npz_h/npz_rot : (only with --out) what the extractor actually used: size AFTER rotation, rotation applied
"""
import os
import re
import argparse
import numpy as np
import pandas as pd
import cv2

VALID_EXT = (".mp4", ".m4v", ".avi", ".mov", ".mkv")
LABEL_RE = re.compile(r"^(10|5|0)(?:[_\-\s]+(\d+))?$")


def video_key(root, path):
    return os.path.splitext(os.path.relpath(path, root))[0].replace(os.sep, "__").replace(":", "")


def scan(root):
    rows = []
    for r, _, fs in os.walk(root):
        for fn in sorted(fs):
            stem, ext = os.path.splitext(fn)
            m = LABEL_RE.match(stem)
            if ext.lower() not in VALID_EXT or not m:
                continue
            p = os.path.join(r, fn)
            cap = cv2.VideoCapture(p)
            ok, fr = cap.read() if cap.isOpened() else (False, None)
            get = lambda prop: cap.get(prop) if cap.isOpened() else 0.0
            fps, frames = get(cv2.CAP_PROP_FPS), int(get(cv2.CAP_PROP_FRAME_COUNT))
            rot = int(get(getattr(cv2, "CAP_PROP_ORIENTATION_META", -1))) if hasattr(cv2, "CAP_PROP_ORIENTATION_META") else 0
            auto = int(get(getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", -1))) if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO") else 0
            cap.release()
            h, w = (fr.shape[:2] if ok else (0, 0))
            rows.append(dict(key=video_key(root, os.path.join(r, m.group(1))), subject=os.path.basename(r),
                             label_name=m.group(1), part=int(m.group(2) or 0), file=p,
                             stored_w=w, stored_h=h,
                             shape=("portrait" if h > w else "landscape" if w > h else "square") if ok else "UNREADABLE",
                             rot_meta=rot, cv_auto_orient=auto, fps=round(fps, 3), frames=frames,
                             duration_s=round(frames / fps, 1) if fps else 0.0))
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["key", "part", "file"]).reset_index(drop=True)
        df["part_idx"] = df.groupby("key").cumcount()          # 0 for the first part, 1 for the second, ...
    return df


def add_npz(df, out_dir):
    """Attach the size/rotation the extractor really used (from raw/<key>.npz), when it exists."""
    cols = {"npz_w": [], "npz_h": [], "npz_rot": []}
    for _, row in df.iterrows():
        f = os.path.join(out_dir, "raw", row.key + ".npz")
        w = h = rot = np.nan
        if os.path.exists(f):
            with np.load(f) as z:
                w, h = [int(v) for v in z["image_wh"]]
                if "rotation_deg" in z.files:
                    r = z["rotation_deg"]
                    rot = int(r[min(int(row.part_idx), len(r) - 1)]) if len(r) else 0
                else:
                    rot = 0                                 # extractor v3 / v4: no rotation
        cols["npz_w"].append(w); cols["npz_h"].append(h); cols["npz_rot"].append(rot)
    for k, v in cols.items():
        df[k] = v
    return df


def summary(df):
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(f"\n{len(df)} files, {df.key.nunique()} logical videos, {df.subject.nunique()} subjects")
    bad = df[df["shape"] == "UNREADABLE"]
    if len(bad):
        print(f"\n!! {len(bad)} UNREADABLE file(s):\n", bad[["file"]].to_string(index=False))
    print("\nframe sizes as decoded (w x h):")
    print(df.groupby(["stored_w", "stored_h", "shape"]).size().rename("files").reset_index().to_string(index=False))
    print("\nrotation flag stored in files (rot_meta) x OpenCV auto-orient:")
    print(df.groupby(["rot_meta", "cv_auto_orient"]).size().rename("files").reset_index().to_string(index=False))
    print("\nfps:", df.fps.round(1).value_counts().sort_index().to_dict())

    lv = df.groupby("key").agg(subject=("subject", "first"), duration_s=("duration_s", "sum"), parts=("part", "count"))
    print(f"\nlogical-video length (s): min {lv.duration_s.min():.0f} | median {lv.duration_s.median():.0f} | "
          f"max {lv.duration_s.max():.0f}")
    odd = lv[(lv.duration_s < 300) | (lv.duration_s > 900)]
    if len(odd):
        print("   outside 5-15 min:\n", odd.to_string())
    multi = lv[lv.parts > 1]
    if len(multi):
        print("\nsplit recordings (stitched by the extractor):\n", multi.to_string())

    shp = df.groupby("subject").apply(lambda g: sorted(set(zip(g.stored_w, g.stored_h))), include_groups=False)
    mixed = shp[shp.map(len) > 1]
    print(f"\nsubjects whose videos do NOT all share one frame size: {len(mixed)} of {len(shp)}")
    if len(mixed):
        print(mixed.to_string())
    if "npz_w" in df and df.npz_w.notna().any():
        e = df[df.npz_w.notna()]
        rotated = e[e.npz_rot > 0]
        print(f"\nextractor outputs found for {e.key.nunique()} logical videos; rotated by the extractor: {rotated.key.nunique()}")
        # after rotation the size should be the stored size, swapped for 90/270
        exp_w = np.where(e.npz_rot.isin([90, 270]), e.stored_h, e.stored_w)
        exp_h = np.where(e.npz_rot.isin([90, 270]), e.stored_w, e.stored_h)
        mism = e[(e.npz_w != exp_w) | (e.npz_h != exp_h)]
        print("   size/rotation mismatches (expected none; videos whose OpenCV decoding differs from the npz):", len(mism))
        if len(mism):
            print(mism[["key", "stored_w", "stored_h", "npz_w", "npz_h", "npz_rot"]].to_string(index=False))
        print("\nfinal shapes the features were computed on (npz_w x npz_h):")
        print(e.groupby(["npz_w", "npz_h"]).size().rename("files").reset_index().to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--csv", default="video_inventory.csv")
    ap.add_argument("--out", default=None, help="extractor output folder (has raw/*.npz) for the cross-check")
    a = ap.parse_args()
    df = scan(a.root)
    if a.out:
        df = add_npz(df, a.out)
    df.to_csv(a.csv, index=False)
    print(f"wrote {a.csv}")
    summary(df)
