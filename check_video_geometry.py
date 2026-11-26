"""
WearySteer - video geometry check (aspect ratio / resolution / rotation / fps)

Answers, per video and per subject:
  * What size/aspect/fps is it?                      (mixed aspect ratios -> some features are distorted)
  * Is the person upright, sideways or upside-down?  (MediaPipe assumes ~upright faces)
  * Did MediaPipe actually find a face/pose in it?
  * Does the file carry a rotation tag, and did OpenCV apply it?
  * Are subject IDs / labels consistent (3 videos per subject, one of each label)?

It needs NO mediapipe. It reads what feature_extractor_full.py already wrote:
  features_full/per_video/*.parquet|csv   (face/pose detection rate, head-pose medians, slump ...)
  features_full/raw/*.npz                 (raw landmarks + image size + fps  -> orientation angle)
and, optionally (--root), the original videos (container info, rotation tag, thumbnails).

ORIENTATION METHOD (data-driven, independent of any rotation tag):
  For every frame with a face, take the vector chin(152) -> forehead(10) in PIXEL coordinates.
  Upright head = vector points to the image top. Angle 0 = up, +90 = head-top points RIGHT,
  -90 = LEFT, +-180 = upside-down. A circular mean over the whole video gives one angle.
  Backup/second opinion: vector shoulder-midpoint -> nose from the Pose landmarks.
  If neither exists (no face, no pose found at all) the video is "unknown": look at the contact sheet.

Usage (PowerShell):
  python check_video_geometry.py --features features_full
  python check_video_geometry.py --features features_full --root "E:\\FYP-Dataset\\UTA-RLDD" --sheet

Outputs (folder --out, default geometry_report):
  video_geometry_report.csv   one row per video, all measurements + flags
  rotation_fixes.json         {video_key: "cw90" | "ccw90" | "180"}  suggestions for confidently-rotated videos
  contact_sheet.jpg           (with --root --sheet) one thumbnail per video, problem videos first, red border
                              = exactly the frame orientation MediaPipe saw (same OpenCV decode path)
"""
import os
import sys
import json
import argparse

import numpy as np
import pandas as pd

try:
    import cv2
except ImportError:
    cv2 = None

VALID_EXT = (".mp4", ".avi", ".mov", ".mkv")
FOREHEAD, CHIN = 10, 152                    # face-mesh indices (both are saved in the raw .npz)
P_NOSE, P_LSH, P_RSH = 0, 11, 12            # MediaPipe pose indices
LABEL_NAMES = {0: "Alert", 1: "LowVig", 2: "Drowsy"}

MIN_ANGLE_FRAMES = 200      # need at least this many usable frames to trust an orientation angle
MIN_CONCENTRATION = 0.80    # circular concentration R (1 = every frame points the same way)
PROBLEM_FLAGS = {"ROTATED", "TILTED", "NO_ANGLE", "ANGLE_UNSTABLE", "FACE_POSE_CONFLICT", "LOW_FACE_RATE",
                 "SLUMP_NEGATIVE", "SIZE_MISMATCH", "LOW_FPS"}      # everything else (PORTRAIT, ASPECT_MINORITY, ROT_TAG) is info only
LOW_FACE_RATE = 0.70
LOW_FPS = 20.0
CONFLICT_DEG = 45.0

WANTED = ["subject_id", "label", "time_s", "face_detected", "pose_detected",
          "head_pitch", "head_yaw", "head_roll", "shoulder_slump", "shoulder_slump_norm",
          "face_height_px"]


# ----------------------------------------------------------------- geometry
def angle_up_deg(vx, vy):
    """Angle of an image-space vector (y points DOWN) relative to 'straight up'. 0=up, +90=right, 180=down."""
    return np.degrees(np.arctan2(vx, -vy))


def circ_mean_deg(theta_deg):
    th = np.radians(theta_deg)
    c, s = float(np.mean(np.cos(th))), float(np.mean(np.sin(th)))
    return float(np.degrees(np.arctan2(s, c))), float(np.hypot(c, s))


def ang_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def orientation_name(a):
    if a is None or a != a:
        return "unknown"
    aa = abs(a)
    if aa <= 30:
        return "upright"
    if aa < 60:
        return "tilted(%+.0f)" % a
    if aa <= 120:
        return "SIDEWAYS head-top->RIGHT" if a > 0 else "SIDEWAYS head-top->LEFT"
    if aa >= 150:
        return "UPSIDE-DOWN"
    return "odd(%+.0f)" % a


def fix_for(a):
    """cv2.rotate code that would make the head upright again (None = no confident fix)."""
    if a is None or a != a:
        return None
    aa = abs(a)
    if 60 <= aa <= 120:
        return "ccw90" if a > 0 else "cw90"       # head-top on the right -> turn image counter-clockwise
    if aa >= 150:
        return "180"
    return None


# ------------------------------------------------------------------ readers
def video_key(root, vid_path):                    # identical to feature_extractor_full.py
    return os.path.splitext(os.path.relpath(vid_path, root))[0].replace(os.sep, "__").replace(":", "")


def analyse_raw(path):
    out = dict(W=np.nan, H=np.nan, fps=np.nan, face_angle=np.nan, face_R=np.nan, face_n=0,
               pose_angle=np.nan, pose_R=np.nan, pose_n=0)
    try:
        d = np.load(path, allow_pickle=False)
        W, H = [int(x) for x in d["image_wh"]]
        out.update(W=W, H=H, fps=float(d["fps"]))
        ids = [int(i) for i in d["face_landmark_ids"]]
        if FOREHEAD in ids and CHIN in ids and W > 0 and H > 0:
            face = d["face"].astype(np.float32)
            fi, ci = ids.index(FOREHEAD), ids.index(CHIN)
            vx = (face[:, fi, 0] - face[:, ci, 0]) * W          # PIXEL space: aspect-ratio safe
            vy = (face[:, fi, 1] - face[:, ci, 1]) * H
            ok = np.isfinite(vx) & np.isfinite(vy) & (np.hypot(vx, vy) > 1e-3)
            out["face_n"] = int(ok.sum())
            if ok.sum() >= MIN_ANGLE_FRAMES:
                out["face_angle"], out["face_R"] = circ_mean_deg(angle_up_deg(vx[ok], vy[ok]))
        pose = d["pose"].astype(np.float32)
        if pose.ndim == 3 and pose.shape[1] > P_RSH and W > 0 and H > 0:
            vis_ok = np.all(np.isfinite(pose[:, [P_NOSE, P_LSH, P_RSH], :]), axis=(1, 2))
            vis_ok &= np.all(pose[:, [P_NOSE, P_LSH, P_RSH], 3] > 0.5, axis=1)
            mx = (pose[:, P_LSH, 0] + pose[:, P_RSH, 0]) / 2.0 * W
            my = (pose[:, P_LSH, 1] + pose[:, P_RSH, 1]) / 2.0 * H
            vx = pose[:, P_NOSE, 0] * W - mx
            vy = pose[:, P_NOSE, 1] * H - my
            ok = vis_ok & np.isfinite(vx) & np.isfinite(vy) & (np.hypot(vx, vy) > 1e-3)
            out["pose_n"] = int(ok.sum())
            if ok.sum() >= MIN_ANGLE_FRAMES:
                out["pose_angle"], out["pose_R"] = circ_mean_deg(angle_up_deg(vx[ok], vy[ok]))
    except Exception as e:
        print("  [warn] could not read raw file %s: %s" % (os.path.basename(path), e))
    return out


def load_table(path):
    try:
        if path.endswith(".parquet"):
            try:
                df = pd.read_parquet(path, columns=WANTED)
            except Exception:
                df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path, usecols=lambda c: c in WANTED, dtype={"subject_id": str})
        return df
    except Exception as e:
        print("  [warn] could not read table %s: %s" % (os.path.basename(path), e))
        return None


def analyse_table(df):
    s = {}
    if df is None or len(df) == 0:
        return s
    s["rows"] = len(df)
    s["subject"] = str(df["subject_id"].iloc[0]) if "subject_id" in df else None
    s["label"] = int(df["label"].iloc[0]) if "label" in df else None
    s["dur_s"] = float(df["time_s"].max()) if "time_s" in df else np.nan
    fd = df["face_detected"].astype(bool)
    pd_ = df["pose_detected"].astype(bool)
    s["face_rate"], s["pose_rate"] = float(fd.mean()), float(pd_.mean())
    f = df[fd]
    s["med_pitch"], s["med_yaw"], s["med_roll"] = (float(f[c].median()) for c in ("head_pitch", "head_yaw", "head_roll"))
    s["face_h_med_px"] = float(f["face_height_px"].median())
    p = df[pd_]
    sl = p["shoulder_slump"].dropna()
    s["slump_neg_frac"] = float((sl < 0).mean()) if len(sl) else np.nan
    s["slump_norm_med"] = float(p["shoulder_slump_norm"].median()) if len(p) else np.nan
    return s


def read_video(path, want_thumb, thumb_frac=0.3, thumb_h=240):
    info = dict(vid_w=np.nan, vid_h=np.nan, vid_fps=np.nan, vid_frames=np.nan, rot_meta=np.nan,
                rot_auto=np.nan, frame_w=np.nan, frame_h=np.nan, thumb=None, readable=False)
    if cv2 is None:
        return info
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return info
    info["vid_w"], info["vid_h"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    info["vid_fps"] = float(cap.get(cv2.CAP_PROP_FPS))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info["vid_frames"] = n
    for name, key in (("CAP_PROP_ORIENTATION_META", "rot_meta"), ("CAP_PROP_ORIENTATION_AUTO", "rot_auto")):
        prop = getattr(cv2, name, None)
        if prop is not None:
            info[key] = float(cap.get(prop))
    ok, fr = cap.read()
    if ok:
        info["readable"] = True
        info["frame_h"], info["frame_w"] = fr.shape[:2]
        if want_thumb:
            if n > 10:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * thumb_frac))
                ok2, fr2 = cap.read()
                if ok2:
                    fr = fr2
            sc = thumb_h / float(fr.shape[0])
            info["thumb"] = cv2.resize(fr, (max(1, int(fr.shape[1] * sc)), thumb_h), interpolation=cv2.INTER_AREA)
    cap.release()
    return info


# --------------------------------------------------------------- contact sheet
def make_sheet(rows, thumbs, path, cols=6, cell_h=250, cell_w=330):
    cells = []
    for r in rows:
        img = thumbs.get(r["key"])
        cell = np.zeros((cell_h, cell_w, 3), np.uint8)
        if img is not None:
            sc = min((cell_h - 34) / img.shape[0], (cell_w - 4) / img.shape[1])
            im = cv2.resize(img, (max(1, int(img.shape[1] * sc)), max(1, int(img.shape[0] * sc))))
            y0, x0 = 34, (cell_w - im.shape[1]) // 2
            cell[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
        else:
            cv2.putText(cell, "no frame", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1, cv2.LINE_AA)
        flagged = bool(r["problem"])
        cv2.rectangle(cell, (0, 0), (cell_w - 1, cell_h - 1), (0, 0, 255) if flagged else (70, 70, 70), 3 if flagged else 1)
        l1 = "%s/%s  %sx%s" % (r["subject"], LABEL_NAMES.get(r["label"], "?"), _i(r["W"]), _i(r["H"]))
        l2 = r["orientation"] + ((" | " + r["flags"].replace(",", " ")) if r["flags"] else "")
        cv2.putText(cell, l1, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(cell, l2[:52], (5, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 200, 255) if flagged else (200, 200, 200), 1, cv2.LINE_AA)
        cells.append(cell)
    while len(cells) % cols:
        cells.append(np.zeros((cell_h, cell_w, 3), np.uint8))
    grid = np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])
    cv2.imwrite(path, grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


def num(x):
    """float(x), or NaN for None / non-numeric (missing measurements must never crash the report)."""
    try:
        return float(x) if x is not None else np.nan
    except (TypeError, ValueError):
        return np.nan


def _i(x):
    return "?" if x != x else str(int(x))


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features_full", help="extractor output folder (per_video/ and raw/)")
    ap.add_argument("--root", default=None, help="dataset root with the original videos (enables rotation tag + thumbnails)")
    ap.add_argument("--out", default="geometry_report")
    ap.add_argument("--sheet", action="store_true", help="write contact_sheet.jpg (needs --root)")
    ap.add_argument("--flagged-only", action="store_true", help="contact sheet: only problem videos")
    a = ap.parse_args()

    pv_dir, raw_dir = os.path.join(a.features, "per_video"), os.path.join(a.features, "raw")
    tables = {os.path.splitext(f)[0]: os.path.join(pv_dir, f) for f in os.listdir(pv_dir)
              if f.endswith((".parquet", ".csv"))} if os.path.isdir(pv_dir) else {}
    raws = {os.path.splitext(f)[0]: os.path.join(raw_dir, f) for f in os.listdir(raw_dir)
            if f.endswith(".npz") and ".tmp" not in f} if os.path.isdir(raw_dir) else {}
    keys = sorted(set(tables) | set(raws))
    if not keys:
        sys.exit("No per_video/raw files found under %s" % a.features)

    vpaths = {}
    if a.root:
        for r, _, fs in os.walk(a.root):
            for fn in fs:
                if fn.lower().endswith(VALID_EXT) and os.path.splitext(fn)[0] in ("0", "5", "10"):
                    p = os.path.join(r, fn)
                    vpaths[video_key(a.root, p)] = p
    if a.sheet and not a.root:
        print("[note] --sheet needs --root; skipping contact sheet.")
    if a.root and cv2 is None:
        print("[note] OpenCV not importable; skipping video-file checks.")

    print("OpenCV %s | videos found in features: %d | raw files: %d | video files found: %d\n"
          % (cv2.__version__ if cv2 else "n/a", len(tables), len(raws), len(vpaths)))

    rows, thumbs = [], {}
    for i, key in enumerate(keys, 1):
        print("\r[%d/%d] %s" % (i, len(keys), key[-60:]), end="", flush=True)
        r = dict(key=key, subject=None, label=None)
        r.update(analyse_table(load_table(tables[key])) if key in tables else {})
        rw = analyse_raw(raws[key]) if key in raws else {}
        r.update(rw)
        if r.get("subject") is None:
            parts = key.split("__")
            r["subject"] = parts[-2] if len(parts) >= 2 else "?"
        if r.get("label") is None:
            try:
                r["label"] = {"0": 0, "5": 1, "10": 2}[key.split("__")[-1]]
            except KeyError:
                r["label"] = -1
        vi = read_video(vpaths[key], want_thumb=a.sheet) if (key in vpaths and cv2 is not None) else {}
        if vi.get("thumb") is not None:
            thumbs[key] = vi.pop("thumb")
        vi.pop("thumb", None)
        r.update(vi)
        # size: prefer what the extractor actually saw (raw), else what the decoder returns now
        W = num(r.get("W"))
        H = num(r.get("H"))
        if W != W or H != H:
            W, H = num(r.get("frame_w")), num(r.get("frame_h"))
        r["W"], r["H"] = W, H
        fps = num(r.get("fps"))
        r["fps"] = fps if fps == fps else num(r.get("vid_fps"))
        r["dur_min"] = num(r.get("dur_s")) / 60.0
        rows.append(r)
    print("\r" + " " * 90 + "\r", end="")

    # ----- aspect groups
    df = pd.DataFrame(rows)
    for c in ("face_angle", "face_R", "face_n", "pose_angle", "pose_R", "pose_n", "face_rate", "pose_rate", "dur_s",
              "slump_neg_frac", "slump_norm_med", "rot_meta", "rot_auto", "frame_w", "frame_h", "W", "H", "fps"):
        if c not in df:
            df[c] = np.nan                       # that source (raw / table / video file) was not available
    for c in ("W", "H", "fps"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["aspect"] = (df["W"] / df["H"]).round(2)
    major_aspect = df["aspect"].mode().iloc[0] if df["aspect"].notna().any() else np.nan

    # ----- orientation + flags
    df["orientation"], df["flags"], df["angle_src"] = "", "", ""
    df["fix"] = pd.Series([None] * len(df), dtype=object)
    for idx, r in df.iterrows():
        flags = []
        fa, pa = r.get("face_angle", np.nan), r.get("pose_angle", np.nan)
        have_f, have_p = fa == fa, pa == pa
        if have_f:
            ang, src, R = fa, "face", r.get("face_R", np.nan)
        elif have_p:
            ang, src, R = pa, "pose", r.get("pose_R", np.nan)
        else:
            ang, src, R = np.nan, "none", np.nan
        if ang == ang and R == R and R < MIN_CONCENTRATION:
            df.at[idx, "orientation"] = "unstable(R=%.2f)" % R
            flags.append("ANGLE_UNSTABLE")
            df.at[idx, "fix"] = None
        else:
            df.at[idx, "orientation"] = orientation_name(ang)
            df.at[idx, "fix"] = fix_for(ang)
            if ang == ang and abs(ang) > 30:
                flags.append("ROTATED" if abs(ang) >= 60 else "TILTED")
        df.at[idx, "angle_src"] = src
        if ang != ang:
            flags.append("NO_ANGLE")
        if have_f and have_p and ang_diff(fa, pa) > CONFLICT_DEG:
            flags.append("FACE_POSE_CONFLICT")
            df.at[idx, "fix"] = None                    # do not auto-suggest when the two disagree
        if r.get("face_rate", 1.0) < LOW_FACE_RATE:
            flags.append("LOW_FACE_RATE")
        if r.get("slump_neg_frac", 0) == r.get("slump_neg_frac", 0) and r.get("slump_neg_frac", 0) > 0.5:
            flags.append("SLUMP_NEGATIVE")              # shoulders ABOVE nose: typical of an upside-down frame
        if r["aspect"] == r["aspect"] and major_aspect == major_aspect and r["aspect"] != major_aspect:
            flags.append("ASPECT_MINORITY")
        if r["H"] == r["H"] and r["H"] > r["W"]:
            flags.append("PORTRAIT")
        if r.get("fps", 99) == r.get("fps", 99) and r.get("fps", 99) < LOW_FPS:
            flags.append("LOW_FPS")
        fw, fh = r.get("frame_w", np.nan), r.get("frame_h", np.nan)
        if fw == fw and r["W"] == r["W"] and (int(fw) != int(r["W"]) or int(fh) != int(r["H"])):
            flags.append("SIZE_MISMATCH")
        rm = r.get("rot_meta", np.nan)
        if rm == rm and abs(rm) > 0.5:
            flags.append("ROT_TAG(%d,auto=%d)" % (int(rm), int(r.get("rot_auto", -1)) if r.get("rot_auto") == r.get("rot_auto") else -1))
        df.at[idx, "flags"] = ",".join(flags)

    df["problem"] = df["flags"].map(lambda f: any(x.split("(")[0] in PROBLEM_FLAGS for x in f.split(",") if x))

    # aspect-corrected shoulder_slump_norm: the extractor divides a height-normalised distance by a
    # width-normalised one, so the stored value is too large by W/H. Corrected = stored * H / W.
    df["slump_norm_fixed_med"] = df["slump_norm_med"] * df["H"] / df["W"]

    # ----- subject sanity
    subj_issue = {}
    for s, g in df.groupby("subject"):
        labs = sorted(g["label"].tolist())
        if len(g) != 3 or labs != [0, 1, 2]:
            subj_issue[s] = "videos=%d labels=%s" % (len(g), labs)

    # ----- report
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "video_geometry_report.csv"), index=False)

    show = df[["subject", "label", "W", "H", "fps", "dur_min", "face_rate", "face_angle", "pose_angle", "orientation", "flags"]].copy()
    show["label"] = show["label"].map(lambda x: LABEL_NAMES.get(x, "?"))
    show["fps"], show["dur_min"] = show["fps"].round(1), show["dur_min"].round(1)
    show["face_rate"] = (show["face_rate"] * 100).round(0)
    show[["face_angle", "pose_angle"]] = show[["face_angle", "pose_angle"]].round(0)
    show = show.rename(columns={"face_rate": "face%", "face_angle": "faceAng", "pose_angle": "poseAng"})
    bad = df["problem"]
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 30,
                           "display.max_colwidth", 70):
        print("=== videos needing attention (%d of %d) ===" % (int(bad.sum()), len(df)))
        print(show[bad].to_string() if bad.any() else "(none)")

    print("\n=== sizes / aspect ratios ===")
    g = df.groupby(["W", "H"]).agg(videos=("key", "count"), aspect=("aspect", "first"),
                                   slump_norm_stored=("slump_norm_med", "median"),
                                   slump_norm_fixed=("slump_norm_fixed_med", "median")).round(3)
    print(g.to_string())
    print("(stored slump_norm = true value x W/H, so videos with different aspect ratios are on different scales; _fixed = stored x H/W)")

    print("\n=== orientation (by %s) ===" % "face angle, else pose angle")
    print(df["orientation"].value_counts().to_string())

    print("\n=== fps ===")
    print("min %.1f | median %.1f | max %.1f" % (df["fps"].min(), df["fps"].median(), df["fps"].max()))
    if "rot_meta" in df and df["rot_meta"].notna().any():
        print("\n=== rotation tags in the files ===")
        print(df["rot_meta"].fillna(-1).astype(int).value_counts().rename("videos").to_string())
        print("(0 = no tag; OpenCV auto-rotate flag on for %d/%d videos)"
              % (int((df["rot_auto"] == 1).sum()), int(df["rot_auto"].notna().sum())))
    if subj_issue:
        print("\n=== subjects that do not have exactly 3 videos with labels 0/5/10 (id collision across folds?) ===")
        for s, m in subj_issue.items():
            print("  subject %s: %s" % (s, m))

    prob = df[df["flags"].str.contains("ROTATED|NO_ANGLE|ANGLE_UNSTABLE|CONFLICT|LOW_FACE")]
    if len(prob):
        print("\n=== subjects affected by a problem video ===")
        for s, g2 in prob.groupby("subject"):
            labs = ", ".join(LABEL_NAMES.get(x, "?") for x in sorted(g2["label"]))
            note = "  <-- Alert video affected: per-subject calibration would be wrong" if 0 in set(g2["label"]) else ""
            print("  subject %s: %s%s" % (s, labs, note))

    fixes = {r["key"]: r["fix"] for _, r in df.iterrows() if isinstance(r["fix"], str)}
    with open(os.path.join(a.out, "rotation_fixes.json"), "w") as fh:
        json.dump(fixes, fh, indent=2)
    print("\nrotation suggestions: %d video(s) -> %s" % (len(fixes), os.path.join(a.out, "rotation_fixes.json")))

    if a.sheet and a.root and cv2 is not None and thumbs:
        order = df.assign(_bad=df["problem"]).sort_values(["_bad", "subject", "label"], ascending=[False, True, True])
        recs = order.to_dict("records")
        if a.flagged_only:
            recs = [r for r in recs if r["problem"]]
        if recs:
            make_sheet(recs, thumbs, os.path.join(a.out, "contact_sheet.jpg"))
            print("contact sheet (%d videos) -> %s" % (len(recs), os.path.join(a.out, "contact_sheet.jpg")))
    print("full table -> %s" % os.path.join(a.out, "video_geometry_report.csv"))


if __name__ == "__main__":
    main()
