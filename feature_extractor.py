"""
WearySteer - full feature extractor (v2)

Idea: run the expensive video step ONCE and save everything useful, so that
choosing which columns to train on becomes a cheap, repeatable decision later.

For every sampled frame of every UTA-RLDD video it saves:
  1. A row of DERIVED features (EAR, MAR, head pose, shoulder metrics, ...)
     plus quality flags (face found? pose found? shoulders visible?)  -> CSV
  2. The RAW landmarks (selected face points + all 33 pose points)    -> NPZ
     so any new feature can be recomputed later without re-reading video.

Output layout (OUTPUT_DIR):
  per_video/<video_key>.csv      derived features, one file per video
  raw/<video_key>.npz            raw landmarks, one file per video
  wearysteer_features_full.csv   all per_video CSVs merged (built at the end)

Resumable: a video counts as done when its per_video CSV exists. Files are
written to a temp name and renamed, so an interruption never leaves a
half-written "done" file. Press 'z' (Windows) or Ctrl+C to stop safely.
"""
import os
import sys
import glob
import numpy as np
import pandas as pd
import cv2
import mediapipe as mp
from tqdm import tqdm

try:                       # Windows-only keyboard listener; optional
    import msvcrt
except ImportError:
    msvcrt = None

# ----------------------------- configuration ------------------------------
DATASET_ROOT = r"E:\FYP-Dataset\UTA-RLDD"
OUTPUT_DIR = "features_full"
FRAME_STEP = 5            # analyse every Nth frame. Use 2-3 if you want blink-level detail
SAVE_RAW = True           # save raw landmarks (NPZ). Turn off to save disk space
VALID_EXT = (".mp4", ".avi", ".mov", ".mkv")
LABEL_MAP = {"0": 0, "5": 1, "10": 2}      # filename -> Alert / Low Vigilance / Drowsy
VIS_THRESHOLD = 0.5       # pose landmark visibility counted as "visible"

# ------------------------- landmark index groups --------------------------
# (identical to the original script so EAR/MAR stay comparable)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [61, 81, 13, 312, 317, 14, 87, 178]

# extra face points
NOSE_TIP, CHIN, FOREHEAD = 1, 152, 10
FACE_LEFT, FACE_RIGHT = 234, 454            # cheek edges (for face width / yaw cue)
MOUTH_CORNER_L, MOUTH_CORNER_R = 61, 291
INNER_LIP_TOP, INNER_LIP_BOT = 13, 14
L_EYE_OUTER, R_EYE_OUTER = 263, 33
L_IRIS_CENTER, R_IRIS_CENTER = 473, 468     # need refine_landmarks=True
BROWS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
IRIS = list(range(468, 478))

# 6 points for solvePnP head pose + a generic 3D face model (arbitrary units)
HEADPOSE_IDX = [NOSE_TIP, CHIN, R_EYE_OUTER, L_EYE_OUTER, MOUTH_CORNER_R, MOUTH_CORNER_L]
MODEL_3D = np.array([
    (0.0, 0.0, 0.0),            # nose tip
    (0.0, -330.0, -65.0),       # chin
    (-225.0, 170.0, -135.0),    # right eye outer corner
    (225.0, 170.0, -135.0),     # left eye outer corner
    (-150.0, -150.0, -125.0),   # right mouth corner
    (150.0, -150.0, -125.0),    # left mouth corner
], dtype=np.float64)

# face landmarks saved raw (superset of everything above)
RAW_FACE_IDX = sorted(set(
    LEFT_EYE + RIGHT_EYE + MOUTH + BROWS + IRIS + HEADPOSE_IDX +
    [FOREHEAD, FACE_LEFT, FACE_RIGHT, INNER_LIP_TOP, INNER_LIP_BOT]
))

PL = mp.solutions.pose.PoseLandmark
mp_face_mesh = mp.solutions.face_mesh
mp_pose = mp.solutions.pose


# ------------------------------- helpers -----------------------------------
def px(lm, idx, w, h):
    """Landmark -> pixel coordinates (float, no int truncation)."""
    return np.array([lm[idx].x * w, lm[idx].y * h], dtype=np.float64)


def ear_of(lm, idxs, w, h):
    p = [px(lm, i, w, h) for i in idxs]
    dh = np.linalg.norm(p[0] - p[3])
    if dh == 0:
        return np.nan
    return (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2.0 * dh)


def mar_of(lm, w, h):
    p = [px(lm, i, w, h) for i in MOUTH]
    dh = np.linalg.norm(p[0] - p[3])
    if dh == 0:
        return np.nan
    return np.linalg.norm(p[2] - p[5]) / dh


def head_pose(lm, w, h):
    """Return (pitch, yaw, roll) in degrees via solvePnP, or NaNs on failure."""
    img_pts = np.array([px(lm, i, w, h) for i in HEADPOSE_IDX], dtype=np.float64)
    cam = np.array([[w, 0, w / 2.0], [0, w, h / 2.0], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(MODEL_3D, img_pts, cam, np.zeros((4, 1)),
                               flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return np.nan, np.nan, np.nan
    rmat, _ = cv2.Rodrigues(rvec)
    angles = cv2.RQDecomp3x3(rmat)[0]          # degrees (x=pitch, y=yaw, z=roll)
    pitch, yaw, roll = [float(a) for a in angles]
    # unwrap the +/-180 flip that solvePnP/RQDecomp can produce for pitch/roll
    def wrap(a):
        if a > 90: a -= 180
        elif a < -90: a += 180
        return a
    return wrap(pitch), yaw, wrap(roll)


def face_features(lm, w, h):
    f = {}
    l_ear, r_ear = ear_of(lm, LEFT_EYE, w, h), ear_of(lm, RIGHT_EYE, w, h)
    f["ear_left"], f["ear_right"] = l_ear, r_ear
    f["ear"] = np.nanmean([l_ear, r_ear])               # original "ear" column
    f["ear_min"] = np.nanmin([l_ear, r_ear])            # more sensitive to one-eye closure
    f["mar"] = mar_of(lm, w, h)                         # original "mar" column

    face_h = np.linalg.norm(px(lm, FOREHEAD, w, h) - px(lm, CHIN, w, h))
    face_w = np.linalg.norm(px(lm, FACE_LEFT, w, h) - px(lm, FACE_RIGHT, w, h))
    f["face_height_px"], f["face_width_px"] = face_h, face_w   # also a distance-to-camera proxy
    f["mouth_open_norm"] = (np.linalg.norm(px(lm, INNER_LIP_TOP, w, h) - px(lm, INNER_LIP_BOT, w, h)) / face_h
                            if face_h else np.nan)

    # head pose
    f["head_pitch"], f["head_yaw"], f["head_roll"] = head_pose(lm, w, h)

    # head position in frame (normalised) -> nodding / drifting cues
    f["nose_x"], f["nose_y"] = lm[NOSE_TIP].x, lm[NOSE_TIP].y

    # eyebrow raise / eye-to-brow distance (fatigue: brows drop or lift to compensate)
    brow_y = np.mean([lm[i].y for i in BROWS]) * h
    eye_y = np.mean([lm[i].y for i in LEFT_EYE + RIGHT_EYE]) * h
    f["brow_eye_dist_norm"] = (eye_y - brow_y) / face_h if face_h else np.nan

    # gaze proxy: iris centre position inside the eye, 0..1 across the eye (0.5 = centred)
    def iris_ratio(iris_i, idxs):
        outer, inner = px(lm, idxs[0], w, h), px(lm, idxs[3], w, h)
        span = inner - outer
        denom = float(np.dot(span, span))
        if denom == 0:
            return np.nan
        return float(np.dot(px(lm, iris_i, w, h) - outer, span) / denom)
    f["iris_x_left"] = iris_ratio(L_IRIS_CENTER, LEFT_EYE)
    f["iris_x_right"] = iris_ratio(R_IRIS_CENTER, RIGHT_EYE)
    return f


def line_tilt_deg(a, b):
    """Tilt of the line through a,b in degrees, 0 = level. Points are ordered left-to-right
    in the image first, so it doesn't matter which body side appears on which image side."""
    if a.x > b.x:
        a, b = b, a
    return float(np.degrees(np.arctan2(b.y - a.y, b.x - a.x)))


def pose_features(plm):
    """Derived upper-body features from the 33 pose landmarks (normalised coords)."""
    g = lambda k: plm[k]
    nose, ls, rs = g(PL.NOSE), g(PL.LEFT_SHOULDER), g(PL.RIGHT_SHOULDER)
    le, re_ = g(PL.LEFT_EAR), g(PL.RIGHT_EAR)
    lw, rw = g(PL.LEFT_WRIST), g(PL.RIGHT_WRIST)

    sh_mid_x, sh_mid_y = (ls.x + rs.x) / 2.0, (ls.y + rs.y) / 2.0
    sh_w = abs(ls.x - rs.x)

    f = {}
    # original feature, same definition (shoulder midpoint minus nose, normalised image y)
    f["shoulder_slump"] = sh_mid_y - nose.y
    # scale-invariant version: divide by shoulder width so camera distance matters less
    f["shoulder_slump_norm"] = (sh_mid_y - nose.y) / sh_w if sh_w > 1e-6 else np.nan
    f["shoulder_width"] = sh_w
    f["shoulder_mid_y"] = sh_mid_y
    f["shoulder_tilt_deg"] = line_tilt_deg(ls, rs)
    f["head_lateral_offset"] = (nose.x - sh_mid_x) / sh_w if sh_w > 1e-6 else np.nan   # head leaning sideways
    f["ear_line_tilt_deg"] = line_tilt_deg(le, re_)  # head tilt from ears

    # visibility / quality flags
    f["vis_l_shoulder"], f["vis_r_shoulder"] = ls.visibility, rs.visibility
    f["vis_nose"] = nose.visibility
    f["shoulders_visible"] = int(
        ls.visibility > VIS_THRESHOLD and rs.visibility > VIS_THRESHOLD
        and 0 <= ls.x <= 1 and 0 <= rs.x <= 1 and 0 <= ls.y <= 1 and 0 <= rs.y <= 1)

    # crude "arms crossed / hands in front of chest" proxy (HEURISTIC, unvalidated):
    # both wrists detected, horizontally between the shoulders and below shoulder level
    lo, hi = min(ls.x, rs.x), max(ls.x, rs.x)
    wr_ok = lw.visibility > 0.3 and rw.visibility > 0.3
    f["wrists_visible"] = int(wr_ok)
    f["arms_crossed_proxy"] = int(
        wr_ok and lo <= lw.x <= hi and lo <= rw.x <= hi and lw.y > sh_mid_y and rw.y > sh_mid_y)
    return f


def quality_nan_pose():
    keys = ["shoulder_slump", "shoulder_slump_norm", "shoulder_width", "shoulder_mid_y",
            "shoulder_tilt_deg", "head_lateral_offset", "ear_line_tilt_deg",
            "vis_l_shoulder", "vis_r_shoulder", "vis_nose"]
    d = {k: np.nan for k in keys}
    d.update(shoulders_visible=0, wrists_visible=0, arms_crossed_proxy=0)
    return d


def face_nan_row():
    keys = ["ear_left", "ear_right", "ear", "ear_min", "mar", "face_height_px", "face_width_px",
            "mouth_open_norm", "head_pitch", "head_yaw", "head_roll", "nose_x", "nose_y",
            "brow_eye_dist_norm", "iris_x_left", "iris_x_right"]
    return {k: np.nan for k in keys}


# ---------------------------- keyboard / progress ---------------------------
def pause_requested():
    if msvcrt and msvcrt.kbhit():
        return msvcrt.getch().decode("utf-8", errors="ignore").lower() == "z"
    return False


def atomic_write_csv(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)          # rename only after the write fully succeeded


def atomic_write_npz(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def video_key(root, vid_path):
    rel = os.path.relpath(vid_path, root)
    return os.path.splitext(rel)[0].replace(os.sep, "__").replace(":", "")


# ------------------------------- main loop ----------------------------------
def process_video(vid_path, subject_id, label, face_mesh, pose, desc):
    cap = cv2.VideoCapture(vid_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows, raw_idx, raw_face, raw_pose = [], [], [], []
    n = 0
    stop = False

    pbar = tqdm(total=total, desc=desc, unit="frame")
    while True:
        if not cap.grab():                     # grab() skips decoding-to-array work on skipped frames
            break
        n += 1
        pbar.update(1)
        if pause_requested():
            stop = True                        # finish this video, then stop
        if n % FRAME_STEP != 0:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        fres, pres = face_mesh.process(rgb), pose.process(rgb)

        row = {"subject_id": subject_id, "label": label, "frame_idx": n,
               "time_s": (n / fps) if fps else np.nan,
               "face_detected": int(bool(fres.multi_face_landmarks)),
               "pose_detected": int(bool(pres.pose_landmarks))}

        flm = fres.multi_face_landmarks[0].landmark if fres.multi_face_landmarks else None
        row.update(face_features(flm, w, h) if flm else face_nan_row())
        row.update(pose_features(pres.pose_landmarks.landmark) if pres.pose_landmarks else quality_nan_pose())
        rows.append(row)

        if SAVE_RAW:
            raw_idx.append(n)
            raw_face.append(np.array([[flm[i].x, flm[i].y, flm[i].z] for i in RAW_FACE_IDX], dtype=np.float16)
                            if flm else np.full((len(RAW_FACE_IDX), 3), np.nan, dtype=np.float16))
            raw_pose.append(np.array([[p.x, p.y, p.z, p.visibility] for p in pres.pose_landmarks.landmark],
                                     dtype=np.float16)
                            if pres.pose_landmarks else np.full((33, 4), np.nan, dtype=np.float16))
    pbar.close()
    cap.release()

    raw = None
    if SAVE_RAW and rows:
        raw = dict(frame_idx=np.array(raw_idx), face=np.stack(raw_face), pose=np.stack(raw_pose),
                   face_landmark_ids=np.array(RAW_FACE_IDX), fps=np.array(fps))
    return pd.DataFrame(rows), raw, stop


def extract_dataset(root=DATASET_ROOT, out_dir=OUTPUT_DIR):
    os.makedirs(os.path.join(out_dir, "per_video"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "raw"), exist_ok=True)

    videos = []
    for r, _, files in os.walk(root):
        for fn in files:
            if fn.lower().endswith(VALID_EXT) and os.path.splitext(fn)[0] in LABEL_MAP:
                videos.append(os.path.join(r, fn))
    videos.sort()

    todo = [v for v in videos
            if not os.path.exists(os.path.join(out_dir, "per_video", video_key(root, v) + ".csv"))]
    print(f"Labelled videos found: {len(videos)} | already done: {len(videos) - len(todo)} | remaining: {len(todo)}")
    print("Press 'z' (Windows) or Ctrl+C to stop safely after the current video.\n")

    if todo:
        face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)
        pose = mp_pose.Pose(min_detection_confidence=0.5)
        try:
            for i, v in enumerate(todo, 1):
                name = os.path.splitext(os.path.basename(v))[0]
                subject = os.path.basename(os.path.dirname(v))
                key = video_key(root, v)
                df, raw, stop = process_video(v, subject, LABEL_MAP[name], face_mesh, pose,
                                              f"[{i}/{len(todo)}] subj {subject} ({name})")
                if len(df):
                    if raw is not None:
                        atomic_write_npz(os.path.join(out_dir, "raw", key + ".npz"), **raw)
                    # CSV written LAST: its existence marks the video as complete
                    atomic_write_csv(df, os.path.join(out_dir, "per_video", key + ".csv"))
                if stop:
                    print("\nStopped on request. Re-run to resume.")
                    break
        except KeyboardInterrupt:
            print("\nInterrupted. The video in progress will be redone next run; finished ones are safe.")
        finally:
            face_mesh.close()
            pose.close()

    merge(out_dir)


def merge(out_dir=OUTPUT_DIR):
    files = sorted(glob.glob(os.path.join(out_dir, "per_video", "*.csv")))
    if not files:
        return
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    atomic_write_csv(df, os.path.join(out_dir, "wearysteer_features_full.csv"))
    print(f"Merged {len(files)} videos -> {len(df)} rows, {df.shape[1]} columns "
          f"({os.path.join(out_dir, 'wearysteer_features_full.csv')})")


if __name__ == "__main__":
    extract_dataset()