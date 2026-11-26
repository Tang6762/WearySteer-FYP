"""
WearySteer - full feature extractor (v3)

Goal: run the expensive video step ONCE, on EVERY frame, and save as many of the
features used in the literature as we can, so that all choices (which columns,
which frame rate) are made later, at training time. See wearysteer_data_tools.py.

Per video it writes (OUT_DIR/per_video/<key>.parquet or .csv):
  * identifiers : video, subject_id, label, frame_idx, time_s
  * quality     : face_detected, pose_detected, pose_age_frames, baseline_ready, visibilities
  * INSTANT features (one frame): EAR (L/R/avg/min), MAR, head pitch/yaw/roll, gaze proxy,
                  brow distance, face geometry, shoulder/upper-body metrics, hand-to-face distance
  * TEMPORAL features (causal rolling windows, computed here at full frame rate):
                  blink events (duration/amplitude/opening-velocity/rate, as in Ghoddoosian 2019),
                  PERCLOS (several windows/definitions), microsleep/closure run, yawn events,
                  head-movement/nodding stats, gaze variability, posture drift, hand-near-face
and (OUT_DIR/raw/<key>.npz) the raw landmarks, so any NEW feature can be recomputed later
without re-reading the video.

All temporal features are CAUSAL (use only the past), so (a) no future leakage and
(b) the same definitions can run live on the phone.

Resumable: a video is "done" once its per_video file exists (written atomically).
Stop safely with 'z' (Windows) or Ctrl+C.

Usage examples
  python feature_extractor_full.py --root E:\\FYP-Dataset\\UTA-RLDD --max-videos 1     # smoke test
  python feature_extractor_full.py --root E:\\FYP-Dataset\\UTA-RLDD                    # everything
  python feature_extractor_full.py --root ... --pose-every 3                           # faster
"""
import os
import re
import argparse
import importlib.util
from collections import deque

import numpy as np
import pandas as pd
import cv2
import mediapipe as mp
from tqdm import tqdm

try:                       # Windows-only keyboard listener; optional
    import msvcrt
except ImportError:
    msvcrt = None

# ------------------------------- configuration ------------------------------
DEFAULT_ROOT = r"E:\FYP-Dataset\UTA-RLDD"
DEFAULT_OUT = "features_full"
VALID_EXT = (".mp4", ".avi", ".mov", ".mkv")
LABEL_MAP = {"0": 0, "5": 1, "10": 2}      # filename -> Alert / Low Vigilance / Drowsy


def label_of(stem):
    """Label from a filename stem. Accepts '0', '5', '10' and multi-part variants
    such as '10_1', '10_2' (same state, different recording/environment).
    Returns None for anything else, so unrelated files are still skipped.
    Each part keeps its own output file because the video key includes the filename."""
    m = re.fullmatch(r"(0|5|10)(?:_\d+)?", stem)
    return LABEL_MAP[m.group(1)] if m else None
VIS_THRESHOLD = 0.5                        # pose visibility counted as "visible"
FALLBACK_FPS = 30.0                        # used only if the video reports no fps

# temporal-feature parameters (all tunable; document whatever you finally use)
BASELINE_S = 30.0          # window for the rolling "eyes open" EAR baseline
BASELINE_PCT = 90          # percentile of EAR in that window = open-eye level
BLINK_CLOSE_RATIO = 0.70   # EAR/baseline below this -> eye closing (blink starts)
BLINK_OPEN_RATIO = 0.80    # ... above this -> eye reopened (blink ends; hysteresis)
FIXED_CLOSED_EAR = 0.20    # fixed-threshold closed definition (classic EAR<0.2)
MICROSLEEP_S = 0.5         # closure at least this long counts as a long closure / microsleep
YAWN_MAR = 0.50           # MAR above this = mouth wide open (TUNE on your data)
YAWN_MIN_S = 1.5           # ... for at least this long = yawn
HEAD_OFF_DEG = 12.0        # |pitch - rolling median| above this = head off neutral
HAND_NEAR = 0.8            # wrist-to-nose distance (in shoulder widths) below this = hand near face
MIN_FILL_S = 10.0          # rolling features are NaN until this many seconds of video have passed

PL = mp.solutions.pose.PoseLandmark
mp_face_mesh = mp.solutions.face_mesh
mp_pose = mp.solutions.pose

# ------------------------- landmark index groups --------------------------
# (EAR/MAR indices identical to the original script)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [61, 81, 13, 312, 317, 14, 87, 178]
NOSE_TIP, CHIN, FOREHEAD = 1, 152, 10
FACE_LEFT, FACE_RIGHT = 234, 454
MOUTH_CORNER_IMG_LEFT, MOUTH_CORNER_IMG_RIGHT = 61, 291   # smaller-x / larger-x in the image
INNER_LIP_TOP, INNER_LIP_BOT = 13, 14
EYE_OUTER_IMG_LEFT, EYE_OUTER_IMG_RIGHT = 33, 263          # smaller-x / larger-x in the image
L_IRIS_CENTER, R_IRIS_CENTER = 473, 468       # require refine_landmarks=True
BROWS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
IRIS = list(range(468, 478))
HEADPOSE_IDX = [NOSE_TIP, CHIN, EYE_OUTER_IMG_LEFT, EYE_OUTER_IMG_RIGHT,
                MOUTH_CORNER_IMG_LEFT, MOUTH_CORNER_IMG_RIGHT]
# Generic 3D face in CAMERA convention: x right, y DOWN (like image pixels), z away from the camera.
# Order matches HEADPOSE_IDX: nose, chin, eye (image-left), eye (image-right), mouth (image-left), mouth (image-right)
MODEL_3D = np.array([
    (0.0, 0.0, 0.0),            # nose tip (closest to camera)
    (0.0, 330.0, 65.0),         # chin
    (-225.0, -170.0, 135.0),    # eye outer corner, image-left
    (225.0, -170.0, 135.0),     # eye outer corner, image-right
    (-150.0, 150.0, 125.0),     # mouth corner, image-left
    (150.0, 150.0, 125.0),      # mouth corner, image-right
], dtype=np.float64)
RAW_FACE_IDX = sorted(set(LEFT_EYE + RIGHT_EYE + MOUTH + BROWS + IRIS + HEADPOSE_IDX +
                          [FOREHEAD, FACE_LEFT, FACE_RIGHT, INNER_LIP_TOP, INNER_LIP_BOT]))

# ------------------------------ column schemas ------------------------------
META_KEYS = ["video", "subject_id", "label", "frame_idx", "time_s",
             "face_detected", "pose_detected", "pose_age_frames"]
FACE_KEYS = ["ear_left", "ear_right", "ear", "ear_min", "mar", "face_height_px", "face_width_px",
             "mouth_open_norm", "head_pitch", "head_yaw", "head_roll", "nose_x", "nose_y",
             "nose_eye_dist_norm", "brow_eye_dist_norm", "iris_x_left", "iris_x_right"]
POSE_KEYS = ["shoulder_slump", "shoulder_slump_norm", "shoulder_width", "shoulder_mid_y",
             "shoulder_tilt_deg", "head_lateral_offset", "ear_line_tilt_deg",
             "vis_l_shoulder", "vis_r_shoulder", "vis_nose", "shoulders_visible",
             "wrists_visible", "hand_nose_dist_norm"]
TEMPORAL_KEYS = [
    "baseline_ready", "ear_open_baseline", "ear_norm", "ear_vel", "ear_mean_5s", "ear_std_5s",
    "closure_run_s", "blink_count_60s", "blink_rate_per_min", "blink_dur_mean_60s",
    "blink_dur_max_60s", "blink_amp_mean_60s", "blink_vel_mean_60s", "last_blink_dur_s",
    "last_blink_amp", "last_blink_vel", "time_since_last_blink_s", "blink_freq_cum",
    "microsleep_count_60s",
    "perclos_r70_10s", "perclos_r70_30s", "perclos_r70_60s",
    "perclos_fixed02_10s", "perclos_fixed02_30s", "perclos_fixed02_60s",
    "mar_mean_5s", "mar_max_5s", "yawn_run_s", "yawn_count_180s",
    "head_pitch_dev", "head_yaw_dev", "head_pitch_vel", "head_pitch_std_5s", "head_yaw_std_5s",
    "head_off_neutral_frac_10s", "head_nod_count_30s", "gaze_x_std_5s",
    "shoulder_slump_norm_dev_60s", "shoulder_slump_norm_std_5s",
    "hand_near_face_frac_10s",
]
NAN = float("nan")


# ------------------------------ instant features ----------------------------
def px(lm, idx, w, h):
    return np.array([lm[idx].x * w, lm[idx].y * h], dtype=np.float64)


def ear_of(lm, idxs, w, h):
    p = [px(lm, i, w, h) for i in idxs]
    dh = np.linalg.norm(p[0] - p[3])
    if dh == 0:
        return NAN
    return (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2.0 * dh)


def mar_of(lm, w, h):
    p = [px(lm, i, w, h) for i in MOUTH]
    dh = np.linalg.norm(p[0] - p[3])
    if dh == 0:
        return NAN
    return np.linalg.norm(p[2] - p[5]) / dh


def head_pose(lm, w, h):
    """(pitch, yaw, roll) in degrees via solvePnP with a generic 3D face model. A frontal face is ~(0,0,0).
    Good for RELATIVE changes (nodding, turning); not metrically exact.
    Signs (non-mirrored camera): pitch > 0 = head tipped UP (chin up), pitch < 0 = head down / drooping;
    yaw > 0 = nose moves toward the image-LEFT; roll = in-plane tilt."""
    img_pts = np.array([px(lm, i, w, h) for i in HEADPOSE_IDX], dtype=np.float64)
    for a, b in ((2, 3), (4, 5)):                  # eyes, mouth corners: smaller image-x goes to the -x model point
        if img_pts[a, 0] > img_pts[b, 0]:
            img_pts[[a, b]] = img_pts[[b, a]]
    cam = np.array([[w, 0, w / 2.0], [0, w, h / 2.0], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(MODEL_3D, img_pts, cam, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return NAN, NAN, NAN
    rmat, _ = cv2.Rodrigues(rvec)
    pitch, yaw, roll = [float(a) for a in cv2.RQDecomp3x3(rmat)[0]]

    def wrap(a):
        if a > 90: return a - 180
        if a < -90: return a + 180
        return a
    return wrap(pitch), yaw, wrap(roll)


def face_features(lm, w, h):
    f = {}
    le, re_ = ear_of(lm, LEFT_EYE, w, h), ear_of(lm, RIGHT_EYE, w, h)
    f["ear_left"], f["ear_right"] = le, re_
    f["ear"] = float(np.nanmean([le, re_]))
    f["ear_min"] = float(np.nanmin([le, re_]))
    f["mar"] = mar_of(lm, w, h)
    face_h = float(np.linalg.norm(px(lm, FOREHEAD, w, h) - px(lm, CHIN, w, h)))
    face_w = float(np.linalg.norm(px(lm, FACE_LEFT, w, h) - px(lm, FACE_RIGHT, w, h)))
    f["face_height_px"], f["face_width_px"] = face_h, face_w
    f["mouth_open_norm"] = (np.linalg.norm(px(lm, INNER_LIP_TOP, w, h) - px(lm, INNER_LIP_BOT, w, h)) / face_h
                            if face_h else NAN)
    f["head_pitch"], f["head_yaw"], f["head_roll"] = head_pose(lm, w, h)
    f["nose_x"], f["nose_y"] = lm[NOSE_TIP].x, lm[NOSE_TIP].y
    eye_y = np.mean([lm[i].y for i in LEFT_EYE + RIGHT_EYE]) * h
    brow_y = np.mean([lm[i].y for i in BROWS]) * h
    # head-down proxy used in the literature: vertical nose-to-eye-level distance (face-height normalised)
    f["nose_eye_dist_norm"] = (lm[NOSE_TIP].y * h - eye_y) / face_h if face_h else NAN
    f["brow_eye_dist_norm"] = (eye_y - brow_y) / face_h if face_h else NAN

    def iris_ratio(iris_i, idxs):                      # 0..1 across the eye, 0.5 = centred
        outer, inner = px(lm, idxs[0], w, h), px(lm, idxs[3], w, h)
        span = inner - outer
        d = float(np.dot(span, span))
        return float(np.dot(px(lm, iris_i, w, h) - outer, span) / d) if d else NAN
    f["iris_x_left"] = iris_ratio(L_IRIS_CENTER, LEFT_EYE)
    f["iris_x_right"] = iris_ratio(R_IRIS_CENTER, RIGHT_EYE)
    return f


def line_tilt_deg(a, b):
    """Tilt of the line through a, b in degrees (0 = level), independent of left/right ordering."""
    if a.x > b.x:
        a, b = b, a
    return float(np.degrees(np.arctan2(b.y - a.y, b.x - a.x)))


def pose_features(plm, w, h):
    nose, ls, rs = plm[PL.NOSE], plm[PL.LEFT_SHOULDER], plm[PL.RIGHT_SHOULDER]
    le, re_ = plm[PL.LEFT_EAR], plm[PL.RIGHT_EAR]
    lw, rw = plm[PL.LEFT_WRIST], plm[PL.RIGHT_WRIST]
    mid_x, mid_y = (ls.x + rs.x) / 2.0, (ls.y + rs.y) / 2.0
    sh_w = abs(ls.x - rs.x)
    f = {}
    f["shoulder_slump"] = mid_y - nose.y                                   # original definition
    f["shoulder_slump_norm"] = (mid_y - nose.y) / sh_w if sh_w > 1e-6 else NAN
    f["shoulder_width"] = sh_w
    f["shoulder_mid_y"] = mid_y
    f["shoulder_tilt_deg"] = line_tilt_deg(ls, rs)
    f["head_lateral_offset"] = (nose.x - mid_x) / sh_w if sh_w > 1e-6 else NAN
    f["ear_line_tilt_deg"] = line_tilt_deg(le, re_)
    f["vis_l_shoulder"], f["vis_r_shoulder"], f["vis_nose"] = ls.visibility, rs.visibility, nose.visibility
    f["shoulders_visible"] = int(ls.visibility > VIS_THRESHOLD and rs.visibility > VIS_THRESHOLD
                                 and 0 <= ls.x <= 1 and 0 <= rs.x <= 1 and 0 <= ls.y <= 1 and 0 <= rs.y <= 1)
    wr_ok = lw.visibility > 0.3 and rw.visibility > 0.3
    f["wrists_visible"] = int(wr_ok)
    # hand-to-face: nearest wrist to nose, in shoulder widths (face rubbing / hand on face cue)
    sw_px = sh_w * w
    dists = [np.hypot((p.x - nose.x) * w, (p.y - nose.y) * h) / sw_px
             for p in (lw, rw) if p.visibility > 0.3 and sw_px > 1e-6]
    f["hand_nose_dist_norm"] = float(min(dists)) if dists else NAN
    return f


def nan_row(keys, zeros=()):
    d = {k: NAN for k in keys}
    for z in zeros:
        d[z] = 0
    return d


# ---------------------------- temporal features -----------------------------
class Window:
    """Time-based rolling buffer of (t, value)."""
    __slots__ = ("span", "t", "v")

    def __init__(self, span):
        self.span, self.t, self.v = span, deque(), deque()

    def add(self, t, v):
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            self.t.append(t)
            self.v.append(float(v))

    def arr(self, now):
        while self.t and now - self.t[0] > self.span:
            self.t.popleft()
            self.v.popleft()
        return np.array(self.v, dtype=float) if self.v else np.empty(0)


def _mean(a): return float(a.mean()) if a.size else NAN
def _std(a): return float(a.std()) if a.size >= 3 else NAN
def _max(a): return float(a.max()) if a.size else NAN


class TemporalFeatures:
    """Causal rolling features. One instance per video; call update() once per frame, in order."""

    def __init__(self, fps):
        self.dt_nom = 1.0 / fps
        self.t0 = None
        self.valid_frames = 0
        self.ear_hist = Window(BASELINE_S)
        self.ear5, self.mar5 = Window(5), Window(5)
        self.closed70 = {s: Window(s) for s in (10, 30, 60)}
        self.fixed02 = {s: Window(s) for s in (10, 30, 60)}
        self.prev_ear = self.prev_t = None
        # blink state machine
        self.in_blink = False
        self.b_start_t = self.b_start_ear = self.b_bot_ear = self.b_bot_t = None
        self.blinks = deque()                  # (t_end, dur_s, amp, vel)
        self.micro = deque()                   # t_end of long closures
        self.blink_total = 0
        self.last_blink = (NAN, NAN, NAN)
        self.last_blink_t = None
        # yawn
        self.in_yawn, self.yawn_start = False, None
        self.yawns = deque()
        # head
        self.pitch60, self.yaw60 = Window(60), Window(60)
        self.pitch5, self.yaw5 = Window(5), Window(5)
        self.pitch_prev = self.pitch_prev_t = None
        self.off10, self.in_off, self.nods = Window(10), False, deque()
        self.gaze5 = Window(5)
        # upper body / hands (updated only on FRESH pose frames)
        self.slump60, self.slump5 = Window(60), Window(5)
        self.hand10 = Window(10)
        self.missing_since = None

    def update(self, t, f, face_ok, p, pose_ok, pose_fresh):
        out = nan_row(TEMPORAL_KEYS, zeros=("baseline_ready",))
        if face_ok:
            self.missing_since = None
            if self.t0 is None:
                self.t0 = t
            self.valid_frames += 1
            ear, mar = f["ear"], f["mar"]
            self.ear_hist.add(t, ear)
            self.ear5.add(t, ear)
            self.mar5.add(t, mar)
            self.fixed02_add(t, ear)
            base = self._baseline(t)
            if base == base:                                   # not NaN
                out["baseline_ready"] = 1
                out["ear_open_baseline"] = base
                self._eye_state(t, ear, base, out)
            if self.prev_ear is not None and t > self.prev_t:
                out["ear_vel"] = (ear - self.prev_ear) / (t - self.prev_t)
            self.prev_ear, self.prev_t = ear, t
            self._yawn(t, mar, out)
            self._head(t, f, out)
            self.gaze5.add(t, np.nanmean([f["iris_x_left"], f["iris_x_right"]]))
        else:
            if self.missing_since is None:
                self.missing_since = t
            elif t - self.missing_since > 0.5:
                self.in_blink = False                          # lost the face: drop any open blink
                self.in_yawn = False
                self.prev_ear = None

        if self.t0 is not None and t - self.t0 >= MIN_FILL_S:
            self._emit_windows(t, out)
        if pose_ok and pose_fresh:
            self.slump60.add(t, p["shoulder_slump_norm"])
            self.slump5.add(t, p["shoulder_slump_norm"])
            if p["hand_nose_dist_norm"] == p["hand_nose_dist_norm"]:
                self.hand10.add(t, float(p["hand_nose_dist_norm"] < HAND_NEAR))
        if self.t0 is not None and t - self.t0 >= MIN_FILL_S:
            self._emit_body(t, p if pose_ok else None, out)
        return out

    # -- pieces --
    def fixed02_add(self, t, ear):
        for s in self.fixed02:
            self.fixed02[s].add(t, float(ear < FIXED_CLOSED_EAR))

    def _baseline(self, t):
        if t - self.t0 < 5.0:
            return NAN
        a = self.ear_hist.arr(t)
        return float(np.percentile(a, BASELINE_PCT)) if a.size else NAN

    def _eye_state(self, t, ear, base, out):
        ratio = ear / base if base else NAN
        out["ear_norm"] = ratio
        for s in self.closed70:
            self.closed70[s].add(t, float(ratio < BLINK_CLOSE_RATIO))
        if not self.in_blink:
            if ratio < BLINK_CLOSE_RATIO:
                self.in_blink = True
                self.b_start_t = t
                self.b_start_ear = self.prev_ear if self.prev_ear is not None else ear
                self.b_bot_ear, self.b_bot_t = ear, t
        else:
            if ear < self.b_bot_ear:
                self.b_bot_ear, self.b_bot_t = ear, t
            if ratio > BLINK_OPEN_RATIO:                       # blink finished
                dur = (t - self.b_start_t) + self.dt_nom       # +1 frame, as in Ghoddoosian et al.
                amp = (self.b_start_ear - 2 * self.b_bot_ear + ear) / 2.0
                vel = (ear - self.b_bot_ear) / (t - self.b_bot_t) if t > self.b_bot_t else NAN
                self.blinks.append((t, dur, amp, vel))
                self.blink_total += 1
                self.last_blink, self.last_blink_t = (dur, amp, vel), t
                if dur >= MICROSLEEP_S:
                    self.micro.append(t)
                self.in_blink = False
        out["closure_run_s"] = (t - self.b_start_t) if self.in_blink else 0.0

    def _yawn(self, t, mar, out):
        if mar == mar and mar > YAWN_MAR:
            if not self.in_yawn:
                self.in_yawn, self.yawn_start = True, t
        elif self.in_yawn:
            if t - self.yawn_start >= YAWN_MIN_S:
                self.yawns.append(t)
            self.in_yawn = False
        out["yawn_run_s"] = (t - self.yawn_start) if self.in_yawn else 0.0

    def _head(self, t, f, out):
        pitch, yaw = f["head_pitch"], f["head_yaw"]
        if pitch != pitch:
            return
        self.pitch60.add(t, pitch)
        self.yaw60.add(t, yaw)
        self.pitch5.add(t, pitch)
        self.yaw5.add(t, yaw)
        if self.pitch_prev is not None and t > self.pitch_prev_t:
            out["head_pitch_vel"] = (pitch - self.pitch_prev) / (t - self.pitch_prev_t)
        self.pitch_prev, self.pitch_prev_t = pitch, t
        if t - self.t0 >= 5.0:
            pdev = pitch - float(np.median(self.pitch60.arr(t)))
            ydev = yaw - float(np.median(self.yaw60.arr(t)))
            out["head_pitch_dev"], out["head_yaw_dev"] = pdev, ydev
            off = abs(pdev) > HEAD_OFF_DEG
            self.off10.add(t, float(off))
            if off and not self.in_off:
                self.nods.append(t)                            # excursion started = one nod/droop event
            self.in_off = off

    def _emit_windows(self, t, out):
        elapsed = t - self.t0
        out["ear_mean_5s"], out["ear_std_5s"] = _mean(self.ear5.arr(t)), _std(self.ear5.arr(t))
        m5 = self.mar5.arr(t)
        out["mar_mean_5s"], out["mar_max_5s"] = _mean(m5), _max(m5)
        for s in (10, 30, 60):
            out[f"perclos_r70_{s}s"] = _mean(self.closed70[s].arr(t))
            out[f"perclos_fixed02_{s}s"] = _mean(self.fixed02[s].arr(t))
        while self.blinks and t - self.blinks[0][0] > 60:
            self.blinks.popleft()
        while self.micro and t - self.micro[0] > 60:
            self.micro.popleft()
        while self.yawns and t - self.yawns[0] > 180:
            self.yawns.popleft()
        while self.nods and t - self.nods[0] > 30:
            self.nods.popleft()
        if out["baseline_ready"]:
            b = np.array(self.blinks, dtype=float).reshape(-1, 4)
            out["blink_count_60s"] = float(len(b))
            out["blink_rate_per_min"] = len(b) * 60.0 / min(60.0, elapsed)
            out["blink_dur_mean_60s"], out["blink_dur_max_60s"] = _mean(b[:, 1]), _max(b[:, 1])
            out["blink_amp_mean_60s"] = _mean(b[:, 2])
            out["blink_vel_mean_60s"] = float(np.nanmean(b[:, 3])) if len(b) and not np.all(np.isnan(b[:, 3])) else NAN
            out["last_blink_dur_s"], out["last_blink_amp"], out["last_blink_vel"] = self.last_blink
            out["time_since_last_blink_s"] = (t - self.last_blink_t) if self.last_blink_t is not None else NAN
            out["blink_freq_cum"] = 100.0 * self.blink_total / max(self.valid_frames, 1)   # Ghoddoosian definition
            out["microsleep_count_60s"] = float(len(self.micro))
        out["yawn_count_180s"] = float(len(self.yawns))
        out["head_nod_count_30s"] = float(len(self.nods))
        out["head_pitch_std_5s"], out["head_yaw_std_5s"] = _std(self.pitch5.arr(t)), _std(self.yaw5.arr(t))
        out["head_off_neutral_frac_10s"] = _mean(self.off10.arr(t))
        out["gaze_x_std_5s"] = _std(self.gaze5.arr(t))

    def _emit_body(self, t, p, out):
        s60 = self.slump60.arr(t)
        if p is not None and p["shoulder_slump_norm"] == p["shoulder_slump_norm"] and s60.size:
            out["shoulder_slump_norm_dev_60s"] = p["shoulder_slump_norm"] - float(np.median(s60))
        out["shoulder_slump_norm_std_5s"] = _std(self.slump5.arr(t))
        out["hand_near_face_frac_10s"] = _mean(self.hand10.arr(t))


# ------------------------------- I/O + main loop ----------------------------
USE_PARQUET = importlib.util.find_spec("pyarrow") is not None
EXT = ".parquet" if USE_PARQUET else ".csv"


def pause_requested():
    return bool(msvcrt and msvcrt.kbhit() and msvcrt.getch().decode("utf-8", errors="ignore").lower() == "z")


def write_table(df, path):
    tmp = path + ".tmp"
    (df.to_parquet(tmp, index=False) if USE_PARQUET else df.to_csv(tmp, index=False))
    os.replace(tmp, path)


def write_npz(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def video_key(root, vid_path):
    return os.path.splitext(os.path.relpath(vid_path, root))[0].replace(os.sep, "__").replace(":", "")


def process_video(vid_path, key, subject, label, face_mesh, pose, step, pose_every, save_raw, desc, max_frames=None):
    cap = cv2.VideoCapture(vid_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or FALLBACK_FPS
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    temporal = TemporalFeatures(fps / step)
    rows, raw_idx, raw_face, raw_pose = [], [], [], []
    cur_pose, cur_pose_ok, last_pose_n = nan_row(POSE_KEYS, zeros=("shoulders_visible", "wrists_visible")), False, None
    n, stop = 0, False
    img_wh = (0, 0)

    pbar = tqdm(total=total, desc=desc, unit="frame")
    while True:
        if not cap.grab():
            break
        n += 1
        pbar.update(1)
        if pause_requested():
            if stop:                                   # second 'z': abort right now (this video is redone next run)
                raise KeyboardInterrupt
            stop = True
            print("\n'z' pressed: will save this video and then stop. Press 'z' again to abort immediately.")
        if max_frames and n > max_frames:
            break                                      # smoke-test mode: stop after N frames, still saves
        if n % step != 0:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        h, w, _ = frame.shape
        img_wh = (w, h)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t = n / fps

        fres = face_mesh.process(rgb)
        flm = fres.multi_face_landmarks[0].landmark if fres.multi_face_landmarks else None
        face_ok = flm is not None
        f = face_features(flm, w, h) if face_ok else nan_row(FACE_KEYS)

        pose_fresh = (len(rows) % pose_every == 0)
        plm = None
        if pose_fresh:
            pres = pose.process(rgb)
            plm = pres.pose_landmarks.landmark if pres.pose_landmarks else None
            cur_pose_ok = plm is not None
            cur_pose = (pose_features(plm, w, h) if cur_pose_ok
                        else nan_row(POSE_KEYS, zeros=("shoulders_visible", "wrists_visible")))
            last_pose_n = n

        row = {"video": key, "subject_id": subject, "label": label, "frame_idx": n, "time_s": t,
               "face_detected": int(face_ok), "pose_detected": int(cur_pose_ok),
               "pose_age_frames": (n - last_pose_n) if last_pose_n is not None else NAN}
        row.update(f)
        row.update(cur_pose)
        row.update(temporal.update(t, f, face_ok, cur_pose, cur_pose_ok, pose_fresh))
        rows.append(row)

        if save_raw:
            raw_idx.append(n)
            raw_face.append(np.array([[flm[i].x, flm[i].y, flm[i].z] for i in RAW_FACE_IDX], dtype=np.float16)
                            if face_ok else np.full((len(RAW_FACE_IDX), 3), np.nan, dtype=np.float16))
            raw_pose.append(np.array([[q.x, q.y, q.z, q.visibility] for q in plm], dtype=np.float16)
                            if plm is not None else np.full((33, 4), np.nan, dtype=np.float16))
    pbar.close()
    cap.release()
    raw = None
    if save_raw and rows:
        raw = dict(frame_idx=np.array(raw_idx), face=np.stack(raw_face), pose=np.stack(raw_pose),
                   face_landmark_ids=np.array(RAW_FACE_IDX), fps=np.array(fps), image_wh=np.array(img_wh),
                   note=np.array("pose rows are only fresh every pose_every frames; others are NaN"))
    return pd.DataFrame(rows), raw, stop


def extract_dataset(root, out_dir, step=1, pose_every=1, save_raw=True, max_videos=None, max_frames=None):
    os.makedirs(os.path.join(out_dir, "per_video"), exist_ok=True)
    if save_raw:
        os.makedirs(os.path.join(out_dir, "raw"), exist_ok=True)
    videos = sorted(os.path.join(r, fn) for r, _, fs in os.walk(root) for fn in fs
                    if fn.lower().endswith(VALID_EXT) and label_of(os.path.splitext(fn)[0]) is not None)
    todo = [v for v in videos if not os.path.exists(os.path.join(out_dir, "per_video", video_key(root, v) + EXT))]
    if max_videos:
        todo = todo[:max_videos]
    print(f"Labelled videos: {len(videos)} | remaining: {len(todo)} | format: {EXT} | "
          f"step={step} pose_every={pose_every} raw={save_raw}")
    print("Press 'z' (Windows) or Ctrl+C to stop safely.\n")
    if not todo:
        return
    face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)
    pose = mp_pose.Pose(min_detection_confidence=0.5)
    try:
        for i, v in enumerate(todo, 1):
            name = os.path.splitext(os.path.basename(v))[0]
            subject = os.path.basename(os.path.dirname(v))
            key = video_key(root, v)
            df, raw, stop = process_video(v, key, subject, label_of(name), face_mesh, pose, step,
                                          pose_every, save_raw, f"[{i}/{len(todo)}] subj {subject} ({name})",
                                          max_frames)
            if len(df):
                if raw is not None:
                    write_npz(os.path.join(out_dir, "raw", key + ".npz"), **raw)
                write_table(df, os.path.join(out_dir, "per_video", key + EXT))   # written LAST = done marker
            if stop:
                print("\nStopped on request. Re-run to resume.")
                break
    except KeyboardInterrupt:
        print("\nInterrupted. The video in progress is redone next run; finished ones are safe.")
    finally:
        face_mesh.close()
        pose.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--step", type=int, default=1, help="analyse every Nth frame (1 = every frame)")
    ap.add_argument("--pose-every", type=int, default=1,
                    help="run pose every Nth analysed frame; others reuse the last pose (see pose_age_frames)")
    ap.add_argument("--no-raw", action="store_true", help="do not save raw landmarks")
    ap.add_argument("--max-videos", type=int, default=None, help="process only N videos (smoke test)")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="only the first N frames of each video (quick smoke test, e.g. 1800 = ~1 min of video)")
    a = ap.parse_args()
    extract_dataset(a.root, a.out, a.step, a.pose_every, not a.no_raw, a.max_videos, a.max_frames)
