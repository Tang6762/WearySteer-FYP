"""
exp_phone_compare.py - what happens when the SAME model meets the phone?   (PC item 18)

    python exp_phone_compare.py phone_logs features_full
    python exp_phone_compare.py phone_logs features_full --tau 20 --on 0.75 --gap 0.2 --plots

phone_logs/ holds one CSV per recorded clip, written by the app (spec: Phone_Logging_Spec.md).
File name = <condition>_<state>[_anything].csv, e.g. normal_alert_s1.csv, sunglasses_alert_s1.csv,
mask_alert_s2.csv, normal_drowsy_s1.csv (state = alert | drowsy-ACTED).
Needs only t_s; every other column is optional and the script says what it could not do:
    t_s, face, calibrating, gate, p_drowsy, alarm, tap, + the app's feature columns (same names as the
    UTA table: ear, mar, head_pitch, ear_norm, blink_rate_per_min, ... and the *_z columns).

What it does (all on rows after calibration):
  1. per clip: effective fps, face-found share, share of rows per gate state, p(drowsy) summary, and a
     REPLAY of the alert logic (causal tau-second mean of p, ON/OFF hysteresis, same as exp_fashift.py) on the
     logged p_drowsy. If the app also logged `alarm`, the agreement with the replay is reported
     (taps shift the threshold in the app, so a few disagreements are normal on clips with taps).
  2. per condition x state: alarms per hour and share of time in alarm on ALERT clips; detection and first
     alarm on ACTED-drowsy clips.
  3. gate check: did the behavioural gate pick the expected state (EXPECTED_GATE below) after --settle-s?
  4. feature shift: phone 'normal' alert clips vs UTA alert rows (median, IQR, shift in UTA-IQR units, share of
     NaN, and where the phone median falls among the UTA per-subject medians). Big shifts = ML Kit vs MediaPipe
     domain gap (or a Dart port difference; check the fixtures first).
Honest limits (also print at the end): a few minutes per condition, a handful of people, ACTED drowsiness.
This is a pilot / domain-gap check, not an accuracy measurement. Needs the UTA table
features_full/train_table_0p2s.parquet for part 4 (skipped if missing).
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd

# what the gate SHOULD say per condition (edit if you disagree, e.g. a niqab that also hides the eyes)
EXPECTED_GATE = {"normal": "none", "glasses": "none", "lowlight": "none",
                 "mask": "mouth_lost", "sunglasses": "eyes_lost", "niqab": "mouth_lost"}
META = {"t_s", "face", "calibrating", "gate", "p_drowsy", "alarm", "tap", "w", "h", "baseline_ready"}
KEY_PLOT = ["ear", "mar", "head_pitch", "ear_norm", "blink_rate_per_min", "perclos_r70_30s"]


# ----------------------------------------------------------------------------- loading
def parse_name(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("_")
    if len(parts) < 2 or parts[1] not in ("alert", "drowsy"):
        return None, None
    return parts[0].lower(), parts[1].lower()


def load_clip(path, skip_s):
    df = pd.read_csv(path)
    if "t_s" not in df.columns:
        raise ValueError("no t_s column")
    df = df.sort_values("t_s").drop_duplicates("t_s").reset_index(drop=True)
    df["t_s"] = df["t_s"].astype(float)
    if "calibrating" in df.columns:
        keep = df["calibrating"].fillna(0).astype(int) == 0
        note = ""
    else:
        keep = df["t_s"] - df["t_s"].iloc[0] >= skip_s
        note = f"no 'calibrating' column: first {skip_s:g} s dropped"
    return df, keep.to_numpy(), note


# ----------------------------------------------------------------------------- alert-logic replay
def replay(t, p, tau, on, gap):
    """causal mean of p over tau s (NaN = no face, ignored), no alarm until tau s of clip, ON/OFF hysteresis."""
    s = pd.Series(p, index=pd.to_timedelta(t - t[0], unit="s")).rolling(f"{int(tau)}s", min_periods=1).mean().to_numpy()
    s = np.where((t - t[0] >= tau) & ~np.isnan(s), s, 0.0)
    st = np.zeros(len(t), np.int8)
    state, onsets, first = 0, 0, np.nan
    for i in range(len(t)):
        if state == 0 and s[i] >= on:
            state, onsets = 1, onsets + 1
            if np.isnan(first):
                first = t[i] - t[0]
        elif state == 1 and s[i] <= on - gap:
            state = 0
        st[i] = state
    return st, onsets, first


def time_weights(t, max_gap=2.0):
    dt = np.diff(t, append=t[-1])
    return np.clip(dt, 0, max_gap)


# ----------------------------------------------------------------------------- parts 1-3
def clip_summary(name, cond, state, df, keep, a):
    d = df[keep].reset_index(drop=True)
    r = dict(clip=name, condition=cond, state=state, rows=len(d))
    if len(d) < 5:
        r["note"] = "too few rows after calibration"
        return r, d
    t = d["t_s"].to_numpy()
    dt = np.diff(t)
    r["minutes"] = (t[-1] - t[0]) / 60
    r["fps_eff"] = 1.0 / np.median(dt) if len(dt) else np.nan
    r["max_gap_s"] = dt.max() if len(dt) else np.nan
    face = d["face"].fillna(0).astype(int).to_numpy() if "face" in d.columns else np.ones(len(d), int)
    r["face_pct"] = 100 * face.mean()
    if "gate" in d.columns:
        g = d["gate"].astype(str)
        for k in ("none", "mouth_lost", "eyes_lost", "both_lost"):
            r[f"gate_{k}_pct"] = 100 * (g == k).mean()
    if "p_drowsy" in d.columns:
        p = d["p_drowsy"].to_numpy(float).copy()
        p[face == 0] = np.nan
        r["p_mean"] = np.nanmean(p) if np.isfinite(p).any() else np.nan
        r["p_p95"] = np.nanpercentile(p, 95) if np.isfinite(p).any() else np.nan
        st, onsets, first = replay(t, p, a.tau, a.on, a.gap)
        w = time_weights(t)
        r["replay_onsets"] = onsets
        r["replay_alarm_time_pct"] = 100 * float((st * w).sum() / max(w.sum(), 1e-9))
        r["replay_first_alarm_s"] = first
        if "alarm" in d.columns:
            ap = d["alarm"].fillna(0).astype(int).to_numpy()
            r["app_onsets"] = int(((ap[1:] == 1) & (ap[:-1] == 0)).sum() + (ap[0] == 1))
            r["alarm_agree_pct"] = 100 * float((ap == st).mean())
        if "tap" in d.columns:
            r["taps"] = int(d["tap"].fillna(0).astype(int).sum())
    return r, d


def condition_table(cs):
    rows = []
    for (cond, state), g in cs.groupby(["condition", "state"]):
        mins = g["minutes"].sum()
        row = dict(condition=cond, state=state, clips=len(g), minutes=mins)
        if "replay_onsets" in g.columns:
            if state == "alert":
                row["alarms_per_hr"] = g["replay_onsets"].sum() / (mins / 60) if mins > 0 else np.nan
                row["alarm_time_pct"] = np.average(g["replay_alarm_time_pct"], weights=g["minutes"]) if mins > 0 else np.nan
                row["note"] = "indicative only (< 20 min)" if mins < 20 else ""
            else:
                row["detected"] = f"{int((g['replay_onsets'] > 0).sum())}/{len(g)}"
                row["median_first_alarm_s"] = g["replay_first_alarm_s"].median()
                row["note"] = "ACTED drowsiness, not real"
        rows.append(row)
    return pd.DataFrame(rows)


def gate_table(cs, clips, a):
    rows = []
    for _, r in cs.iterrows():
        d = clips.get(r["clip"])
        if d is None or "gate" not in d.columns or r["condition"] not in EXPECTED_GATE:
            continue
        d = d[d["t_s"] - d["t_s"].iloc[0] >= a.settle_s]
        if len(d) == 0:
            continue
        g = d["gate"].astype(str)
        exp = EXPECTED_GATE[r["condition"]]
        rows.append(dict(clip=r["clip"], condition=r["condition"], expected=exp,
                         match_pct=100 * (g == exp).mean(), most_common=g.mode().iloc[0]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- part 4
def uta_alert_rows(root):
    p = os.path.join(root, "train_table_0p2s.parquet")
    if not os.path.exists(p):
        return None
    u = pd.read_parquet(p)
    ycol = next((c for c in ("y", "label", "state") if c in u.columns), None)
    if ycol is None:
        print(f"  (no label column in {p}; feature comparison skipped)")
        return None
    alert = u[ycol].min()                                  # UTA: 0 / 5 / 10 or 0 / 1 / 2, Alert is the smallest
    m = u[ycol] == alert
    if "usable" in u.columns:
        m &= u["usable"] == 1
    if "in_baseline" in u.columns:
        m &= u["in_baseline"] == 0
    print(f"  UTA reference: {int(m.sum())} alert rows (label {ycol}=={alert}, usable, not in baseline)")
    return u[m]


def feature_shift(phone_ref, uta, out):
    feats = [c for c in phone_ref.columns if c in uta.columns and c not in META
             and pd.api.types.is_numeric_dtype(phone_ref[c]) and pd.api.types.is_numeric_dtype(uta[c])]
    sub = "subject_id" if "subject_id" in uta.columns else ("video" if "video" in uta.columns else None)
    rows = []
    for c in feats:
        x, u = phone_ref[c].dropna(), uta[c].dropna()
        if len(x) < 20 or len(u) < 100:
            continue
        pm, um = x.median(), u.median()
        iqr = u.quantile(.75) - u.quantile(.25)
        rank = np.nan
        if sub:
            sm = uta.groupby(sub)[c].median().dropna()
            rank = 100 * float((sm < pm).mean())
        rows.append(dict(feature=c, phone_median=pm, uta_median=um, uta_iqr=iqr,
                         shift_in_iqr=(pm - um) / iqr if iqr > 0 else np.nan,
                         phone_iqr=x.quantile(.75) - x.quantile(.25),
                         phone_nan_pct=100 * phone_ref[c].isna().mean(), uta_nan_pct=100 * uta[c].isna().mean(),
                         pct_rank_among_uta_subjects=rank))
    t = pd.DataFrame(rows)
    if len(t):
        t = t.reindex(t["shift_in_iqr"].abs().sort_values(ascending=False).index)
        t.to_csv(out, index=False)
    return t


def plot_hist(phone_ref, uta, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("  (matplotlib missing; plots skipped)")
        return
    cols = [c for c in KEY_PLOT if c in phone_ref.columns and c in uta.columns]
    if not cols:
        return
    fig, ax = plt.subplots(2, 3, figsize=(12, 6))
    for k, c in enumerate(cols[:6]):
        a_ = ax.flat[k]
        u = uta[c].dropna()
        lo, hi = u.quantile(.01), u.quantile(.99)
        a_.hist(u.clip(lo, hi), bins=50, density=True, alpha=.5, label="UTA alert (MediaPipe)")
        a_.hist(phone_ref[c].dropna().clip(lo, hi), bins=50, density=True, alpha=.5, label="phone normal (ML Kit)")
        a_.set_title(c)
    ax.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"  wrote {out}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phone_dir")
    ap.add_argument("uta_dir", nargs="?", default="features_full")
    ap.add_argument("--tau", type=float, default=20)
    ap.add_argument("--on", type=float, default=0.75)
    ap.add_argument("--gap", type=float, default=0.2)
    ap.add_argument("--skip-s", type=float, default=60, help="used only if the log has no 'calibrating' column")
    ap.add_argument("--settle-s", type=float, default=15, help="gate check: ignore the first seconds of a clip")
    ap.add_argument("--ref-condition", default="normal")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.phone_dir, "*.csv")))
    out_dir = os.path.join(a.phone_dir, "compare_out")
    os.makedirs(out_dir, exist_ok=True)
    rows, clips, ref_parts = [], {}, []
    print(f"alert logic for the replay: tau {a.tau:g} s, on {a.on:g}, off {a.on - a.gap:.2f}\n")
    for f in files:
        cond, state = parse_name(f)
        name = os.path.splitext(os.path.basename(f))[0]
        if cond is None:
            print(f"  skip {name}: name must be <condition>_<alert|drowsy>[_x].csv")
            continue
        try:
            df, keep, note = load_clip(f, a.skip_s)
        except Exception as e:
            print(f"  skip {name}: {e}")
            continue
        r, d = clip_summary(name, cond, state, df, keep, a)
        if note:
            r["note"] = note
        rows.append(r)
        clips[name] = d
        if cond == a.ref_condition and state == "alert" and len(d):
            dd = d[d["face"].fillna(0).astype(int) == 1] if "face" in d.columns else d
            ref_parts.append(dd)
    if not rows:
        raise SystemExit(f"no usable clips in {a.phone_dir}")
    cs = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    show = [c for c in ("clip", "minutes", "fps_eff", "max_gap_s", "face_pct", "p_mean", "p_p95", "replay_onsets",
                        "replay_alarm_time_pct", "replay_first_alarm_s", "app_onsets", "alarm_agree_pct", "taps", "note")
            if c in cs.columns]
    print("1) per clip (after calibration):")
    print(cs[show].round(2).to_string(index=False))
    cs.to_csv(os.path.join(out_dir, "clip_summary.csv"), index=False)

    if "minutes" in cs.columns:
        ct = condition_table(cs.dropna(subset=["minutes"]))
        print("\n2) per condition (replayed alert logic on the logged p_drowsy):")
        print(ct.round(2).to_string(index=False))
        ct.to_csv(os.path.join(out_dir, "condition_summary.csv"), index=False)

    gt = gate_table(cs, clips, a)
    if len(gt):
        print(f"\n3) gate check (expected state per condition, first {a.settle_s:g} s ignored):")
        print(gt.round(1).to_string(index=False))
        gt.to_csv(os.path.join(out_dir, "gate_check.csv"), index=False)
    else:
        print("\n3) gate check skipped (no 'gate' column).")

    print("\n4) feature shift, phone vs UTA alert rows:")
    uta = uta_alert_rows(a.uta_dir)
    if uta is None or not ref_parts:
        print(f"  skipped (need UTA table and at least one {a.ref_condition}_alert clip with feature columns)")
    else:
        ref = pd.concat(ref_parts, ignore_index=True)
        ft = feature_shift(ref, uta, os.path.join(out_dir, "feature_shift.csv"))
        if len(ft):
            print(f"  {len(ft)} features in common, {len(ref)} phone rows. Largest shifts (in UTA IQRs):")
            print(ft.head(15)[["feature", "phone_median", "uta_median", "shift_in_iqr", "phone_nan_pct",
                               "uta_nan_pct", "pct_rank_among_uta_subjects"]].round(2).to_string(index=False))
            far = ft[(ft.pct_rank_among_uta_subjects < 5) | (ft.pct_rank_among_uta_subjects > 95)]
            if len(far):
                print("  outside the UTA per-subject range (below 5th / above 95th percentile): " + ", ".join(far.feature))
        else:
            print("  no common numeric feature columns (check the CSV header names against the UTA table)")
        if a.plots:
            plot_hist(ref, uta, os.path.join(out_dir, "feature_hist.png"))

    print(f"\nSaved to {out_dir}\\ (clip_summary.csv, condition_summary.csv, gate_check.csv, feature_shift.csv).")
    print("Limits: minutes per condition, few people, ACTED drowsiness: a pilot / domain-gap check, not accuracy. "
          "Alert-clip alarms are false alarms by definition; quote counts and minutes, not a precise FA/hr.")


if __name__ == "__main__":
    main()
