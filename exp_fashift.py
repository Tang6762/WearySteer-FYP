"""
exp_fashift.py - what does the "false alarm" button cost?   (item 15)

    python exp_fashift.py features_full --source robust_5fps --tau 20 --on 0.75 --gap 0.2
    python exp_fashift.py features_full --source robust_5fps --tau 20 --on 0.75 --gap 0.2 --caps 0 0.05 0.1 0.15 --decay-s 600

Replays the alert logic on the saved out-of-fold probabilities (results/probs_<source>_binary.parquet) with the feedback
rule of FR-4.2 / AC-10:
    every time the alarm turns ON the driver may tap "false alarm"; a tap raises the ON threshold by --step
    (the OFF threshold moves with it, gap unchanged), up to a maximum shift --cap; the shift then decays back to zero
    linearly (a full cap's worth in --decay-s seconds) so the app never stays desensitised for good.
Two driver models:
  * "honest":  taps every alarm on ALERT videos (every alarm there is false by definition) and never taps on drowsy videos
  * "wrong":   ALSO taps a fraction q of the alarms on DROWSY videos (a drowsy driver who dismisses a true alarm).
Reported:
  table 1 (honest driver, several caps): false alarms/hr and share of alert-video time in alarm (what the button buys),
          and what it costs on drowsy videos: detection (>= 1 alarm; the FIRST alarm always comes before any tap, so this
          cannot fall) and COVERAGE = share of 120 s blocks (after the window has filled) with the alarm on at some point.
  table 2 (cap fixed, q = 0, 0.5, 1): how much protection a wrongly tapping driver loses.
The base setting (tau, on, gap) is NOT tuned here: pass the one you chose (e.g. from show_grid.py). Differences between
rows of a few percent are within the noise of 120 videos. Needs results/probs_<source>_binary.parquet.
"""
import argparse
import os
import numpy as np
import pandas as pd


def load(out_dir, source):
    p = os.path.join(out_dir, "results", f"probs_{source}_binary.parquet")
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found. Run export_final.py (or exp_trees.py for 'hgb') first.")
    o = pd.read_parquet(p).sort_values(["video", "time_s"]).reset_index(drop=True)
    vids = []
    for v, g in o.groupby("video", sort=True):
        t = g.time_s.to_numpy(float)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.2
        vids.append(dict(video=v, y=int(g.y.iloc[0]), t=t, p=g.p1.to_numpy(float), dt=dt))
    return vids


def smooth(vd, tau):
    s = pd.Series(vd["p"], index=pd.to_timedelta(vd["t"], unit="s"))
    sm = s.rolling(f"{int(tau)}s").mean().to_numpy()
    return np.where(vd["t"] - vd["t"][0] >= tau, sm, 0.0)          # no alarm before the window has filled


def simulate(sm, t, on, gap, step, cap, rate, tap_prob, rng):
    """Returns the alarm state per row and the number of onsets. rate = threshold units per second of decay."""
    n = len(sm)
    st = np.zeros(n, np.int8)
    shift, state, onsets, last_t = 0.0, 0, 0, t[0]
    for i in range(n):
        dt = t[i] - last_t
        last_t = t[i]
        if shift > 0 and dt > 0:
            shift = max(0.0, shift - rate * dt)
        thr_on = on + shift
        if state == 0:
            if sm[i] >= thr_on:
                state = 1
                onsets += 1
                if cap > 0 and tap_prob > 0 and (tap_prob >= 1.0 or rng.random() < tap_prob):
                    shift = min(cap, shift + step)
        elif sm[i] <= thr_on - gap:
            state = 0
        st[i] = state
    return st, onsets


def run(vids, sms, a, cap, q_drowsy, seeds):
    rate = cap / a.decay_s if cap > 0 else 0.0
    res = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        det = []
        a_on, a_h, a_alarm, a_dur = 0, 0.0, 0.0, 0.0
        cov_n = cov_k = d_on = d_h = 0
        for vd, sm in zip(vids, sms):
            tap = 1.0 if vd["y"] == 0 else q_drowsy
            st, onsets = simulate(sm, vd["t"], a.on, a.gap, a.step, cap, rate, tap, rng)
            dur = len(sm) * vd["dt"]
            if vd["y"] == 0:
                a_on += onsets
                a_h += dur / 3600
                a_alarm += float(st.mean()) * dur
                a_dur += dur
            else:
                det.append(int(st.any()))
                d_on += onsets
                d_h += dur / 3600
                blk = np.floor((vd["t"] - vd["t"][0]) / a.block_s).astype(int)
                start_ok = vd["t"][0] + a.tau
                for b in np.unique(blk):
                    m = blk == b
                    if vd["t"][m][0] < start_ok or m.sum() * vd["dt"] < 0.5 * a.block_s:
                        continue
                    cov_n += 1
                    cov_k += int(st[m].any())
        res.append(dict(fa_per_hr=a_on / a_h, alert_time_pct=100 * a_alarm / a_dur, detected=int(sum(det)),
                        n_drowsy=len(det), coverage_pct=100 * cov_k / cov_n, drowsy_onsets_per_hr=d_on / d_h))
    return pd.DataFrame(res).mean().to_dict()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="features_full")
    ap.add_argument("--source", default="robust_5fps")
    ap.add_argument("--tau", type=float, default=20)
    ap.add_argument("--on", type=float, default=0.75)
    ap.add_argument("--gap", type=float, default=0.2)
    ap.add_argument("--step", type=float, default=0.05, help="threshold increase per tap")
    ap.add_argument("--caps", nargs="+", type=float, default=[0, 0.05, 0.10, 0.15])
    ap.add_argument("--cap", type=float, default=0.10, help="cap used for table 2")
    ap.add_argument("--decay-s", type=float, default=600, help="seconds for a full cap's worth of shift to decay")
    ap.add_argument("--block-s", type=float, default=120)
    ap.add_argument("--seeds", type=int, default=10, help="repeats for the random taps of table 2")
    a = ap.parse_args()

    vids = load(a.out_dir, a.source)
    sms = [smooth(v, a.tau) for v in vids]
    n_d = sum(v["y"] == 1 for v in vids)
    print(f"{a.source}: {len(vids)} videos ({n_d} drowsy) | base setting tau {a.tau:g} s, on {a.on:g}, off {a.on - a.gap:.2f} | "
          f"tap = +{a.step:g} on threshold, decays over {a.decay_s:g} s")

    rows = []
    for cap in a.caps:
        r = run(vids, sms, a, cap, 0.0, 1)
        r["cap"] = cap
        rows.append(r)
    T1 = pd.DataFrame(rows)[["cap", "fa_per_hr", "alert_time_pct", "detected", "n_drowsy", "coverage_pct"]]
    print("\nTable 1: honest driver (taps every alarm on alert videos, none on drowsy videos), by maximum shift:")
    print(T1.round(2).to_string(index=False))
    print("  cap 0 = button disabled. coverage = share of 120 s blocks of drowsy videos with the alarm on at some point.")

    rows = []
    for q in (0.0, 0.5, 1.0):
        r = run(vids, sms, a, a.cap, q, a.seeds if q not in (0.0, 1.0) else 1)
        r["q_wrong_taps_on_drowsy"] = q
        rows.append(r)
    T2 = pd.DataFrame(rows)[["q_wrong_taps_on_drowsy", "detected", "n_drowsy", "coverage_pct", "drowsy_onsets_per_hr",
                             "fa_per_hr", "alert_time_pct"]]
    print(f"\nTable 2: cap {a.cap:g}; a drowsy driver who taps 'false alarm' on a fraction q of true alarms:")
    print(T2.round(2).to_string(index=False))
    base = run(vids, sms, a, 0.0, 0.0, 1)
    print(f"  no button at all: detected {int(base['detected'])}/{int(base['n_drowsy'])}, coverage {base['coverage_pct']:.1f}%, "
          f"{base['fa_per_hr']:.2f} FA/hr, {base['alert_time_pct']:.1f}% of alert time in alarm")
    out = os.path.join(a.out_dir, "results", f"fashift_{a.source}.csv")
    pd.concat([T1.assign(table=1), T2.assign(table=2)]).to_csv(out, index=False)
    print(f"Saved {out}. Detection (>= 1 alarm per video) cannot drop because the first alarm precedes any tap; "
          "coverage is the honest measure of lost protection.")
