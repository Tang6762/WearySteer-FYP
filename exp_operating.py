"""
exp_operating.py - alert operating points + segment-level accuracy from saved out-of-fold probabilities   (item 14)

    python exp_operating.py features_full --source robust_5fps
    python exp_operating.py features_full --source robust_5fps robust_3fps final_5fps --targets 1 2 5

Reads features_full/results/probs_<source>_binary.parquet, written by export_final.py
(sources: final_15fps final_8fps final_5fps final_3fps robust_15fps ... ; also 'hgb' = probs_hgb_binary from exp_trees.py).
No retraining; takes about a minute per source.

PART A - alert logic. Causal smoothing of P(drowsy) over the last `tau` seconds, then an alarm with hysteresis:
  alarm turns ON when the smoothed value >= on, turns OFF when it falls to <= off (= on - gap).
  WARM-UP: no alarm until a full tau seconds of the video have been seen (an app cannot alarm from one frame before its
  window has filled; without this the first frame alone could trigger an alarm and inflate detection).
  Grid: tau {10,20,30,60,90,120,180} s x on {0.50..0.95} x gap {0.1,0.2,0.3}  (210 settings). If the honest choices sit
  on the edge of the grid (tau 180 or on 0.95) the optimum may be beyond it: the script warns when that happens.
  Per setting, over ALL held-out videos (every prediction is out-of-fold):
    detected   = share of drowsy videos with at least one alarm
    FA/hr      = alarm ONSETS per hour on alert videos
    alert-time = share of alert-video time spent IN alarm  (FA/hr alone can hide an alarm that never switches off)
    first alarm (median s) = lower bound only (includes the warm-up): UTA labels the whole video drowsy, so real detection lag is unknown
  Honest selection (the part that matters): for each held-out fold the setting is chosen on the OTHER four folds
  (max detection subject to FA/hr <= target), then scored on the held-out fold, then pooled. The chosen settings per
  fold are printed so you can see how stable they are. The full grid (scored on all folds) is a curve, not a result.
PART B - segment-level accuracy. Non-overlapping segments of 30/60/120 s (and the whole video); a segment is called
  drowsy if its mean P(drowsy) > 0.5; its true label is the video label. 95% intervals come from resampling VIDEOS.
Writes results/operating_grid_<src>.csv, operating_lofo_<src>.csv, segment_acc_<src>.csv.
"""
import argparse
import os
import numpy as np
import pandas as pd

TAUS = [10, 20, 30, 60, 90, 120, 180]
ONS = [round(x, 2) for x in np.arange(0.50, 0.951, 0.05)]
GAPS = [0.1, 0.2, 0.3]
WARM_FRAC = 1.0        # alarms allowed only after WARM_FRAC * tau seconds of video
SEG_LENS = [30, 60, 120, None]


def load(out_dir, source):
    p = os.path.join(out_dir, "results", f"probs_{source}_binary.parquet")
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found. Run export_final.py (or exp_trees.py for 'hgb') first.")
    o = pd.read_parquet(p)
    need = {"video", "fold", "time_s", "y", "p1"}
    if need - set(o.columns):
        raise SystemExit(f"{p} lacks columns {sorted(need - set(o.columns))}")
    return o.sort_values(["video", "time_s"]).reset_index(drop=True)


def hysteresis(sm, on, off):
    ev = np.where(sm >= on, 1, np.where(sm <= off, 0, -1))
    idx = np.where(ev >= 0, np.arange(len(ev)), 0)
    st = ev[np.maximum.accumulate(idx)]
    return np.where(st < 0, 0, st)          # undecided start = off


def build_videos(o):
    vids = []
    for v, g in o.groupby("video", sort=True):
        t = g.time_s.to_numpy(float)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.2
        vids.append(dict(video=v, fold=int(g.fold.iloc[0]), y=int(g.y.iloc[0]), t=t, p=g.p1.to_numpy(float), dt=dt,
                         dur=len(t) * dt))
    return vids


def grid_stats(vids):
    rows = []
    cfgs = [(tau, on, gap) for tau in TAUS for on in ONS for gap in GAPS]
    for vd in vids:
        s = pd.Series(vd["p"], index=pd.to_timedelta(vd["t"], unit="s"))
        for tau in TAUS:
            sm = s.rolling(f"{tau}s").mean().to_numpy()
            sm = np.where(vd["t"] - vd["t"][0] >= WARM_FRAC * tau, sm, 0.0)      # warm-up: window not full yet
            for on in ONS:
                for gap in GAPS:
                    st = hysteresis(sm, on, round(on - gap, 2))
                    onsets = int(((st[1:] == 1) & (st[:-1] == 0)).sum() + (st[0] if len(st) else 0))
                    first = vd["t"][np.argmax(st)] - vd["t"][0] if st.any() else np.nan
                    rows.append((vd["video"], vd["fold"], vd["y"], tau, on, gap, int(st.any()), onsets,
                                 vd["dur"] / 3600, float(st.mean()) * vd["dur"], vd["dur"], first))
    cols = ["video", "fold", "y", "tau", "on", "gap", "det", "onsets", "hours", "alarm_s", "dur_s", "first_s"]
    return pd.DataFrame(rows, columns=cols)


def summarize(df):
    a, d = df[df.y == 0], df[df.y == 1]
    return dict(n_drowsy=int(len(d)), detected=int(d.det.sum()),
                detect_rate=float(d.det.mean()) if len(d) else np.nan,
                fa_per_hr=float(a.onsets.sum() / a.hours.sum()) if len(a) and a.hours.sum() else np.nan,
                alert_time_pct=float(100 * a.alarm_s.sum() / a.dur_s.sum()) if len(a) else np.nan,
                drowsy_time_pct=float(100 * d.alarm_s.sum() / d.dur_s.sum()) if len(d) else np.nan,
                first_alarm_med_s=float(d.first_s.median()) if len(d) else np.nan)


def per_cfg(df):
    out = []
    for (tau, on, gap), g in df.groupby(["tau", "on", "gap"]):
        r = summarize(g)
        r.update(tau=tau, on=on, gap=gap)
        out.append(r)
    return pd.DataFrame(out)


def choose(train_tab, target, cap=None):
    ok = train_tab[train_tab.fa_per_hr <= target]
    if cap is not None:
        ok = ok[ok.alert_time_pct <= cap]
    if len(ok):
        return ok.sort_values(["detect_rate", "fa_per_hr", "alert_time_pct"], ascending=[False, True, True]).iloc[0]
    return train_tab.sort_values(["fa_per_hr", "detect_rate"], ascending=[True, False]).iloc[0]


def part_a(out_dir, source, G, targets, cap=None):
    tab = per_cfg(G)
    tab.to_csv(os.path.join(out_dir, "results", f"operating_grid_{source}.csv"), index=False)
    print(f"\n=== PART A: alert logic ({source}) ===")
    print(f"{G.video.nunique()} videos ({int((G.drop_duplicates('video').y == 1).sum())} drowsy), "
          f"{G[G.y == 0].drop_duplicates('video').hours.sum():.1f} h of alert video")
    print("\nCurve (all folds, best detection per false-alarm band; this is a curve, NOT an honest result):")
    bands = [0.5, 1, 2, 3, 5, 8, 12, 20, 1e9]
    best = []
    for hi in bands:
        c = tab[tab.fa_per_hr <= hi]
        if len(c):
            best.append(c.sort_values(["detect_rate", "fa_per_hr"], ascending=[False, True]).iloc[0])
    cur = pd.DataFrame(best).drop_duplicates(["tau", "on", "gap"])
    print(cur[["fa_per_hr", "detected", "n_drowsy", "detect_rate", "alert_time_pct", "tau", "on", "gap"]]
          .round(3).to_string(index=False))

    folds = sorted(G.fold.unique())
    rows, lofo_all = [], []
    for target in targets:
        pooled, picks = [], []
        for f in folds:
            tr = G[G.fold != f]
            pick = choose(per_cfg(tr), target, cap)
            te = G[(G.fold == f) & (G.tau == pick.tau) & (G.on == pick.on) & (G.gap == pick.gap)]
            pooled.append(te)
            r = summarize(te)
            picks.append(dict(target=target, fold=f, tau=pick.tau, on=pick.on, gap=pick.gap,
                              train_fa=round(pick.fa_per_hr, 2), detected=r["detected"], n_drowsy=r["n_drowsy"],
                              fa_per_hr=round(r["fa_per_hr"], 2) if r["fa_per_hr"] == r["fa_per_hr"] else np.nan))
        P = summarize(pd.concat(pooled))
        lofo_all += picks
        rows.append(dict(target_fa=target, detected=f"{P['detected']}/{P['n_drowsy']}",
                         detect_pct=round(100 * P["detect_rate"], 1), fa_per_hr=round(P["fa_per_hr"], 2),
                         alert_time_pct=round(P["alert_time_pct"], 1), drowsy_time_in_alarm_pct=round(P["drowsy_time_pct"], 1),
                         first_alarm_med_s=round(P["first_alarm_med_s"], 1)))
    print("\nHonest result: setting chosen on the other 4 folds, scored on the held-out fold, pooled over folds"
          + (f" (also required: alert-video time in alarm <= {cap:g}%)" if cap is not None else "") + ":")
    print(pd.DataFrame(rows).to_string(index=False))
    L = pd.DataFrame(lofo_all)
    L.to_csv(os.path.join(out_dir, "results", f"operating_lofo_{source}.csv"), index=False)
    print("\nWhat each fold chose (instability = present it as a tradeoff, not one number):")
    print(L.to_string(index=False))
    edge = L[(L.tau == max(TAUS)) | (L.on == max(ONS))]
    if len(edge):
        print(f"\nWARNING: {len(edge)} of {len(L)} choices sit on the edge of the grid (tau {max(TAUS)} s or on {max(ONS)}). "
              "The optimum may be beyond it (for tau 180 s that is already an unusable 3-minute lag).")
    return L


def part_c(out_dir, source, vids, L, target):
    """Tier table: slow ALERT tier = the setting most often chosen at `target`; fast CAUTION tier tried at a few settings."""
    tau, on, gap = L[L.target == target].groupby(["tau", "on", "gap"]).size().sort_values(ascending=False).index[0]
    print(f"\n=== PART C: tiers ({source}) ===")
    print(f"ALERT tier = most often chosen setting at target {target:g} FA/hr: tau {tau:g} s, on {on:g}, off {on - gap:.2f}. "
          "CAUTION tier (fast) settings tried below; % of time in normal/caution/alert per true class, and caution onsets/hr on alert videos.")
    rows = []
    for ctau in (10, 20, 30):
        for con in (0.5, 0.6, 0.7, 0.8):
            tot = {0: np.zeros(3), 1: np.zeros(3)}
            c_on, c_h = 0, 0.0
            for vd in vids:
                s = pd.Series(vd["p"], index=pd.to_timedelta(vd["t"], unit="s"))
                el = vd["t"] - vd["t"][0]
                sa = np.where(el >= WARM_FRAC * tau, s.rolling(f"{int(tau)}s").mean().to_numpy(), 0.0)
                sc = np.where(el >= WARM_FRAC * ctau, s.rolling(f"{ctau}s").mean().to_numpy(), 0.0)
                st_a = hysteresis(sa, on, round(on - gap, 2))
                st_c = hysteresis(sc, con, round(con - 0.1, 2))
                tier = np.where(st_a == 1, 2, np.where(st_c == 1, 1, 0))
                for k in range(3):
                    tot[vd["y"]][k] += (tier == k).mean() * vd["dur"]
                if vd["y"] == 0:
                    c_on += int(((st_c[1:] == 1) & (st_c[:-1] == 0)).sum() + st_c[0])
                    c_h += vd["dur"] / 3600
            pct = {y: 100 * tot[y] / tot[y].sum() for y in (0, 1)}
            rows.append(dict(caution_tau=ctau, caution_on=con, caution_onsets_per_hr=round(c_on / c_h, 1),
                             alert_vid_normal_caution_alert="/".join(f"{x:.0f}" for x in pct[0]),
                             drowsy_vid_normal_caution_alert="/".join(f"{x:.0f}" for x in pct[1])))
    R = pd.DataFrame(rows)
    print(R.to_string(index=False))
    R.to_csv(os.path.join(out_dir, "results", f"operating_tiers_{source}.csv"), index=False)


def part_b(out_dir, source, o):
    print(f"\n=== PART B: segment-level accuracy ({source}) ===")
    rng = np.random.default_rng(0)
    out = []
    for L in SEG_LENS:
        per_vid = []
        for v, g in o.groupby("video"):
            t = g.time_s.to_numpy(float)
            dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.2
            y = int(g.y.iloc[0])
            seg = np.zeros(len(t), int) if L is None else np.floor((t - t[0]) / L).astype(int)
            n_ok = c_ok = 0
            for s_id in np.unique(seg):
                m = seg == s_id
                if L is not None and m.sum() * dt < 0.5 * L:
                    continue                                   # drop a short final segment
                pred = int(g.p1.to_numpy(float)[m].mean() > 0.5)
                n_ok += 1
                c_ok += int(pred == y)
            if n_ok:
                per_vid.append((y, n_ok, c_ok))
        A = np.array(per_vid)

        def stats(ix):
            a = A[ix]
            n0, c0 = a[a[:, 0] == 0, 1].sum(), a[a[:, 0] == 0, 2].sum()
            n1, c1 = a[a[:, 0] == 1, 1].sum(), a[a[:, 0] == 1, 2].sum()
            return (c0 + c1) / (n0 + n1), 0.5 * (c0 / n0 + c1 / n1), c1 / n1, c0 / n0
        acc, bal, rec, spec = stats(np.arange(len(A)))
        bs = np.array([stats(rng.integers(0, len(A), len(A))) for _ in range(1000)])
        lo, hi = np.percentile(bs[:, 1], [2.5, 97.5])
        name = "whole video" if L is None else f"{L} s"
        out.append(dict(segment=name, n_segments=int(A[:, 1].sum()), accuracy=round(acc, 3),
                        balanced_acc=round(bal, 3), bal_acc_95ci=f"{lo:.3f}-{hi:.3f}",
                        drowsy_recall=round(rec, 3), alert_specificity=round(spec, 3)))
    R = pd.DataFrame(out)
    print(R.to_string(index=False))
    R.to_csv(os.path.join(out_dir, "results", f"segment_acc_{source}.csv"), index=False)
    print("Label every one of these as segment-level (acted drowsiness, whole video = one label), next to the frame-level "
          "figure. The interval resamples videos, so it is the honest spread; it does not include phone/domain shift.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="features_full")
    ap.add_argument("--source", nargs="+", default=["robust_5fps"])
    ap.add_argument("--targets", nargs="+", type=float, default=[1, 2, 5])
    ap.add_argument("--max-alert-time", type=float, default=None,
                    help="also require the share of ALERT-video time spent in alarm to be <= this percent (e.g. 8)")
    ap.add_argument("--warm-frac", type=float, default=1.0,
                    help="fraction of tau that must have elapsed before alarms (0 = the old, inflated behaviour)")
    a = ap.parse_args()
    globals()["WARM_FRAC"] = a.warm_frac
    for src in a.source:
        o = load(a.out_dir, src)
        vids = build_videos(o)
        G = grid_stats(vids)
        L = part_a(a.out_dir, src, G, a.targets, a.max_alert_time)
        part_c(a.out_dir, src, vids, L, 2.0 if 2.0 in a.targets else a.targets[0])
        part_b(a.out_dir, src, o)
