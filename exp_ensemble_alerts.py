"""
Ensemble + alert logic (smoothing, hysteresis, tiers) with parameters chosen WITHOUT the test fold.

    python exp_ensemble_alerts.py features_full --task binary --sources hgb gru
    python exp_ensemble_alerts.py features_full --task binary --sources hgb          # trees only

Needs results/probs_<source>_<task>.parquet from exp_trees.py / exp_gru.py.

1. Ensemble: average the sources' probabilities on the rows they share, compare each source vs the average.
2. Alert logic on the drowsy probability: time-based EMA (tau seconds) -> ON when EMA >= on for min_on seconds,
   OFF when EMA < off. Parameters are chosen leave-one-fold-out: for each test fold, pick the setting on the
   other 4 folds that gives the most drowsy-video detections subject to <= --max-fa false alarms/hour.
3. Reports per held-out fold, pooled: drowsy-video detection rate, false alarms/hr on alert videos, median
   time-to-first-alarm, and (3-class) how often Low Vigilance videos trigger an alarm.
4. Tier table: share of time each true class spends in Normal / Caution / Alert (graded display idea for the app).
"""
import argparse
import itertools
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from common import load_probs, prob_cols, add_pred, summarize

TAUS = [5, 10, 20, 30, 60]
ONS = [0.5, 0.6, 0.7, 0.8]
GAPS = [0.1, 0.2]
MIN_ONS = [0, 5, 10]


def ema(x, alpha):
    return lfilter([alpha], [1, -(1 - alpha)], x, zi=[(1 - alpha) * x[0]])[0]


def hysteresis(sm, on, off, min_n):
    out = np.zeros(len(sm), bool)
    state, run = False, 0
    for i, v in enumerate(sm):
        if not state:
            run = run + 1 if v >= on else 0
            if run >= max(1, min_n):
                state = True
        elif v < off:
            state, run = False, 0
        out[i] = state
    return out


def events(state):
    return int(state[0]) + int(((state[1:]) & (~state[:-1])).sum()) if len(state) else 0


class Videos:
    def __init__(self, ens, drowsy_cls, dt):
        self.dt = dt
        self.v = []
        s = ens[f"p{drowsy_cls}"].to_numpy()
        for vid, g in ens.assign(_s=s).sort_values("time_s").groupby("video"):
            self.v.append(dict(video=vid, fold=int(g.fold.iloc[0]), y=int(g.y.iloc[0]), t=g.time_s.to_numpy(),
                               s=g._s.to_numpy()))
        self._cache = {}
        self.drowsy = drowsy_cls

    def smooth(self, i, tau):
        key = (i, tau)
        if key not in self._cache:
            alpha = 1 - np.exp(-self.dt / tau) if tau > 0 else 1.0
            self._cache[key] = ema(self.v[i]["s"], alpha)
        return self._cache[key]

    def evaluate(self, idx, tau, on, off, min_on_s):
        det = n_d = ev = rows = lv_hit = n_lv = 0
        lat = []
        for i in idx:
            v = self.v[i]
            st = hysteresis(self.smooth(i, tau), on, off, int(round(min_on_s / self.dt)))
            if v["y"] == self.drowsy:
                n_d += 1
                if st.any():
                    det += 1
                    lat.append(v["t"][int(np.argmax(st))] - v["t"][0])
            elif v["y"] == 0:
                ev += events(st)
                rows += len(st)
            else:
                n_lv += 1
                lv_hit += int(st.any())
        hours = rows * self.dt / 3600
        return dict(det=det, n_d=n_d, ev=ev, hours=hours, lat=lat, lv_hit=lv_hit, n_lv=n_lv)


def choose(vids, idx, max_fa):
    best, best_key = None, None
    for tau, on, gap, mo in itertools.product(TAUS, ONS, GAPS, MIN_ONS):
        r = vids.evaluate(idx, tau, on, round(on - gap, 2), mo)
        fa = r["ev"] / r["hours"] if r["hours"] else np.inf
        det = r["det"] / max(1, r["n_d"])
        key = (fa <= max_fa, det if fa <= max_fa else -fa, -tau)
        if best_key is None or key > best_key:
            best, best_key = (tau, on, round(on - gap, 2), mo), key
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="features_full")
    ap.add_argument("--task", default="binary", choices=["binary", "3class"])
    ap.add_argument("--sources", nargs="+", default=["hgb", "gru"])
    ap.add_argument("--max-fa", type=float, default=2.0, help="target false alarms per hour")
    ap.add_argument("--grid-s", type=float, default=2.0, help="thin everything to this time grid (seconds)")
    a = ap.parse_args()

    srcs = [load_probs(a.out_dir, s, a.task) for s in a.sources]
    pcs = prob_cols(srcs[0])
    # align all sources on the rows they share (video + time)
    merged = None
    for name, s in zip(a.sources, srcs):
        s = s.copy()
        s["tk"] = (s.time_s * 1000).round().astype(np.int64)
        s = s.rename(columns={c: f"{c}__{name}" for c in pcs})
        keep = ["video", "tk"] + [f"{c}__{name}" for c in pcs]
        merged = s if merged is None else merged.merge(s[keep], on=["video", "tk"])
    drow = 2 if a.task == "3class" else 1
    base = merged.drop(columns=[c for c in merged.columns if "__" in c] + ["pred"], errors="ignore").reset_index(drop=True)
    grid_dt = float(np.median(np.diff(base.sort_values(["video", "time_s"]).time_s.to_numpy()[:500]).clip(0.01)))
    print(f"{len(base):,} shared rows across {a.sources} (grid ~{grid_dt:.1f}s)")

    def frame_with(probs):
        o = base.copy()
        for c in pcs:
            o[c] = probs[c]
        return add_pred(o)

    # ---- 1. ensemble vs single sources on the same rows ----
    print("\nSingle sources vs average (same rows):")
    for name in a.sources:
        print(f"  {name:10s}", summarize(frame_with({c: merged[f"{c}__{name}"].to_numpy() for c in pcs}), a.task, grid_dt))
    o = frame_with({c: np.mean([merged[f"{c}__{n}"].to_numpy() for n in a.sources], 0) for c in pcs})
    if len(a.sources) > 1:
        print(f"  {'average':10s}", summarize(o, a.task, grid_dt))

    # ---- thin to a common coarse grid for alert logic ----
    o = o.sort_values(["video", "time_s"])
    o = o[~o.assign(b=np.floor(o.time_s / a.grid_s)).duplicated(["video", "b"])]
    dt = max(grid_dt, a.grid_s)
    V = Videos(o, drow, dt)

    # ---- 2. leave-one-fold-out parameter choice ----
    folds = sorted({v["fold"] for v in V.v})
    tot = dict(det=0, n_d=0, ev=0, hours=0.0, lat=[], lv_hit=0, n_lv=0)
    raw = dict(det=0, n_d=0, ev=0, hours=0.0, lat=[], lv_hit=0, n_lv=0)
    chosen = []
    for f in folds:
        tr_idx = [i for i, v in enumerate(V.v) if v["fold"] != f]
        te_idx = [i for i, v in enumerate(V.v) if v["fold"] == f]
        p = choose(V, tr_idx, a.max_fa)
        chosen.append(p)
        r = V.evaluate(te_idx, p[0], p[1], p[2], p[3])
        rr = V.evaluate(te_idx, 0, 0.5, 0.5, 0)          # no smoothing, plain threshold 0.5
        for T, R in ((tot, r), (raw, rr)):
            for k in T:
                T[k] = T[k] + R[k]
        print(f"  held-out fold {f}: chose tau={p[0]}s on={p[1]} off={p[2]} min_on={p[3]}s  "
              f"-> detected {r['det']}/{r['n_d']}, FA/hr {r['ev'] / r['hours'] if r['hours'] else float('nan'):.1f}")

    def line(name, T):
        fa = T["ev"] / T["hours"] if T["hours"] else float("nan")
        lat = np.median(T["lat"]) if T["lat"] else float("nan")
        lv = f", Low-Vigilance videos with alarm {T['lv_hit']}/{T['n_lv']}" if T["n_lv"] else ""
        print(f"  {name:24s} drowsy videos detected {T['det']}/{T['n_d']} ({T['det'] / max(1, T['n_d']):.0%}), "
              f"false alarms/hr {fa:.1f}, median time to first alarm {lat:.0f}s{lv}")

    print(f"\nPooled over held-out folds (target <= {a.max_fa} false alarms/hr chosen on the OTHER folds):")
    line("no smoothing (thr 0.5)", raw)
    line("tuned alert logic", tot)

    # ---- 4. tier table with the most common chosen tau/on/off ----
    mode = max(set(chosen), key=chosen.count)
    tau, on, off, _ = mode
    names = {0: "Alert", 1: "Low Vigilance" if a.task == "3class" else "Drowsy", 2: "Drowsy"}
    rows = []
    for v_i, v in enumerate(V.v):
        sm = V.smooth(v_i, tau)
        rows.append(dict(cls=v["y"], normal=(sm < off).mean(), caution=((sm >= off) & (sm < on)).mean(), alert=(sm >= on).mean()))
    T = pd.DataFrame(rows).groupby("cls").mean().round(3)
    T.index = [names[i] for i in T.index]
    print(f"\nTier table (tau={tau}s, caution from {off}, alert from {on}); share of time per true class:")
    print((T * 100).round(1).astype(str).add("%").to_string())
