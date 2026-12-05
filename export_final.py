"""
export_final.py - the model the app ships (item 13)

    python export_final.py features_full                  # CV check of the exact recipe (~20 min), then export
    python export_final.py features_full --skip-cv        # export only
    python export_final.py features_full --fps 15 8 5 3 --calib-s 60

Recipe (each part is backed by an earlier experiment):
  * per-person z-scores from the first --calib-s seconds (default 60) of the alert video   (exp_calib.py)
  * trained on several analysis frame rates at once (default 15 8 5 3 fps, read from features_full/lowfps/)  (exp_lowfps.py)
  * default HistGradientBoosting parameters, 55 features, binary Alert vs Drowsy
  * TWO models are exported:
      final   trained on clean features
      robust  trained with random group dropout (mouth, eyes, or both blanked to NaN), so it still works when the
              app's gate says "mouth lost" / "eyes lost". It is a single model: the gate only decides which
              feature groups to pass as NaN.
Evaluation (CV, subject-disjoint UTA folds, same row rules as train_eval.py), for each frame rate:
  both models x scenarios {none, mouth lost, eyes lost, both lost} (blanking is PERFECT-GATE simulation).
Also saves out-of-fold probabilities results/probs_<final|robust>_<fps>fps_binary.parquet (no occlusion).
Writes to <out_dir>/flutter/:
  wearysteer_final.json, wearysteer_robust.json   same format as wearysteer_hgb.json (hgb_model.dart reads both)
  wearysteer_manifest.json                        feature order, groups -> indices, gate states, calibration, fps notes
  test_vectors_final.json                         unit-test vectors for both models + one per gate state
Parity with scikit-learn is checked before finishing. Needs exp_lowfps.py's features_full/lowfps/fps*/ folders.
"""
import argparse
import glob
import json
import os
import time
import numpy as np
import pandas as pd

from common import G, feats_for, task_view, fit_hgb, make_hgb, video_weights, summarize, META, add_pred, save_probs
from build_training_table import correct_aspect, NORM_COLS, DROP_COLS, STD_FLOOR_FRAC, BASELINE_FRACTION
from export_for_flutter import export_trees, predict_json


def build_table(dfs, tag, calib_s):
    """Same rules as build_training_table.py; the z-score baseline = first calib_s seconds of the alert video.
    Evaluation rows stay the same as everywhere else (first-third rows are excluded)."""
    dfs = [correct_aspect(d, int(d.w.iloc[0]), int(d.h.iloc[0])) for d in dfs]
    base = {}
    for d in dfs:
        if int(d.label.iloc[0]) != 0:
            continue
        cut = d.time_s.max() * BASELINE_FRACTION
        b = d[(d.time_s <= calib_s) & (d.face_detected == 1)]
        cols = [c for c in NORM_COLS if c in d]
        base[d.subject_id.iloc[0]] = dict(mu=b[cols].mean(), sd=b[cols].std(), cut=cut, n=len(b))
    floor = STD_FLOOR_FRAC * pd.DataFrame({s: v["sd"] for s, v in base.items()}).T.median()
    parts = []
    for d in dfs:
        sid = d.subject_id.iloc[0]
        if sid not in base:
            continue
        w, h = int(d.w.iloc[0]), int(d.h.iloc[0])
        cols = [c for c in NORM_COLS if c in d]
        d["usable"] = ((d.face_detected == 1) & (d.baseline_ready == 1)).astype(np.int8)
        d["in_baseline"] = ((d.time_s <= base[sid]["cut"]).astype(np.int8) if int(d.label.iloc[0]) == 0 else 0)
        mu, sd = base[sid]["mu"], base[sid]["sd"]
        den = np.maximum(sd, floor[cols]).replace(0, np.nan)
        for c in cols:
            d[c + "_z"] = ((d[c] - mu[c]) / den[c]).astype(np.float32)
        d["orientation"] = "portrait" if h > w else "landscape"
        short = min(w, h)
        d["res_bucket"] = "low" if short < 400 else ("mid" if short < 800 else "high")
        d = d.drop(columns=[c for c in DROP_COLS if c in d])
        d = d[~pd.Series(np.floor(d.time_s.to_numpy() / 0.2)).duplicated().to_numpy()]
        parts.append(d.assign(video=d.video + "@" + tag))
    t = pd.concat(parts, ignore_index=True)
    t = t[(t.usable == 1) & (t.in_baseline == 0)].sort_values(["video", "time_s"]).reset_index(drop=True)
    t["fold"] = t.video.str.extract(r"Fold(\d+)")[0].astype(int)
    t["is_train_row"] = ~t.assign(b=np.floor(t.time_s / 1.0)).duplicated(["video", "b"]).to_numpy()
    n_cal = pd.Series({s: v["n"] for s, v in base.items()})
    return t, floor, n_cal


def make_groups(feats):
    zn = lambda c: c + "_z" if (c + "_z") in feats else c
    raw = dict(
        mouth=["mar", "mouth_open_norm", "mar_mean_5s", "mar_max_5s", "yawn_run_s", "yawn_count_180s"],
        eyes=["ear", "ear_min", "iris_x_left", "iris_x_right", "brow_eye_dist_norm"] + G["eye_temporal"]
             + ["gaze_x_std_5s"],
        head=G["head_inst"] + [c for c in G["head_temporal"] if c != "gaze_x_std_5s"],
        body=G["pose_inst"] + G["pose_temporal"])
    idx = {k: sorted(feats.index(zn(c)) for c in v if zn(c) in feats) for k, v in raw.items()}
    allidx = sorted(i for v in idx.values() for i in v)
    assert allidx == list(range(len(feats))), "feature groups do not cover every feature exactly once"
    return idx


def scenarios(groups):
    return {"none": [], "mouth_lost": groups["mouth"], "eyes_lost": groups["eyes"],
            "both_lost": groups["mouth"] + groups["eyes"]}


def blank(X, cols):
    X = X.copy()
    if cols:
        X[:, cols] = np.nan
    return X


def fit_robust(tr, feats, scen, seed=0):
    rng = np.random.default_rng(seed)
    X = tr[feats].to_numpy(np.float32).copy()
    pick = rng.choice(4, size=len(X), p=[0.4, 0.2, 0.2, 0.2])
    for k, cols in enumerate(list(scen.values())[1:], 1):
        rows = np.flatnonzero(pick == k)
        X[np.ix_(rows, cols)] = np.nan
    m = make_hgb()
    m.fit(X, tr.y.to_numpy(), sample_weight=video_weights(tr))
    return m


def median_dt(t):
    d = t.groupby("video").time_s.diff().dropna()
    return round(float(d[d > 0].median()), 3)


def pred_frame(m, te, X):
    P = m.predict_proba(X)
    o = te[META + ["arm"]].copy()
    for k, c in enumerate(m.classes_):
        o[f"p{int(c)}"] = P[:, k]
    return o


def write_model(path, m, feats, zbase, floors, calib_s):
    trees, base = export_trees(m)
    spec = dict(task="binary", classes=[int(c) for c in m.classes_], features=feats, baseline=base, trees=trees,
                z_base_features=zbase, z_std_floor=floors,
                calibration=dict(window_s=calib_s,
                                 note="mu/sd per z_base_feature over the first window_s seconds of the rested "
                                      "calibration (face-detected frames); z = (x - mu) / max(sd, floor); NaN if the "
                                      "denominator is 0"),
                missing_value_note="pass NaN for a feature that is not visible/valid")
    json.dump(spec, open(path, "w"))
    return spec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="features_full")
    ap.add_argument("--fps", nargs="+", type=float, default=[15, 8, 5, 3])
    ap.add_argument("--calib-s", type=float, default=60.0)
    ap.add_argument("--skip-cv", action="store_true")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="feature names to leave out of the model, e.g. the iris features ML Kit may not provide: "
                         "--exclude iris_x_left_z iris_x_right_z gaze_x_std_5s")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. --tag _noiris -> wearysteer_robust_noiris.json")
    a = ap.parse_args()
    tag = lambda T: f"{T:g}"

    tabs, floors, n_cal = [], None, None
    feats = None
    for T in a.fps:
        paths = sorted(glob.glob(os.path.join(a.out_dir, "lowfps", f"fps{tag(T)}", "*.parquet")))
        if not paths:
            raise SystemExit(f"No cached frames for {tag(T)} fps in {a.out_dir}/lowfps. Run exp_lowfps.py first.")
        tb, fl, nc = build_table([pd.read_parquet(p) for p in paths], tag(T), a.calib_s)
        if feats is None:
            feats = [f for f in feats_for("+head+upper_body", "z", set(tb.columns)) if f not in a.exclude]
            bad = [f for f in a.exclude if f not in feats_for("+head+upper_body", "z", set(tb.columns))]
            if bad:
                raise SystemExit(f"--exclude names not in the feature set: {bad}")
            floors, n_cal = fl, nc
        tb["arm"] = T
        keep = list(dict.fromkeys(META[:4] + ["res_bucket", "orientation", "label", "fold", "is_train_row", "arm"]
                                  + feats))
        tabs.append(tb[[c for c in keep if c in tb.columns]])
        print(f"  {tag(T):>4s} fps: {len(paths)} videos, {len(tb):,} eval rows")
    ALL = pd.concat(tabs, ignore_index=True)
    d0, _ = task_view(ALL, "binary")
    dts = {T: median_dt(d0[d0.arm == T]) for T in a.fps}
    groups = make_groups(feats)
    scen = scenarios(groups)
    zbase = [c[:-2] for c in feats if c.endswith("_z")]
    zfloors = {c: float(floors[c]) for c in zbase}
    print(f"{len(feats)} features | calibration {a.calib_s:g} s (median {int(n_cal.median())} frames per subject) | "
          f"groups: " + ", ".join(f"{k}={len(v)}" for k, v in groups.items()))

    if not a.skip_cv:
        t0 = time.time()
        outs = {}
        for f in sorted(d0.fold.unique()):
            tr = d0[(d0.fold != f) & d0.is_train_row]
            te = d0[d0.fold == f]
            models = {"final": fit_hgb(tr, feats), "robust": fit_robust(tr, feats, scen)}
            Xte = te[feats].to_numpy(np.float32)
            for mname, m in models.items():
                for sname, cols in scen.items():
                    outs.setdefault((mname, sname), []).append(pred_frame(m, te, blank(Xte, cols)))
            print(f"  fold {f} done ({time.time() - t0:.0f}s)")
        rows = []
        for (mname, sname), lst in outs.items():
            o = add_pred(pd.concat(lst, ignore_index=True))
            for T in a.fps:
                r = summarize(o[o.arm == T], "binary", dts[T])
                r.update(model=mname, scenario=sname, fps=T)
                rows.append(r)
                if sname == "none":      # out-of-fold probabilities, used by exp_operating.py (--source final_5fps ...)
                    save_probs(a.out_dir, f"{mname}_{T:g}fps{a.tag}", "binary", o[o.arm == T].reset_index(drop=True))
        res = pd.DataFrame(rows)
        os.makedirs(os.path.join(a.out_dir, "results"), exist_ok=True)
        res.to_csv(os.path.join(a.out_dir, "results", f"final_cv{a.tag}.csv"), index=False)
        for metric in ("macroF1", "false_alarms_per_hr", "drowsy_recall"):
            print(f"\n{metric} (rows: model/scenario, columns: analysis fps):")
            print(res.pivot_table(index=["model", "scenario"], columns="fps", values=metric)
                  .reindex([(m, s) for m in ("final", "robust") for s in scen]).round(3).to_string())
        print("\nBlanking is a PERFECT-GATE simulation. Differences under ~0.04 are noise (fold std 0.02-0.04).")

    # ---------------- final fit on all data + export ----------------
    tr_all = d0[d0.is_train_row]
    final = fit_hgb(tr_all, feats)
    robust = fit_robust(tr_all, feats, scen)
    outd = os.path.join(a.out_dir, "flutter")
    os.makedirs(outd, exist_ok=True)
    specs = {}
    for name, m in (("final", final), ("robust", robust)):
        specs[name] = write_model(os.path.join(outd, f"wearysteer_{name}{a.tag}.json"), m, feats, zbase, zfloors, a.calib_s)

    rng = np.random.default_rng(0)
    te = d0.sample(600, random_state=0)
    X = te[feats].to_numpy(np.float32).astype(np.float64)
    Xn = X.copy()
    for i in range(0, len(Xn), 3):
        Xn[i, rng.choice(len(feats), size=max(1, len(feats) // 4), replace=False)] = np.nan
    for name, m in (("final", final), ("robust", robust)):
        for label, XX in (("real rows", X), ("rows with NaNs", Xn)):
            diff = np.abs(m.predict_proba(XX.astype(np.float32)) - predict_json(specs[name], XX)).max()
            print(f"parity {name:6s} ({label}): max |sklearn - exported| = {diff:.2e}")
            assert diff < 1e-4, f"{name}: exported model does not match scikit-learn"

    vec = {}
    for name, m in (("final", final), ("robust", robust)):
        vec[name] = [dict(x=[None if np.isnan(v) else float(v) for v in row], p=[float(q) for q in p])
                     for row, p in zip(Xn[:20], m.predict_proba(Xn[:20].astype(np.float32)))]
    base_rows = X[:6]
    vec["gate_states_robust"] = []
    for sname, cols in scen.items():
        XX = blank(base_rows.astype(np.float32), cols).astype(np.float64)
        for row, p in zip(XX, robust.predict_proba(XX.astype(np.float32))):
            vec["gate_states_robust"].append(dict(state=sname, x=[None if np.isnan(v) else float(v) for v in row],
                                                  p=[float(q) for q in p]))
    json.dump(dict(features=feats, vectors=vec), open(os.path.join(outd, f"test_vectors_final{a.tag}.json"), "w"))

    manifest = dict(
        features=feats, classes=[0, 1], positive_class="drowsy (p[1])",
        groups={k: dict(indices=v, names=[feats[i] for i in v]) for k, v in groups.items()},
        gate_states={k: dict(nan_indices=v) for k, v in scen.items()},
        models=dict(final=f"wearysteer_final{a.tag}.json", robust=f"wearysteer_robust{a.tag}.json"),
        excluded_features=a.exclude,
        recommendation="Use 'robust' for every gate state if final_cv.csv shows no clean-case loss; otherwise use "
                       "'final' when the gate says full and 'robust' otherwise.",
        calibration=dict(window_s=a.calib_s, std_floor=zfloors,
                         note="same floors as in the model json; floors were computed on this window length"),
        training=dict(analysis_fps=a.fps, dt_nom_note="Blink duration adds one analysis interval (dt_nom). In the app "
                      "set dt_nom to the measured analysis interval (rolling median of frame gaps); training used "
                      "1/target fps for each rate.",
                      min_tested_fps=min(a.fps)))
    json.dump(manifest, open(os.path.join(outd, f"wearysteer_manifest{a.tag}.json"), "w"), indent=1)
    kb = {n: os.path.getsize(os.path.join(outd, f"wearysteer_{n}{a.tag}.json")) / 1024 for n in ("final", "robust")}
    print(f"\nWrote {outd}: wearysteer_final{a.tag}.json ({kb['final']:.0f} KB), wearysteer_robust{a.tag}.json ({kb['robust']:.0f} KB), "
          f"wearysteer_manifest{a.tag}.json, test_vectors_final{a.tag}.json")
    print("Feature order the app must produce (unchanged from before if identical):", feats)
