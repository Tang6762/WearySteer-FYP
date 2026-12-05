"""
Export the final tree model for Flutter (no pickle, no native library needed).

    python export_for_flutter.py features_full --task binary
    python export_for_flutter.py features_full --task binary --params features_full/results/best_params_binary.json

Trains ONE final model on all data (default settings unless --params) and writes, in <out_dir>/flutter/:
  wearysteer_hgb.json    trees + ordered feature names + per-person z-score spec (std floors)
  test_vectors.json      inputs with the expected probabilities (use them as a unit test in Dart)
Copy wearysteer_hgb.json into the Flutter assets and use hgb_model.dart to evaluate it (pure Dart, microseconds per call).
Missing values are handled natively: a feature passed as NaN follows the branch the model uses for missing values.
The script re-evaluates the exported JSON in plain numpy and checks it matches scikit-learn before finishing.
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
from common import FEATURE_SETS, feats_for, load_table, task_view, fit_hgb


def export_trees(model):
    per_iter = model._predictors                     # [iteration][tree_of_class]
    k = len(per_iter[0])
    trees = [[] for _ in range(k)]
    for it in per_iter:
        for c, tp in enumerate(it):
            n = tp.nodes
            leaf = n["is_leaf"].astype(bool)
            trees[c].append(dict(
                f=[-1 if lf else int(fi) for lf, fi in zip(leaf, n["feature_idx"])],
                t=[0.0 if lf else float(th) for lf, th in zip(leaf, n["num_threshold"])],
                l=[int(x) for x in n["left"]], r=[int(x) for x in n["right"]],
                m=[int(x) for x in n["missing_go_to_left"]],
                v=[float(x) if lf else 0.0 for lf, x in zip(leaf, n["value"])]))
    base = [float(x) for x in np.asarray(model._baseline_prediction).ravel()]
    return trees, base


def predict_json(spec, X):
    """Plain re-implementation of what the Dart code does."""
    out = np.zeros((len(X), len(spec["trees"])))
    for c, tl in enumerate(spec["trees"]):
        out[:, c] = spec["baseline"][c]
        for tr in tl:
            f, t, l, r, m, v = (np.asarray(tr[k]) for k in "ftlrmv")
            for i, x in enumerate(X):
                n = 0
                while f[n] >= 0:
                    xv = x[f[n]]
                    n = (l[n] if m[n] else r[n]) if np.isnan(xv) else (l[n] if xv <= t[n] else r[n])
                out[i, c] += v[n]
    if out.shape[1] == 1:
        p1 = 1 / (1 + np.exp(-out[:, 0]))
        return np.c_[1 - p1, p1]
    e = np.exp(out - out.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="features_full")
    ap.add_argument("--task", default="binary", choices=["binary", "3class"])
    ap.add_argument("--features", default="+head+upper_body", choices=[k for k in FEATURE_SETS if k != "blink_rate_only"])
    ap.add_argument("--params", default=None)
    a = ap.parse_args()

    df, dt = load_table(a.out_dir)
    d0, classes = task_view(df, a.task)
    feats = feats_for(a.features, "z", set(df.columns))
    params = json.load(open(a.params))["params"] if a.params else None
    model = fit_hgb(d0[d0.is_train_row], feats, params)
    trees, base = export_trees(model)

    # z-score spec: the app computes mean/std of these base features during calibration, then (x-mu)/max(sd, floor)
    zbase = [c[:-2] for c in feats if c.endswith("_z")]
    floors, bl_path = {}, os.path.join(a.out_dir, "subject_baselines.csv")
    if os.path.exists(bl_path):
        bl = pd.read_csv(bl_path, index_col=[0, 1])
        sd = bl["sd"].unstack(level=1)
        floors = {c: float(0.25 * sd[c].median()) for c in zbase if c in sd}
    else:
        print("WARN: subject_baselines.csv not found; std floors not exported")

    spec = dict(task=a.task, classes=[int(c) for c in model.classes_], features=feats, baseline=base, trees=trees,
                z_base_features=zbase, z_std_floor=floors,
                calibration=dict(note="mu/sd per z_base_feature from the rested calibration window; "
                                      "z = (x - mu) / max(sd, floor); NaN if the denominator is 0",
                                 dataset_window="first third of the alert video (about 200 s)"),
                missing_value_note="pass NaN for a feature that is not visible/valid")
    outd = os.path.join(a.out_dir, "flutter")
    os.makedirs(outd, exist_ok=True)
    json.dump(spec, open(os.path.join(outd, "wearysteer_hgb.json"), "w"))

    # parity check on real rows + rows with some features set to NaN
    rng = np.random.default_rng(0)
    te = d0.sample(600, random_state=0)
    X = te[feats].to_numpy(np.float32).astype(np.float64)
    Xn = X.copy()
    for i in range(0, len(Xn), 3):
        Xn[i, rng.choice(len(feats), size=max(1, len(feats) // 4), replace=False)] = np.nan
    for name, XX in (("real rows", X), ("rows with NaNs", Xn)):
        ref = model.predict_proba(XX.astype(np.float32))
        mine = predict_json(spec, XX)
        print(f"parity ({name}): max |sklearn - exported| = {np.abs(ref - mine).max():.2e}")
        assert np.abs(ref - mine).max() < 1e-4, "exported model does not match scikit-learn"

    vec = [dict(x=[None if np.isnan(v) else float(v) for v in row], p=[float(q) for q in p])
           for row, p in zip(Xn[:20], model.predict_proba(Xn[:20].astype(np.float32)))]
    json.dump(dict(features=feats, vectors=vec), open(os.path.join(outd, "test_vectors.json"), "w"))
    size = os.path.getsize(os.path.join(outd, "wearysteer_hgb.json")) / 1024
    print(f"\nWrote {outd}/wearysteer_hgb.json ({size:.0f} KB, {len(trees[0])} trees x {len(trees)} class-output(s), "
          f"{len(feats)} features) and test_vectors.json")
    print("Feature order the app must produce:", feats)
