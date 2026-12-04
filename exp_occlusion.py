"""
Occlusion experiment: what happens when part of the face is not usable (mask / niqab / sunglasses)?

    python exp_occlusion.py features_full --task binary

Scenarios (simulated on UTA, because UTA has almost no real occlusion; confirm on your own clips):
  none          everything visible
  mouth_lost    mask or niqab            -> mouth features unusable (MAR, yawns)
  eyes_lost     sunglasses               -> eye features unusable (EAR, blinks, PERCLOS, iris, brow)
  both_lost     niqab/mask + sunglasses  -> only head pose and upper body remain

Strategies compared (same subject-disjoint UTA folds):
  full + NaN        the normal model, lost features passed as NaN (what you hope the phone returns)
  full + garbage    the normal model, lost features replaced by plausible-looking constants
                    (what a landmark model that 'hallucinates' behind the cloth/lenses would return)
  specialist        a model trained WITHOUT the lost groups, assuming a perfect visibility gate
  dropout-trained   ONE model trained with random groups hidden (NaN), tested with NaN
Read it as: if 'full + garbage' is much worse than 'full + NaN', you need the visibility gate;
if 'specialist' ~ 'dropout-trained', one model is enough. Saves results/occlusion.csv.
"""
import argparse
import os
import numpy as np
import pandas as pd
from common import (G, FEATURE_SETS, feats_for, load_table, task_view, fit_hgb, summarize, add_pred, META)

EYE = set(G["eye_temporal"]) | {"ear", "ear_min", "iris_x_left", "iris_x_right", "brow_eye_dist_norm", "gaze_x_std_5s"}
MOUTH = {"mar", "mouth_open_norm", "mar_mean_5s", "mar_max_5s", "yawn_run_s", "yawn_count_180s"}
SCEN = {"none": set(), "mouth_lost": MOUTH, "eyes_lost": EYE, "both_lost": MOUTH | EYE}


def base(c):
    return c[:-2] if c.endswith("_z") else c


ap = argparse.ArgumentParser()
ap.add_argument("out_dir", nargs="?", default="features_full")
ap.add_argument("--task", default="binary", choices=["binary", "3class"])
ap.add_argument("--features", default="+head+upper_body", choices=[k for k in FEATURE_SETS if k != "blink_rate_only"])
ap.add_argument("--cannot-assess-below", type=float, default=0.65, help="macro-F1 under which we'd say 'Cannot Assess'")
a = ap.parse_args()

df, dt = load_table(a.out_dir)
d0, classes = task_view(df, a.task)
feats = feats_for(a.features, "z", set(df.columns))
lost = {s: [c for c in feats if base(c) in g] for s, g in SCEN.items()}
rng = np.random.default_rng(0)
preds = {}


def frame(model, te, X):
    P = model.predict_proba(X.astype(np.float32))
    o = te[META].copy()
    for k, c in enumerate(model.classes_):
        o[f"p{int(c)}"] = P[:, k]
    return add_pred(o)


def keep(key, o):
    preds.setdefault(key, []).append(o)


for f in sorted(d0.fold.unique()):
    tr = d0[(d0.fold != f) & d0.is_train_row]
    te = d0[d0.fold == f]
    full = fit_hgb(tr, feats)

    # dropout-trained: original rows + copy where each training video hides a random scenario
    aug = tr.copy()
    vids = aug.video.unique()
    pick = dict(zip(vids, rng.choice(["mouth_lost", "eyes_lost", "both_lost"], len(vids))))
    for s in ("mouth_lost", "eyes_lost", "both_lost"):
        m = aug.video.map(pick) == s
        aug.loc[m, lost[s]] = np.nan
    drop = fit_hgb(pd.concat([tr, aug], ignore_index=True), feats)

    # per-video medians of training videos -> 'garbage' constants (plausible but uninformative)
    med = tr.groupby("video")[feats].median()
    for s, cols in lost.items():
        X = te[feats].copy()
        if cols:
            X[cols] = np.nan
        Xn = X.to_numpy()
        keep(("full + NaN", s), frame(full, te, Xn))
        keep(("dropout-trained", s), frame(drop, te, Xn))
        if cols:
            Xg = te[feats].copy()
            for v, idx in te.groupby("video").indices.items():
                donor = med.iloc[rng.integers(len(med))]
                Xg.iloc[idx, [feats.index(c) for c in cols]] = donor[cols].to_numpy()
            keep(("full + garbage", s), frame(full, te, Xg.to_numpy()))
            fs = [c for c in feats if c not in cols]
            spec = fit_hgb(tr, fs)
            keep(("specialist", s), frame(spec, te, te[fs].to_numpy()))
        else:
            keep(("specialist", s), frame(full, te, te[feats].to_numpy()))
            keep(("full + garbage", s), frame(full, te, te[feats].to_numpy()))
    print(f"  fold {f} done")

rows = []
for (strat, scn), parts in preds.items():
    r = summarize(pd.concat(parts, ignore_index=True), a.task, dt)
    rows.append(dict(scenario=scn, strategy=strat, macroF1=r["macroF1"], drowsy_recall=r["drowsy_recall"],
                     video_acc=r["video_acc"], false_alarms_per_hr=r["false_alarms_per_hr"]))
res = pd.DataFrame(rows)
order = ["full + NaN", "full + garbage", "specialist", "dropout-trained"]
res["strategy"] = pd.Categorical(res.strategy, order)
res["scenario"] = pd.Categorical(res.scenario, list(SCEN))
res = res.sort_values(["scenario", "strategy"])
os.makedirs(os.path.join(a.out_dir, "results"), exist_ok=True)
res.to_csv(os.path.join(a.out_dir, "results", "occlusion.csv"), index=False)
print("\n" + res.round(3).to_string(index=False))
print("\nScenarios where even the best strategy is below macro-F1", a.cannot_assess_below, "-> candidates for 'Cannot Assess':")
best = res.groupby("scenario", observed=True).macroF1.max()
print(", ".join(f"{s} ({v:.2f})" for s, v in best.items() if v < a.cannot_assess_below) or "none")
print("(Note: 'specialist' assumes the gate always picks the right model; a real gate will make mistakes.)")
