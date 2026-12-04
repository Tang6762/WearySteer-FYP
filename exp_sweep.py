"""
Hyperparameter sweep for the tree model WITHOUT touching the test folds.

    python exp_sweep.py features_full --task binary --n-configs 8

Nested procedure:
  outer loop = the 5 UTA folds (test people never used for tuning)
  inner loop = GroupKFold(3) by person inside the training folds picks the best of N random configs
Reports the nested (honest) score next to the default-parameter score, then runs the same selection on all
data once and writes results/best_params_<task>.json for the final model.
Time: about n_configs * 3 * 6 fits (a binary run with 8 configs is typically 20-40 minutes).
"""
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from common import (feats_for, FEATURE_SETS, load_table, task_view, fit_hgb, cv_predict, summarize, META, add_pred,
                    DEFAULT_PARAMS)

GRID = dict(max_iter=[100, 200, 300], learning_rate=[0.03, 0.06, 0.1], max_leaf_nodes=[15, 31, 63],
            min_samples_leaf=[50, 100, 300, 600], l2_regularization=[0.0, 1.0, 10.0], max_depth=[None, 6, 10])


def sample_configs(n, seed=0):
    rng = np.random.default_rng(seed)
    cfgs = [dict(DEFAULT_PARAMS)]                       # always include the default
    while len(cfgs) < n:
        c = {k: v[rng.integers(len(v))] for k, v in GRID.items()}
        if c not in cfgs:
            cfgs.append(c)
    return cfgs


def pick_best(tr, feats, cfgs, inner=3):
    """Choose a config using only `tr` (grouped by person). Returns (best_cfg, scores)."""
    tr = tr[tr.groupby("video").cumcount() % 2 == 0]    # thin for speed
    sc = np.zeros(len(cfgs))
    for a_idx, b_idx in GroupKFold(inner).split(tr, groups=tr.subject_id):
        a_, b_ = tr.iloc[a_idx], tr.iloc[b_idx]
        for i, c in enumerate(cfgs):
            m = fit_hgb(a_, feats, c)
            sc[i] += f1_score(b_.y, m.predict(b_[feats].to_numpy(np.float32)), average="macro") / inner
    return cfgs[int(sc.argmax())], sc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="features_full")
    ap.add_argument("--task", default="binary", choices=["binary", "3class"])
    ap.add_argument("--features", default="+head+upper_body", choices=[k for k in FEATURE_SETS if k != "blink_rate_only"])
    ap.add_argument("--norm", default="z", choices=["raw", "z"])
    ap.add_argument("--n-configs", type=int, default=8)
    a = ap.parse_args()

    df, dt = load_table(a.out_dir)
    d0, classes = task_view(df, a.task)
    feats = feats_for(a.features, a.norm, set(df.columns))
    cfgs = sample_configs(a.n_configs)
    print(f"{len(feats)} features, {len(cfgs)} configs (first = default)")

    t0 = time.time()
    outs, chosen = [], []
    for f in sorted(d0.fold.unique()):
        tr = d0[(d0.fold != f) & d0.is_train_row]
        te = d0[d0.fold == f]
        best, sc = pick_best(tr, feats, cfgs)
        chosen.append(best)
        m = fit_hgb(tr, feats, best)
        P = m.predict_proba(te[feats].to_numpy(np.float32))
        o = te[META].copy()
        for k, c in enumerate(m.classes_):
            o[f"p{int(c)}"] = P[:, k]
        outs.append(o)
        print(f"  outer fold {f}: inner-best={best}  (inner F1 {sc.max():.3f}, default {sc[0]:.3f})  [{time.time() - t0:.0f}s]")
    nested = summarize(add_pred(pd.concat(outs, ignore_index=True)), a.task, dt)
    default = summarize(cv_predict(d0, feats, None), a.task, dt)
    print("\nDefault parameters :", default)
    print("Tuned (nested, honest):", nested)

    final, sc = pick_best(d0[d0.is_train_row], feats, cfgs)
    os.makedirs(os.path.join(a.out_dir, "results"), exist_ok=True)
    p = os.path.join(a.out_dir, "results", f"best_params_{a.task}.json")
    json.dump(dict(params=final, nested=nested, default=default, per_fold_choices=chosen), open(p, "w"), indent=1)
    print("Final params (selected on all data, for deployment):", final, "->", p)
    print("Use --params", p, "with exp_trees.py. Report the NESTED score, not a score from these final params.")
