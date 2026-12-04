"""Shared helpers for the exp_*.py scripts (put this file next to train_eval.py)."""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from train_eval import G, FEATURE_SETS, feats_for, evaluate  # noqa: F401  (re-exported)

META = ["video", "subject_id", "fold", "time_s", "y", "res_bucket", "orientation"]
DEFAULT_PARAMS = dict(max_iter=150, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=100,
                      l2_regularization=1.0, max_depth=None)


def find_table(out_dir, table=None):
    if table:
        return table
    for f in sorted(os.listdir(out_dir)):
        if f.startswith("train_table_0p") and f.endswith(".parquet"):
            return os.path.join(out_dir, f)
    raise SystemExit("No train_table_*.parquet found. Run build_training_table.py first.")


def load_table(out_dir, table=None, folds="uta", train_every_s=1.0, keep_baseline=False):
    """Usable rows only; calibration-window rows dropped (unless keep_baseline). Adds fold + is_train_row."""
    df = pd.read_parquet(find_table(out_dir, table))
    df = df[df.usable == 1]
    if not keep_baseline:
        df = df[df.in_baseline == 0]
    df = df.sort_values(["video", "time_s"]).reset_index(drop=True)
    if folds == "uta":
        m = df.video.str.extract(r"Fold(\d+)")[0]
        if m.isna().any():
            folds = "group"
        else:
            df["fold"] = m.astype(int)
    if folds == "group":
        from sklearn.model_selection import GroupKFold
        df["fold"] = -1
        for i, (_, te) in enumerate(GroupKFold(5).split(df, groups=df.subject_id)):
            df.loc[df.index[te], "fold"] = i + 1
    leak = df.groupby("subject_id").fold.nunique()
    assert (leak == 1).all(), f"subjects in more than one fold: {leak[leak > 1].index.tolist()}"
    d = df.groupby("video").time_s.diff().dropna()
    dt = round(float(d[d > 0].median()), 2) or 0.2
    b = np.floor(df.time_s / train_every_s)
    df["is_train_row"] = ~df.assign(b=b).duplicated(["video", "b"]).to_numpy()
    return df, dt


def task_view(df, task):
    if task == "3class":
        d = df.copy()
        d["y"] = d.label
        return d, [0, 1, 2]
    d = df[df.label != 1].copy()
    d["y"] = (d.label == 2).astype(int)
    return d, [0, 1]


def video_weights(tr):
    w = 1.0 / tr.groupby("video").video.transform("size")
    return (w / w.mean()).to_numpy()


def make_hgb(params=None):
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    return HistGradientBoostingClassifier(early_stopping=False, random_state=0, **p)


def fit_hgb(tr, feats, params=None, weighted=True):
    m = make_hgb(params)
    m.fit(tr[feats].to_numpy(np.float32), tr.y.to_numpy(), sample_weight=video_weights(tr) if weighted else None)
    return m


def cv_predict(d0, feats, params=None, weighted=True, train_mask_col="is_train_row"):
    """Out-of-fold probabilities. Returns a frame with META + p0.. + pred."""
    outs = []
    for f in sorted(d0.fold.unique()):
        tr = d0[(d0.fold != f) & d0[train_mask_col]]
        te = d0[d0.fold == f]
        m = fit_hgb(tr, feats, params, weighted)
        P = m.predict_proba(te[feats].to_numpy(np.float32))
        o = te[META].copy()
        for k, c in enumerate(m.classes_):
            o[f"p{int(c)}"] = P[:, k]
        outs.append(o)
    o = pd.concat(outs, ignore_index=True)
    return add_pred(o)


def prob_cols(o):
    return sorted([c for c in o.columns if c.startswith("p") and c[1:].isdigit()])


def add_pred(o):
    pc = prob_cols(o)
    o["pred"] = np.array([int(c[1:]) for c in pc])[o[pc].to_numpy().argmax(1)]
    return o


def summarize(o, task, dt):
    r = evaluate(o, task, dt)
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}


def save_probs(out_dir, name, task, o):
    os.makedirs(os.path.join(out_dir, "results"), exist_ok=True)
    p = os.path.join(out_dir, "results", f"probs_{name}_{task}.parquet")
    o.to_parquet(p, index=False)
    return p


def load_probs(out_dir, name, task):
    p = os.path.join(out_dir, "results", f"probs_{name}_{task}.parquet")
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found. Run the script that creates '{name}' first.")
    return pd.read_parquet(p)
