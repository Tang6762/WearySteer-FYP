"""
Sequence model: GRU over a sliding window of the same per-person-normalised features.

    pip install tensorflow                      # (you already use it for TFLite)
    python exp_gru.py features_full --task binary
    python exp_gru.py features_full --task binary --export     # also trains a final model and writes a .tflite

Window = --win steps spaced --step-s seconds apart (default 30 x 1 s = last 30 s). Test windows end every
--test-stride steps. Same subject-disjoint UTA folds, same equal-weight-per-video training as the tree model.
Saves out-of-fold probabilities to results/probs_gru_<task>.parquet (used by exp_ensemble_alerts.py).
The GRU is built with unroll=True, which is the usual fix for TFLite conversion problems with Keras GRUs.
"""
import argparse
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import time
import numpy as np
import pandas as pd
from common import (FEATURE_SETS, feats_for, load_table, task_view, summarize, save_probs, add_pred, META)


def build_windows(df, feats, mean, std, win, k, stride, step_s, with_y=True):
    Xs, ys, metas = [], [], []
    for v, g in df.groupby("video", sort=False):
        g = g.sort_values("time_s").iloc[::k]
        if len(g) < win:
            continue
        M = np.nan_to_num((g[feats].to_numpy(np.float32) - mean) / std, nan=0.0)
        t = g.time_s.to_numpy()
        ends = [e for e in range(win - 1, len(g), stride) if t[e] - t[e - win + 1] <= win * step_s * 1.5]
        if not ends:
            continue
        Xs.append(np.stack([M[e - win + 1:e + 1] for e in ends]))
        metas.append(g.iloc[ends][META])
    if not Xs:
        return np.zeros((0, win, len(feats)), np.float32), pd.DataFrame(columns=META)
    return np.concatenate(Xs).astype(np.float32), pd.concat(metas, ignore_index=True)


def window_weights(meta):
    w = 1.0 / meta.groupby("video").video.transform("size")
    return (w / w.mean()).to_numpy().astype(np.float32)


def build_model(win, nf, ncls, units, dropout, unroll):
    import keras
    inp = keras.Input((win, nf))
    x = keras.layers.GRU(units, unroll=unroll)(inp)
    x = keras.layers.Dropout(dropout)(x)
    x = keras.layers.Dense(16, activation="relu")(x)
    out = keras.layers.Dense(ncls, activation="softmax")(x)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    return m


def train_one(Xtr, ytr, wtr, Xva, yva, wva, args, ncls, seed):
    import keras
    keras.utils.set_random_seed(int(seed))
    m = build_model(Xtr.shape[1], Xtr.shape[2], ncls, args.units, args.dropout, not args.no_unroll)
    m.fit(Xtr, ytr, sample_weight=wtr, validation_data=(Xva, yva, wva), epochs=args.epochs, batch_size=128,
          callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
          verbose=0)
    return m


def split_val(meta, frac, seed):
    subj = np.array(sorted(meta.subject_id.unique()))
    rng = np.random.default_rng(seed)
    val = set(rng.choice(subj, max(1, int(len(subj) * frac)), replace=False))
    return meta.subject_id.isin(val).to_numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="features_full")
    ap.add_argument("--task", default="binary", choices=["binary", "3class"])
    ap.add_argument("--features", default="+head+upper_body", choices=[k for k in FEATURE_SETS if k != "blink_rate_only"])
    ap.add_argument("--norm", default="z", choices=["raw", "z"])
    ap.add_argument("--win", type=int, default=30)
    ap.add_argument("--step-s", type=float, default=1.0)
    ap.add_argument("--train-stride", type=int, default=5)
    ap.add_argument("--test-stride", type=int, default=2)
    ap.add_argument("--units", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--no-unroll", action="store_true")
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()

    df, dt = load_table(a.out_dir)
    d0, classes = task_view(df, a.task)
    feats = feats_for(a.features, a.norm, set(df.columns))
    k = max(1, int(round(a.step_s / dt)))
    ncls = len(classes)
    print(f"{len(feats)} features | window {a.win} x {a.step_s}s | task {a.task}")

    t0 = time.time()
    outs = []
    for f in sorted(d0.fold.unique()):
        tr_df, te_df = d0[d0.fold != f], d0[d0.fold == f]
        tr_rows = tr_df[tr_df.is_train_row]
        mean = np.nanmean(tr_rows[feats].to_numpy(np.float32), 0)
        std = np.nanstd(tr_rows[feats].to_numpy(np.float32), 0) + 1e-6
        Xtr, mtr = build_windows(tr_df, feats, mean, std, a.win, k, a.train_stride, a.step_s)
        Xte, mte = build_windows(te_df, feats, mean, std, a.win, k, a.test_stride, a.step_s)
        isv = split_val(mtr, 0.15, f)
        ytr, yte = mtr.y.to_numpy(), mte.y.to_numpy()
        wtr = window_weights(mtr[~isv])
        wva = window_weights(mtr[isv])
        m = train_one(Xtr[~isv], ytr[~isv], wtr, Xtr[isv], ytr[isv], wva, a, ncls, seed=f)
        P = m.predict(Xte, batch_size=512, verbose=0)
        o = mte.copy()
        for j, c in enumerate(classes):
            o[f"p{c}"] = P[:, j]
        outs.append(o)
        acc = (P.argmax(1) == yte).mean()
        print(f"  fold {f}: train windows {len(Xtr)}, test windows {len(Xte)}, window-acc {acc:.3f}  [{time.time() - t0:.0f}s]")
    o = add_pred(pd.concat(outs, ignore_index=True))
    print("GRU:", summarize(o, a.task, a.test_stride * a.step_s))
    print("saved", save_probs(a.out_dir, "gru", a.task, o))

    if a.export:
        import tensorflow as tf
        rows = d0[d0.is_train_row]
        mean = np.nanmean(rows[feats].to_numpy(np.float32), 0)
        std = np.nanstd(rows[feats].to_numpy(np.float32), 0) + 1e-6
        X, mt = build_windows(d0, feats, mean, std, a.win, k, a.train_stride, a.step_s)
        isv = split_val(mt, 0.15, 99)
        y = mt.y.to_numpy()
        m = train_one(X[~isv], y[~isv], window_weights(mt[~isv]), X[isv], y[isv], window_weights(mt[isv]), a, ncls, 99)
        res = os.path.join(a.out_dir, "results")
        np.savez(os.path.join(res, f"gru_scaler_{a.task}.npz"), mean=mean, std=std, features=np.array(feats),
                 win=a.win, step_s=a.step_s)
        try:
            conv = tf.lite.TFLiteConverter.from_keras_model(m)
            tfl = conv.convert()
            note = "builtin ops"
        except Exception as e:                       # fall back to Select TF ops
            print("plain conversion failed:", repr(e)[:200])
            conv = tf.lite.TFLiteConverter.from_keras_model(m)
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS]
            tfl = conv.convert()
            note = "needs SELECT_TF_OPS (bigger app size)"
        p = os.path.join(res, f"wearysteer_gru_{a.task}.tflite")
        open(p, "wb").write(tfl)
        print(f"exported {p} ({len(tfl) / 1024:.0f} KB, {note}); scaler saved alongside.")
