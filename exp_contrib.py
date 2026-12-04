"""
exp_contrib.py - per-modality contributions for the app ("why did it alarm?")   (item 16)

    python exp_contrib.py features_full --tag _noiris          # 5 fps arm, about 3 minutes
    python exp_contrib.py features_full --tag _noiris --fps 5 3

For each frame the app shows how much each GROUP of features (eyes, mouth, head, body) pushes P(drowsy) up.
Method (cheap enough for the phone: 4 extra tree evaluations per prediction, microseconds each):
    contribution_g = P(drowsy | actual features) - P(drowsy | group g's features replaced by a typical ALERT driver)
  "typical alert driver" = the median of every feature over alert training rows, in the calibrated (z-score) space,
  so it is an in-distribution value, not a made-up one. Positive = that group pushes towards drowsy.
  Why not NaN? The shipped model was trained with eyes/mouth blanked, never with head/body blanked, so a NaN head or
  body group is out-of-distribution. The NaN version is also computed for eyes and mouth as a cross-check.
Offline checks (out-of-fold models, the shipped recipe: robust model, 60 s calibration, same rows as the other scripts):
  1. mean contribution per group on alert vs drowsy videos (should be near 0 on alert, positive on drowsy)
  2. which group is the top contributor on frames the model flags (P > 0.7): drowsy videos (true alarms) vs alert videos
     (false alarms: what drives them)
  3. fold-to-fold spread of those means, and agreement of the reference and NaN versions for eyes/mouth
  4. additivity: how much of (P - P with ALL groups at reference) the four contributions add up to
Writes results/contrib_<tag>.csv and flutter/wearysteer_contrib<tag>.json (reference vector, group indices, and unit-test
vectors computed with the SHIPPED exported model, for hgb_model.dart).
"""
import argparse
import json
import os
import time
import numpy as np
import pandas as pd

import export_final as EF
from common import task_view, META
from export_for_flutter import predict_json

GROUPS = ["eyes", "mouth", "head", "body"]


def build_pool(a, feats):
    tabs = []
    for T in a.fps:
        paths = sorted(__import__("glob").glob(os.path.join(a.out_dir, "lowfps", f"fps{T:g}", "*.parquet")))
        if not paths:
            raise SystemExit(f"No cached frames for {T:g} fps in {a.out_dir}/lowfps (run exp_lowfps.py first).")
        tb, _, _ = EF.build_table([pd.read_parquet(p) for p in paths], f"{T:g}", a.calib_s)
        missing = [f for f in feats if f not in tb.columns]
        if missing:
            raise SystemExit(f"features missing from the table: {missing}")
        tb["arm"] = T
        keep = list(dict.fromkeys(META[:4] + ["res_bucket", "orientation", "label", "fold", "is_train_row", "arm"] + feats))
        tabs.append(tb[keep])
    d0, _ = task_view(pd.concat(tabs, ignore_index=True), "binary")
    return d0


def contributions(model_proba, X, ref, groups):
    """model_proba: callable X -> P(drowsy). Returns p, {g: reference-version}, {g: NaN-version for eyes/mouth}."""
    p = model_proba(X)
    dref, dnan = {}, {}
    for g in GROUPS:
        idx = groups[g]
        Xg = X.copy()
        Xg[:, idx] = ref[idx]
        dref[g] = p - model_proba(Xg)
        if g in ("eyes", "mouth"):
            Xn = X.copy()
            Xn[:, idx] = np.nan
            dnan[g] = p - model_proba(Xn)
    Xall = X.copy()
    for g in GROUPS:
        Xall[:, groups[g]] = ref[groups[g]]
    return p, dref, dnan, p - model_proba(Xall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="features_full")
    ap.add_argument("--fps", nargs="+", type=float, default=[5.0])
    ap.add_argument("--calib-s", type=float, default=60.0)
    ap.add_argument("--tag", default="_noiris", help="which export to use (feature list + unit-test vectors)")
    ap.add_argument("--flag", type=float, default=0.7, help="P(drowsy) above which a frame counts as flagged")
    a = ap.parse_args()

    mpath = os.path.join(a.out_dir, "flutter", f"wearysteer_robust{a.tag}.json")
    if not os.path.exists(mpath):
        raise SystemExit(f"{mpath} not found. Run export_final.py first (same --tag).")
    spec = json.load(open(mpath))
    feats = spec["features"]
    groups = EF.make_groups(feats)
    scen = EF.scenarios(groups)
    d0 = build_pool(a, feats)
    print(f"{len(feats)} features | groups: " + ", ".join(f"{g}={len(groups[g])}" for g in GROUPS) +
          f" | fps {a.fps} | {len(d0):,} rows")

    rows = []
    t0 = time.time()
    for f in sorted(d0.fold.unique()):
        tr = d0[(d0.fold != f) & d0.is_train_row]
        te = d0[d0.fold == f]
        m = EF.fit_robust(tr, feats, scen)
        ref = tr[tr.y == 0][feats].median().fillna(0.0).to_numpy(np.float32)
        proba = lambda X: m.predict_proba(X.astype(np.float32))[:, 1]
        X = te[feats].to_numpy(np.float32)
        p, dref, dnan, dall = contributions(proba, X, ref, groups)
        o = te[["video", "fold", "y", "arm", "time_s"]].copy()
        o["p"], o["explained"] = p, dall
        for g in GROUPS:
            o[f"d_{g}"] = dref[g]
        for g in ("eyes", "mouth"):
            o[f"dnan_{g}"] = dnan[g]
        rows.append(o)
        print(f"  fold {f} done ({time.time() - t0:.0f}s)")
    R = pd.concat(rows, ignore_index=True)
    dc = [f"d_{g}" for g in GROUPS]

    def pos_share(df):
        pos = df[dc].clip(lower=0)
        s = pos.sum(1).replace(0, np.nan)
        return pos.div(s, axis=0)

    out = []
    print("\n1) Mean contribution to P(drowsy) per group (reference method):")
    t1 = R.groupby("y")[dc].mean().round(3)
    t1.index = ["alert videos", "drowsy videos"]
    print(t1.to_string())
    flagged = R[R.p > a.flag]
    for y, name in ((1, "drowsy videos (true alarms)"), (0, "alert videos (FALSE alarms)")):
        g = flagged[flagged.y == y]
        if not len(g):
            print(f"\n2) {name}: no flagged frames"); continue
        top = g[dc].idxmax(axis=1).str[2:].value_counts(normalize=True).reindex(GROUPS).fillna(0).round(3)
        sh = pos_share(g).mean().round(3)
        sh.index = GROUPS
        print(f"\n2) Flagged frames (P > {a.flag:g}) in {name}: n = {len(g):,}")
        print(pd.DataFrame({"top_contributor_share": top, "mean_positive_share": sh}).to_string())
        for gname in GROUPS:
            out.append(dict(frames=name, group=gname, top_share=top[gname], mean_share=sh[gname], n=len(g)))
    print("\n3) Fold spread of the mean contribution on DROWSY videos (min .. max over the 5 held-out folds):")
    pf = R[R.y == 1].groupby("fold")[dc].mean()
    print(pd.DataFrame({"min": pf.min(), "max": pf.max()}).round(3).to_string())
    for g in ("eyes", "mouth"):
        c = np.corrcoef(R[f"d_{g}"], R[f"dnan_{g}"])[0, 1]
        print(f"   reference vs NaN version, {g}: correlation {c:.2f}, mean {R[f'd_{g}'].mean():.3f} vs {R[f'dnan_{g}'].mean():.3f}")
    ssum = R[dc].sum(1)
    c = np.corrcoef(ssum, R.explained)[0, 1]
    print(f"4) Additivity: sum of the four contributions vs total effect of resetting everything: correlation {c:.2f}, "
          f"mean sum {ssum.mean():.3f} vs mean total {R.explained.mean():.3f}")
    print("   (trees interact, so the sum is not exact; if the correlation is high the display can show normalised shares)")
    os.makedirs(os.path.join(a.out_dir, "results"), exist_ok=True)
    pd.DataFrame(out).to_csv(os.path.join(a.out_dir, "results", f"contrib{a.tag}.csv"), index=False)

    # ---------- final reference + unit-test vectors with the SHIPPED model ----------
    ref_all = d0[(d0.y == 0) & d0.is_train_row][feats].median().fillna(0.0).to_numpy(np.float64)
    rng = np.random.default_rng(0)
    pick = d0.sample(24, random_state=0)
    X = pick[feats].to_numpy(np.float64)
    shipped = lambda Z: predict_json(spec, Z)[:, 1]
    p, dref, dnan, dall = contributions(shipped, X, ref_all, groups)
    vec = []
    for i in range(len(X)):
        vec.append(dict(x=[None if np.isnan(v) else float(v) for v in X[i]], p=float(p[i]),
                        contrib={g: float(dref[g][i]) for g in GROUPS},
                        contrib_nan={g: float(dnan[g][i]) for g in ("eyes", "mouth")}))
    spec_out = dict(method="contribution_g = P(x) - P(x with group g features replaced by `reference`); positive pushes "
                           "towards drowsy. For the display use max(contribution,0) normalised to shares. Cross-check "
                           "versions with NaN exist for eyes and mouth only.",
                    features=feats, reference=[float(v) for v in ref_all],
                    groups={g: dict(indices=groups[g], names=[feats[i] for i in groups[g]]) for g in GROUPS},
                    flag_threshold_used_in_report=a.flag, vectors=vec)
    p_out = os.path.join(a.out_dir, "flutter", f"wearysteer_contrib{a.tag}.json")
    json.dump(spec_out, open(p_out, "w"))
    print(f"\nWrote {p_out} ({len(vec)} unit-test vectors computed with {os.path.basename(mpath)}).")


if __name__ == "__main__":
    main()
