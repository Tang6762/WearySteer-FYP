"""
show_grid.py - browse the alert-setting grid written by exp_operating.py (no computation)

    python show_grid.py features_full --source robust_5fps --tau 10 20 30
    python show_grid.py features_full --source robust_5fps --tau 20 --gap 0.2 0.3 --max-alert-time 10

Rows are ALL folds pooled (a descriptive curve, not the honest nested result). Use it to pick a default setting
and to see how sensitive detection, false alarms and time-in-alarm are to the threshold around that setting.
"""
import argparse
import os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("out_dir", nargs="?", default="features_full")
ap.add_argument("--source", default="robust_5fps")
ap.add_argument("--tau", nargs="+", type=float, default=[10, 20, 30])
ap.add_argument("--gap", nargs="+", type=float, default=None)
ap.add_argument("--max-alert-time", type=float, default=None)
a = ap.parse_args()
p = os.path.join(a.out_dir, "results", f"operating_grid_{a.source}.csv")
if not os.path.exists(p):
    raise SystemExit(f"{p} not found. Run exp_operating.py first.")
g = pd.read_csv(p)
g = g[g.tau.isin(a.tau)]
if a.gap:
    g = g[g.gap.isin(a.gap)]
if a.max_alert_time is not None:
    g = g[g.alert_time_pct <= a.max_alert_time]
g = g.assign(off=(g.on - g.gap).round(2), detected_pct=(100 * g.detect_rate).round(1))
cols = ["tau", "on", "off", "detected", "n_drowsy", "detected_pct", "fa_per_hr", "alert_time_pct", "drowsy_time_pct",
        "first_alarm_med_s"]
print(g.sort_values(["tau", "on", "gap"])[cols].round(2).to_string(index=False))
