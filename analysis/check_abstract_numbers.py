#!/usr/bin/env python3
"""Check every number in the VSS abstract against results/ (numbers as written in the abstract are listed below).
Prints one line per number and exits 1 on any mismatch.  python analysis/check_abstract_numbers.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
D = pd.read_csv(R / "descriptives.csv", index_col=0).value
V = pd.read_csv(R / "detection_validation.csv").set_index(["set", "measure"]).value
S = pd.read_csv(R / "age_scene_slopes.csv").set_index("measure")
B = pd.read_csv(R / "age_scene_bins.csv", header=[0, 1], index_col=0)
C = pd.read_csv(R / "context_by_age.csv").set_index(["variable", "level", "bin"])["mean"]
A = pd.read_csv(R / "scene_by_activity.csv", header=[0, 1], index_col=0)["size_pct"]["mean"]
G = pd.read_csv(R / "age_given_context.csv").set_index(["measure", "model"]).age_slope
Z = pd.read_csv(R / "size_summary.csv").set_index("format")
b = lambda col, i: B[(col, "mean")].iloc[i]
ex = lambda col: 100 * (np.exp(S.loc[col, "slope_per_year"]) - 1)

# (text in the abstract, number as written, computed value, decimals to round to)
CHECKS = [
    ("≈1,430 hours", 1430, D["hours (frames x 5 s)"], -1),
    ("35 children", 35, D["children"], 0),
    ("aged 5–36 months (min)", 5, np.floor(D["age_min_months"]), 0),
    ("aged 5–36 months (max)", 36, np.floor(D["age_max_months"]), 0),
    ("13.4M objects", 13.4, D["objects (body parts excluded)"] / 1e6, 1),
    ("precision .88", .88, V["without body parts", "precision"], 2),
    ("recall .81", .81, V["without body parts", "recall"], 2),
    ("object size 10.6% before 12 months", 10.6, b("size_pct", 0), 1),
    ("object size 7.9% after 24 months", 7.9, b("size_pct", 3), 1),
    ("−22% of the mean per year", -22, S.loc["size_pct", "pct_of_mean_per_year"], 0),
    ("objects per frame 12.1", 12.1, b("n_obj", 0), 1),
    ("objects per frame 14.2", 14.2, b("n_obj", 3), 1),
    ("categories per frame 9.7", 9.7, b("n_distinct", 0), 1),
    ("categories per frame 10.9", 10.9, b("n_distinct", 3), 1),
    ("cut off 58%", 58, 100 * b("truncated", 0), 0),
    ("cut off 52%", 52, 100 * b("truncated", 3), 0),
    ("scene depth +8% per year", 8, ex("log_scene"), 0),
    ("nearest object: n.s. (p >= .05)", 1, float(S.loc["log_nearest", "p"] >= .05), 0),
    ("two-thirds of frames with an object within 0.5 m", .67, S.loc["any_near05", "mean"], 2),
    ("within 0.5 m does not change: n.s.", 1, float(S.loc["any_near05", "p"] >= .05), 0),
    ("within category −4.9% per year", -4.9, 100 * Z.loc["all", "pooled_within_cat_pct"], 1),
    ("within category n.s.", 1, float(Z.loc["all", "pooled_p"] >= .05), 0),
    ("play 53%", 53, 100 * C["Activity", "playing", "<12 mo"], 0),
    ("play 41%", 41, 100 * C["Activity", "playing", "24+ mo"], 0),
    ("reading 6%", 6, 100 * C["Activity", "reading", "<12 mo"], 0),
    ("reading 13%", 13, 100 * C["Activity", "reading", "24+ mo"], 0),
    ("watching screens 3%", 3, 100 * C["Activity", "watching tv", "<12 mo"], 0),
    ("watching screens 16%", 16, 100 * C["Activity", "watching tv", "24+ mo"], 0),
    ("objects largest lying down (18%)", 18, A["lying down"], 0),
    ("being held (14%)", 14, A["being held"], 0),
    ("lying down / being held are the two largest", 1, float(set(A.nlargest(2).index) == {"lying down", "being held"}), 0),
    ("context explains < a quarter of the size change", 1, float(1 - G["size_pct", "+ activity + location"] / G["size_pct", "age only"] < .25), 0),
]
bad = 0
for txt, want, got, nd in CHECKS:
    ok = round(got, nd) == round(want, nd)
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'}  {txt:52s} written {want:<8g} computed {got:.4g}")
print(f"\n{len(CHECKS) - bad}/{len(CHECKS)} match")
sys.exit(bool(bad))
