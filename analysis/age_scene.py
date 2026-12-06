#!/usr/bin/env python3
"""How children's object experience changes with age (BabyView only). Ported from object-detection's dev_age_scene.py.

One camera throughout, so no field-of-view assumption enters the age effects (depth is scaled with the same focal
length for every frame, so relative changes in depth do not depend on it).
Per frame (0.2 Hz, body parts excluded): objects, distinct categories, people, share depicted, median object size
(share of the frame), share of objects cut off by the frame edge (within 1%), vertical position of objects (mean box
center, 0 = top), scene depth (median depth of the frame), nearest object depth, any object within 0.5 m (Depth Pro 2).
Image clutter (edge density, segments, Feature Congestion) on the clutter sample (up to 200 frames per child).
Context: BabyView's per-10-s-clip labels (Location, Activity; model-generated from video).
1 Age: child x age-month means (>= 50 frames); mixed model y ~ within-child age (years) + child-mean age, random
  intercept per child; slope per year and as % of the mean.
2 Context by age: share of frames per activity / location, by age bin (frames pooled within child, mean over children).
3 Does context explain the age change? Frame-level OLS with child fixed effects, y ~ age (+ activity + location),
  SE clustered by child; the age slope with and without context.
Input: data/private/frames.parquet, clutter.parquet (export/export_data.py)
Outputs: results/age_scene_slopes.csv, age_scene_bins.csv, context_by_age.csv, age_given_context.csv,
         scene_by_activity.csv, child_month_means.csv (pseudonymized child x month means)
  python analysis/age_scene.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "private"
RES = ROOT / "results"; RES.mkdir(exist_ok=True)
BINS = [(0, 12, "<12 mo"), (12, 18, "12-18 mo"), (18, 24, "18-24 mo"), (24, 48, "24+ mo")]
POSTURE = ["being held", "lying down", "sitting", "crawling", "walking"]


def frames():
    f = pd.read_parquet(DATA / "frames.parquet").rename(columns={"child": "unit"})
    f["depicted"] = f.n_depicted / f.n_obj; f["size_pct"] = 100 * f.median_area
    f["scene_d"] = f.scene_d.where(f.scene_d > 0).clip(upper=100)
    f["log_scene"], f["log_nearest"] = np.log(f.scene_d), np.log(f.nearest)
    f["age_y"] = f.age_months / 12
    return f


MEASURES = {"size_pct": "median object size (% of frame)", "n_obj": "objects per frame", "n_distinct": "categories per frame",
            "n_person": "people per frame", "depicted": "share of objects depicted", "truncated": "share cut off by frame edge",
            "mean_cy": "vertical position of objects (0 = top)", "log_scene": "log scene depth (m)",
            "log_nearest": "log nearest-object depth (m)", "any_near05": "frames with an object within 0.5 m"}


CM = []


def slopes(f, measures, min_frames=50, tag="all frames"):
    rows = []
    f = f.assign(month=np.floor(f.age_months))
    for col, lab in measures.items():
        g = f.dropna(subset=[col]).groupby(["unit", "month"]).agg(y=(col, "mean"), n=(col, "size"), age=("age_y", "mean")).reset_index()
        g = g[g.n >= min_frames]
        CM.append(g.assign(sample=tag, measure=col)[["sample", "measure", "unit", "month", "age", "n", "y"]])
        g["age_mean"] = g.groupby("unit").age.transform("mean"); g["age_w"] = g.age - g.age_mean
        m = smf.mixedlm("y ~ age_w + age_mean", g, groups=g.unit).fit(reml=True)
        b, se, p = m.params["age_w"], m.bse["age_w"], m.pvalues["age_w"]
        mean = g.y.mean()
        rows.append(dict(sample=tag, measure=col, label=lab, child_months=len(g), children=g.unit.nunique(), mean=mean,
                         slope_per_year=b, se=se, p=p, pct_of_mean_per_year=100 * b / mean if not col.startswith("log") else np.nan,
                         pct_change_per_year_log=100 * (np.exp(b) - 1) if col.startswith("log") else np.nan))
    return pd.DataFrame(rows)


def bins(f, cols):
    f = f.assign(bin=pd.cut(f.age_months, [b[0] for b in BINS] + [48], right=False, labels=[b[2] for b in BINS]))
    u = f.groupby(["unit", "bin"], observed=True)[cols].mean().reset_index()
    s = u.groupby("bin", observed=True)[cols].agg(["mean", "sem", "count"])
    return s


def main():
    f = frames()
    print(f"{len(f):,} BabyView frames, {f.unit.nunique()} children; context matched for {f.Activity.notna().mean():.1%}")
    S = slopes(f, MEASURES)
    try:
        cl = pd.read_parquet(DATA / "clutter.parquet").rename(columns={"child": "unit"}); cl["age_y"] = cl.age_months / 12
        S = pd.concat([S, slopes(cl, {"edge_density": "edge density", "n_segments": "image segments",
                                       "fc": "Feature Congestion"}, min_frames=10, tag="clutter sample")])
    except FileNotFoundError:
        pass
    S.to_csv(RES / "age_scene_slopes.csv", index=False)
    (pd.concat(CM).rename(columns={"unit": "child", "age": "age_years", "n": "frames", "y": "mean"})
       .to_csv(RES / "child_month_means.csv", index=False))
    print(S[["sample", "measure", "child_months", "mean", "slope_per_year", "p", "pct_of_mean_per_year", "pct_change_per_year_log"]].round(4).to_string(index=False))
    B = bins(f, list(MEASURES)); B.to_csv(RES / "age_scene_bins.csv"); print(B.xs("mean", axis=1, level=1).round(3).T.to_string())

    # 2 context by age
    f["bin"] = pd.cut(f.age_months, [b[0] for b in BINS] + [48], right=False, labels=[b[2] for b in BINS])
    rows = []
    for var in ("Activity", "Location"):
        x = f.dropna(subset=[var])
        sh = x.groupby(["unit", "bin"], observed=True)[var].value_counts(normalize=True).rename("share").reset_index()
        full = sh.pivot_table(index=["unit", "bin"], columns=var, values="share", fill_value=0).stack().rename("share").reset_index()
        m = full.groupby(["bin", var], observed=True).share.agg(["mean", "sem"]).reset_index().rename(columns={var: "level"})
        m.insert(0, "variable", var); rows.append(m)
    Cx = pd.concat(rows); Cx.to_csv(RES / "context_by_age.csv", index=False)
    top = Cx[(Cx.variable == "Activity") & Cx.level.isin(POSTURE + ["playing", "eating", "reading", "watching tv", "being held"])]
    print("\ncontext (share of frames) by age bin\n", top.pivot_table(index="level", columns="bin", values="mean", observed=True).round(3).to_string())
    loc = Cx[(Cx.variable == "Location")]
    print(loc.pivot_table(index="level", columns="bin", values="mean", observed=True).round(3).sort_values("<12 mo", ascending=False).head(8).to_string())

    # scene by activity (frames pooled within child, mean over children)
    acts = f.Activity.value_counts(); acts = acts[acts >= 5000].index
    sa = f[f.Activity.isin(acts)].groupby(["unit", "Activity"])[["size_pct", "log_scene", "log_nearest", "truncated", "n_obj"]].mean()
    sa = sa.groupby("Activity").agg(["mean", "sem", "count"]); sa.to_csv(RES / "scene_by_activity.csv")
    print("\nscene by activity\n", sa.xs("mean", axis=1, level=1).assign(scene_m=lambda d: np.exp(d.log_scene), nearest_m=lambda d: np.exp(d.log_nearest)).round(2).sort_values("size_pct").to_string())

    # 3 age effect with and without context (child fixed effects, clustered SE)
    rows = []
    x = f.dropna(subset=["Activity", "Location"]).copy()
    top_a = x.Activity.value_counts().index[:15]; top_l = x.Location.value_counts().index[:12]
    x["act"] = x.Activity.where(x.Activity.isin(top_a), "other"); x["loc"] = x.Location.where(x.Location.isin(top_l), "other")
    for col in ("size_pct", "log_scene", "log_nearest", "truncated", "n_obj", "mean_cy"):
        d = x.dropna(subset=[col])
        for nm, rhs in (("age only", "age_y + C(unit)"), ("+ activity", "age_y + C(act) + C(unit)"),
                        ("+ activity + location", "age_y + C(act) + C(loc) + C(unit)")):
            m = smf.ols(f"{col} ~ {rhs}", d).fit(cov_type="cluster", cov_kwds={"groups": d.unit.astype("category").cat.codes})
            rows.append(dict(measure=col, model=nm, frames=len(d), age_slope=m.params["age_y"], se=m.bse["age_y"], p=m.pvalues["age_y"]))
    A = pd.DataFrame(rows); A.to_csv(RES / "age_given_context.csv", index=False)
    print("\nage slope (per year) with and without context\n", A.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
