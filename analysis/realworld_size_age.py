#!/usr/bin/env python3
"""Why object distance looks flat with age (real-world size report). Ported from object-detection's
analysis/qwen-open-vocab/realworld_size_age.py, 2026-12-05; scene depth from data/private/frames.parquet.

The pooled within-child age effect on object distance is null (realworld_size.py claims), although whole-frame scene
depth grows with age. Three checks, BabyView, real main-set objects, within-child age (mixed model, random intercept per
child; per child-month medians of log10 distance; % change per year):
  1 scene depth (median of the whole depth map; depth run) and nearest object, per frame: the pipeline's age sensitivity
  2 object distance pooled over categories vs. within category (child x month x category medians, centered on the
    category mean, >= 5 boxes), overall and per size third; visual size the same way
  3 composition: within-child change in each category's share of boxes (% points per year), vs. its median distance
Per-child slopes for children followed >= 12 months (within-category distance, OLS over months with data, >= 6 months).

  4 per category: within-child slope of distance with age (child fixed effects; children with >= 3 months of the
    category; categories with >= 8 such children), median over categories with a bootstrap CI and a sign test

  python analysis/realworld_size_age.py
Outputs: results/realworld_size/age_diagnostics.csv, age_category_share.csv, age_by_category.csv,
         figures/realworld_size/fig8_age_diagnostics.png
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import realworld_size as W
import realworld_size_figures as FS

warnings.filterwarnings("ignore")
GC = {"small": "#8FB0DA", "medium": "#4A7BC0", "big": "#1B3D73"}
pc = lambda c: 100 * (10 ** (12 * c) - 1)


def fit(df, y):
    df = df.copy()
    df["age_c"] = df.month - df.groupby("unit").month.transform("mean")
    df["age_m"] = df.groupby("unit").month.transform("mean") - df.month.mean()
    f = smf.mixedlm(f"{y} ~ age_c + age_m", df, groups=df.unit).fit(reml=True)
    lo, hi = f.conf_int().loc["age_c"]
    return dict(pct_per_year=pc(f.params.age_c), lo=pc(lo), hi=pc(hi), p=f.pvalues.age_c, children=df.unit.nunique(), cells=len(df))


def main():
    R = W.ratings(); R["group"] = pd.qcut(R["size"], 3, labels=["small", "medium", "big"]).astype(str)
    b = W.load_boxes(); b["ld"] = np.log10(b.d); b["la"] = np.log10(b.area)
    b["group"] = b.cat.map(R.group); b["month"] = np.floor(b.age_months)
    r = b[b.real]
    rows = []
    S = pd.read_parquet(W.PRIV_BASE / "frames.parquet", columns=["child", "age_months", "scene_d", "nearest", "indoor"]).rename(columns={"child": "unit"})
    S = S.dropna(subset=["scene_d", "nearest"]); S["month"] = np.floor(S.age_months)
    us = S.groupby(["unit", "month"]).agg(scene=("scene_d", lambda v: np.log10(v).median()),
                                          nearest=("nearest", lambda v: np.log10(v).median()), n=("scene_d", "size")).reset_index()
    us = us[us.n >= 20]
    rows.append(dict(measure="scene depth (whole frame)", **fit(us, "scene")))
    rows.append(dict(measure="nearest object", **fit(us, "nearest")))
    up = r.groupby(["unit", "month"]).agg(y=("ld", "median"), n=("ld", "size")).reset_index(); up = up[up.n >= 20]
    rows.append(dict(measure="object distance, pooled over categories", **fit(up, "y")))
    uc = r.groupby(["unit", "month", "cat"]).agg(y=("ld", "median"), a=("la", "median"), n=("ld", "size")).reset_index()
    uc = uc[uc.n >= 5]
    uc["y"] -= uc.groupby("cat").y.transform("mean"); uc["a"] -= uc.groupby("cat").a.transform("mean"); uc["group"] = uc.cat.map(R.group)
    rows.append(dict(measure="object distance, within category", **fit(uc, "y")))
    for g in ("small", "medium", "big"):
        rows.append(dict(measure=f"object distance, within category, {g}", **fit(uc[uc.group == g], "y")))
    rows.append(dict(measure="visual size, within category", **fit(uc, "a")))
    fr = b.groupby(["unit", "month", "video_id", "frame_number"]).size().rename("n").reset_index()
    uf = fr.groupby(["unit", "month"]).agg(y=("n", lambda v: np.log10(v).mean()), k=("n", "size")).reset_index(); uf = uf[uf.k >= 20]
    rows.append(dict(measure=f"{W.SET}-set boxes per frame", **fit(uf, "y")))
    A = pd.DataFrame(rows); A.round(4).to_csv(W.RES / "age_diagnostics.csv", index=False)
    print(A.round(3).to_string(index=False))

    # composition
    cs = r.groupby(["unit", "month"]).cat.value_counts(normalize=True).rename("s").reset_index()
    tot = r.groupby(["unit", "month"]).size().rename("n").reset_index(); cs = cs.merge(tot); cs = cs[cs.n >= 200]
    full = cs.pivot_table(index=["unit", "month"], columns="cat", values="s", fill_value=0).reset_index()
    full["age_c"] = full.month - full.groupby("unit").month.transform("mean")
    T = pd.DataFrame([dict(cat=c, group=R.group[c], share_pct=100 * full[c].mean(),
                           change_pts_per_year=100 * 12 * np.polyfit(full.age_c, full[c], 1)[0], median_d=r[r.cat == c].d.median())
                      for c in R.index if c in full]).sort_values("change_pts_per_year")
    T.round(4).to_csv(W.RES / "age_category_share.csv", index=False)
    print("\nrho(median distance, share change) =", round(T[["median_d", "change_pts_per_year"]].corr("spearman").iloc[0, 1], 3))

    # per child (followed >= 12 months)
    span = r.groupby("unit").age_months.agg(lambda a: a.max() - a.min()); L = span[span >= 12].index
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4))
    ax = axs[0]
    for u in L:
        q = us[us.unit == u].sort_values("month")
        ax.plot(q.month, 10 ** q.scene, color=FS.MUTED, lw=.8, alpha=.6)
    m = us[us.unit.isin(L)].groupby("month").scene.agg(["mean", "size"]); m = m[m["size"] >= 5]
    ax.plot(m.index, 10 ** m["mean"], color=FS.DS_COLOR["bv"], lw=2.5)
    a0 = A.set_index("measure").loc["scene depth (whole frame)"]
    ax.set_title(f"Whole scene: deeper with age\n{a0.pct_per_year:+.1f}%/yr [{a0.lo:+.1f}, {a0.hi:+.1f}]")
    ax.set_xlabel("age (months)"); ax.set_ylabel("median scene depth (m)")
    ax = axs[1]
    slopes = []
    for u in L:
        q = uc[uc.unit == u].groupby("month").y.mean()
        if len(q) >= 6:
            ax.plot(q.index, 100 * (10 ** q.values - 1), color=FS.MUTED, lw=.8, alpha=.6)
            slopes.append(pc(np.polyfit(q.index, q.values, 1)[0]))
    m = uc[uc.unit.isin(L)].groupby(["unit", "month"]).y.mean().groupby("month").agg(["mean", "size"]); m = m[m["size"] >= 5]
    ax.plot(m.index, 100 * (10 ** m["mean"] - 1), color=FS.DS_COLOR["bv"], lw=2.5)
    ax.axhline(0, color=FS.BASELINE, lw=.8)
    a1 = A.set_index("measure").loc["object distance, within category"]
    cm = uc.groupby(["unit", "month"]).agg(y=("y", "mean"), k=("y", "size")).reset_index(); cm = fit(cm[cm.k >= 3], "y")
    rows.append(dict(measure="object distance, within category, child-month means (conservative)", **cm))
    ax.set_title(f"Same category: at most slightly farther\n{a1.pct_per_year:+.1f}%/yr [{a1.lo:+.1f}, {a1.hi:+.1f}]; child-month means "
                 f"{cm['pct_per_year']:+.1f} [{cm['lo']:+.1f}, {cm['hi']:+.1f}]\n{sum(s > 0 for s in slopes)} of {len(slopes)} children rise", fontsize=10)
    ax.set_xlabel("age (months)"); ax.set_ylabel("distance vs. category mean (%)")
    ax.set_ylim(-60, 80)
    ax = axs[2]
    for g in ("small", "medium", "big"):
        q = T[T.group == g]; ax.scatter(q.median_d, q.change_pts_per_year, s=22, color=GC[g], lw=0, label=g, alpha=.85)
    for c in ("curtain", "light", "plant", "chair", "table", "cup", "pillow", "phone"):
        q = T[T.cat == c]
        if len(q):
            ax.annotate(c, (q.median_d.iloc[0], q.change_pts_per_year.iloc[0]), xytext=(4, 2), textcoords="offset points", fontsize=7.5, color=FS.MUTED)
    ax.axhline(0, color=FS.BASELINE, lw=.8); ax.set_xscale("log")
    ax.set_xlabel("category median distance (m)"); ax.set_ylabel("change in share of boxes\n(% points per year)")
    ax.set_title("A few frequent, distant categories drop out\n(curtain, ceiling light, plant, chair)", fontsize=10)
    ax.legend(title="real-world size", fontsize=8, title_fontsize=8, loc="lower left")
    fig.text(.5, -.06, f"Gray lines = {len(L)} children followed ≥ 12 months (left; middle: children with ≥ 6 months of data); blue = mean over them (months with ≥ 5 children). "
             "Within-child effects: mixed model, all 35 children.\nPooled over categories, object distance shows no change "
             f"({A.set_index('measure').loc['object distance, pooled over categories'].pct_per_year:+.1f}%/yr). Right: across all categories the share change barely tracks distance "
             f"(Spearman {T[['median_d', 'change_pts_per_year']].corr('spearman').iloc[0, 1]:.2f}); the pooled median moves with a few frequent categories.",
             ha="center", fontsize=8, color=FS.MUTED)
    fig.tight_layout()
    FS.text_overlaps(fig, "fig8_age_diagnostics")
    FS.save(fig, "fig8_age_diagnostics")
    pd.DataFrame(rows).round(4).to_csv(W.RES / "age_diagnostics.csv", index=False)

    # 4 per category
    from scipy import stats
    uc2 = r.groupby(["unit", "month", "cat"]).agg(y=("ld", "median"), n=("ld", "size")).reset_index(); uc2 = uc2[uc2.n >= 5]
    out = []
    for c, q in uc2.groupby("cat"):
        q = q.copy(); q["x"] = q.month - q.groupby("unit").month.transform("mean"); q["yy"] = q.y - q.groupby("unit").y.transform("mean")
        q = q[q.groupby("unit").month.transform("nunique") >= 3]
        if q.unit.nunique() < 8:
            continue
        k = (q.x * q.yy).sum() / (q.x ** 2).sum()
        out.append(dict(cat=c, group=R.group[c], pct_per_year=pc(k), children=q.unit.nunique(), cells=len(q)))
    T4 = pd.DataFrame(out).sort_values("pct_per_year"); T4.round(3).to_csv(W.RES / "age_by_category.csv", index=False)
    rng = np.random.default_rng(0)
    for g in ("all", "small", "medium", "big"):
        v = (T4 if g == "all" else T4[T4.group == g]).pct_per_year.to_numpy()
        bs = [np.median(rng.choice(v, len(v))) for _ in range(5000)]
        print(f"per category, {g}: n={len(v)}, median {np.median(v):+.1f}%/yr [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}], "
              f"farther in {(v > 0).sum()}/{len(v)} (sign test p={stats.binomtest(int((v > 0).sum()), len(v)).pvalue:.2g})")


if __name__ == "__main__":
    main()
