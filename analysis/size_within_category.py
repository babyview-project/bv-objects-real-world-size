#!/usr/bin/env python3
"""Do the same objects look smaller as children grow, or do children see different objects?
Ported from object-detection's development_within_child.py (size_by_category).

Boxes of the main-set categories (data/included_categories_qwen_core.txt), area = share of the frame.
Per (child, month of age, category): median log area (>= 3 boxes).
  per category   mixed model log area ~ within-child age + child-mean age, random intercept + age slope per child
                 (random intercept only if that fails); child fixed-effects slope as a check; BH q over categories
  pooled         within-category slope: child x category means removed; OLS slope with SEs clustered by child,
                 and a mixed model with a random age slope per child
  overall        per child-month median log area, raw and with the category mix held at the overall mix
All formats, and real objects only.
Input: data/private/boxes_core.parquet (export/export_data.py)
Outputs: results/size_by_category.csv, results/size_summary.csv
  python analysis/size_within_category.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"; RES.mkdir(exist_ok=True)
DOM = pd.read_csv(DATA / "category_domains_things27.csv", index_col=0).domain.to_dict()


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty_like(q); out[o] = np.minimum(q, 1); return out


def mixed(df, y, extra=""):
    """y ~ aw + ab (+ extra), random intercept + aw slope per child; returns slope/yr, CI, p, model used."""
    d = df.dropna(subset=[y]).copy()
    sd = d[y].std(); d["_y"] = (d[y] - d[y].mean()) / sd
    f = "_y ~ aw + ab" + extra
    for re in ("~aw", None):
        try:
            m = smf.mixedlm(f, d, groups=d.unit, re_formula=re).fit(reml=True, method=["lbfgs", "powell"])
            if not m.converged and re is not None:
                continue
            b, se = m.params["aw"], m.bse["aw"]
            return dict(slope=b * sd, lo=(b - 1.96 * se) * sd, hi=(b + 1.96 * se) * sd, p=m.pvalues["aw"],
                        between=m.params["ab"] * sd, p_between=m.pvalues["ab"], re="slope" if re else "intercept",
                        n=len(d), children=d.unit.nunique())
        except Exception:
            continue
    return dict(slope=np.nan, n=len(d), children=d.unit.nunique(), re="failed")


def child_fe(df, y):
    """Within-child OLS slope (child-demeaned), SE clustered by child."""
    d = df.dropna(subset=[y])
    d = d[d.groupby("unit").unit.transform("size") >= 2]
    yy = d[y] - d.groupby("unit")[y].transform("mean"); x = d.age - d.groupby("unit").age.transform("mean")
    b = (x * yy).sum() / (x * x).sum(); e = yy - b * x
    g = (x * e).groupby(d.unit).sum(); G = len(g)
    se = np.sqrt((g ** 2).sum() * G / (G - 1)) / (x * x).sum()
    return b, se, 2 * stats.t.sf(abs(b / se), G - 1)


def add_age(df):
    mu = df.groupby("unit").age.transform("mean")
    df["aw"] = (df.age - mu) / 12; df["ab"] = (mu - df.age.mean()) / 12
    return df


def size_by_category():
    bx = pd.read_parquet(DATA / "private" / "boxes_core.parquet").rename(columns={"child": "unit"})
    MAIN = {l.strip() for l in open(DATA / "included_categories_qwen_core.txt") if l.strip()}
    bx = bx[bx.category.astype(str).isin(MAIN)]
    bx = bx[bx.area > 0].assign(la=lambda d: np.log(d.area))
    out, summ = [], []
    for fmt in ("all", "real"):
        b = bx if fmt == "all" else bx[bx.format == "real"]
        cm = b.groupby(["unit", "month", "category"]).agg(la=("la", "median"), n=("la", "size"), age=("age_months", "mean")).reset_index()
        cm = cm[cm.n >= 3]
        rows = []
        for c, g in cm.groupby("category"):
            g = g[g.groupby("unit").unit.transform("size") >= 2]
            if g.unit.nunique() < 5 or len(g) < 20:
                continue
            r = mixed(add_age(g.copy()), "la")
            b_, se_, p_ = child_fe(g, "la")
            rows.append(dict(format=fmt, category=c, domain=DOM.get(c, "other"), child_months=len(g), children=g.unit.nunique(),
                             boxes=int(g.n.sum()), pct_per_year=np.expm1(r["slope"]), lo=np.expm1(r.get("lo", np.nan)),
                             hi=np.expm1(r.get("hi", np.nan)), p=r.get("p", np.nan), re=r["re"],
                             fe_pct_per_year=np.expm1(b_ * 12), fe_p=p_))
        t = pd.DataFrame(rows); t["q"] = bh(t.p.fillna(1)); out.append(t)
        # pooled within-category slope: child x category means removed
        g = cm.copy(); g["cc"] = g.unit + "|" + g.category
        g = g[g.groupby("cc").cc.transform("size") >= 2]
        g["y"] = g.la - g.groupby("cc").la.transform("mean"); g["x"] = (g.age - g.groupby("cc").age.transform("mean")) / 12
        bfe = (g.x * g.y).sum() / (g.x ** 2).sum(); e = g.y - bfe * g.x; sc = (g.x * e).groupby(g.unit).sum(); G = len(sc)
        sefe = np.sqrt((sc ** 2).sum() * G / (G - 1)) / (g.x ** 2).sum()
        m = smf.mixedlm("y ~ x", g, groups=g.unit, re_formula="~x").fit(reml=True, method=["lbfgs", "powell"])
        # overall trend with and without changes in category mix
        wts = b.category.value_counts(normalize=True)
        raw = b.groupby(["unit", "month"]).agg(y=("la", "median"), age=("age_months", "mean"), n=("la", "size")).reset_index()
        cmw = cm.assign(w=cm.category.map(wts))
        fix = cmw.groupby(["unit", "month"]).apply(lambda d: np.average(d.la, weights=d.w)).rename("y_fix").reset_index()
        raw = add_age(raw.merge(fix, on=["unit", "month"])); raw = raw[raw.n >= 200]
        a, f_ = mixed(raw, "y"), mixed(raw, "y_fix")
        summ.append(dict(format=fmt, categories=len(t), share_decreasing=(t.pct_per_year < 0).mean(),
                         n_decr_q05=int(((t.q < .05) & (t.pct_per_year < 0)).sum()),
                         n_incr_q05=int(((t.q < .05) & (t.pct_per_year > 0)).sum()),
                         sign_test_p=stats.binomtest(int((t.pct_per_year < 0).sum()), len(t)).pvalue,
                         median_cat_pct_per_year=t.pct_per_year.median(),
                         pooled_within_cat_pct=np.expm1(bfe), pooled_lo=np.expm1(bfe - 1.96 * sefe),
                         pooled_hi=np.expm1(bfe + 1.96 * sefe), pooled_p=2 * stats.t.sf(abs(bfe / sefe), G - 1),
                         pooled_mixed_pct=np.expm1(m.params["x"]), pooled_mixed_p=m.pvalues["x"], pooled_mixed_converged=m.converged,
                         overall_median_pct=np.expm1(a["slope"]), overall_p=a["p"],
                         fixed_mix_pct=np.expm1(f_["slope"]), fixed_mix_p=f_["p"]))
    return pd.concat(out, ignore_index=True), pd.DataFrame(summ)


if __name__ == "__main__":
    T, U = size_by_category()
    T.to_csv(RES / "size_by_category.csv", index=False); U.to_csv(RES / "size_summary.csv", index=False)
    print(U.T.to_string())
