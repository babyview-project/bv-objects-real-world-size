#!/usr/bin/env python3
"""Do small objects get closer with age? Decomposition for the expanded set (2026-12-06).

With 395 categories, real small objects were 8.5% closer per year (within children; with 150 categories the estimate
was -3.7%, not significant). This asks whether that is the same objects seen closer (manipulation, self-feeding,
drawing) or a change in which small objects are in view. Real objects of the small third of the expanded set
(data/private/expanded/small_boxes.parquet, export/export_small_hands.py), activity from frames.parquet.
Model: per child x month (x category / activity) median log distance ~ within-child age + child-mean age, random
intercept per child (as realworld_size.py); % change per year of the median.

  python analysis/realworld_size_small_age.py
Outputs: results/realworld_size_expanded/small_age.csv (age slope per subset),
         small_age_by_category.csv (per category, >= 8 children), small_age_share.csv (share of small views, younger vs
         older half of each child's recordings)
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import realworld_size as W

warnings.filterwarnings("ignore")
RES = W.ROOT / "results" / "realworld_size_expanded"
pc = lambda c: 100 * (10 ** (12 * c) - 1)


def slope(b, label, by=(), min_n=20):
    u = b.groupby(["child", "month", *by], observed=True).agg(ld=("ld", "median"), n=("ld", "size")).reset_index()
    u = u[u.n >= min_n]
    if u.child.nunique() < 8 or len(u) < 30:
        return None
    u["age_c"] = u.month - u.groupby("child").month.transform("mean")
    u["age_m"] = u.groupby("child").month.transform("mean") - u.month.mean()
    f = smf.mixedlm("ld ~ age_c + age_m" + "".join(f" + C({x})" for x in by), u, groups=u.child).fit(reml=True)
    lo, hi = f.conf_int().loc["age_c"]
    return dict(subset=label, pct_per_year=pc(f.params.age_c), lo=pc(lo), hi=pc(hi), p=f.pvalues.age_c,
                children=u.child.nunique(), cells=len(u), boxes=len(b), median_distance_m=b.distance_m.median())


def main():
    R = pd.read_csv(W.ROOT / "data" / "realworld_size_ratings_expanded.csv", index_col=0)
    s = pd.read_parquet(W.PRIV_BASE / "expanded" / "small_boxes.parquet")
    s = s[s.real].copy()
    F = pd.read_parquet(W.PRIV_BASE / "frames.parquet", columns=["video", "frame_number", "Activity"])
    s = s.merge(F, on=["video", "frame_number"], how="left")
    s["ld"] = np.log10(s.distance_m); s["month"] = np.floor(s.age_months)
    s["domain"] = s.category.map(R.domain)
    far = s.groupby("category").distance_m.median(); far = far[far > 1.5].index
    rows = [slope(s, "all small, real"), slope(s[s.category != "plant"], "without plant"),
            slope(s[~s.category.isin(far)], f"without the {len(far)} small categories usually > 1.5 m away ({', '.join(far)})"),
            slope(s[s.category.isin(R.index[R.main_set])], "main-set categories only"),
            slope(s[~s.category.isin(R.index[R.main_set])], "new categories only"),
            slope(s, "within category", by=("category",), min_n=5),
            slope(s, "within activity", by=("Activity",), min_n=10),
            slope(s, "within category and activity", by=("category", "Activity"), min_n=5),
            slope(s[s.hand], "a hand on the object", min_n=5), slope(s[~s.hand], "no hand on the object"),
            slope(s[~s.hand_any_in_frame], "no hand anywhere in the frame")]
    for a in ["eating", "playing", "reading", "watching tv", "exploring", "cooking", "cleaning"]:
        rows.append(slope(s[s.Activity == a], f"activity: {a}"))
    for d in ["food", "tool", "container", "clothing", "electronic device", "other"]:
        rows.append(slope(s[s.domain == d], f"domain: {d}"))
    T = pd.DataFrame([r for r in rows if r]); T.round(4).to_csv(RES / "small_age.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(T.round(3).to_string(index=False))

    rows = []
    for c, b in s.groupby("category"):
        r = slope(b, c, min_n=5)
        if r:
            rows.append(r | dict(domain=R.domain.get(c), size=R["size"].get(c), hand_share=b.hand.mean()))
    P = pd.DataFrame(rows).rename(columns={"subset": "category"}).sort_values("pct_per_year")
    P.round(4).to_csv(RES / "small_age_by_category.csv", index=False)
    print(f"\nper category ({len(P)}): median {P.pct_per_year.median():.1f}%/yr; significantly closer {int((P.hi < 0).sum())}, "
          f"farther {int((P.lo > 0).sum())}")

    s["older"] = s.age_months > s.groupby("child").age_months.transform("median")
    sh = s.groupby(["child", "older"]).category.value_counts(normalize=True).unstack(fill_value=0).groupby(level="older").mean().T
    sh.columns = ["younger", "older"]; sh["change_pts"] = 100 * (sh.older - sh.younger)
    sh["median_distance_m"] = s.groupby("category").distance_m.median()
    sh.sort_values("change_pts").round(4).to_csv(RES / "small_age_share.csv", index_label="category")
    for nm, col in (("hand on the object", s.hand), ("eating", s.Activity.eq("eating"))):
        x = s.assign(v=col).groupby(["child", "older"]).v.mean().unstack().mean()
        print(f"share {nm}: younger {x[False]:.3f}, older {x[True]:.3f}")
    print("median distance, hand on object vs not:", s.groupby("hand").distance_m.median().round(2).to_dict())


if __name__ == "__main__":
    main()
