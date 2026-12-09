#!/usr/bin/env python3
"""Each size-group effect of the abstract, tested in each child separately (abstract check, 2026-12-08).

Children: the 32 of rdm_tests_children.csv / rdm_animacy_children.csv (>= 30 categories with >= 20 boxes, all formats).
Objects: inanimate categories (THINGS-27 domain not animal), real objects only; size thirds of the 150 as everywhere.
Per child, as in claims (realworld_size.py), but within one child:
  distance big / small        ratio of medians of distance (m)
  area big / small            ratio of medians of box area (share of the frame)
  within 0.5 m small - big    difference in the share of boxes within 0.5 m
  area within 0.5 m big/small ratio of medians of area among boxes within 0.5 m (each group >= 20 such boxes)
95% CI: bootstrap over the child's videos (1,000 draws; video = resampling unit, boxes of a video kept together);
an effect "holds" in a child if the CI excludes no effect (ratio 1, difference 0).
Also, descriptively: share of each child's vehicle boxes (all formats) that are depictions.

  [RWS_SET=expanded|new] python analysis/realworld_size_children_effects.py
Output: results/realworld_size[_set]/children_effects.csv (one row per child, anonymous, random order)
"""
import numpy as np
import pandas as pd

import realworld_size as W

N_BOOT, MIN_CATS, MIN_BOXES, MIN_NEAR = 1_000, 30, 20, 20


def wmedian(v_sorted, w_sorted):
    """Median of sorted values v with integer weights w (per box); w is (draws, boxes)."""
    c = np.cumsum(w_sorted, axis=1); half = c[:, -1:] / 2
    return v_sorted[np.argmax(c >= half, axis=1)]


def child_effects(b, rng):
    vid = pd.factorize(b.video_id)[0]; nv = vid.max() + 1
    W_ = np.stack([np.bincount(rng.integers(0, nv, nv), minlength=nv) for _ in range(N_BOOT)])   # draws x videos
    W_ = np.vstack([np.ones(nv, int), W_])                                                        # row 0 = observed

    def med(mask, col):
        v = b[col].to_numpy()[mask]; o = np.argsort(v)
        return wmedian(v[o], W_[:, vid[mask][o]])

    def share(mask, cond):
        w = W_[:, vid[mask]]; return (w * cond[mask]).sum(1) / w.sum(1)

    g = b.group.to_numpy(); near = (b.d < .5).to_numpy()
    sm, bg = g == "small", g == "big"
    out = dict(dist=med(bg, "d") / med(sm, "d"), area=med(bg, "area") / med(sm, "area"),
               near_share=share(sm, near) - share(bg, near))
    if (sm & near).sum() >= MIN_NEAR and (bg & near).sum() >= MIN_NEAR:
        out["near_area"] = med(bg & near, "area") / med(sm & near, "area")
    null = dict(dist=1, area=1, near_share=0, near_area=1)
    r = dict(videos=nv)
    for k, v in out.items():
        lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
        r[k], r[k + "_lo"], r[k + "_hi"], r[k + "_holds"] = v[0], lo, hi, lo > null[k]
    r["small_near_area_pct"] = 100 * np.median(b.area[sm & near]) if (sm & near).sum() >= MIN_NEAR else np.nan
    return r


def main():
    rng = np.random.default_rng(0)
    R, bx, K, SV = W._load_all()
    n = K.groupby(["unit", "cat"]).n.sum()
    ncat = (n >= MIN_BOXES).groupby(level="unit").sum()
    units = sorted(ncat[ncat >= MIN_CATS].index)
    inan = R.index[~R.animate]; veh = R.index[R.domain == "vehicle"]
    b = bx[bx.real & bx.cat.isin(inan)].merge(R[["group"]], left_on="cat", right_index=True)
    rows = []
    for u in units:
        r = dict(categories=int(ncat[u]), **child_effects(b[b.unit == u], rng))
        v = bx[(bx.unit == u) & bx.cat.isin(veh)]
        r["vehicle_boxes"], r["vehicle_depicted"] = len(v), (1 - v.real.mean()) if len(v) else np.nan
        rows.append(r)
    C = pd.DataFrame(rows).sample(frac=1, random_state=0).reset_index(drop=True)   # row order not tied to child ids
    C.round(5).to_csv(W.RES / "children_effects.csv", index=False)

    print(f"children: {len(C)}")
    for k, lab in (("dist", "big farther than small (ratio)"), ("area", "big larger in frame than small (ratio)"),
                   ("near_share", "small more often within 0.5 m (difference)"),
                   ("near_area", "within 0.5 m, big larger in frame than small (ratio)")):
        c = C[k].dropna()
        print(f"{lab:52s} median {c.median():.3f} (range {c.min():.3f}-{c.max():.3f}); "
              f"right direction {int((c > (0 if k == 'near_share' else 1)).sum())}, CI excludes null "
              f"{int(C[k + '_holds'].sum())} of {len(c)}")
    s = C.small_near_area_pct.dropna()
    print(f"small objects within 0.5 m, % of frame: median over children {s.median():.2f} (range {s.min():.2f}-{s.max():.2f}); n {len(s)}")
    v = C[C.vehicle_boxes >= 20]
    print(f"vehicles depicted (children with >= 20 vehicle boxes, n {len(v)}): median {v.vehicle_depicted.median():.3f}, "
          f"range {v.vehicle_depicted.min():.3f}-{v.vehicle_depicted.max():.3f}, > 50% in {int((v.vehicle_depicted > .5).sum())}")


if __name__ == "__main__":
    main()
