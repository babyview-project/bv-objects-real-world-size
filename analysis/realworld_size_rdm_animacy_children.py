#!/usr/bin/env python3
"""RDM ~ real-world size among inanimate categories, in each child separately (abstract check, 2026-12-08).

Same measure and permutation test as realworld_size_rdm_tests.py / realworld_size_rdm_animacy.py. Each child's RDM is
built from that child's categories (all formats, >= 20 boxes each; children with >= 30 categories, as in
rdm_tests_children.csv), then restricted to inanimate categories (THINGS-27 domain not animal), as the set-level
animacy test does. Controls: visual size, distance, domain (the abstract's list), then + depiction.
Also the set-level inanimate test with visual size, distance and domain but no depiction (10,000 permutations).

  [RWS_SET=expanded|new] python analysis/realworld_size_rdm_animacy_children.py
Outputs: results/realworld_size[_set]/rdm_animacy_children.csv (per child, anonymous rows, random order),
         results/realworld_size[_set]/rdm_animacy_nodep.csv (set level)
"""
import numpy as np
import pandas as pd

import realworld_size as W
from realworld_size_rdm_animacy import sub
from realworld_size_rdm_tests import mats, test

N_PERM, N_PERM_CHILD = 10_000, 2_000
STEPS = (("none", []), ("visual size, distance, domain", ["LA", "LD", "DM"]),
         ("+ depiction", ["LA", "LD", "DM", "DEP"]))


def main():
    rng = np.random.default_rng(0)
    R, bx, K, SV = W._load_all(); cats = sorted(R.index)

    rows = []                                                                    # set level, no depiction control
    for nm, km, bm in (("all", np.ones(len(K), bool), np.ones(len(bx), bool)), ("real", K.real.to_numpy(), bx.real.to_numpy())):
        good, M = mats(R, bx, K, SV, km, bm, cats)
        ix = np.where(~R.loc[good, "animate"].to_numpy())[0]
        rho, p, _ = test(sub(M, ix), ["LA", "LD", "DM"], N_PERM, rng)
        rows.append(dict(slice=nm, group="inanimate", categories=len(ix), controls="visual size, distance, domain", rho=rho, p_perm=p))
        print(f"set {nm:4s} inanimate {len(ix)} visual size, distance, domain rho={rho:.3f} p={p:.4f}", flush=True)
    pd.DataFrame(rows).round(5).to_csv(W.RES / "rdm_animacy_nodep.csv", index=False)

    rows = []
    for unit in sorted(K.unit.unique()):
        good, M = mats(R, bx, K, SV, (K.unit == unit).to_numpy(), (bx.unit == unit).to_numpy(), cats)
        if len(good) < 30:
            continue
        ix = np.where(~R.loc[good, "animate"].to_numpy())[0]
        m = sub(M, ix); r = dict(categories=len(good), inanimate=len(ix))
        for step, keys in STEPS:
            rho, p, _ = test(m, keys, N_PERM_CHILD, rng)
            k = {"none": "", "visual size, distance, domain": "_controls", "+ depiction": "_controls_dep"}[step]
            r["rho" + k], r["p" + k] = rho, p
        rows.append(r)
    C = pd.DataFrame(rows).sample(frac=1, random_state=0).reset_index(drop=True)   # row order not tied to child ids
    C.round(5).to_csv(W.RES / "rdm_animacy_children.csv", index=False)
    print(f"\nchildren: {len(C)}; inanimate categories per child {C.inanimate.min()}-{C.inanimate.max()}")
    for k in ("", "_controls", "_controls_dep"):
        v = C["rho" + k]
        print(f"rho{k:14s} mean {v.mean():.3f} [{v.mean() - 1.96 * v.sem():.3f}, {v.mean() + 1.96 * v.sem():.3f}]; "
              f"positive {int((v > 0).sum())}; p < .05 {int((C['p' + k] < .05).sum())} of {len(C)}")


if __name__ == "__main__":
    main()
