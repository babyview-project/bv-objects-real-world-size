#!/usr/bin/env python3
"""Is the RDM ~ real-world size relation carried by inanimate objects, as in adults (Konkle & Caramazza, 2013)?
(reviewer question, 2026-12-06). Same measure and permutation test as realworld_size_rdm_tests.py, restricted to
inanimate categories (THINGS-27 domain not animal) or to animals; controls: visual size, distance, domain (inanimate
only), depiction.

  [RWS_SET=expanded|new] python analysis/realworld_size_rdm_animacy.py
Output: results/realworld_size[_set]/rdm_animacy.csv
"""
import numpy as np
import pandas as pd

import realworld_size as W
from realworld_size_rdm_tests import mats, test

N_PERM = 10_000


def sub(M, ix):
    return {k: (v[np.ix_(ix, ix)] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in M.items()}


def main():
    rng = np.random.default_rng(0)
    R, bx, K, SV = W._load_all(); cats = sorted(R.index)
    rows = []
    for nm, km, bm in (("all", np.ones(len(K), bool), np.ones(len(bx), bool)), ("real", K.real.to_numpy(), bx.real.to_numpy())):
        good, M = mats(R, bx, K, SV, km, bm, cats)
        anim = R.loc[good, "animate"].to_numpy()
        for grp, ix in (("inanimate", np.where(~anim)[0]), ("animals", np.where(anim)[0])):
            if len(ix) < 8:
                continue
            m = sub(M, ix)
            for step, keys in (("none", []), ("visual size, distance, depiction", ["LA", "LD", "DEP"]),
                               ("+ domain", ["LA", "LD", "DEP", "DM"])):
                if grp == "animals" and step == "+ domain":
                    continue
                rho, p, _ = test(m, keys, N_PERM, rng)
                rows.append(dict(slice=nm, group=grp, categories=len(ix), controls=step, rho=rho, p_perm=p))
                print(f"{nm:4s} {grp:9s} {len(ix):3d} {step:34s} rho={rho:.3f} p={p:.4f}", flush=True)
    pd.DataFrame(rows).round(5).to_csv(W.RES / "rdm_animacy.csv", index=False)


if __name__ == "__main__":
    main()
