#!/usr/bin/env python3
"""DINOv3 RDM vs human similarity (THINGS odd-one-out), and real-world size beyond it (2026-12-06).

Human similarity: THINGS-data (Hebart et al., 2023, eLife; OSF f5rn6, data/spose_similarity.mat): predicted probability
that two concepts are chosen together in the triplet odd-one-out task, from the 66-dimension SPoSE embedding, 1854
concepts in THINGS order (= THINGSplus uniqueID order). Downloaded to /data2/j7yang/ext/things_behavior/.
Category value: mean similarity over the THINGS concepts the size rating uses (data/realworld_size_ratings*.csv,
things_concepts: the exact match, or the concepts mapped to a broad category); human RDM = 1 - similarity.
Tests (Spearman over category pairs; partial = controls' ranks regressed out of both; permutation p as
realworld_size_rdm_tests.py, 10,000 shuffles of the first RDM's category labels):
  DINOv3 ~ human; human ~ |size difference|; DINOv3 ~ size | human; DINOv3 ~ size | human + visual size, distance,
  animacy, domain, depiction.
Caveat: human similarity includes size knowledge (the SPoSE embedding has a large-size dimension), so "beyond human
similarity" is conservative.

  [RWS_SET=expanded|new] python analysis/realworld_size_human_sim.py
Output: results/realworld_size[_set]/rdm_human.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import stats

import realworld_size as W
from realworld_size_rdm_tests import mats

EXT = Path("/data2/j7yang/ext")
N_PERM = 10_000


def human_rdm(R, good):
    ids = list(pd.read_csv(EXT / "thingsplus" / "property-ratings.tsv", sep="\t").uniqueID)
    S = sio.loadmat(EXT / "things_behavior" / "spose_similarity.mat")["spose_sim"]
    assert S.shape == (len(ids), len(ids))
    ix = {c: i for i, c in enumerate(ids)}
    con = [[ix[c.strip()] for c in str(R.at[g, "things_concepts"]).split(",")] for g in good]
    H = np.array([[S[np.ix_(a, b)].mean() for b in con] for a in con])
    return 1 - H


def test(Y, X, covs, rng):
    n = len(Y); a, b = np.triu_indices(n, 1)
    x = stats.rankdata(X[a, b])
    Q = np.linalg.qr(np.column_stack([np.ones(len(a))] + [stats.rankdata(C[a, b]) for C in covs]))[0]
    xr = x - Q @ (Q.T @ x); xr /= np.linalg.norm(xr)
    rY = np.zeros((n, n)); rY[a, b] = stats.rankdata(Y[a, b]); rY = rY + rY.T
    def r(p=None):
        y = rY[a, b] if p is None else rY[p[a], p[b]]
        y = y - Q @ (Q.T @ y); return float(xr @ y / np.linalg.norm(y))
    obs = r(); null = np.array([r(rng.permutation(n)) for _ in range(N_PERM)])
    return obs, (np.sum(null >= obs) + 1) / (N_PERM + 1)


def main():
    rng = np.random.default_rng(0)
    R, bx, K, SV = W._load_all(); cats = sorted(R.index)
    rows = []
    for nm, km, bm in (("all", np.ones(len(K), bool), np.ones(len(bx), bool)), ("real", K.real.to_numpy(), bx.real.to_numpy())):
        good, M = mats(R, bx, K, SV, km, bm, cats)
        HU = human_rdm(R, good); ctl = [M[k] for k in ("LA", "LD", "AN", "DM", "DEP")]
        for lab, Y, X, cov in (("DINOv3 ~ human", M["D"], HU, []),
                               ("human ~ size difference", HU, M["SZ"], []),
                               ("DINOv3 ~ size difference", M["D"], M["SZ"], []),
                               ("DINOv3 ~ size | human", M["D"], M["SZ"], [HU]),
                               ("DINOv3 ~ size | controls (+ depiction)", M["D"], M["SZ"], ctl),
                               ("DINOv3 ~ size | human + controls (+ depiction)", M["D"], M["SZ"], [HU] + ctl),
                               ("human ~ size | controls (+ depiction)", HU, M["SZ"], ctl)):
            rho, p = test(Y, X, cov, rng)
            rows.append(dict(slice=nm, categories=len(good), test=lab, rho=rho, p_perm=p))
            print(f"{nm:5s} {len(good)} {lab:48s} rho={rho:.3f} p={p:.4f}", flush=True)
    pd.DataFrame(rows).round(5).to_csv(W.RES / "rdm_human.csv", index=False)


if __name__ == "__main__":
    main()
