#!/usr/bin/env python3
"""Fig 11: the three matrices the RDM tests correlate, side by side: real-world size difference, the DINOv3 RDM of
children's views, and the human RDM (THINGS odd-one-out). Categories sorted by THINGSplus size rating; each cell shown
as its rank within its own matrix (the tests are rank correlations). Also prints a 6-category excerpt of each matrix
(the worked example in the report). Category-level only. Needs data/private/ and the THINGS files of
realworld_size_human_sim.py.

  [RWS_SET=expanded|new] python analysis/realworld_size_fig11.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import realworld_size as W
from realworld_size_human_sim import human_rdm
from realworld_size_rdm_tests import mats

EXAMPLE = ["spoon", "cup", "pillow", "cat", "chair", "couch"]
TICKS = ["eraser", "spoon", "cup", "sock", "phone", "cat", "pillow", "chair", "refrigerator", "couch", "truck"]


def pair_ranks(M):
    n = len(M); a, b = np.triu_indices(n, 1)
    P = np.zeros((n, n)); P[a, b] = stats.rankdata(M[a, b]) / len(a)
    return P + P.T


def main():
    R, bx, K, SV = W._load_all(); cats = sorted(R.index)
    good, M = mats(R, bx, K, SV, np.ones(len(K), bool), np.ones(len(bx), bool), cats)
    HU = human_rdm(R, good)
    size = R.loc[good, "size"].to_numpy(); o = np.argsort(size, kind="stable")

    ex = [c for c in EXAMPLE if c in good]; ix = [good.index(c) for c in ex]
    print("size:", R.loc[ex, "size"].round(0).to_dict())
    for nm, X in (("DINOv3 RDM", M["D"]), ("|size difference|", M["SZ"]), ("human RDM", HU)):
        print(nm); print(pd.DataFrame(X[np.ix_(ix, ix)], index=ex, columns=ex).round(2).to_string())

    lab = [(i, c) for i, c in enumerate(np.array(good)[o]) if c in TICKS]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.9), constrained_layout=True)
    for ax, (t, X) in zip(axs, (("Real-world size difference\n|size_i − size_j|", M["SZ"]),
                                ("DINOv3 RDM\n(children's views)", M["D"]),
                                ("Human RDM\n(THINGS odd-one-out)", HU))):
        im = ax.imshow(pair_ranks(X)[np.ix_(o, o)], cmap="Blues_r", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(t, fontsize=11)
        ax.set_xticks([i for i, _ in lab], [c for _, c in lab], rotation=90, fontsize=7)
        ax.set_yticks([i for i, _ in lab], [c for _, c in lab], fontsize=7)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axs, shrink=.8)
    cb.set_label("pair's rank within its matrix (dark = most similar, light = most different)", fontsize=9)
    fig.text(.01, .01, f"{len(good)} categories, sorted by THINGSplus size rating (smallest top-left). All formats.",
             fontsize=8.5, color="#444")
    for ext in ("png", "pdf"):
        fig.savefig(W.FIG / f"fig11_matrices.{ext}", dpi=160)
    print("saved", W.FIG / "fig11_matrices.png")


if __name__ == "__main__":
    main()
