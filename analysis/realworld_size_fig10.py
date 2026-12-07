#!/usr/bin/env python3
"""Fig 10: what carries the RDM ~ real-world size relation: inanimate objects vs animals, and human similarity.
Reads results/realworld_size[_set]/rdm_animacy.csv and rdm_human.csv (realworld_size_rdm_animacy.py,
realworld_size_human_sim.py). Aggregates only.

  [RWS_SET=expanded|new] python analysis/realworld_size_fig10.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import realworld_size as W

A = pd.read_csv(W.RES / "rdm_animacy.csv"); H = pd.read_csv(W.RES / "rdm_human.csv")
A = A[A.slice == "all"]; H = H[H.slice == "all"]
star = lambda p: "p < .001" if p < .001 else f"p = {p:.2f}".replace("0.", ".")
fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.8))

ax = axs[0]
for i, (grp, col) in enumerate((("inanimate", "#1f4e99"), ("animals", "#c07a2b"))):
    q = A[A.group == grp].set_index("controls")
    for j, step in enumerate(("none", "visual size, distance, depiction")):
        r = q.loc[step]; x = j * 3 + i
        ax.bar(x, r.rho, color=col, alpha=1 if j else .55, width=.9)
        ax.text(x, r.rho + .01, star(r.p_perm), ha="center", fontsize=7.5)
ax.set_xticks([.5, 3.5], ["no controls", "controls: visual size,\ndistance, depiction"])
n_i, n_a = A[A.group == "inanimate"].categories.iloc[0], A[A.group == "animals"].categories.iloc[0]
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#1f4e99"), plt.Rectangle((0, 0), 1, 1, color="#c07a2b")],
          labels=[f"inanimate ({n_i} categories)", f"animals ({n_a})"], fontsize=8, loc="upper right")
ax.set_ylabel("Spearman ρ, RDM ~ |size difference|"); ax.set_title("Carried by inanimate objects")
ax.set_ylim(0, A.rho.max() * 1.15)
ax.axhline(0, color="#bbb", lw=.8)

ax = axs[1]
h = H.set_index("test")
items = [("DINOv3 ~ human", "DINOv3 ~ human", "#777777"),
         ("human ~ size difference", "human ~ size", "#777777"),
         ("DINOv3 ~ size difference", "DINOv3 ~ size", "#1f4e99"),
         ("DINOv3 ~ size | human", "DINOv3 ~ size | human", "#1f4e99"),
         ("DINOv3 ~ size | human + controls (+ depiction)", "DINOv3 ~ size | human + controls", "#1f4e99")]
for i, (k, lab, col) in enumerate(items):
    r = h.loc[k]; ax.bar(i, r.rho, color=col, width=.75); ax.text(i, r.rho + .01, star(r.p_perm), ha="center", fontsize=7.5)
ax.set_xticks(range(len(items)), [l for _, l, _ in items], fontsize=7.5, rotation=25, ha="right")
ax.set_ylim(0, H.rho.max() * 1.15); ax.set_ylabel("Spearman ρ")
ax.set_title("Size in DINOv3 is not what it shares with human similarity"); ax.axhline(0, color="#bbb", lw=.8)
fig.text(.5, -.12, "Human similarity: THINGS odd-one-out (Hebart et al., 2023). Controls: visual size, distance, animacy, domain, "
         "depiction. Permutation p (10,000 shuffles of category labels). All formats.", ha="center", fontsize=8, color="#666")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(W.FIG / f"fig10_animacy_human.{ext}", dpi=200, bbox_inches="tight")
print("saved", W.FIG / "fig10_animacy_human.png")
