#!/usr/bin/env python3
"""RDM ~ real-world size: permutation tests, the depiction control, and each child (reviewer questions, 2026-12-06).

Measure (as realworld_size.py): RDM = cosine distance between z-scored DINOv3 category means; predictor = |size_i -
size_j| (continuous THINGSplus ratings, not big vs small); Spearman over category pairs, controls partialled out of both
(ranks): visual size |la_i - la_j|, distance |ld_i - ld_j|, animacy (same / different), semantic domain (same /
different), and here also depiction: |share depicted_i - share depicted_j| (Qwen's format label per box: real vs toy,
drawing, photo, screen).
Permutation test (partial Mantel): category labels of the RDM shuffled (rows and columns together), predictor and
controls fixed; p = (exceedances + 1) / (permutations + 1), one-sided (rho > 0). 10,000 permutations; 2,000 per child.

  [RWS_SET=expanded|new] python analysis/realworld_size_rdm_tests.py
Outputs: results/realworld_size[_set]/rdm_tests.csv (set level), rdm_tests_children.csv (per child, anonymous rows),
         figures/realworld_size[_set]/fig9_rdm_controls.{png,pdf}
"""
import numpy as np
import pandas as pd
from scipy import stats

import realworld_size as W

N_PERM, N_PERM_CHILD = 10_000, 2_000


def mats(R, bx, K, SV, km, bm, cats):
    good, M = W._mats(R, bx, K, SV, km, bm, cats)
    b = bx[bm & bx.cat.isin(good)]
    dep = (1 - bx[bx.cat.isin(good)].groupby("cat").real.mean()).reindex(good).to_numpy()   # all formats: format mix
    M["DEP"] = np.abs(dep[:, None] - dep[None, :])
    M["dep"] = dep
    return good, M


def prep(M, keys):
    """Ranked pair vectors: y = RDM ranks (as a matrix, to permute), x residual and projection for the controls."""
    n = len(M["D"]); a, b = np.triu_indices(n, 1)
    x = stats.rankdata(M["SZ"][a, b])
    Z = np.column_stack([np.ones(len(a))] + [stats.rankdata(M[k][a, b]) for k in keys])
    Q = np.linalg.qr(Z)[0]                                                       # orthonormal basis of the controls
    xr = x - Q @ (Q.T @ x); xr /= np.linalg.norm(xr)
    rD = np.zeros((n, n)); rD[a, b] = stats.rankdata(M["D"][a, b]); rD = rD + rD.T
    return a, b, Q, xr, rD


def rho_of(rD, a, b, Q, xr, perm=None):
    y = rD[a, b] if perm is None else rD[perm[a], perm[b]]
    y = y - Q @ (Q.T @ y)
    return float(xr @ y / np.linalg.norm(y))


def test(M, keys, n_perm, rng):
    a, b, Q, xr, rD = prep(M, keys)
    obs = rho_of(rD, a, b, Q, xr)
    null = np.array([rho_of(rD, a, b, Q, xr, rng.permutation(len(rD))) for _ in range(n_perm)])
    return obs, (np.sum(null >= obs) + 1) / (n_perm + 1), np.percentile(null, 97.5)


STEPS = [("none", []), ("+ visual size", ["LA"]), ("+ distance", ["LA", "LD"]), ("+ animacy", ["LA", "LD", "AN"]),
         ("+ domain", ["LA", "LD", "AN", "DM"]), ("+ depiction", ["LA", "LD", "AN", "DM", "DEP"])]


def main():
    rng = np.random.default_rng(0)
    R, bx, K, SV = W._load_all(); cats = sorted(R.index)
    T = np.ones(len(K), bool); Tb = np.ones(len(bx), bool)
    dep_all = 1 - bx.groupby("cat").real.mean()
    slices = {"all": (T, Tb), "real": (K.real.to_numpy(), bx.real.to_numpy())}
    keep = dep_all[dep_all <= .5].index                                          # drop categories seen mostly as depictions
    slices["all, categories <= 50% depicted"] = (K.cat.isin(keep).to_numpy(), bx.cat.isin(keep).to_numpy())
    rows = []
    for nm, (km, bm) in slices.items():
        good, M = mats(R, bx, K, SV, km, bm, cats)
        for step, keys in STEPS:
            obs, p, crit = test(M, keys, N_PERM, rng)
            rows.append(dict(slice=nm, categories=len(good), controls=step, rho=obs, p_perm=p, null_97_5=crit))
            print(f"{nm:32s} {len(good):3d} {step:14s} rho={obs:.3f} p={p:.4f} (null 97.5% {crit:.3f})", flush=True)
    S = pd.DataFrame(rows); S.round(5).to_csv(W.RES / "rdm_tests.csv", index=False)

    rows = []
    for i, unit in enumerate(sorted(K.unit.unique())):
        good, M = mats(R, bx, K, SV, (K.unit == unit).to_numpy(), (bx.unit == unit).to_numpy(), cats)
        if len(good) < 30:
            continue
        r0, p0, _ = test(M, [], N_PERM_CHILD, rng)
        r1, p1, _ = test(M, ["LA", "LD", "AN", "DM"], N_PERM_CHILD, rng)
        r2, p2, _ = test(M, ["LA", "LD", "AN", "DM", "DEP"], N_PERM_CHILD, rng)
        rows.append(dict(categories=len(good), rho=r0, p=p0, rho_controls=r1, p_controls=p1, rho_controls_dep=r2, p_controls_dep=p2))
    C = pd.DataFrame(rows).sample(frac=1, random_state=0).reset_index(drop=True)   # row order not tied to child ids
    C.round(5).to_csv(W.RES / "rdm_tests_children.csv", index=False)
    for c in ("p", "p_controls", "p_controls_dep"):
        print(f"children with {c} < .05: {int((C[c] < .05).sum())} of {len(C)}")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
    for nm, col in (("all", "#1f4e99"), ("real", "#6a8fcf"), ("all, categories <= 50% depicted", "#999999")):
        q = S[S.slice == nm]
        axs[0].plot(range(len(q)), q.rho, "-o", color=col, label=f"{nm} ({q.categories.iloc[0]} categories)")
        axs[0].plot(range(len(q)), q.null_97_5, ":", color=col, lw=1)
    axs[0].set_xticks(range(len(STEPS)), [s for s, _ in STEPS], rotation=20, ha="right"); axs[0].axhline(0, color="#bbb", lw=.8)
    axs[0].set_ylabel("Spearman ρ, RDM ~ |size difference|\n(controls partialled, cumulative)")
    axs[0].set_title("Size effect as controls are added"); axs[0].legend(fontsize=7.5, loc="upper right")
    for i, (c, lab) in enumerate((("rho", "no controls"), ("rho_controls", "controls"), ("rho_controls_dep", "+ depiction"))):
        pc = {"rho": "p", "rho_controls": "p_controls", "rho_controls_dep": "p_controls_dep"}[c]
        x = i + rng.uniform(-.15, .15, len(C))
        axs[1].scatter(x, C[c], s=14, c=np.where(C[pc] < .05, "#1f4e99", "#bbbbbb"), lw=0)
        axs[1].text(i, C[c].max() + .03, f"{int((C[pc] < .05).sum())}/{len(C)}", ha="center", fontsize=8)
    axs[1].set_ylim(min(0, C.rho_controls_dep.min()) - .02, C.rho.max() + .08)
    axs[1].axhline(0, color="#bbb", lw=.8); axs[1].set_xticks(range(3), ["no controls", "controls", "+ depiction"])
    axs[1].set_title("Each child (blue: permutation p < .05)"); axs[1].set_ylabel("Spearman ρ, one child's RDM")
    fig.text(.5, -.04, "Dotted: 97.5th percentile of the permutation null (category labels shuffled, 10,000 permutations). "
             "Controls: visual size, distance, animacy, domain.", ha="center", fontsize=8, color="#666")
    fig.tight_layout(); W.FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(W.FIG / f"fig9_rdm_controls.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
