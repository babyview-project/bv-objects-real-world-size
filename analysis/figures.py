#!/usr/bin/env python3
"""Figures from the result tables (results/*.csv); no frame-level data or images are read.

  fig1_age_changes        frame measures by age bin (mean over children +/- 1 SE), within-child slope per year
  fig2_context_by_age     share of frames per activity by age bin (+/- 1 SE)
  fig3_size_by_activity   median object size per activity (mean over children +/- 1 SE)
  fig4_context_explains   within-child age slope of object size and scene depth, with and without activity / location
  fig5_size_by_category   within-category change in object size per year (+/- 1 SE), pooled estimate
Error bars are +/- 1 SE throughout (over children; for categories, from the model's standard error).
  python analysis/figures.py
Outputs: figures/*.png, *.pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"; FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
BV = "#1F5CA8"                      # BabyView blue, as in the manuscript
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]   # fixed categorical order
MARKERS = ["o", "s", "^", "D", "v", "P"]
BINS = ["<12 mo", "12-18 mo", "18-24 mo", "24+ mo"]
BIN_LAB = ["<12", "12–18", "18–24", "24+"]
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans",
                     "pdf.fonttype": 42})


def style(ax):
    ax.yaxis.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=2)


def pfmt(p):
    return "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig); print(FIG / f"{name}.png")


# ---------------------------------------------------------------- 1 age changes
B = pd.read_csv(RES / "age_scene_bins.csv", header=[0, 1], index_col=0).loc[BINS]
S = pd.read_csv(RES / "age_scene_slopes.csv").set_index("measure")
PANELS = [("size_pct", "Median object size", "% of frame", 1, None),
          ("n_obj", "Objects per frame", "count", 1, None),
          ("n_distinct", "Categories per frame", "count", 1, None),
          ("truncated", "Cut off by the frame edge", "% of objects", 100, None),
          ("log_scene", "Scene depth", "m (geometric mean)", None, "exp"),
          ("log_nearest", "Nearest object", "m (geometric mean)", None, "exp"),
          ("any_near05", "Object within 0.5 m", "% of frames", 100, None),
          ("depicted", "Depictions", "% of objects", 100, None)]
fig, axs = plt.subplots(2, 4, figsize=(10, 4.8)); x = np.arange(4)
for ax, (col, title, unit, k, tr) in zip(axs.ravel(), PANELS):
    m, se = B[(col, "mean")].values, B[(col, "sem")].values
    if tr == "exp":
        y, lo, hi = np.exp(m), np.exp(m - se), np.exp(m + se)
    else:
        y, lo, hi = m * k, (m - se) * k, (m + se) * k
    ax.plot(x, y, color=BV, lw=1.2, zorder=2)
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=5, color=BV, mec="white", mew=.8, elinewidth=1.2, capsize=0, zorder=3)
    r = S.loc[col]
    if tr == "exp":
        eff = f"{100 * (np.exp(r.slope_per_year) - 1):+.1f}% per year"
    elif col in ("truncated", "any_near05", "depicted"):
        eff = f"{100 * r.slope_per_year:+.1f} points per year"
    else:
        eff = f"{r.slope_per_year:+.2f} per year ({r.pct_of_mean_per_year:+.0f}%)"
    sig = pfmt(r.p) if r.p < .05 else f"n.s. ({pfmt(r.p)})"
    ax.set_title(f"{title}\n", loc="left", fontsize=8.5, color=INK, fontweight="bold")
    ax.text(0, 1.02, f"{eff}, {sig}", transform=ax.transAxes, fontsize=7, color=MUTED, va="bottom")
    ax.set_xticks(x, BIN_LAB); ax.set_ylabel(unit, fontsize=7.5); ax.set_xlim(-.4, 3.4); style(ax)
    pad = (hi.max() - lo.min()) * .6; ax.set_ylim(lo.min() - pad, hi.max() + pad)
for ax in axs[1]:
    ax.set_xlabel("age (months)", fontsize=7.5)
n = B[("size_pct", "count")].astype(int).tolist()
fig.suptitle("How objects in children's views change with age", x=.01, ha="left", fontsize=10, fontweight="bold", y=1.02)
fig.text(.01, -.03, f"Mean over children ± 1 SE (children per age bin: {', '.join(map(str, n))}). Above each panel: within-child "
         "slope per year (mixed model over child-months, random intercept per child).", fontsize=7, color=MUTED)
fig.tight_layout(); save(fig, "fig1_age_changes")

# ---------------------------------------------------------------- 2 context by age
C = pd.read_csv(RES / "context_by_age.csv"); C = C[C.variable == "Activity"]
ACTS = ["playing", "eating", "reading", "watching tv", "being held", "lying down"]
fig, ax = plt.subplots(figsize=(5.2, 3.4)); ends = []
for i, a in enumerate(ACTS):
    d = C[C.level == a].set_index("bin").reindex(BINS)
    ax.errorbar(x, 100 * d["mean"], yerr=100 * d["sem"], color=SERIES[i], marker=MARKERS[i], ms=4.5, mec="white", mew=.6,
                lw=1.4, elinewidth=1, capsize=0, label=a)
    ends.append((100 * d["mean"].iloc[-1], a))
ends.sort(); pos = []
for yv, a in ends:                                        # at least 2.6 points apart
    yy = max(yv, pos[-1] + 2.6) if pos else yv; pos.append(yy)
    ax.text(3.15, yy, a, color=INK, fontsize=7, va="center")
ax.set_xticks(x, BIN_LAB); ax.set_xlim(-.3, 4.0); ax.set_xlabel("age (months)"); ax.set_ylabel("% of frames"); style(ax)
ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(.45, 1.16))
ax.set_title("Activities in view by age", loc="left", fontsize=9, fontweight="bold", pad=26)
fig.text(.01, -.04, "Share of frames per activity (model-generated label per 10-s clip); mean over children ± 1 SE.", fontsize=7, color=MUTED)
fig.tight_layout(); save(fig, "fig2_context_by_age")

# ---------------------------------------------------------------- 3 object size by activity
A = pd.read_csv(RES / "scene_by_activity.csv", header=[0, 1], index_col=0)
if ("size_pct", "sem") in A.columns:
    d = A["size_pct"].sort_values("mean")
    fig, ax = plt.subplots(figsize=(4.6, 0.22 * len(d) + 0.9)); y = np.arange(len(d))
    ax.errorbar(d["mean"], y, xerr=d["sem"], fmt="o", ms=5, color=BV, mec="white", mew=.8, elinewidth=1.2, capsize=0)
    ax.set_yticks(y, [f"{a} ({int(c)})" for a, c in zip(d.index, d["count"])], fontsize=7.5)
    ax.set_xlabel("median object size (% of frame)"); ax.xaxis.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.set_title("Object size by activity", loc="left", fontsize=9, fontweight="bold")
    fig.text(.01, -.02, "Mean over children ± 1 SE (children with frames in that activity in parentheses).",
             fontsize=7, color=MUTED)
    fig.tight_layout(); save(fig, "fig3_size_by_activity")

# ---------------------------------------------------------------- 4 does context explain the age change?
G = pd.read_csv(RES / "age_given_context.csv")
MODELS = ["age only", "+ activity", "+ activity + location"]
fig, axs = plt.subplots(1, 2, figsize=(7, 2.5))
for ax, (col, lab, tr) in zip(axs, [("size_pct", "Object size\n(points of % of frame per year)", None),
                                    ("log_scene", "Scene depth\n(% per year)", "exp")]):
    d = G[G.measure == col].set_index("model").loc[MODELS]
    b, se = d.age_slope.values, d.se.values
    if tr == "exp":
        v, lo, hi = 100 * np.expm1(b), 100 * np.expm1(b - se), 100 * np.expm1(b + se)
    else:
        v, lo, hi = b, b - se, b + se
    y = np.arange(3)[::-1]
    ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="o", ms=5, color=BV, mec="white", mew=.8, elinewidth=1.2, capsize=0)
    for yi, vi in zip(y, v):
        ax.text(vi, yi + .22, f"{vi:+.2f}" if tr is None else f"{vi:+.1f}%", ha="center", fontsize=7, color=INK)
    ax.axvline(0, color=MUTED, lw=.8); ax.set_yticks(y, MODELS); ax.set_ylim(-.6, 2.7)
    ax.set_title(lab, loc="left", fontsize=8, fontweight="bold"); ax.xaxis.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True)
    share = 1 - v[-1] / v[0]
    ax.text(1, -.32, f"context explains {share:.0%}", transform=ax.transAxes, ha="right", fontsize=7, color=MUTED)
axs[1].set_yticklabels([])
fig.suptitle("Age change in the view, with and without context", x=.01, ha="left", fontsize=9.5, fontweight="bold", y=1.0)
fig.text(.01, -.06, "Frame-level regression with child fixed effects; ± 1 SE clustered by child.", fontsize=7, color=MUTED)
fig.tight_layout(); save(fig, "fig4_context_explains")

# ---------------------------------------------------------------- 5 within-category size change
T = pd.read_csv(RES / "size_by_category.csv"); U = pd.read_csv(RES / "size_summary.csv").set_index("format")
t = T[T.format == "all"].copy()
t["v"], t["l"] = 100 * t.pct_per_year, np.log1p(t.pct_per_year)
t["se"] = (np.log1p(t.hi) - np.log1p(t.lo)) / 3.92
t["lo1"], t["hi1"] = 100 * np.expm1(t.l - t.se), 100 * np.expm1(t.l + t.se)
t = t.sort_values("v").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.2, 3.0)); x5 = np.arange(len(t))
ax.vlines(x5, t.lo1, t.hi1, color=BV, alpha=.35, lw=.8)
out = t.v.abs() > 58
ax.scatter(x5[~out], t.v[~out], s=9, color=BV, zorder=3, lw=0)
for sg, mk in ((1, "^"), (-1, "v")):                                                   # beyond the axis
    o = out & (np.sign(t.v) == sg)
    ax.scatter(x5[o], np.full(o.sum(), sg * 58), s=16, color=BV, zorder=3, lw=0, marker=mk)
beyond = ", ".join(f"{c} {v:+.0f}%" for c, v in t.loc[out, ["category", "v"]].values)
u = U.loc["all"]
ax.axhline(0, color=MUTED, lw=.8)
ax.axhline(100 * u.pooled_within_cat_pct, color=INK, lw=1, ls="--",
           label=f"pooled within category: {100 * u.pooled_within_cat_pct:+.1f}% per year, n.s. ({pfmt(u.pooled_p)})")
ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7, framealpha=1)
ax.set_xlim(-2, len(t) + 1); ax.set_xticks([]); ax.set_ylim(-60, 60)
ax.set_xlabel(f"categories, sorted ({len(t)}; {u.share_decreasing:.0%} shrink, {int(u.n_decr_q05)} reliably after BH correction)")
ax.set_ylabel("change in box area per year (%)"); style(ax)
ax.set_title("Do the same objects look smaller as children grow?", loc="left", fontsize=9, fontweight="bold")
fig.text(.01, -.04, "Within-child change per category (mixed model over child-months, random intercept and age slope per child), "
         "± 1 SE; long error bars are clipped at the axis.\nTriangles: estimates beyond the axis (" + beyond + "; 7–17 children each).", fontsize=7, color=MUTED)
fig.tight_layout(); save(fig, "fig5_size_by_category")
