"""Part I, Figures 1 and 2. Run scripts/letter_numbers.py first.

    python figures/letter/make_letter_figs.py
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]; DATA = REPO / "results" / "phase15" / "letter"
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from consensus_law import terms  # noqa: E402
for f in ("arial.ttf", "arialbd.ttf", "ariali.ttf"):
    if (Path("C:/Windows/Fonts") / f).exists(): font_manager.fontManager.addfont(f"C:/Windows/Fonts/{f}")
MM = 1 / 25.4; FULL = 180 * MM
FONT = {"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"} \
    if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else {}
plt.rcParams.update({**FONT,
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3, "axes.linewidth": .6,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#444444", "pdf.fonttype": 42, "legend.frameon": False})
OR, BL, G1, G2, LG, INK, GRID = "#f47230", "#257de0", "#8a8a8a", "#4a4a4a", "#c4c4c4", "#191919", "#e7e7e7"
rng = np.random.default_rng(0)


def panel(ax, k, x): ax.text(x, 1.04, k, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")


def save(fig, n):
    fig.savefig(OUT / f"{n}.pdf", bbox_inches="tight", pad_inches=.02); fig.savefig(OUT / f"{n}.png", dpi=220, bbox_inches="tight", pad_inches=.02)


def strip(ax, data, labels, cols, xlabel, lim):
    for i, (v, c) in enumerate(zip(data, cols)):
        ax.plot(v, i + .16 + rng.uniform(-.09, .09, len(v)), "o", ms=2, color=c, alpha=.45, mew=0)
        ax.errorbar(v.mean(), i - .14, xerr=v.std(ddof=1), fmt="o", ms=4, color=c, lw=1)
        ax.text(lim[1], i - .14, f"{v.mean():.2f}".replace("-", "\u2212"), ha="right", va="center", fontsize=6.3)
    ax.set_yticks(range(len(data)), labels); ax.set_ylim(len(data) - .5, -.5); ax.set_xlim(*lim); ax.axvline(0, color=GRID, lw=.6, zorder=0)
    ax.set_xlabel(xlabel); ax.tick_params(axis="y", length=0)


H = pd.concat([pd.read_json(REPO / f"results/phase{k}/results.jsonl", lines=True) for k in (4, 5)]); H = H[H.split == "group"].drop_duplicates(["method", "seed"])
D = pd.read_csv(DATA / "heldout.csv"); T, y, g = terms(); P = pd.read_csv(DATA / "lofo_predictions.csv"); K = pd.read_csv(DATA / "candidates_curve.csv")
fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, 58 * MM), gridspec_kw=dict(wspace=.62, width_ratios=[1, .95, 1.1]))
ms = [("gbm_chem", "Composition", LG), ("gbm_chem+geo", "+ geometry", G2), ("gbm_chem+ph", "+ PH", OR), ("cds", "Cycle model", OR)]
strip(a, [H[H.method == m].r2_poly.values for m, _, _ in ms], [l for _, l, _ in ms], [q for *_, q in ms], "Polymorph $R^2$ (10 splits)", (-.1, 1.1)); panel(a, "a", -.42)
q = T["<pers>_BH1"].values; cen = lambda v: v - pd.Series(v).groupby(g).transform("mean").values
x, z = cen(q), cen(y); s = (x @ z) / (x @ x)
b.scatter(x, z, s=4, color=OR, alpha=.35, lw=0, rasterized=True); xx = np.array([-.55, .6]); b.plot(xx, s * xx, color=INK, lw=1)
b.text(.98, .98, f"slope \u2212{abs(s):.2f} eV \u00c5$^{{-1}}$", transform=b.transAxes, ha="right", va="top", fontsize=6.3)
b.set_xlabel("Ring persistence, centred (\u00c5)"); b.set_ylabel("$E_g$, centred (eV)"); panel(b, "b", -.3)
ls = [("comp", "Composition", LG), ("geo1", "+ 1 geometric", G1), ("geo2", "+ 2 geometric", G2), ("geo3", "+ 3 geometric", G2), ("ring", "+ ring (Eq. 1)", OR), ("geo3+ring", "+ 3 geom. + ring", BL)]
F = D[D.split == "formula"]
strip(c, [F[F.law == l].r2_poly.values for l, *_ in ls], [t for _, t, _ in ls], [q for *_, q in ls], "Polymorph $R^2$ (50 fresh splits)", (-.1, .9)); panel(c, "c", -.5)
save(fig, "fig1")

fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, 60 * MM), gridspec_kw=dict(wspace=.4, width_ratios=[1.35, .9, 1]))
sp = [("formula", "Formula\n(50)"), ("halide", "Halide\n(4)"), ("metal", "Metal\n(3)"), ("cation", "Cation\n(16)")]
st = [("geo1", "Best 1 geometric term", G1, "s"), ("geo2", "Best 2 geometric terms", G2, "D"), ("ring", "Ring law, Eq. (1)", OR, "o")]
for j, (l, lab, col, mk) in enumerate(st):
    for i, (t, _) in enumerate(sp):
        v = D[(D.split == t) & (D.law == l)].r2_poly.values; xo = i + (j - 1) * .25
        a.plot(xo + rng.uniform(-.05, .05, len(v)), v, mk, ms=2, color=col, alpha=.4, mew=0)
        a.plot([xo - .1, xo + .1], [np.median(v)] * 2, color=col, lw=2, solid_capstyle="butt")
    a.plot([], [], mk, color=col, ms=4, label=lab)
a.axhline(0, color=GRID, lw=.6, zorder=0); a.annotate("F held out", (1.0, -.40), fontsize=5.8, va="center", ha="center"); a.annotate("butyl-\nammonium", (3.31, -.36), fontsize=5.8, va="center", ha="left", annotation_clip=False)
a.set_xticks(range(4), [t for _, t in sp]); a.tick_params(axis="x", length=0); a.set_xlim(-.5, 3.6); a.set_ylim(-.45, 1.0); a.set_ylabel("Polymorph $R^2$, unseen chemistry")
a.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handletextpad=.1, columnspacing=.7, borderaxespad=.1); a.text(-.17, 1.09, "a", transform=a.transAxes, fontsize=8, fontweight="bold", va="bottom")
S = P[P.groupby("formula").gap.transform("size") >= 4]; u = S.gap - S.groupby("formula").gap.transform("mean"); v = S.ring - S.groupby("formula").ring.transform("mean")
b.plot([-1.5, 1.3], [-1.5, 1.3], color=LG, lw=.8, zorder=0); b.scatter(u, v, s=4, color=OR, alpha=.35, lw=0, rasterized=True)
b.set_xlim(-1.6, 1.3); b.set_ylim(-1.6, 1.3); b.set_box_aspect(1); b.text(.04, .97, f"r = {np.corrcoef(u, v)[0, 1]:.2f}", transform=b.transAxes, va="top", fontsize=6.3)
b.set_xlabel("HSE06 deviation (eV)"); b.set_ylabel("Predicted deviation (eV)"); panel(b, "b", -.32)
for m, lab, col, mk, ls_ in [("random", "Random order", LG, "^", ":"), ("geo1", "Best 1 geometric term", G1, "s", "--"), ("geo2", "Best 2 geometric terms", G2, "D", "--"), ("ring", "Ring law, Eq. (1)", OR, "o", "-")]:
    c.plot(K.k, K[m], ls_, marker=mk, ms=3.2, color=col, lw=1.1, label=lab)
c.set_ylim(0, .72); c.set_xticks(range(1, 7)); c.set_xlabel("Candidates sent to HSE06"); c.set_ylabel("Excess over true lowest gap (eV)"); c.legend(loc="upper right", labelspacing=.25, handlelength=1.8, borderaxespad=0); panel(c, "c", -.26)
save(fig, "fig2")
