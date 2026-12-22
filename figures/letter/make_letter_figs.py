"""Figures for the short paper on the topology + geometry (hybrid) polymorph band-gap law.

    python figures/letter/make_letter_figs.py

Reads results/phase6, phase7, phase9, phase15 of the public repository and writes
fig1..fig3 (pdf + png) next to this script (Part I of the README).
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent
for f in list((OUT / "fonts").glob("*.ttf")) + [Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")]:
    if f.exists():
        font_manager.fontManager.addfont(str(f))
FAM = "Arial" if any("Arial" in x.name for x in font_manager.fontManager.ttflist) else "DejaVu Sans"
MM = 1 / 25.4
FULL = 180 * MM
plt.rcParams.update({
    "font.family": FAM, "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.labelcolor": "#191919", "text.color": "#191919", "pdf.fonttype": 42, "legend.frameon": False,
})
# roles: hybrid law blue, ring persistence (topology alone) orange, geometry grey, black box green
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
INK, GREY, LGREY, GRID = "#191919", "#666666", "#b5b5b5", "#e7e7e7"
LAW_C = {"comp": LGREY, "geo": GREY, "topo1": ORANGE, "hybrid": BLUE, "gbm": GREEN}
LAW_L = {"comp": "Composition only", "geo": "Geometry law", "topo1": "Topology law",
         "hybrid": "Topology + geometry (hybrid)", "gbm": "Black-box GBM"}
LAW_M = {"comp": "o", "geo": "s", "topo1": "^", "hybrid": "D", "gbm": "P"}
MINUS = "\u2212"
RNG = np.random.default_rng(0)


def m(s):
    return str(s).replace("-", MINUS)


def panel(ax, k, x=-0.16, y=1.03):
    ax.text(x, y, k, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fmt_axis(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: m(f"{v:g}")))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: m(f"{v:g}")))


def fig_ladder(res):
    """Split ladder: polymorph R2 of the four linear laws under increasingly hard splits."""
    C6 = pd.read_csv(res / "phase6" / "confirm_law.csv")
    C15 = pd.read_csv(res / "phase15" / "confirm_law_cation.csv")
    splits = [("Formula\n(50 splits)", C6[C6.split == "group_fresh"], "mean"),
              ("Halide\n(4 folds)", C6[C6.split == "loo_X"], "median"),
              ("Metal\n(3 folds)", C6[C6.split == "loo_B"], "median"),
              ("Cation\n(16 folds)", C15[C15.split == "loco"], "mean"),
              ("Cation+halide\n(64 folds)", C15[C15.split == "loco_x"], "median")]
    laws = ["comp", "geo", "topo1", "hybrid"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 66 * MM), gridspec_kw=dict(width_ratios=[2.3, 1], wspace=0.32))
    xs = np.arange(len(splits))
    off = dict(zip(laws, np.linspace(-0.21, 0.21, len(laws))))
    for law in laws:
        v = [getattr(S[S.law == law].r2_poly, agg)() for _, S, agg in splits]
        a.plot(xs + off[law], v, ls="none", marker=LAW_M[law], ms=4.5, mfc=LAW_C[law], mec="white", mew=0.6,
               color=LAW_C[law], label=LAW_L[law], zorder=3)
    a.text(2, -0.085, "held out of fitting (coefficients refit on the rest of HOIP)", ha="center", va="bottom", fontsize=5.8, color=GREY)
    a.set_xticks(xs, [s[0] for s in splits])
    a.set_xlim(-0.5, len(splits) - 0.5)
    a.set_ylim(-0.1, 0.85)
    a.axhline(0, color=GRID, lw=0.6, zorder=0)
    a.set_ylabel("Polymorph $R^2$ (within-formula)")
    a.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.2, columnspacing=0.9, borderaxespad=0.2)
    fmt_axis(a)
    a.xaxis.set_major_formatter(matplotlib.ticker.NullFormatter())
    a.set_xticks(xs)
    a.set_xticklabels([s[0] for s in splits])
    a.tick_params(axis="x", length=0)
    panel(a, "a", x=-0.08, y=1.16)
    # b: paired difference hybrid - geometry per held-out cation
    L = C15[C15.split == "loco"].pivot(index="fold", columns="law", values="r2_poly")
    d = (L["hybrid"] - L["geo"]).sort_values()
    y = np.arange(len(d))
    b.axvline(0, color=GRID, lw=0.8)
    b.hlines(y, 0, d.values, color=[BLUE if v > 0 else LGREY for v in d.values], lw=1.6)
    b.plot(d.values, y, "o", ms=3.2, color=INK, mec="white", mew=0.4)
    b.set_yticks(y, [x.replace("CH3", "CH$_3$").replace("NH3", "NH$_3$").replace("NH2", "NH$_2$")
                     .replace("CH2", "CH$_2$").replace("C3H5N2", "C$_3$H$_5$N$_2$").replace("C3H6N2", "C$_3$H$_6$N$_2$")
                     .replace("NH4", "NH$_4$").replace(")3", ")$_3$").replace(")2", ")$_2$").replace(")4", ")$_4$")
                     for x in d.index], fontsize=5.6)
    b.set_xlabel("Hybrid $-$ geometry, polymorph $R^2$")
    b.text(0.98, 0.04, f"{(d > 0).sum()}/{len(d)} cations better\nmean +{d.mean():.3f}", transform=b.transAxes,
           ha="right", va="bottom", fontsize=6)
    b.tick_params(axis="y", length=0)
    b.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: m(f"{v:g}")))
    panel(b, "b", x=-0.62, y=1.16)
    save(fig, "fig2")


def fig_demo(res):
    """Demo: unseen-cation polymorph gap differences."""
    P = pd.read_csv(res / "phase15" / "demo_loco_predictions.csv")
    R = pd.read_csv(res / "phase15" / "demo_ranking.csv")
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 60 * MM), gridspec_kw=dict(width_ratios=[1, 1, 1.05], wspace=0.42))
    a, b, c = axs
    # a: centred predicted vs centred HSE (hybrid), unseen cation
    Q = P.copy()
    cnt = Q.groupby("formula").gap_hse.transform("size")
    Q = Q[cnt >= 2]
    yc = Q.gap_hse - Q.groupby("formula").gap_hse.transform("mean")
    pc = Q.pred_hybrid - Q.groupby("formula").pred_hybrid.transform("mean")
    a.plot([-1.3, 1.3], [-1.3, 1.3], color=GRID, lw=0.8, zorder=0)
    a.scatter(yc, pc, s=5, color=BLUE, alpha=0.45, lw=0)
    r2 = 1 - ((yc - pc) ** 2).sum() / (yc ** 2).sum()
    a.text(0.04, 0.96, f"Hybrid law, cation never seen\npolymorph $R^2$ = {r2:.2f}, n = {len(Q)}",
           transform=a.transAxes, va="top", fontsize=6)
    a.set_xlim(-1.3, 1.3); a.set_ylim(-1.3, 1.3)
    a.set_xlabel("HSE gap $-$ formula mean (eV)")
    a.set_ylabel("Predicted gap $-$ formula mean (eV)")
    fmt_axis(a)
    panel(a, "a", x=-0.3)
    # b: per-cation error of polymorph gap differences, geometry vs hybrid, GBM reference
    C = R.pivot_table(index="cation", columns="model", values="dgap_mae")
    C = C.sort_values("geo")
    for i, (cat, r) in enumerate(C.iterrows()):
        col = BLUE if r.hybrid < r.geo else LGREY
        b.plot([0, 1], [r.geo, r.hybrid], color=col, lw=0.9, alpha=0.9)
    b.plot(np.zeros(len(C)), C.geo, "s", ms=3, color=GREY, mec="white", mew=0.4)
    b.plot(np.ones(len(C)), C.hybrid, "D", ms=3, color=BLUE, mec="white", mew=0.4)
    b.plot(np.full(len(C), 1.75), C.gbm, "P", ms=3.4, color=GREEN, mec="white", mew=0.4)
    b.set_xticks([0, 1, 1.75], ["Geometry\nlaw", "Hybrid\nlaw", "Black-box\nGBM"])
    b.set_xlim(-0.35, 2.1)
    b.set_ylabel("Error of polymorph gap differences (eV)")
    nb = int((C.hybrid < C.geo).sum())
    b.text(0.5, 1.0, f"{nb}/{len(C)} unseen cations improved", transform=b.transAxes, ha="center", va="bottom", fontsize=6)
    b.tick_params(axis="x", length=0)
    fmt_axis(b)
    b.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["Geometry\nlaw", "Hybrid\nlaw", "Black-box\nGBM"]))
    panel(b, "b", x=-0.3)
    # c: worked example, MAPbI3 polymorphs with methylammonium held out
    E = P[(P.cation == "CH3NH3") & (P.formula == "CH3NH3-Pb-I")].sort_values("gap_hse").reset_index(drop=True)
    x = np.arange(len(E))
    c.plot(x, E.gap_hse, "-o", color=INK, ms=3.5, lw=1.0, label="HSE (reference)", zorder=3)
    c.plot(x, E.pred_hybrid, "--D", color=BLUE, ms=3.2, lw=0.9, label="Hybrid law")
    c.plot(x, E.pred_geo, ":s", color=GREY, ms=3.0, lw=0.9, label="Geometry law")
    c.plot(x, E.pred_comp, "-", color=LGREY, lw=0.9, label="Composition only")
    c.set_xticks(x, [f"P{i + 1}" for i in x])
    c.set_xlabel("MAPbI$_3$ polymorphs (sorted by HSE gap)")
    c.set_ylabel("Band gap (eV)")
    c.legend(loc="lower right", handlelength=2.2)
    c.text(0.03, 0.97, "MA$^+$ held out of training", transform=c.transAxes, ha="left", va="top", fontsize=6, color=GREY)
    fmt_axis(c)
    c.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"P{i + 1}" for i in x]))
    panel(c, "c", x=-0.3)
    save(fig, "fig3")


def fig_discovery(res, repo):
    """Discovery: PH adds structure information; the law's ring term tracks the gap within formulas."""
    R = pd.read_json(res / "phase4" / "results.jsonl", lines=True)
    R = R[R.split == "group"]
    sets = [("gbm_chem", "Composition"), ("gbm_chem+rdf", "+ RDF"), ("gbm_chem+geo", "+ geometry"),
            ("gbm_chem+ph", "+ persistent\nhomology"), ("gbm_chem+geo+ph", "+ geometry\n+ PH")]
    cols = [LGREY, LGREY, GREY, ORANGE, BLUE]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 58 * MM), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.35))
    for i, ((k, lab), c) in enumerate(zip(sets, cols)):
        v = R[R.method == k].r2_poly.values
        a.bar(i, v.mean(), width=0.62, color=c, edgecolor="white", lw=0)
        a.plot(i + RNG.uniform(-0.16, 0.16, len(v)), v, "o", ms=2.2, color=INK, alpha=0.55, mew=0)
        a.text(i, max(v.max(), 0) + 0.03, f"{v.mean():.2f}".replace("-", MINUS), ha="center", fontsize=6)
    a.set_xticks(range(len(sets)), [l for _, l in sets])
    a.set_ylim(-0.1, 1.0)
    a.axhline(0, color=GRID, lw=0.6)
    a.set_ylabel("Polymorph $R^2$ (gradient boosting,\n10 unseen-formula splits)")
    a.tick_params(axis="x", length=0)
    fmt_axis(a)
    a.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([l for _, l in sets]))
    panel(a, "a", x=-0.13)
    # b: within-formula Spearman of ring persistence vs HSE gap
    sys.path.insert(0, str(repo)); sys.path.insert(0, str(repo / "scripts"))
    from consensus_law import terms
    from scipy.stats import spearmanr
    T, y, g = terms()
    rho = []
    for f in np.unique(g):
        i = g == f
        if i.sum() >= 3 and np.ptp(T["<pers>_BH1"].values[i]) > 0:
            rho.append(spearmanr(T["<pers>_BH1"].values[i], y[i]).statistic)
    rho = np.array(rho)
    bins = np.linspace(-1, 1, 21)
    hn, _ = np.histogram(rho, bins)
    ctr = (bins[:-1] + bins[1:]) / 2
    b.bar(ctr, hn, width=0.095, color=[ORANGE if c < 0 else LGREY for c in ctr], lw=0)
    b.axvline(0, color=GREY, lw=0.7, ls="--")
    b.set_xlabel("Within-formula Spearman $\\rho$ (ring persistence vs HSE gap)")
    b.set_ylabel("Formulas")
    b.text(0.97, 0.97, f"{(rho < 0).mean() * 100:.0f}% of {len(rho)} formulas negative\nmedian $\\rho$ = {np.median(rho):.2f}".replace("-", MINUS),
           transform=b.transAxes, va="top", ha="right", fontsize=6)
    fmt_axis(b)
    panel(b, "b", x=-0.2)
    save(fig, "fig1")
    return rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(OUT.parents[1]))
    res = Path(ap.parse_args().repo) / "results"
    rho = fig_discovery(res, Path(ap.parse_args().repo))
    print("ring rho: n", len(rho), "neg", (rho < 0).mean(), "median", np.median(rho))
    fig_ladder(res)
    fig_demo(res)


if __name__ == "__main__":
    main()
