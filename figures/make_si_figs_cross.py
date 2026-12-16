"""Supplementary figure S4, cross-dataset development (run from the repo root):
    python figures/make_si_figs_cross.py  -> figures/figS4.pdf/.png"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from dev_cross import GAP, load  # noqa: E402
from diagnose import load_alex  # noqa: E402

from matplotlib import font_manager as _fm
for _f in (Path(__file__).resolve().parent / 'fonts').glob('*.ttf'):
    _fm.fontManager.addfont(str(_f))
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})
GREY, DARK, BLUE, LBLUE, ORANGE = "#b5b5b5", "#666666", "#f47230", "#f9c3a6", "#b5b5b5"
DSN = {"hoip": "HOIP\nHSE", "jarvis": "JARVIS\noptB88", "mp": "MP\nPBE", "alex": "Alex.\nPBE"}
DSC = {"hoip": "#666666", "jarvis": "#666666", "mp": "#666666", "alex": "#666666"}


def panel(ax, k):
    ax.text(-0.16, 1.04, k, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def main():
    warnings.simplefilter("ignore")
    Ds = {ds: load(ds) for ds in GAP}
    Ds["alex"] = load_alex()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.25], wspace=0.42))
    # a: within-formula median Spearman with the gap
    ax = axs[0]
    terms = [("p", r"$\langle p\rangle$", BLUE), ("BXB_mean", r"$\langle\angle$BXB$\rangle$", DARK),
             ("BX_offc", "off-centring", ORANGE)]
    x = np.arange(4)
    for j, (t, lab, c) in enumerate(terms):
        v = []
        for ds in Ds:
            D = Ds[ds]
            rr = [spearmanr(d[t], d.gap)[0] for _, d in D.groupby("formula")
                  if len(d) >= 3 and d[t].std() > 0 and d.gap.std() > 0]
            v.append(np.nanmedian(rr))
        ax.bar(x + (j - 1) * 0.26, v, 0.25, color=c, label=lab)
    ax.axhline(0, color=GREY, lw=0.5)
    ax.set_xticks(x, [DSN[d] for d in Ds], fontsize=6)
    ax.set_ylabel(r"median within-formula $\rho$ with $E_g$")
    ax.set_ylim(-1.05, 1.0)
    ax.legend(fontsize=5.5, loc="upper left", ncol=1)
    panel(ax, "a")
    # b: pre-registered final test (results/phase9/final_test.txt)
    ax = axs[1]
    laws = ["$\\langle p\\rangle$", "topo3", "geo2", "angle", "off-c.+\nangle"]
    hull = [-0.254, 0.109, 0.121, 0.191, 0.315]
    allr = [0.001, 0.325, 0.319, 0.149, 0.318]
    xx = np.arange(len(laws))
    ax.bar(xx - 0.19, hull, 0.36, color=DARK, label=r"$E_{\rm hull}\leq0.1$ eV (primary)")
    ax.bar(xx + 0.19, allr, 0.36, color=GREY, label="all structures")
    ax.axhline(0, color=GREY, lw=0.5)
    ax.set_xticks(xx, laws, fontsize=5.5)
    ax.set_ylabel(r"polymorph $R^2$, frozen coefficients")
    ax.set_ylim(-0.3, 0.5)
    ax.legend(fontsize=5.5, loc="upper left")
    panel(ax, "b")
    # c: leave-one-dataset-out over four datasets (results/phase10/channel_lodo.csv)
    ax = axs[2]
    R = pd.read_csv(ROOT / "results" / "phase10" / "channel_lodo.csv").set_index("terms")
    rows = [("p", r"$\langle p\rangle$"), ("BX_offc+BB_min", "geo2"), ("p+BX_offc+BB_min", "topo3"),
            ("BX_offc+BXB_mean", "off-c.+angle"),
            ("p+BX_offc+BXB_mean+cos_half", "topo + off-c.\n+ angle"),
            ("BX_offc+BXB_mean+cos_half+links_B", "off-c. + angle\n+ links")]
    mk = {"hoip": "o", "jarvis": "s", "mp": "^", "alex": "D"}
    for i, (t, lab) in enumerate(rows):
        r = R.loc[t]
        for ds in mk:
            ax.scatter(r[ds], i, marker=mk[ds], s=14, color=DSC[ds], lw=0, zorder=3,
                       label={"hoip": "HOIP", "jarvis": "JARVIS", "mp": "MP", "alex": "Alexandria"}[ds] if i == 0 else None)
        ax.plot([r[list(mk)].min(), r[list(mk)].max()], [i, i], color=GREY, lw=0.6, zorder=0)
    ax.set_yticks(range(len(rows)), [l for _, l in rows], fontsize=5.5)
    ax.invert_yaxis()
    ax.axvline(0, color=GREY, lw=0.5)
    ax.set_xlim(-0.25, 0.8)
    ax.set_xlabel(r"polymorph $R^2$, dataset held out")
    ax.legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=4, handletextpad=0.1, columnspacing=0.6)
    panel(ax, "c")
    fig.savefig(ROOT / "figures" / "figS4.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "figures" / "figS4.png", dpi=160, bbox_inches="tight")
    print("ok")


if __name__ == "__main__":
    main()
