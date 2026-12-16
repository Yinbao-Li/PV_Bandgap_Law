"""Supplementary figures S1-S3 (HOIP development set; run from the repo root):
    python figures/make_si_figs_hoip.py  -> figures/figS1..S3.pdf/.png"""
import json
import sys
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
OUT = ROOT / "figures"
RES = ROOT / "results"
from matplotlib import font_manager as _fm
for _f in (Path(__file__).resolve().parent / 'fonts').glob('*.ttf'):
    _fm.fontManager.addfont(str(_f))
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})
GREY, DARK, BLUE, LBLUE = "#b5b5b5", "#666666", "#f47230", "#f9c3a6"


def jl(p):
    return pd.DataFrame([json.loads(s) for s in open(p) if s.strip()])


def panel(ax, k):
    ax.text(-0.16, 1.04, k, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def strip(ax, data, labels, colors):
    rng = np.random.default_rng(0)
    for i, (v, c) in enumerate(zip(data, colors)):
        v = np.asarray(v)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=6, color=c, alpha=0.55, lw=0, zorder=2)
        ax.errorbar(i + 0.28, v.mean(), yerr=v.std(), fmt="o", ms=3.5, color=c if c != GREY else DARK,
                    capsize=1.5, lw=0.8, zorder=3)
    ax.set_xticks(range(len(labels)), labels)


def fig2():
    r = pd.concat([jl(RES / "phase4" / "results.jsonl"), jl(RES / "phase5" / "results.jsonl"),
                   jl(RES / "phase6" / "grid.jsonl")], ignore_index=True)
    g = r[r.split == "group"].drop_duplicates(["method", "seed"], keep="last")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.45, 1]})
    m = [("gbm_chem", "chem"), ("gbm_chem+rdf", "+RDF"), ("gbm_chem+geo", "+geometry"), ("gbm_chem+ph", "+PH"),
         ("gbm_chem+geo+ph", "+geom.\n+PH"), ("ctf", "cycle\nTransf."), ("cds", "cycle\nDeepSets")]
    data = [g[g.method == k].sort_values("seed").r2_poly.values for k, _ in m]
    cols = [GREY, GREY, GREY, BLUE, BLUE, LBLUE, BLUE]
    strip(a, data, [l for _, l in m], cols)
    a.axhline(0, color=GREY, lw=0.5, ls=":")
    a.set_ylabel("Polymorph $R^2$ (formula-held-out)")
    a.set_ylim(-0.15, 1.0)
    panel(a, "a")
    lad = [("add_nc", "separable"), ("add", "+composition\ndependence"), ("add_pair", "+pair\ncoupling"),
           ("cds", "non-additive")]
    piv = g[g.method.isin([k for k, _ in lad])].pivot(index="seed", columns="method", values="r2_poly")[
        [k for k, _ in lad]]
    for _, row in piv.iterrows():
        b.plot(range(4), row.values, color=GREY, lw=0.5, alpha=0.6)
    b.plot(range(4), piv.mean().values, "o-", color=BLUE, lw=1.4, ms=4)
    for i, v in enumerate(piv.mean().values):
        b.text(i, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, color=BLUE)
    b.set_xticks(range(4), [l for _, l in lad])
    b.set_xlim(-0.4, 3.4)
    b.set_ylabel("Polymorph $R^2$")
    panel(b, "b")
    fig.tight_layout()
    fig.savefig(OUT / "figS1.pdf"); fig.savefig(OUT / "figS1.png", dpi=160)


def fig3():
    from consensus_law import terms
    T, y, f = terms()
    geo = pd.read_csv(ROOT / "data" / "processed" / "hoip_geo.csv")
    d = pd.DataFrame({"p": T["<pers>_BH1"].values, "gap": y, "f": f, "ang": geo.BXB_mean.values})
    for c in ("p", "gap", "ang"):
        d[c + "_c"] = d[c] - d.groupby("f")[c].transform("mean")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.1]})
    sc = a.scatter(d.p_c, d.gap_c, c=d.ang_c, cmap="coolwarm", s=5, lw=0, alpha=0.9, vmin=-12, vmax=12)
    k = np.polyfit(d.p_c, d.gap_c, 1)
    xs = np.linspace(d.p_c.quantile(0.01), d.p_c.quantile(0.99), 2)
    a.plot(xs, np.polyval(k, xs), color=DARK, lw=1)
    a.set_xlabel(r"$\langle p\rangle_{\mathrm{B\!-\!X\!-\!B}}$ $-$ formula mean (Å)")
    a.set_ylabel("$E_g$ $-$ formula mean (eV)")
    a.text(0.97, 0.95, f"slope {k[0]:.2f} eV/Å\nSpearman {spearmanr(d.p_c, d.gap_c)[0]:.2f}".replace("-", "\u2212"),
           transform=a.transAxes, ha="right", va="top", fontsize=6.5)
    cb = fig.colorbar(sc, ax=a, fraction=0.05, pad=0.02)
    cb.set_label("mean B–X–B angle\n$-$ formula mean (°)", fontsize=6)
    cb.ax.tick_params(labelsize=6)
    panel(a, "a")
    pm = pd.read_csv(RES / "phase6" / "pers_meaning.csv")
    names = {"BXB_mean": "mean B–X–B angle", "BB_min": "min B–B distance", "BXB_min": "min B–X–B angle",
             "gap": "band gap $E_g$", "NX_min": "min N···X", "NX_mean": "mean N···X", "HX_min": "min H···X",
             "BX_max": "max B–X", "XBX_dev": "X–B–X distortion", "BX_mean": "mean B–X",
             "BX_offc": "B off-centring"}
    pm = pm[pm.quantity.isin(names)].sort_values("within_formula_median")
    cols = [BLUE if q == "gap" else GREY for q in pm.quantity]
    b.barh(range(len(pm)), pm.within_formula_median, color=cols, height=0.65)
    b.set_yticks(range(len(pm)), [names[q] for q in pm.quantity])
    b.axvline(0, color=DARK, lw=0.6)
    for i, v in enumerate(pm.within_formula_median):
        b.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:.2f}".replace("-", "\u2212"), va="center", ha="left" if v >= 0 else "right",
               fontsize=6)
    b.set_xlim(-0.85, 0.95)
    b.set_xlabel(r"Spearman with $\langle p\rangle$ within formulas (median of 141)")
    panel(b, "b")
    fig.tight_layout()
    fig.savefig(OUT / "figS2.pdf"); fig.savefig(OUT / "figS2.png", dpi=160)


def fig4():
    c = pd.read_csv(RES / "phase6" / "confirm_law.csv")
    laws = [("comp", "compo-\nsition"), ("geo", "geometry\nA"), ("geo_angle_BB", "geometry\nB"),
            ("topo1", "topology\n" + r"$\langle p\rangle$"), ("hybrid", "hybrid")]
    fr = c[c.split == "group_fresh"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.1, 1]})
    strip(a, [fr[fr.law == k].r2_poly.values for k, _ in laws], [l for _, l in laws],
          [GREY, GREY, GREY, BLUE, LBLUE])
    a.axhline(0, color=GREY, lw=0.5, ls=":")
    a.set_ylabel("Polymorph $R^2$ (50 fresh splits)")
    panel(a, "a")
    lo = c[c.split.str.startswith("loo")].copy()
    lo["fam"] = lo.split.str[-1] + "=" + lo.seed.astype(str)
    order = ["X=Cl", "X=Br", "X=I", "B=Ge", "B=Sn", "B=Pb", "X=F"]
    for k, lab, col, mk in (("geo", "geometry A", GREY, "s"), ("geo_angle_BB", "geometry B", GREY, "^"),
                            ("topo1", r"topology $\langle p\rangle$", BLUE, "o"), ("hybrid", "hybrid", LBLUE, "D")):
        v = lo[lo.law == k].set_index("fam").r2_poly.reindex(order)
        b.scatter(range(len(order)), v.clip(lower=-0.6), marker=mk, s=16, color=col, label=lab,
                  facecolors=col if k in ("topo1", "hybrid") else "none", lw=0.8, zorder=3)
    b.axhline(0, color=GREY, lw=0.5, ls=":")
    b.set_xticks(range(len(order)), ["held-out\n" + o.replace("=", " = ") for o in order], fontsize=6)
    b.set_ylim(-0.65, 0.85)
    b.set_ylabel("Polymorph $R^2$")
    b.legend(loc="lower left", fontsize=6, ncol=2)
    panel(b, "b")
    fig.tight_layout()
    fig.savefig(OUT / "figS3.pdf"); fig.savefig(OUT / "figS3.png", dpi=160)


if __name__ == "__main__":
    fig2()
    fig3()
    fig4()
    print("ok")

