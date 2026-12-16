"""Main-text figures 2-6 for the Nature Computational Science version (run from repo root on the training box):
    python figures/make_figs.py            -> figures/fig{2..6}.pdf and fig{2..6}.png (previews)
Figure 1 is drawn in TikZ inside main.tex."""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "figures"
RES = ROOT / "results"
for f in (OUT / "fonts").glob("*.ttf"):   # optional: drop Arial .ttf files here (not redistributed)
    font_manager.fontManager.addfont(str(f))

MM = 1 / 25.4
FULL = 180 * MM
plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.labelcolor": "#191919", "text.color": "#191919", "pdf.fonttype": 42, "legend.frameon": False,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
})
# roles: bandwidth law = blue, ring persistence (topological hypothesis) = orange, geometry/other = greys
BLUE, LBLUE, ORANGE, LORANGE = "#257de0", "#b6d5f8", "#f47230", "#f9c3a6"
INK, GREY, LGREY, GRID = "#191919", "#666666", "#b5b5b5", "#e7e7e7"
DS = ["hoip", "jarvis", "mp", "alex", "self"]
DSL = {"hoip": "HOIP (HSE)", "jarvis": "JARVIS (OptB88vdW)", "mp": "Materials Project (PBE)",
       "alex": "Alexandria (PBE)", "self": "New polymorphs (PBE)"}
DSS = {"hoip": "HOIP", "jarvis": "JARVIS", "mp": "MP", "alex": "Alexandria", "self": "New set"}
MK = {"hoip": "o", "jarvis": "s", "mp": "^", "alex": "D", "self": "*"}
RNG = np.random.default_rng(0)
MINUS = "−"


def m(s):
    return str(s).replace("-", MINUS)


def panel(ax, k, x=-0.2, y=1.02):
    ax.text(x, y, k, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


def centre(D, cols):
    return {c: (D[c] - D.groupby("formula")[c].transform("mean")).values for c in cols}


def slope(D, t, y="gap"):
    x = D[t].fillna(D[t].median())
    xc = (x - x.groupby(D.formula.values).transform("mean")).values
    yc = (D[y] - D.groupby("formula")[y].transform("mean")).values
    return (xc @ yc) / (xc @ xc)


def boot(D, fn, n=2000, seed=20261215):
    rng = np.random.default_rng(seed)
    g = list(D.groupby("formula").indices.values())
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(g), len(g))
        Db = D.iloc[np.concatenate([g[i] for i in pick])].reset_index(drop=True)
        Db["formula"] = np.concatenate([np.full(len(g[i]), j) for j, i in enumerate(pick)])
        out.append(fn(Db))
    return np.percentile(out, [2.5, 97.5])


def jl(p):
    return pd.DataFrame([json.loads(s) for s in open(p) if s.strip()])


def load_ds():
    from rework_stats import load_all
    from rework_v3 import load_selfcalc
    Ds = load_all()
    Ds["self"] = load_selfcalc()
    return Ds


# ---------------------------------------------------------------- Fig. 2: the hypothesis inside one dataset
def fig2():
    from consensus_law import terms
    r = pd.concat([jl(RES / "phase4" / "results.jsonl"), jl(RES / "phase5" / "results.jsonl"),
                   jl(RES / "phase6" / "grid.jsonl")], ignore_index=True)
    g = r[r.split == "group"].drop_duplicates(["method", "seed"], keep="last")
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 58 * MM), gridspec_kw=dict(width_ratios=[1.05, 1.0, 1.05], wspace=0.55))

    ax = axs[0]
    rows = [("gbm_chem", "Composition", LGREY), ("gbm_chem+geo", "+ geometry", GREY), ("gbm_chem+ph", "+ PH", ORANGE),
            ("cds", "Cycle DeepSets", ORANGE)]
    for i, (k, lab, c) in enumerate(rows):
        v = g[g.method == k].r2_poly.values
        ax.scatter(v, i + RNG.uniform(-0.13, 0.13, len(v)), s=7, color=c, alpha=0.6, lw=0, zorder=2)
        ax.errorbar(v.mean(), i - 0.33, xerr=v.std(), fmt="o", ms=3.2, color=c if c != LGREY else GREY, capsize=0, lw=0.9)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.invert_yaxis()
    ax.axvline(0, color=LGREY, lw=0.5)
    ax.set_xlim(-0.1, 1.0)
    ax.set_xlabel("Polymorph $R^2$ (10 formula-held-out splits)")
    ax.set_title("Structure-aware models", loc="left", color=GREY)
    panel(ax, "a", x=-0.5)

    ax = axs[1]
    T, y, f = terms()
    d = pd.DataFrame({"p": T["<pers>_BH1"].values, "gap": y, "formula": f})
    c = centre(d, ["p", "gap"])
    ax.scatter(c["p"], c["gap"], s=3, color=ORANGE, alpha=0.35, lw=0, rasterized=True)
    k = np.polyfit(c["p"], c["gap"], 1)
    xs = np.array([np.percentile(c["p"], 1), np.percentile(c["p"], 99)])
    ax.plot(xs, np.polyval(k, xs), color=INK, lw=1)
    rho = spearmanr(c["p"], c["gap"])[0]
    ax.text(0.97, 0.96, m(f"slope {k[0]:.2f} eV Å$^{{-1}}$\nSpearman ρ = {rho:.2f}\n1,346 structures"),
            transform=ax.transAxes, ha="right", va="top", fontsize=6.3)
    ax.set_xlabel(r"Ring persistence $\langle p\rangle$, centred (Å)")
    ax.set_ylabel(r"$E_g$, centred (eV)")
    ax.set_title("Within-formula effect in HOIP", loc="left", color=GREY)
    panel(ax, "b", x=-0.3)

    ax = axs[2]
    cf = pd.read_csv(RES / "phase6" / "confirm_law.csv")
    fr = cf[cf.split == "group_fresh"]
    rows = [("comp", "Composition", LGREY), ("geo", "Geometry A", GREY), ("geo_angle_BB", "Geometry B", GREY),
            ("topo1", r"Topology $\langle p\rangle$", ORANGE)]
    for i, (k, lab, col) in enumerate(rows):
        v = fr[fr.law == k].r2_poly.values
        ax.scatter(v, i + RNG.uniform(-0.13, 0.13, len(v)), s=6, color=col, alpha=0.55, lw=0, zorder=2)
        ax.errorbar(v.mean(), i - 0.33, xerr=v.std(), fmt="o", ms=3.2, color=col if col != LGREY else GREY, capsize=0, lw=0.9)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.invert_yaxis()
    ax.axvline(0, color=LGREY, lw=0.5)
    ax.set_xlim(-0.1, 0.8)
    ax.text(0.98, 0.97, "topology beats\ngeometry A in\n49 of 50 splits", transform=ax.transAxes, ha="right", va="top",
            fontsize=6.3, color=INK)
    ax.set_xlabel("Polymorph $R^2$ (50 fresh splits)")
    ax.set_title("Compact laws", loc="left", color=GREY)
    panel(ax, "c", x=-0.42)
    fig.subplots_adjust(left=0.115, right=0.99, bottom=0.2, top=0.88)
    save(fig, "fig2")


# ---------------------------------------------------------------- Fig. 3: sealed test 1 fails; which slopes are shared
def fig3(Ds):
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 62 * MM), gridspec_kw=dict(width_ratios=[0.8, 1.35], wspace=0.32))
    ax = axs[0]
    laws = [(r"$\langle p\rangle$", -0.254, 0.001, ORANGE), ("topo3", 0.109, 0.325, ORANGE), ("geo2", 0.121, 0.319, GREY),
            ("Angle", 0.191, 0.149, GREY), ("Off-centring\n+ angle", 0.315, 0.318, GREY)]
    for i, (lab, h, a, c) in enumerate(laws):
        ax.barh(i, h, height=0.6, color=c)
        ax.scatter(a, i, marker="o", s=14, facecolor="white", edgecolor=INK, lw=0.7, zorder=3,
                   label="all structures" if i == 0 else None)
        ax.text((max(h, a) + 0.03) if h >= 0 else h - 0.015, i, m(f"{h:.2f}"), va="center", ha="left" if h >= 0 else "right", fontsize=6)
    ax.set_yticks(range(len(laws)), [l[0] for l in laws])
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_xlim(-0.4, 0.5)
    ax.set_xlabel("Polymorph $R^2$, frozen coefficients")
    ax.set_title("Pre-registered test on sealed Alexandria\n(698 structures, 97 formulas)", loc="left", color=GREY)
    ax.legend(loc="upper right", handletextpad=0.2, bbox_to_anchor=(1.02, 1.0))
    panel(ax, "a", x=-0.45, y=1.1)

    ax = axs[1]
    H = pd.read_csv(RES / "phase12" / "hier_single_full.csv").set_index("term")
    terms = [("W", "Bandwidth $W$", BLUE), ("BXB_mean", r"Mean B–X–B angle", GREY), ("p", r"Ring persistence $\langle p\rangle$", ORANGE),
             ("BX_offc", "B off-centring", LGREY)]
    dev = ["hoip", "jarvis", "mp", "alex"]
    ylab, yt = [], []
    for i, (t, lab, c) in enumerate(terms):
        mu = H.loc[t, "mu"]
        base = i * 5.2
        for j, ds in enumerate(dev):
            yy = base + j
            b = slope(Ds[ds], t) / mu
            lo, hi = boot(Ds[ds], lambda D: slope(D, t) / mu)
            ax.plot([lo, hi], [yy, yy], color=c, lw=1.0, solid_capstyle="butt")
            ax.scatter(b, yy, marker=MK[ds], s=16, color=c, lw=0, zorder=3)
            yt.append(yy)
            ylab.append(DSS[ds])
        ax.text(0.01, base - 0.95, lab, fontsize=6.8, fontweight="bold", va="center", ha="left",
                transform=ax.get_yaxis_transform())
        ax.text(1.0, base + 1.5, m(f"$I^2$ = {H.loc[t, 'I2']:.2f}"), fontsize=6.5, va="center", ha="right",
                transform=ax.get_yaxis_transform())
    ax.axvline(1, color=INK, lw=0.6, ls=(0, (3, 2)))
    ax.axvline(0, color=LGREY, lw=0.5)
    ax.set_yticks(yt, ylab, fontsize=6)
    ax.set_ylim(max(yt) + 0.8, -1.8)
    ax.set_xlim(-0.6, 2.8)
    ax.set_xlabel("Within-formula slope relative to the pooled slope (95% CI)")
    ax.set_title("Which effects are shared across datasets (after unsealing)", loc="left", color=GREY)
    panel(ax, "b", x=-0.2, y=1.02)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.16, top=0.84)
    save(fig, "fig3")


# ---------------------------------------------------------------- Fig. 4: one slope everywhere
def fig4(Ds):
    pre = json.loads((RES / "phase12" / "preregistration_v2.json").read_text())
    fig = plt.figure(figsize=(FULL, 100 * MM))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.42, left=0.07, right=0.985, top=0.93, bottom=0.1)
    for n, ds in enumerate(DS):
        ax = fig.add_subplot(gs[n // 3, n % 3])
        D = Ds[ds]
        c = centre(D.assign(W=D.W.fillna(D.W.median())), ["W", "gap"])
        ax.scatter(c["W"], c["gap"], s=4 if len(D) > 500 else 7, color=GREY, alpha=0.35 if len(D) > 500 else 0.6,
                   lw=0, rasterized=True)
        b = slope(D, "W")
        lo, hi = boot(D, lambda DD: slope(DD, "W"))
        xs = np.array([-1.0, 1.0])
        ax.fill_between(xs, -1.184 * xs, -0.797 * xs, color=LBLUE, alpha=0.6, lw=0, zorder=0)
        ax.plot(xs, b * xs, color=BLUE, lw=1.3)
        ax.set_xlim(-0.75, 0.75)
        ax.set_ylim(-1.6, 1.6)
        ax.axhline(0, color=GRID, lw=0.5, zorder=0)
        ax.axvline(0, color=GRID, lw=0.5, zorder=0)
        ax.set_title(DSL[ds] + ("  · sealed" if ds == "self" else ""), loc="left", fontsize=7)
        ax.text(0.97, 0.95, m(f"slope {b:.2f} eV\n[{lo:.2f}, {hi:.2f}]\n{len(D):,} str., {D.formula.nunique()} formulas"),
                transform=ax.transAxes, ha="right", va="top", fontsize=6)
        if n % 3 == 0:
            ax.set_ylabel(r"$E_g$, centred (eV)")
        ax.set_xlabel(r"Bandwidth term $W$, centred")
        panel(ax, "abcde"[n], x=-0.22, y=1.04)
    ax = fig.add_subplot(gs[1, 2])
    R = pd.read_csv(RES / "phase12" / "lodo_full.csv").set_index("law")
    rows = [("T1_p", r"$\langle p\rangle$", ORANGE), ("G7_geo2", "geo2", GREY), ("T2_topo3", "topo3", ORANGE),
            ("G2_offc_angle", "Off-c. + angle", GREY), ("G3_W", "$W$", BLUE), ("G4_W_offc", "$W$ + off-c.", BLUE)]
    for i, (k, lab, col) in enumerate(rows):
        v = [R.loc[k, f"R2_{d}"] for d in ("hoip", "jarvis", "mp", "alex")]
        ax.plot([min(v), max(v)], [i, i], color=col, lw=0.8, alpha=0.7)
        for d, x in zip(("hoip", "jarvis", "mp", "alex"), v):
            ax.scatter(x, i, marker=MK[d], s=12, color=col, lw=0, zorder=3)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.set_ylim(len(rows) + 0.9, -0.6)
    ax.axvline(0, color=LGREY, lw=0.5)
    ax.set_xlim(-0.25, 0.8)
    ax.set_xlabel("Polymorph $R^2$, dataset held out")
    ax.set_title("Leave-one-dataset-out", loc="left", fontsize=7)
    hs = [plt.Line2D([], [], marker=MK[d], ls="", color=GREY, ms=3.5, label=DSS[d]) for d in ("hoip", "jarvis", "mp", "alex")]
    ax.legend(handles=hs, loc="lower center", ncol=4, handletextpad=0.05, columnspacing=0.5, fontsize=5.8, borderaxespad=0.1)
    panel(ax, "f", x=-0.35, y=1.04)
    save(fig, "fig4")


# ---------------------------------------------------------------- Fig. 5: sealed test 2
def fig5(Ds):
    T = json.loads((RES / "phase13" / "final_test_v2.json").read_text())["laws"]
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 60 * MM), gridspec_kw=dict(width_ratios=[1.1, 1.0, 1.0], wspace=0.55))
    ax = axs[0]
    rows = [("P1", "P1: $W$ + off-c.", BLUE), ("P2", "P2: $W$", BLUE), ("C1", "Off-c. + angle", GREY),
            ("C4", r"P1 + $\langle p\rangle/d_{\rm BX}$", ORANGE), ("C2", "geo2", GREY), ("C3", "topo3", ORANGE),
            ("C5", r"$\langle p\rangle$", ORANGE)]
    for i, (k, lab, col) in enumerate(rows):
        r = T[k]
        ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=1.1, solid_capstyle="butt")
        ax.scatter(r["R2"], i, s=18 if k == "P1" else 13, color=col, lw=0, zorder=3)
    ax.axvline(0.20, color=BLUE, lw=0.7, ls=(0, (3, 2)))
    ax.text(0.23, -0.55, "H1 bound", fontsize=6, color=INK, va="bottom")
    ax.axvline(0, color=LGREY, lw=0.5)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -1.0)
    ax.set_xlim(-1.0, 0.8)
    ax.set_xlabel("Polymorph $R^2$, frozen coefficients (95% CI)")
    ax.set_title("Pre-registered laws", loc="left", color=GREY)
    panel(ax, "a", x=-0.55)

    ax = axs[1]
    D = Ds["self"]
    rr = []
    for fml, d in D.groupby("formula"):
        if len(d) >= 3 and d.W.std() > 0 and d.gap.std() > 0:
            rr.append((fml, spearmanr(d.W, d.gap)[0]))
    rr = sorted(rr, key=lambda t: t[1])
    v = np.array([x[1] for x in rr])
    ax.bar(range(len(v)), v, width=0.75, color=np.where(v < 0, BLUE, LGREY))
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks([])
    ax.set_xlabel(f"Formulas (n = {len(v)}), sorted")
    ax.set_ylabel(r"Spearman $\rho(W, E_g)$ within formula")
    ax.set_ylim(-1.05, 0.5)
    ax.text(0.97, 0.95, m(f"{(v < 0).sum()} of {len(v)} negative\nmedian ρ = {np.median(v):.2f}"),
            transform=ax.transAxes, ha="right", va="top", fontsize=6.3)
    ax.set_title("H2: sign within formulas", loc="left", color=GREY)
    panel(ax, "b", x=-0.32)

    ax = axs[2]
    for i, ds in enumerate(DS):
        b = slope(Ds[ds], "W")
        lo, hi = boot(Ds[ds], lambda DD: slope(DD, "W"))
        col = BLUE if ds == "self" else GREY
        ax.plot([lo, hi], [i, i], color=col, lw=1.1, solid_capstyle="butt")
        ax.scatter(b, i, marker=MK[ds], s=30 if ds == "self" else 14, color=col, lw=0, zorder=3)
    ax.axvspan(-1.184, -0.797, color=LBLUE, alpha=0.6, lw=0)
    ax.text(-0.99, -0.75, "predicted\ninterval", ha="center", va="bottom", fontsize=6)
    ax.set_yticks(range(len(DS)), [DSS[d] + (" (sealed)" if d == "self" else "") for d in DS])
    ax.set_ylim(len(DS) - 0.5, -1.0)
    ax.set_xlim(-1.6, -0.5)
    ax.set_xlabel("Slope of $W$ (eV, 95% CI)")
    ax.set_title("H3: slope", loc="left", color=GREY)
    panel(ax, "c", x=-0.45)
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.2, top=0.87)
    save(fig, "fig5")


# ---------------------------------------------------------------- Fig. 6: SOC, oxides, measured gaps
def fig6():
    from rework_v3 import load_selfcalc
    from oxide_test import load as load_ox
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 54 * MM), gridspec_kw=dict(width_ratios=[1, 1, 0.85, 1.05], wspace=0.6))
    ax = axs[0]
    S = jl(ROOT / "data" / "raw" / "selfcalc_sealed" / "qe_soc.jsonl")
    S = S[S.ok]
    D = load_selfcalc().merge(S[["id", "gap_sr", "gap_soc"]], on="id")
    D = D[(D.gap_soc > 0) & (D.gap_sr > 0)]
    D = D[D.formula.map(D.formula.value_counts()) >= 2].reset_index(drop=True)
    c = centre(D, ["gap_sr", "gap_soc"])
    pb = D.formula.str.contains("Pb").values
    ax.plot([-1, 1], [-1, 1], color=LGREY, lw=0.6, zorder=0)
    ax.scatter(c["gap_sr"][pb], c["gap_soc"][pb], s=12, color=INK, lw=0, label="Cs–Pb–X")
    ax.scatter(c["gap_sr"][~pb], c["gap_soc"][~pb], s=12, facecolor="white", edgecolor=INK, lw=0.7, label="Cs–Sn–X")
    r = np.corrcoef(c["gap_sr"], c["gap_soc"])[0, 1]
    ax.text(0.04, 0.96, f"r = {r:.3f}\n{len(D)} structures", transform=ax.transAxes, ha="left", va="top", fontsize=6.3)
    ax.set_xlim(-0.9, 0.9)
    ax.set_ylim(-0.9, 0.9)
    ax.set_xlabel("Scalar-relativistic $E_g$, centred (eV)")
    ax.set_ylabel("With spin–orbit, centred (eV)")
    ax.legend(loc="lower right", handletextpad=0.1)
    ax.set_title("Spin–orbit coupling", loc="left", color=GREY)
    panel(ax, "a", x=-0.38)

    ax = axs[1]
    O = load_ox()
    cc = centre(O.assign(W=O.W.fillna(O.W.median())), ["W", "gap"])
    ax.scatter(cc["W"], cc["gap"], s=5, color=GREY, alpha=0.55, lw=0, rasterized=True)
    b = slope(O, "W")
    xs = np.array([-0.6, 0.6])
    ax.plot(xs, b * xs, color=BLUE, lw=1.3, label=m(f"oxides {b:.2f} eV"))
    ax.plot(xs, -0.99 * xs, color=INK, lw=0.8, ls=(0, (3, 2)), label=m("halides −0.99 eV"))
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel(r"$W$, centred")
    ax.set_ylabel(r"$E_g$, centred (eV)")
    ax.legend(loc="upper right", handlelength=1.6)
    ax.set_title(f"Oxide ABO$_3$ ({len(O)} str.)", loc="left", color=GREY)
    panel(ax, "b", x=-0.36)

    ax = axs[2]
    rows = [("$W$", 0.452, 0.291, 0.589, BLUE), ("$W$ + off-c.", 0.469, 0.324, 0.603, BLUE), ("Angle", 0.432, 0.274, 0.560, GREY),
            (r"$\langle p\rangle$", -0.012, -0.018, 0.019, ORANGE)]
    for i, (lab, v, lo, hi, col) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=col, lw=1.1, solid_capstyle="butt")
        ax.scatter(v, i, s=14, color=col, lw=0, zorder=3)
    ax.axvline(0, color=LGREY, lw=0.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(-0.1, 0.7)
    ax.set_xlabel("Polymorph $R^2$ (LOFO)")
    ax.set_title("Oxides (LOFO)", loc="left", color=GREY)
    panel(ax, "c", x=-0.6)

    ax = axs[3]
    pairs = [(r"CsPbI$_3$ $\gamma\rightarrow\delta$", 0.773, 0.872, 0.950), (r"CsSnI$_3$ B-$\gamma\rightarrow$Y", 0.848, 1.594, 1.220)]
    for i, (lab, pred, pbe, exp) in enumerate(pairs):
        ax.barh(i - 0.25, pred, height=0.24, color=BLUE, label="$W$ law" if i == 0 else None)
        ax.barh(i, pbe, height=0.24, color=LGREY, label="PBE" if i == 0 else None)
        ax.barh(i + 0.25, exp, height=0.24, color=INK, label="Measured" if i == 0 else None)
        for dy, v in ((-0.25, pred), (0, pbe), (0.25, exp)):
            ax.text(v + 0.03, i + dy, f"+{v:.2f}", va="center", fontsize=5.8)
    ax.set_yticks(range(len(pairs)), [p[0] for p in pairs])
    ax.invert_yaxis()
    ax.set_xlim(0, 2.0)
    ax.set_xlabel(r"Gap change $\Delta E_g$ (eV)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.08, 1.0), ncol=3, handlelength=0.9, handletextpad=0.25, columnspacing=0.6, fontsize=6, borderaxespad=0.1)
    panel(ax, "d", x=-0.62)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.22, top=0.86)
    save(fig, "fig6")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    which = sys.argv[1:] or ["2", "3", "4", "5", "6"]
    Ds = load_ds() if set(which) & {"3", "4", "5"} else None
    for w in which:
        {"2": lambda: fig2(), "3": lambda: fig3(Ds), "4": lambda: fig4(Ds), "5": lambda: fig5(Ds), "6": lambda: fig6()}[w]()
        print("fig", w, "ok")
