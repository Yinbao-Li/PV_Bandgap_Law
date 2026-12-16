"""Phase 4b audit report: python scripts/report_phase4b.py [results/phase4b] -> results/phase4b_report.md"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report_phase4 import _md  # noqa: E402

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"


def main(d):
    d = Path(d)
    out = ["# Phase 4b: interpretability audit of crystal-PH models (HOIP)\n"]

    a1 = pd.read_csv(d / "a1_importance_stability.csv", index_col=0)
    a1.index.name = "feature"
    out += ["\n## A1 Importance stability (GBM chem+geo+ph, 20 group splits, permutation importance)\n",
            _md(a1.head(15)),
            f"\nFeatures in the top 10 in at least 80 % of splits: {int((a1.top10_freq >= 0.8).sum())}; "
            f"PH among them: {int(((a1.top10_freq >= 0.8) & a1.index.str.contains('_H')).sum())}."]

    a2 = pd.read_csv(d / "a2_ph_vs_geo.csv")
    imp_ph = a1[a1.index.str.contains("_H")].sort_values("mean_imp", ascending=False).head(10).index
    t = a2.set_index("ph").loc[imp_ph]
    t.index.name = "PH feature (top-10 by importance)"
    out += ["\n## A2 How much of each PH feature is geometry\n",
            "R2 of predicting the PH summary out-of-fold (by formula) from the 14 geometric descriptors, "
            "or from geometry + composition; best single geometric partner by |Spearman|.\n",
            _md(t),
            f"\nAll 90 PH summaries: median R2 from geometry {a2.r2_from_geo.median():.2f}, "
            f"from geometry + composition {a2.r2_from_chem_geo.median():.2f}; "
            f"share with R2 < 0.5 from geometry + composition: {(a2.r2_from_chem_geo < 0.5).mean():.2f}."]

    a3 = pd.read_csv(d / "a3_residual_test.csv")
    p = a3.pivot(index="seed", columns="set")
    rows = []
    for s in ("chem+geo", "chem+geo+ph", "chem+geo+ph_resid"):
        rows.append(dict(set=s, r2=p["r2"][s].mean(), r2_poly=p["r2_poly"][s].mean()))
    out += ["\n## A3 Does the non-geometric part of PH still help?\n",
            "PH_resid = PH minus its out-of-fold prediction from composition + geometry (no target used).\n",
            _md(pd.DataFrame(rows), idx=False)]
    for m in ("r2", "r2_poly"):
        dlt = p[m]["chem+geo+ph_resid"] - p[m]["chem+geo"]
        out.append(f"\n- {m}: chem+geo+PH_resid minus chem+geo = {dlt.mean():+.3f}, "
                   f"Wilcoxon p = {wilcoxon(dlt).pvalue:.3g} ({(dlt > 0).sum()}/10 splits positive)")

    a4 = pd.read_csv(d / "a4_cycles.csv")
    geo = pd.read_csv(PROC / "hoip_geo.csv")
    h = pd.read_csv(PROC / "hoip.csv")
    a4 = a4.merge(geo, on="id").merge(h[["id", "gap_hse", "B", "X"]].assign(id=h["id"].astype(int)), on="id")
    ok = a4["BH1_bridge_BX"].notna()
    bridged = a4.BH1_bridge_BX <= 1.25 * a4.BX_max
    out += ["\n## A4 Representative cycles: which atoms the topological features are\n",
            f"Most persistent B-sublattice loop (B_H1): birth radius = half the B-B distance of its birth edge "
            f"(median ratio BB/2/birth = {np.median(a4.BH1_BB[ok] / 2 / a4.BH1_birth[ok]):.3f}); "
            f"the two B atoms share a bridging X (B-X <= 1.25 x longest B-X bond) in {bridged.mean():.0%} of structures, "
            f"i.e. the loop is the corner-sharing B-X-B ring of the octahedral network.\n"]
    rows = []
    for a, b in (("BH1_birth", "BB_min"), ("BH1_bridge_angle", "BXB_mean"), ("BH1_bridge_angle", "BXB_min"),
                 ("BH1_death", "BB_min"), ("BH1_death", "gap_hse"), ("BH1_bridge_angle", "gap_hse"),
                 ("XH2_death", "NX_mean"), ("XH2_N_dist", "gap_hse"), ("XH2_death", "gap_hse")):
        sub = a4[[a, b]].dropna()
        rows.append(dict(cycle_quantity=a, compared_with=b, spearman=spearmanr(sub[a], sub[b])[0]))
    out.append(_md(pd.DataFrame(rows), idx=False))
    out.append(f"\nMost persistent X-sublattice cavity (X_H2): its centre lies {a4.XH2_N_dist.median():.2f} A "
               f"(median) from the nearest N and {a4.XH2_B_dist.median():.2f} A from the nearest metal; "
               f"an organic heavy atom is within 1.5 A of the centre in {(a4.XH2_org_dist < 1.5).mean():.0%} of "
               "structures, i.e. the cavity is the A-site pocket holding the cation.")
    # within-formula: does the loop angle rank polymorphs?
    wf = []
    for f, gdf in a4.assign(formula=h["formula"].values[:len(a4)]).groupby("formula"):
        if len(gdf) >= 4 and gdf.BH1_bridge_angle.std() > 0:
            wf.append(spearmanr(gdf.BH1_bridge_angle, gdf.gap_hse)[0])
    out.append(f"\nWithin a formula (polymorphs only, {len(wf)} formulas): median Spearman(B_H1 bridge angle, gap) = "
               f"{np.nanmedian(wf):.2f}; negative in {np.mean(np.array(wf) < 0):.0%} of formulas.")

    r = [json.loads(x) for x in (d / "a5_pysr_boot.jsonl").read_text().splitlines()]
    R = pd.DataFrame(r)
    out.append("\n## A5 PySR stability over 20 bootstrap fits per feature set (+ A6 units)\n")
    s = R.groupby("fs").agg(r2=("r2", "mean"), r2_sd=("r2", "std"), r2_poly=("r2_poly", "mean"),
                            complexity=("complexity", "mean"), units_strict=("units_strict", "mean"),
                            units_loose=("units_loose", "mean"))
    s.index.name = "feature set"
    out.append(_md(s))
    for fs, gdf in R.groupby("fs"):
        cnt = Counter(v for u in gdf.used for v in set(u))
        out.append(f"\n**{fs}** variable frequency (of {len(gdf)}): " +
                   ", ".join(f"{k} {v / len(gdf):.2f}" for k, v in cnt.most_common(10)))
        forms = Counter(" + ".join(sorted(set(u))) for u in gdf.used)
        out.append(f"\n  most common variable sets: " + "; ".join(f"[{k}] x{v}" for k, v in forms.most_common(3)))
        best = gdf.sort_values("r2", ascending=False).head(3)
        for _, b in best.iterrows():
            out.append(f"\n  - R2 {b.r2:.3f} poly {b.r2_poly:.3f} c={b.complexity} units {'ok' if b.units_loose else 'X'}: `{b.expr}`")
    (d.parent / "phase4b_report.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/phase4b")
