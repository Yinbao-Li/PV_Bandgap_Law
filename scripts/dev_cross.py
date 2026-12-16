"""Phase 9: cross-dataset development (HOIP-HSE, JARVIS-OptB88vdW, MP-PBE).

    python scripts/dev_cross.py  -> results/phase9/dev_*.{csv,txt}

Pre-registered domain (applied to every dataset, incl. the sealed final test):
  ABX3, B in {Ge,Sn,Pb}, X halide, A monovalent in A_OK (or organic), formula with >= 2 polymorphs.
Only polymorph-level (formula-centred) structure->gap relations are compared, because
composition offsets and the functional's absolute gap level differ between datasets.

Analyses
1. overlap between JARVIS and MP (same formula + matching structure)
2. per-dataset within-formula Spearman of every structural term with the gap
3. law search: every subset (<= 3) of structural terms; fit on formula-centred data of two
   datasets, test on the third (leave-one-dataset-out), with a free per-dataset gap scale
   (one slope, fitted on the test set's own training formulas is NOT allowed -> we report
   the scale-free Pearson^2 of centred prediction vs centred gap and the strict polymorph R2).
"""
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results" / "phase9"
OUT.mkdir(parents=True, exist_ok=True)
A_OK = {"Li", "Na", "K", "Rb", "Cs", "Tl", "In", "Cu", "Ag", "org"}
TERMS = ["p", "p_w", "p_rel", "bBX_offc", "bBXB_mean", "bBB_mean", "links_B", "f_bridge", "CN_B", "bBX_mean",
         "BX_offc", "BXB_mean", "BB_min"]
GAP = {"hoip": "gap_hse", "jarvis": "gap_opt", "mp": "gap_pbe"}


def load(ds):
    F = pd.read_csv(PROC / f"unified_{ds}.csv", dtype={"id": str})
    T = pd.read_csv(PROC / f"unified_{ds}_targets.csv", dtype={"id": str})
    D = F.merge(T, on="id")
    if ds == "hoip":
        from topo_sr.pipeline_real import load as L
        h, _, _ = L("hoip")
        D["formula"] = h.formula.values
    D = D[D.ok & D.A.isin(A_OK)].copy()
    D["gap"] = D[GAP[ds]]
    D = D[D.gap.notna() & (D.gap > 0)]
    D = D[D.formula.map(D.formula.value_counts()) >= 2].reset_index(drop=True)
    D["ds"] = ds
    return D


def centred(D, cols):
    return D[cols] - D.groupby("formula")[cols].transform("mean")


def main():
    warnings.simplefilter("ignore")
    Ds = {ds: load(ds) for ds in GAP}
    lines = []
    for ds, D in Ds.items():
        lines.append(f"{ds}: {len(D)} structures, {D.formula.nunique()} polymorph formulas, A {D.A.value_counts().to_dict()}")
    # 1. overlap JARVIS vs MP
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    sm = StructureMatcher()
    jd, md = Ds["jarvis"], Ds["mp"]
    raw = ROOT / "data" / "raw"
    n_match = 0
    for f_ in set(jd.formula) & set(md.formula):
        js = [Structure.from_file(raw / "jarvis" / "cifs" / f"{i}.cif") for i in jd[jd.formula == f_].id]
        ms = [Structure.from_file(raw / "mp" / "cifs" / f"{i}.cif") for i in md[md.formula == f_].id]
        n_match += sum(any(sm.fit(a, b) for b in js) for a in ms)
    lines.append(f"JARVIS/MP shared formulas {len(set(jd.formula) & set(md.formula))}; MP structures matching a JARVIS one: {n_match}/{len(md)}")
    # 2. within-formula Spearman
    rows = []
    for ds, D in Ds.items():
        for t in TERMS:
            rr = []
            for _, d in D.groupby("formula"):
                d = d.dropna(subset=[t])
                if len(d) >= 3 and d[t].std() > 1e-9 and d.gap.std() > 0:
                    rr.append(spearmanr(d[t], d.gap)[0])
            rows.append(dict(ds=ds, term=t, median_rho=np.nanmedian(rr) if rr else np.nan, n=len(rr),
                             frac_neg=np.mean(np.array(rr) < 0) if rr else np.nan))
    S = pd.DataFrame(rows).pivot(index="term", columns="ds", values=["median_rho", "frac_neg"]).round(2)
    S.to_csv(OUT / "dev_spearman.csv")
    lines.append("\nwithin-formula Spearman (median) and fraction negative:\n" + S.to_string())
    # 3. law search, leave-one-dataset-out on centred data
    med = pd.concat(Ds.values())[TERMS].median()
    C = {}
    for ds, D in Ds.items():
        X = D[TERMS].fillna(med)
        X = X - X.groupby(D.formula).transform("mean")
        y = (D.gap - D.groupby("formula").gap.transform("mean")).values
        C[ds] = (X, y)
    res = []
    for k in (1, 2, 3):
        for cols in itertools.combinations(TERMS, k):
            cols = list(cols)
            r = dict(terms="+".join(cols), k=k)
            for te in GAP:
                tr = [d for d in GAP if d != te]
                Xtr = np.vstack([C[d][0][cols].values for d in tr])
                ytr = np.concatenate([C[d][1] for d in tr])
                w = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
                X, y = C[te]
                p = X[cols].values @ w
                r[f"{te}_poly"] = 1 - ((y - p) ** 2).sum() / (y ** 2).sum()
                r[f"{te}_corr2"] = np.corrcoef(p, y)[0, 1] ** 2 if p.std() > 0 else 0
            r["mean_corr2"] = np.mean([r[f"{d}_corr2"] for d in GAP])
            r["min_corr2"] = np.min([r[f"{d}_corr2"] for d in GAP])
            res.append(r)
    R = pd.DataFrame(res).sort_values("mean_corr2", ascending=False).round(3)
    R.to_csv(OUT / "dev_lodo_search.csv", index=False)
    show = ["terms", "hoip_corr2", "jarvis_corr2", "mp_corr2", "mean_corr2", "min_corr2", "hoip_poly", "jarvis_poly", "mp_poly"]
    lines.append("\nleave-one-dataset-out, top 20 by mean corr^2:\n" + R[show].head(20).to_string(index=False))
    for t in ("p", "p_w", "bBXB_mean", "BX_offc", "bBX_offc", "BXB_mean"):
        lines.append("single " + R[R.terms == t][show].to_string(index=False, header=False))
    txt = "\n".join(lines)
    print(txt)
    (OUT / "dev_cross.txt").write_text(txt)


if __name__ == "__main__":
    main()
