"""Phase 9c: the pre-registered final test on sealed Alexandria data.

    python scripts/final_test.py -> results/phase9/final_test.txt
Follows results/phase9/preregistration.json exactly (laws, frozen coefficients, domain, metrics).
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROC, SEALED = ROOT / "data" / "processed", ROOT / "data" / "raw" / "alexandria_sealed"
OUT = ROOT / "results" / "phase9"
PRE = json.loads((OUT / "preregistration.json").read_text())


def dedupe(D, db):
    """Drop Alexandria structures matching a JARVIS or MP dev structure of the same formula."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    sm = StructureMatcher()
    dev = []
    for ds in ("jarvis", "mp"):
        F = pd.read_csv(PROC / f"unified_{ds}.csv", dtype={"id": str})
        F = F[F.ok]
        for _, r in F.iterrows():
            dev.append((r.formula, ROOT / "data" / "raw" / ds / "cifs" / f"{r.id}.cif"))
    devf = {}
    for f_, p in dev:
        devf.setdefault(f_, []).append(p)
    cache = {}
    drop = np.zeros(len(D), bool)
    for i, r in enumerate(D.itertuples()):
        if r.formula not in devf:
            continue
        s = Structure.from_file(SEALED / f"cifs_{db}" / f"{r.id}.cif")
        for p in devf[r.formula]:
            if p not in cache:
                cache[p] = Structure.from_file(p)
            if sm.fit(s, cache[p]):
                drop[i] = True
                break
    return D[~drop], int(drop.sum())


def evaluate(D, gapcol, tag, lines):
    med = pd.Series(PRE["impute_median"])
    D = D.copy()
    D["gap"] = pd.to_numeric(D[gapcol], errors="coerce")
    D = D[D.gap.notna() & (D.gap > 0)]
    D = D[D.formula.map(D.formula.value_counts()) >= 2].reset_index(drop=True)
    lines.append(f"\n[{tag}] {len(D)} structures, {D.formula.nunique()} polymorph formulas; "
                 f"A {D.A.value_counts().head(8).to_dict()}; B {D.B.value_counts().to_dict()}")
    if D.formula.nunique() < 3:
        lines.append("too few formulas")
        return
    cols = sorted({c for v in PRE["laws"].values() for c in v})
    X = D[cols].fillna(med[cols])
    Xc = X - X.groupby(D.formula).transform("mean")
    yc = (D.gap - D.groupby("formula").gap.transform("mean")).values
    preds = {}
    for law, w in PRE["laws"].items():
        p = sum(Xc[c].values * v for c, v in w.items())
        preds[law] = p
        r2 = 1 - ((yc - p) ** 2).sum() / (yc ** 2).sum()
        c2 = np.corrcoef(p, yc)[0, 1] ** 2 if p.std() > 0 else 0
        lines.append(f"[{tag}] {law:9s} strict polymorph R2 {r2:+.3f}   corr^2 {c2:.3f}")
    # paired formula bootstrap L1 - L0
    fs = D.formula.values
    uf = np.unique(fs)
    idx = {f_: np.flatnonzero(fs == f_) for f_ in uf}
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(2000):
        ii = np.concatenate([idx[f_] for f_ in rng.choice(uf, len(uf))])
        den = (yc[ii] ** 2).sum()
        diffs.append(((yc[ii] - preds["L0_geo2"][ii]) ** 2).sum() / den - ((yc[ii] - preds["L1_topo3"][ii]) ** 2).sum() / den)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    lines.append(f"[{tag}] L1_topo3 - L0_geo2 polymorph R2: {np.mean(diffs):+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
                 f"-> topology {'GENERAL' if lo > 0 else 'not shown general'}")
    rr = []
    for _, d in D.groupby("formula"):
        d = d.dropna(subset=["p"])
        if len(d) >= 2 and d.p.std() > 0 and d.gap.std() > 0:
            rr.append(spearmanr(d.p, d.gap)[0] if len(d) > 2 else np.sign(np.corrcoef(d.p, d.gap)[0, 1]))
    rr = np.array(rr)
    lines.append(f"[{tag}] within-formula sign test p vs gap: {(rr < 0).sum()}/{len(rr)} negative "
                 f"(median rho {np.median(rr):+.2f}, binomial p {binomtest(int((rr < 0).sum()), len(rr), 0.5).pvalue:.2g})")


def main():
    warnings.simplefilter("ignore")
    dom = PRE["domain"]
    lines = [f"pre-registration created {PRE['created']}"]
    for db, gapcol in (("pbe", "_alexandria_band_gap"), ("pbesol", "_alexandria_scan_band_gap")):
        F = pd.read_csv(PROC / f"unified_alexandria_{db}.csv", dtype={"id": str})
        T = pd.read_csv(SEALED / f"unified_alexandria_{db}_targets.csv", dtype={"id": str})
        D = F.merge(T, on="id")
        n0 = len(D)
        D = D[D.ok & D.A.isin(dom["A_OK"])]
        hull = [c for c in D.columns if "hull" in c]
        lines.append(f"\n=== alexandria {db}: {n0} fetched, {len(D)} in A domain; hull field {hull}")
        D, nd = dedupe(D, db)
        lines.append(f"removed {nd} structures matching JARVIS/MP development structures")
        if hull:
            h = pd.to_numeric(D[hull[0]], errors="coerce")
            evaluate(D[h <= dom["ehull_primary_max"]], gapcol, f"{db} ehull<=0.1", lines)
        evaluate(D, gapcol, f"{db} all", lines)
    txt = "\n".join(lines)
    print(txt)
    (OUT / "final_test.txt").write_text(txt)


if __name__ == "__main__":
    main()
