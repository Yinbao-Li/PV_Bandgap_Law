"""Phase 12c: freeze the v2 pre-registration (dev data only; sealed gaps never read).

    python scripts/freeze_prereg_v2.py -> results/phase12/preregistration_v2.json (+ .sha256)

Coefficients: formula-centred, no intercept, 4 dev datasets pooled with dataset-equal weights.
Also hashes the analysis script (final_test_v2.py) and the sealed id/CIF lists so that none of
them can change after unsealing.
"""
import datetime
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rework_stats import OUT, centre, hierarchical, load_all, ols  # noqa: E402

LAWS = {
    "P1": ["W", "BX_offc"],
    "P2": ["W"],
    "C1": ["BX_offc", "BXB_mean"],
    "C2": ["BX_offc", "BB_min"],
    "C3": ["p", "BX_offc", "BB_min"],
    "C4": ["W", "BX_offc", "p_shape"],
    "C5": ["p"],
}
GRID = [(m, n, b) for m in (1, 2, 4) for n in (0, 2, 3.5) for b in ("links", "none")]


def w_variant(D, m, n, b):
    lk = D.links_B.fillna(0).round().clip(0, 6)
    th = D.bBXB_mean.fillna(D.BXB_mean)
    f = lk / 6 if b == "links" else (lk > 0).astype(float)
    return np.where(lk > 0, f * np.abs(np.cos(np.radians(th))) ** m * (D.bBX_mean / 3.0) ** -n, 0.0)


def fit(Ds, cols):
    med = pd.concat(Ds.values())[cols].median()
    C = [centre(D, cols, med) for D in Ds.values()]
    X = np.vstack([c[0] for c in C])
    y = np.concatenate([c[1] for c in C])
    w = np.concatenate([np.full(len(c[1]), 1 / len(c[1])) for c in C])
    return dict(zip(cols, map(float, ols(X, y, w)))), {c: float(med[c]) for c in cols}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    warnings.simplefilter("ignore")
    Ds = load_all()
    laws = {}
    for k, cols in LAWS.items():
        coef, med = fit(Ds, cols)
        laws[k] = dict(terms=cols, coef=coef, fill_median=med)
    grid = {}
    for m, n, b in GRID:
        name = f"W_m{m}_n{n}_{b}"
        for D in Ds.values():
            D[name] = w_variant(D, m, n, b)
        for cols in ([name], [name, "BX_offc"]):
            coef, med = fit(Ds, cols)
            grid["+".join(cols)] = dict(m=m, n=n, bridge=b, terms=cols, coef=coef, fill_median=med)
    h = hierarchical(Ds, pd.concat(Ds.values())[["W"]].median(), ["W"])[0]
    sc = ROOT / "data" / "raw" / "selfcalc_sealed"
    pre = dict(
        version="v2", frozen_utc=datetime.datetime.utcnow().isoformat(timespec="seconds"),
        dev_datasets={k: dict(structures=len(D), formulas=int(D.formula.nunique())) for k, D in Ds.items()},
        sealed=dict(name="selfcalc QE-PBE (SSSP 1.3, even Gamma mesh 0.25/A, no SOC) on MACE-MP-0 structures",
                    retained_ids_sha256=sha(sc / "retained_ids.txt"),
                    seal_record=json.loads((ROOT / "results" / "phase11" / "seal_selfcalc.json").read_text()),
                    inclusion="QE ok and gap > 0; formulas with >= 2 remaining polymorphs"),
        W_definition="W = (links_B/6) * cos^2(theta_BXB) * (d_BX / 3 A)^-2, 0 if links_B == 0; "
                     "theta = bBXB_mean (fallback BXB_mean), d_BX = bBX_mean, links_B rounded and clipped to [0,6]",
        fitting="formula-centred features and gaps, no intercept, 4 dev datasets pooled with dataset-equal weights; "
                "NaN features filled with the pooled dev median listed per law",
        laws=laws, sensitivity_grid=grid,
        hypotheses=dict(
            H1="P1 polymorph R2 on sealed; success if formula-bootstrap (2000) 95% CI lower bound > 0.20",
            H2="within-formula Spearman(W, gap) < 0 in more formulas than chance; one-sided binomial p < 0.05 "
               "(formulas with >= 3 polymorphs and non-constant W and gap)",
            H3=f"sealed-only formula-centred OLS slope of W lies inside dev random-effects 95% PI "
               f"[{h['PI_lo']:.3f}, {h['PI_hi']:.3f}] eV",
            H4="topology increment dR2(C3-C2) and dR2(C4-P1): 'no material gain' if 90% CI inside +/-0.05; "
               "'gain' if 95% CI lower > 0; 'loss' if 95% CI upper < 0",
            secondary="sensitivity grid R2, scale-free r2, connectivity regimes, all laws' R2 (descriptive only)"),
        dev_W_hierarchical={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in h.items()},
        analysis_script_sha256=sha(ROOT / "scripts" / "final_test_v2.py"),
        bootstrap=dict(resamples=2000, seed=20261214, unit="formula"),
        limitations=["MACE (not DFT) relaxed structures", "PBE without SOC", "27 formulas",
                     "169/237 structures from rattled restarts"],
        qe_gaps_read_before_freeze=False,
    )
    p = OUT / "preregistration_v2.json"
    p.write_text(json.dumps(pre, indent=1))
    s = sha(p)
    (OUT / "preregistration_v2.sha256").write_text(s + "  preregistration_v2.json\n")
    print("frozen", p, s)
    for k, v in laws.items():
        print(k, {t: round(c, 4) for t, c in v["coef"].items()})
    print("H3", pre["hypotheses"]["H3"])


if __name__ == "__main__":
    main()
