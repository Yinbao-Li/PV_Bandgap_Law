"""Phase 14c: does the bandwidth law generalise to oxide perovskites? (pre-registered, Alexandria PBE ABO3)

    TOPO_CHEM=oxide python scripts/unified_features.py oxide --jobs 12   # features (gaps unread)
    python scripts/oxide_test.py --freeze    # write results/phase14/oxide_prereg.json (+ sha256) BEFORE reading gaps
    python scripts/oxide_test.py             # run the test (checks hashes)

Domain: ABO3, B in {Ti,Zr,Hf,Sn} with A2+ or B in {Nb,Ta} with A+ (fixed list), Alexandria hull distance
<= 0.1 eV/atom, PBE gap > 0, formulas with >= 2 polymorphs. Halide coefficients are NOT expected to
transfer in magnitude (different orbitals and bond lengths), so the hypotheses are about direction and
about which structural term carries the within-formula signal.
"""
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rework_stats import add_terms  # noqa: E402

OUT = ROOT / "results" / "phase14"
OUT.mkdir(parents=True, exist_ok=True)
OD = ROOT / "data" / "raw" / "oxide_sealed"
PRE = OUT / "oxide_prereg.json"
NB, SEED = 2000, 20261215
HYP = dict(
    O1="within-formula Spearman(W, gap) < 0 in more formulas than chance (formulas with >=3 polymorphs and "
       "non-constant W and gap; one-sided binomial p < 0.05)",
    O2="leave-one-formula-out polymorph R2 (refit on oxide training formulas, formula-centred, no intercept): "
       "W-only law beats <p>-only law, 95% formula-bootstrap CI of the difference above 0",
    O3="W-only LOFO polymorph R2 has a 95% formula-bootstrap CI lower bound above 0",
    O4="the oxide W slope (formula-centred OLS on all oxide data) is negative with 95% CI below 0",
    descriptive="halide-frozen v2 coefficients applied unchanged (P1, P2) -- no prediction; W+offc and angle laws LOFO",
)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load():
    F = pd.read_csv(ROOT / "data" / "processed" / "unified_oxide.csv", dtype={"id": str})
    T = pd.read_csv(OD / "unified_oxide_targets.csv", dtype={"id": str})
    D = F[F.ok].merge(T, on="id")
    D = D[pd.to_numeric(D._alexandria_hull_distance, errors="coerce") <= 0.1]
    D["gap"] = pd.to_numeric(D._alexandria_band_gap, errors="coerce")
    D = D[D.gap.notna() & (D.gap > 0)]
    D = D[D.formula.map(D.formula.value_counts()) >= 2].reset_index(drop=True)
    return add_terms(D)


def centred(D, cols):
    X = D[cols].fillna(D[cols].median())
    Xc = (X - X.groupby(D.formula.values).transform("mean")).values
    yc = (D.gap - D.groupby("formula").gap.transform("mean")).values
    return Xc, yc


def lofo_pred(D, cols):
    Xc, yc = centred(D, cols)
    f = D.formula.values
    p = np.zeros_like(yc)
    for g in np.unique(f):
        m = f == g
        w = np.linalg.lstsq(Xc[~m], yc[~m], rcond=None)[0]
        p[m] = Xc[m] @ w
    return yc, p


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / (y ** 2).sum()


def main():
    warnings.simplefilter("ignore")
    if "--freeze" in sys.argv:
        pre = dict(hypotheses=HYP, analysis_script_sha256=sha(__file__),
                   features_sha256=sha(ROOT / "data" / "processed" / "unified_oxide.csv"),
                   bootstrap=dict(resamples=NB, seed=SEED, unit="formula"), gaps_read_before_freeze=False)
        PRE.write_text(json.dumps(pre, indent=1))
        (OUT / "oxide_prereg.sha256").write_text(sha(PRE) + "  oxide_prereg.json\n")
        print("frozen", sha(PRE))
        return
    pre = json.loads(PRE.read_text())
    assert sha(PRE) == (OUT / "oxide_prereg.sha256").read_text().split()[0]
    assert sha(__file__) == pre["analysis_script_sha256"], "analysis script changed"
    assert sha(ROOT / "data" / "processed" / "unified_oxide.csv") == pre["features_sha256"], "features changed"
    D = load()
    rng = np.random.default_rng(SEED)
    L = [f"oxide test: {len(D)} structures / {D.formula.nunique()} formulas; B counts {D.B.value_counts().to_dict()}"]
    L.append(f"links_B distribution {D.links_B.round().clip(0, 6).value_counts().sort_index().to_dict()}")
    rr = [spearmanr(g.W, g.gap)[0] for _, g in D.groupby("formula") if len(g) >= 3 and g.W.std() > 0 and g.gap.std() > 0]
    neg = int(sum(r < 0 for r in rr))
    p1 = binomtest(neg, len(rr), 0.5, alternative="greater").pvalue
    L.append(f"O1: {neg}/{len(rr)} formulas negative, median rho {np.nanmedian(rr):.2f}, p {p1:.2e} -> {'PASS' if p1 < 0.05 else 'FAIL'}")
    groups = list(D.groupby("formula").indices.values())

    def boot():
        pick = rng.integers(0, len(groups), len(groups))
        Db = D.iloc[np.concatenate([groups[i] for i in pick])].reset_index(drop=True)
        Db["formula"] = np.concatenate([np.full(len(groups[i]), j) for j, i in enumerate(pick)])
        return Db

    laws = {"W": ["W"], "p": ["p"], "W+offc": ["W", "BX_offc"], "angle": ["BXB_mean"], "offc+angle": ["BX_offc", "BXB_mean"],
            "W1": ["W"]}
    laws.pop("W1")
    base = {k: r2(*lofo_pred(D, c)) for k, c in laws.items()}
    BS = [boot() for _ in range(300)]          # LOFO inside each resample is costly: 300 resamples for LOFO laws
    bs = {k: np.array([r2(*lofo_pred(Db, c)) for Db in BS]) for k, c in laws.items()}
    for k in laws:
        lo, hi = np.percentile(bs[k], [2.5, 97.5])
        L.append(f"LOFO {k:10s} R2 {base[k]:.3f} [{lo:.3f}, {hi:.3f}]")
    d = bs["W"] - bs["p"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    L.append(f"O2: R2(W)-R2(p) {base['W'] - base['p']:.3f} [{lo:.3f}, {hi:.3f}] -> {'PASS' if lo > 0 else 'FAIL'}")
    lo3 = np.percentile(bs["W"], 2.5)
    L.append(f"O3: W LOFO R2 lower bound {lo3:.3f} -> {'PASS' if lo3 > 0 else 'FAIL'}")
    X, y = centred(D, ["W"])
    s = float(np.linalg.lstsq(X, y, rcond=None)[0][0])
    sb = []
    for _ in range(NB):
        Db = boot()
        Xb, yb = centred(Db, ["W"])
        sb.append(np.linalg.lstsq(Xb, yb, rcond=None)[0][0])
    lo, hi = np.percentile(sb, [2.5, 97.5])
    L.append(f"O4: oxide W slope {s:.3f} eV [{lo:.3f}, {hi:.3f}] -> {'PASS' if hi < 0 else 'FAIL'}")
    v2 = json.loads((ROOT / "results" / "phase12" / "preregistration_v2.json").read_text())["laws"]
    for k in ("P1", "P2"):
        cols = v2[k]["terms"]
        Xc, yc = centred(D, cols)
        L.append(f"descriptive: halide-frozen {k} on oxides R2 {r2(yc, Xc @ np.array([v2[k]['coef'][c] for c in cols])):.3f}")
    txt = "\n".join(L)
    print(txt)
    (OUT / "oxide_test.txt").write_text(txt)


if __name__ == "__main__":
    main()
