"""Phase 15: leave-one-organic-cation-out tests of the fixed-form HOIP laws.

    python scripts/confirm_law_cation.py [--out results/phase15]

HOIP has 16 A-site cations, each combined with every B (Ge, Sn, Pb) and X (F, Cl, Br, I),
i.e. 12 formulas per cation. Two split families, both new (never used to choose law terms):

* loco     : hold out every structure of one cation (16 folds)
* loco_x   : hold out one cation x one halide; training drops that cation AND that halide
             entirely, so the test block is unseen in both its A site and its X site (64 folds)

Law forms are the ones fixed in phase 6 (consensus_law.FORMS); only coefficients are refit.
Caveat: the forms were chosen on group splits of all of HOIP, so every cation was present
during term selection.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from consensus_law import FORMS, terms  # noqa: E402
from run_phase4 import metrics  # noqa: E402
from topo_sr.pipeline_real import load  # noqa: E402

PAIRS = (("topo1", "geo"), ("topo1", "geo1"), ("topo1", "geo_angle_BB"), ("hybrid", "geo"), ("topo1", "comp"))


def splits(df):
    n = np.arange(len(df))
    cat, X = df["cation"].values, df["X"].values
    for c in sorted(set(cat)):
        te = n[cat == c]
        yield "loco", c, np.setdiff1d(n, te), te
    for c in sorted(set(cat)):
        for x in ("F", "Cl", "Br", "I"):
            te = n[(cat == c) & (X == x)]
            tr = n[(cat != c) & (X != x)]
            yield "loco_x", f"{c}|{x}", tr, te


def boot_ci(d, rng, nb=10000):
    m = [rng.choice(d, len(d)).mean() for _ in range(nb)]
    return np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase15")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    df, _, _ = load("hoip")
    T, y, g = terms()
    rows = []
    for sp, fold, tr, te in splits(df):
        for nm, cols in FORMS.items():
            A = np.column_stack([np.ones(len(y)), T[cols].values])
            ok_tr = tr[np.isfinite(A[tr]).all(1)]
            ok_te = te[np.isfinite(A[te]).all(1)]
            coef = np.linalg.lstsq(A[ok_tr], y[ok_tr], rcond=None)[0]
            rows.append(dict(split=sp, fold=fold, law=nm, n_test=len(ok_te),
                             **metrics(y[ok_te], A[ok_te] @ coef, g[ok_te])))
    R = pd.DataFrame(rows)
    R.to_csv(out / "confirm_law_cation.csv", index=False)
    rng = np.random.default_rng(0)
    lines = []
    for sp in ("loco", "loco_x"):
        S = R[R.split == sp]
        lines.append(f"== {sp}: {S.fold.nunique()} folds")
        lines.append(S.groupby("law")[["r2", "r2_poly", "mae"]].agg(["mean", "median", "std"]).round(3).to_string())
        if sp == "loco":
            lines.append("\nper-cation r2_poly")
            lines.append(S.pivot(index="fold", columns="law", values="r2_poly").round(3).to_string())
        lines.append("")
        for x, z in PAIRS:
            for m in ("r2", "r2_poly"):
                d = (S[S.law == x].set_index("fold")[m] - S[S.law == z].set_index("fold")[m]).dropna().values
                lo, hi = boot_ci(d, rng)
                lines.append(f"{sp:7s} {x:7s} vs {z:13s} {m:8s} diff {d.mean():+.4f} CI95 [{lo:+.3f}, {hi:+.3f}]"
                             f"  wins {(d > 0).sum()}/{len(d)}  wilcoxon p {wilcoxon(d).pvalue:.1e}")
        lines.append("")
    txt = "\n".join(lines)
    (out / "confirm_law_cation.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
