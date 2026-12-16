"""Phase 6c: confirm the fixed-form laws on splits never used to choose them.

    python scripts/confirm_law.py [--out results/phase6]

* group seeds 10-59 (the law terms were chosen on group seeds 0-4; Table 3 used 0-9)
* leave-one-halide-out (F, Cl, Br, I) and leave-one-B-out (Ge, Sn, Pb)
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
from topo_sr.pipeline_real import load, make_split  # noqa: E402


def splits():
    df, _, _ = load("hoip")
    for s in range(10, 60):
        yield "group_fresh", s, *make_split("hoip", "group", 0, s)
    n = np.arange(len(df))
    for col, vals in (("X", ("F", "Cl", "Br", "I")), ("B", ("Ge", "Sn", "Pb"))):
        for v in vals:
            te = n[df[col].values == v]
            yield f"loo_{col}", v, np.setdiff1d(n, te), te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase6")
    a = ap.parse_args()
    T, y, g = terms()
    rows = []
    for sp, s, tr, te in splits():
        for nm, cols in FORMS.items():
            A = np.column_stack([np.ones(len(y)), T[cols].values])
            coef = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
            rows.append(dict(split=sp, seed=s, law=nm, **metrics(y[te], A[te] @ coef, g[te])))
    R = pd.DataFrame(rows)
    R.to_csv(Path(a.out) / "confirm_law.csv", index=False)
    pd.set_option("display.width", 200)
    print(R[R.split == "group_fresh"].groupby("law")[["r2", "r2_poly"]].agg(["mean", "std"]).round(3).to_string())
    for sp in ("loo_X", "loo_B"):
        print(f"\n{sp} r2 / r2_poly")
        print(R[R.split == sp].pivot(index="law", columns="seed", values=["r2", "r2_poly"]).round(3).to_string())
    print()
    F = R[R.split == "group_fresh"]
    for x, z in (("topo1", "geo"), ("topo1", "geo1"), ("topo1", "geo_angle_BB"), ("hybrid", "geo"), ("topo1", "comp")):
        for m in ("r2", "r2_poly"):
            d = F[F.law == x].set_index("seed")[m] - F[F.law == z].set_index("seed")[m]
            print(f"{x:7s} vs {z:13s} {m:8s} diff {d.mean():+.4f}  wins {(d > 0).sum()}/50  p {wilcoxon(d).pvalue:.1e}")
    L = R[R.split.str.startswith("loo")]
    for x, z in (("topo1", "geo"), ("topo1", "geo_angle_BB")):
        d = L[L.law == x].set_index(["split", "seed"]).r2_poly - L[L.law == z].set_index(["split", "seed"]).r2_poly
        print(f"loo {x} vs {z} r2_poly wins {(d > 0).sum()}/{len(d)}  mean {d.mean():+.3f}")


if __name__ == "__main__":
    main()
