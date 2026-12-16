"""Phase 14d: illustrative experimental check of the bandwidth law on measured polymorph pairs.

    python scripts/exp_check.py -> results/phase14/exp_check.txt
Structures: ICSD-derived Materials Project entries matched to the experimental phases by space group and
connectivity (results/phase14/exp_candidates.csv). Experimental gaps: same-paper pairs from
data/literature/exp_polymorph_gaps.csv. Prediction: dEg = coef_P2 * dW with the frozen v2 coefficient.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C = pd.read_csv(ROOT / "results" / "phase14" / "exp_candidates.csv", dtype={"id": str}).set_index(["ds", "id"])
coef = json.loads((ROOT / "results" / "phase12" / "preregistration_v2.json").read_text())["laws"]["P2"]["coef"]["W"]
PAIRS = [  # (label, phase1 (ds,id), phase2 (ds,id), exp gap1, exp gap2, source, clean?)
    ("CsPbI3 gamma -> delta", ("mp", "51311"), ("mp", "95286"), 1.63, 2.58, "Straus 2019 JACS, same paper, RT", True),
    ("CsSnI3 B-gamma -> Y", ("mp", "65882"), ("mp", "100617"), 1.27, 2.49, "Zhang 2014 Sci Rep, same paper, RT", True),
    ("CsPbI3 gamma -> alpha", ("mp", "51311"), ("mp", "35300"), 1.725, 1.78, "Sutton 2018, RT vs 623 K (T-confounded)", False),
]
L = [f"frozen v2 P2 coefficient {coef:.3f} eV per unit W", ""]
L.append(f"{'pair':24s} {'dW':>7s} {'pred dEg':>9s} {'exp dEg':>8s} {'PBE dEg':>8s}  source")
for lab, a, b, e1, e2, src, clean in PAIRS:
    ra, rb = C.loc[a], C.loc[b]
    dW = rb.W - ra.W
    L.append(f"{lab:24s} {dW:7.3f} {coef * dW:9.3f} {e2 - e1:8.3f} {rb.gap - ra.gap:8.3f}  {src}{'' if clean else ' [not a clean test]'}")
txt = "\n".join(L)
print(txt)
(ROOT / "results" / "phase14" / "exp_check.txt").write_text(txt)
