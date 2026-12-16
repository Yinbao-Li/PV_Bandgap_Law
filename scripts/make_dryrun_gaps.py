"""Synthetic gaps for a dry run of final_test_v2.py (never touches qe_gaps.jsonl).

gap = 1.5 + 0.3*formula_index - 0.9*W + 1.2*BX_offc + noise, plus a few failed / zero-gap records.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rework_stats import add_terms  # noqa: E402

keep = set((ROOT / "data/raw/selfcalc_sealed/retained_ids.txt").read_text().split())
F = pd.read_csv(ROOT / "data/processed/unified_selfcalc.csv", dtype={"id": str})
F = add_terms(F[F.ok & F.id.isin(keep)]).reset_index(drop=True)
rng = np.random.default_rng(1)
fi = F.formula.astype("category").cat.codes
g = 1.5 + 0.3 * fi - 0.9 * F.W + 1.2 * F.BX_offc.fillna(1.2) + rng.normal(0, 0.1, len(F))
out = Path(sys.argv[1])
with open(out, "w") as fo:
    for k, (i, v) in enumerate(zip(F.id, g)):
        rec = dict(id=i, ok=k % 50 != 7, gap=(0.0 if k % 60 == 3 else float(v)))
        fo.write(json.dumps(rec) + "\n")
print("wrote", out, len(F))
