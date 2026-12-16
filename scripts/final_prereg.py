"""Phase 9b: pre-register the final test BEFORE looking at the sealed Alexandria gaps.

    python scripts/final_prereg.py -> results/phase9/preregistration.json

Laws (structural, formula-centred; coefficients fitted on HOIP+JARVIS+MP pooled, then frozen):
  L1_topo3   p + BX_offc + BB_min        (best worst-case dev law, with topology)
  L0_geo2    BX_offc + BB_min            (best worst-case dev law without topology)
  L2_p       p                           (original HOIP topological term)
  L3_angle   BXB_mean                    (classic tilt descriptor)
  L4_geo2b   BX_offc + BXB_mean          (best mean-corr classic pair)
Test set: Alexandria PBE (primary; gap = _alexandria_band_gap) and PBEsol structures with
SCAN gaps (secondary; gap = _alexandria_scan_band_gap).
Domain (same as development): ABX3, B in {Ge,Sn,Pb}, X halide, A in A_OK, gap > 0,
featurisation ok, e_above_hull <= 0.1 eV/atom (primary) / no hull cut (secondary),
structures matching (pymatgen StructureMatcher) any JARVIS or MP development structure removed,
formulas with >= 2 remaining polymorphs.
Metrics: strict polymorph R2 with frozen coefficients; corr^2 of centred prediction vs centred gap;
within-formula sign test of p; paired bootstrap (formulas resampled) of L1 - L0.
Decision rule: topology is "general" if L1 beats L0 on strict polymorph R2 with the 95% bootstrap
interval of the difference above 0 in the primary set.
"""
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from dev_cross import A_OK, GAP, TERMS, load  # noqa: E402

LAWS = {"L1_topo3": ["p", "BX_offc", "BB_min"], "L0_geo2": ["BX_offc", "BB_min"], "L2_p": ["p"],
        "L3_angle": ["BXB_mean"], "L4_geo2b": ["BX_offc", "BXB_mean"]}

Ds = [load(ds) for ds in GAP]
med = pd.concat(Ds)[TERMS].median()
Xs, ys = [], []
for D in Ds:
    X = D[TERMS].fillna(med)
    Xs.append(X - X.groupby(D.formula).transform("mean"))
    ys.append((D.gap - D.groupby("formula").gap.transform("mean")).values)
X, y = pd.concat(Xs), np.concatenate(ys)
coef = {k: dict(zip(c, np.linalg.lstsq(X[c].values, y, rcond=None)[0].round(6).tolist())) for k, c in LAWS.items()}
pre = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), laws=coef, impute_median=med.round(6).to_dict(),
           domain=dict(A_OK=sorted(A_OK), gap_gt=0, ehull_primary_max=0.1, min_polymorphs=2,
                       dedupe="StructureMatcher vs JARVIS and MP dev structures of the same formula"),
           primary="alexandria_pbe/_alexandria_band_gap", secondary="alexandria_pbesol/_alexandria_scan_band_gap",
           decision="L1_topo3 beats L0_geo2 on strict polymorph R2, 95% formula-bootstrap CI of difference > 0",
           dev_sets={ds: dict(n=len(D), formulas=int(D.formula.nunique())) for ds, D in zip(GAP, Ds)})
out = ROOT / "results" / "phase9" / "preregistration.json"
out.write_text(json.dumps(pre, indent=1))
print(json.dumps(pre["laws"], indent=1))
