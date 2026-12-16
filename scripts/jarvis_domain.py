"""Post hoc: split the JARVIS test by octahedral connectivity (domain of the HOIP-derived law).

    python scripts/jarvis_domain.py  (after jarvis_test.py) -> appends to results/phase7/jarvis_test.txt
Corner-sharing proxy: minimum B-X-B bridge angle > 120 deg (edge/face sharing gives ~75-105 deg).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from consensus_law import FORMS, terms  # noqa: E402
from jarvis_test import r2_poly  # noqa: E402

OUT = ROOT / "results" / "phase7"
geoH = pd.read_csv(ROOT / "data" / "processed" / "hoip_geo.csv")
T = pd.read_csv(OUT / "jarvis_terms.csv")
H, yh, _ = terms()
lines = [f"HOIP min B-X-B > 120 deg: {(geoH.BXB_min > 120).mean():.3f} of {len(geoH)}; "
         f"BXB_min quartiles {np.percentile(geoH.BXB_min, [5, 25, 50, 75]).round(1).tolist()}",
         f"JARVIS min B-X-B quartiles {np.percentile(T.BXB_min.dropna(), [5, 25, 50, 75]).round(1).tolist()}"]
T["corner"] = T.BXB_min > 120
lines.append(f"JARVIS corner-sharing: {T.corner.sum()} / {len(T)}; formulas with >=2 corner-sharing polymorphs: "
             f"{(T[T.corner].groupby('formula').size() >= 2).sum()}")
coefs = {}
for nm in ("geo", "geo_angle_BB", "topo1", "hybrid"):
    cols = FORMS[nm]
    coefs[nm] = (cols, np.linalg.lstsq(np.column_stack([np.ones(len(yh)), H[cols].values]), yh, rcond=None)[0])
for gap in ("gap_opt", "gap_mbj"):
    for dom, D in (("corner-sharing", T[T.corner & T[gap].notna()]), ("not corner-sharing / mixed", T[~T.corner & T[gap].notna()])):
        D = D[D.formula.map(D.formula.value_counts()) >= 2]
        if D.formula.nunique() < 3:
            lines.append(f"{gap} {dom}: too few polymorph formulas ({D.formula.nunique()})")
            continue
        for nm, (cols, c) in coefs.items():
            p = np.column_stack([np.ones(len(D)), D[cols].fillna(H[cols].median()).values]) @ c
            lines.append(f"{gap} {dom:27s} n={len(D):3d} formulas={D.formula.nunique():2d} transfer {nm:13s} "
                         f"poly R2 {r2_poly(D[gap].values, p, D.formula.values):+.3f}")
        rh = []
        for _, d in D.groupby("formula"):
            if d["<pers>_BH1"].std() > 0 and d[gap].std() > 0:
                rh.append(spearmanr(d["<pers>_BH1"], d[gap])[0] if len(d) > 2 else
                          np.sign(np.corrcoef(d["<pers>_BH1"], d[gap])[0, 1]))
        rh = np.array(rh)
        lines.append(f"{gap} {dom}: <p> vs gap negative in {(rh < 0).sum()}/{len(rh)} formulas "
                     f"(binomial p {binomtest(int((rh < 0).sum()), len(rh), 0.5).pvalue:.3g})")
print("\n".join(lines))
with open(OUT / "jarvis_test.txt", "a") as fh:
    fh.write("\n\n# post hoc, by connectivity\n" + "\n".join(lines))
