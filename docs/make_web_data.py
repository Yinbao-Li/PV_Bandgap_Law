"""Compact data for the interactive page and the README animation.

    python docs/make_web_data.py  -> docs/data.json

One record per structure with a usable W, for the five halide datasets:
dataset, formula, id, space group (if known), W, gap, and formula-centred W and gap.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from rework_stats import load_all  # noqa: E402
from rework_v3 import load_selfcalc  # noqa: E402

Ds = load_all()
Ds["self"] = load_selfcalc()
LABEL = {"hoip": "HOIP (HSE)", "jarvis": "JARVIS (OptB88vdW)", "mp": "Materials Project (PBE)",
         "alex": "Alexandria (PBE)", "self": "New polymorphs (PBE, sealed test 2)"}
out = {"datasets": [], "points": []}
for ds, D in Ds.items():
    D = D.assign(W=D.W.fillna(D.W.median()))
    D = D[D.formula.map(D.formula.value_counts()) >= 2].reset_index(drop=True)
    wc = D.W - D.groupby("formula").W.transform("mean")
    gc = D.gap - D.groupby("formula").gap.transform("mean")
    s = float((wc @ gc) / (wc @ wc))
    out["datasets"].append(dict(key=ds, label=LABEL[ds], n=len(D), formulas=int(D.formula.nunique()), slope=round(s, 3)))
    idc = next((c for c in ("id", "jid", "mpid") if c in D.columns), None)
    sgc = next((c for c in ("spg", "sg", "spacegroup", "space_group") if c in D.columns), None)
    for i, r in D.iterrows():
        out["points"].append([ds, r.formula, str(r[idc]) if idc else "", str(r[sgc]) if sgc and r[sgc] == r[sgc] else "",
                              round(float(r.W), 4), round(float(r.gap), 3), round(float(wc[i]), 4), round(float(gc[i]), 3)])
out["fields"] = ["dataset", "formula", "id", "spacegroup", "W", "gap", "W_c", "gap_c"]
pre = json.loads((ROOT / "results" / "phase12" / "preregistration_v2.json").read_text())
out["coef_P2"] = pre["laws"]["P2"]["coef"]["W"]
(ROOT / "docs" / "data.json").write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
print({d["key"]: (d["n"], d["formulas"], d["slope"]) for d in out["datasets"]}, len(out["points"]))
