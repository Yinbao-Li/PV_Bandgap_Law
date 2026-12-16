"""Phase 14a: can the bandwidth law be improved? Dev-only on five datasets
(HOIP, JARVIS, MP, Alexandria, self-computed set 2 -- the latter is unsealed and now development data).

    python scripts/rework_v3.py -> results/phase14/rework_v3.txt, lodo_v3.csv

Fixed candidate list (no free search): chemistry-dependent off-centring, W variants, connectivity.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rework_stats import add_terms, centre, hierarchical, load_all, lodo, r2  # noqa: E402

OUT = ROOT / "results" / "phase14"
OUT.mkdir(parents=True, exist_ok=True)
SC = ROOT / "data" / "raw" / "selfcalc_sealed"


def load_selfcalc():
    F = pd.read_csv(ROOT / "data" / "processed" / "unified_selfcalc.csv", dtype={"id": str})
    keep = set((SC / "retained_ids.txt").read_text().split())
    G = pd.DataFrame([json.loads(x) for x in (SC / "qe_gaps.jsonl").read_text().splitlines() if x.strip()])
    G["id"] = G["id"].astype(str)
    D = F[F.ok & F.id.isin(keep)].merge(G[G.ok][["id", "gap"]], on="id")
    D = D[D.gap > 0]
    D = D[D.formula.map(D.formula.value_counts()) >= 2].reset_index(drop=True)
    D["ds"] = "self"
    return add_terms(D)


def extra(D):
    D = D.copy()
    lk = D.links_B.fillna(0).round().clip(0, 6)
    th = D.bBXB_mean.fillna(D.BXB_mean)
    D["W1"] = np.where(lk > 0, lk / 6 * np.abs(np.cos(np.radians(th))) * (D.bBX_mean / 3.0) ** -2, 0.0)
    lp = D.B.isin(["Ge", "Sn"]).astype(float)
    D["offc_lp"] = D.BX_offc * lp                 # lone-pair-active B (Ge, Sn)
    D["offc_pb"] = D.BX_offc * (1 - lp)
    D["W_org"] = D.W * (D.A == "org")             # organic-A interaction
    return D


LAWS = {
    "W+offc (v2 P1)": ["W", "BX_offc"],
    "W": ["W"],
    "W1+offc": ["W1", "BX_offc"],
    "W+offc_lp+offc_pb": ["W", "offc_lp", "offc_pb"],
    "W+offc_lp": ["W", "offc_lp"],
    "W+offc+dim": ["W", "BX_offc", "dim"],
    "W+offc_lp+offc_pb+dim": ["W", "offc_lp", "offc_pb", "dim"],
    "W1+offc_lp+offc_pb": ["W1", "offc_lp", "offc_pb"],
    "W+offc+BXB_mean": ["W", "BX_offc", "BXB_mean"],
}


def main():
    warnings.simplefilter("ignore")
    Ds = load_all()
    Ds["self"] = load_selfcalc()
    Ds = {k: extra(v) for k, v in Ds.items()}
    L = ["Phase 14a: law improvement on five development datasets"]
    L += [f"{k:6s} {len(D):5d} structures / {D.formula.nunique()} formulas" for k, D in Ds.items()]
    allc = sorted({c for v in LAWS.values() for c in v})
    med = pd.concat(Ds.values())[allc].median()
    rows = []
    for name, cols in LAWS.items():
        W = lodo(Ds, med, cols)
        r = dict(law=name)
        for te, w in W.items():
            X, y = centre(Ds[te], cols, med)
            r[te] = r2(y, X @ w)
        r["min"] = min(r[d] for d in Ds)
        r["mean"] = np.mean([r[d] for d in Ds])
        rows.append(r)
    R = pd.DataFrame(rows).sort_values("min", ascending=False)
    R.to_csv(OUT / "lodo_v3.csv", index=False)
    L.append("\nLODO (5 datasets, equal weights), polymorph R2:\n" + R.round(3).to_string(index=False))
    L.append("\nhierarchical slopes (single and in W+offc_lp+offc_pb):")
    H = []
    for t in ("W", "W1", "BX_offc", "offc_lp", "offc_pb"):
        H += hierarchical(Ds, med, [t])
    H += [dict(term="[multi] " + h["term"], **{k: v for k, v in h.items() if k != "term"})
          for h in hierarchical(Ds, med, ["W", "offc_lp", "offc_pb"])]
    L.append(pd.DataFrame(H).round(4).to_string(index=False))
    txt = "\n".join(L)
    print(txt)
    (OUT / "rework_v3.txt").write_text(txt)


if __name__ == "__main__":
    main()
