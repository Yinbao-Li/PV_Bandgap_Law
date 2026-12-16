"""Phase 8d: aligned definitions of the B-ring term (bonded rings, multiplicity weighting).

    python scripts/ringdef_test.py --jobs 12  -> results/phase8/ringdef_*.{csv,txt}

B_H1 loops are computed on B positions only; a loop counts as a *bonded* B-X-B ring
when the halide bridging its birth edge is bonded to both B (bridge_BX <= 1.25 x the
structure's mean bonded B-X length).
  p          mean pers, all B_H1 classes, classes weighted equally   (current)
  p_w        copies-weighted mean pers
  p_bond     mean pers over bonded rings only (median-imputed if none)
  p_bond0    as p_bond but 0 when the structure has no bonded ring
  p_bond0_w  copies-weighted p_bond0
  f_bond     fraction of B_H1 classes that are bonded rings
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "phase8"
NAMES = ["p", "p_w", "p_bond", "p_bond0", "p_bond0_w", "f_bond"]


def ring_defs(tok, bx_ref, tol=1.25):
    from run_phase5 import GROUPS, _group_of
    from topo_sr import cycle_tokens as CT
    f = {n: i for i, n in enumerate(CT.FEATS)}
    tok = np.asarray(tok, float)
    out = dict.fromkeys(NAMES, np.nan)
    if tok.ndim != 2 or not len(tok):
        out.update(p_bond0=0.0, p_bond0_w=0.0, f_bond=0.0)
        return [out[k] for k in NAMES]
    sel = _group_of(tok[None])[0] == GROUPS.index("B_H1")
    if not sel.any():
        out.update(p_bond0=0.0, p_bond0_w=0.0, f_bond=0.0)
        return [out[k] for k in NAMES]
    p, w = tok[sel, f["pers"]], np.maximum(tok[sel, f["copies"]], 1e-9)
    bonded = tok[sel, f["bridge_BX"]] <= tol * bx_ref
    out["p"], out["p_w"] = p.mean(), (p * w).sum() / w.sum()
    out["f_bond"] = bonded.mean()
    if bonded.any():
        out["p_bond"] = out["p_bond0"] = p[bonded].mean()
        out["p_bond0_w"] = (p[bonded] * w[bonded]).sum() / w[bonded].sum()
    else:
        out["p_bond0"] = out["p_bond0_w"] = 0.0
    return [out[k] for k in NAMES]


def jjob(args):
    path, bx = args
    from topo_sr import cycle_tokens as CT
    try:
        tok, _ = CT.cycles(path)
    except Exception:  # noqa: BLE001
        tok = np.zeros((0, 27))
    return ring_defs(tok, bx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    from consensus_law import terms
    from scalefree_test import lofo, r2_poly
    from topo_sr.pipeline_real import make_split
    T, y, g = terms()
    HB = pd.read_csv(OUT / "connectivity_H_1.4.csv")
    JB = pd.read_csv(OUT / "connectivity_J_1.4.csv")
    z = np.load(ROOT / "data" / "processed" / "hoip_cycles.npz")
    hb = HB.bBX_mean.fillna(HB.bBX_mean.median()).values
    hs = np.array([ring_defs(t[m], b) for t, m, b in zip(z["tokens"], z["mask"], hb)], float)
    J = pd.read_csv(ROOT / "results" / "phase7" / "jarvis_terms.csv")
    jb = JB.bBX_mean.fillna(JB.bBX_mean.median()).values
    jp = [str(ROOT / "data" / "raw" / "jarvis" / "cifs" / f"{i}.cif") for i in J.id]
    with Pool(a.jobs) as pool:
        js = np.array(pool.map(jjob, list(zip(jp, jb))), float)
    comp = ["sqrt(vol_fu/Z_X)", "EN_X", "EN_B"]

    def build(base, st, B):
        D = base[comp].reset_index(drop=True).copy()
        for i, n in enumerate(NAMES):
            D[n] = st[:, i]
        D["offc"] = B.bBX_offc.values
        D["links"] = B.links_B.values
        D["bBXB_mean"], D["bBB_mean"] = B.bBXB_mean.values, B.bBB_mean.values
        D["BX_offc_old"], D["logBXBmin_old"] = base["BX_offc"].values, base["log(BXB_min)"].values
        return D
    H, Jt = build(T, hs, HB), build(J, js, JB)
    med = H.median()
    H, Jt = H.fillna(med), Jt.fillna(med)
    Jt["formula"], Jt["gap_opt"] = J.formula.values, J.gap_opt.values
    pd.concat([H.assign(ds="HOIP"), Jt.assign(ds="JARVIS")]).to_csv(OUT / "ringdef_terms.csv", index=False)
    lines = [f"HOIP f_bond median {np.nanmedian(hs[:, 5]):.2f}; structures without bonded ring {np.mean(hs[:, 3] == 0):.3f}",
             f"JARVIS f_bond median {np.nanmedian(js[:, 5]):.2f}; structures without bonded ring {np.mean(js[:, 3] == 0):.3f}"]
    forms = {"geo A (old)": ["BX_offc_old", "logBXBmin_old"], "geo bridges+offc": ["bBXB_mean", "bBB_mean", "offc"]}
    for n in NAMES[:5]:
        forms[n] = [n]
        forms[n + "+offc"] = [n, "offc"]
    forms["p_bond0+f_bond+offc"] = ["p_bond0", "f_bond", "offc"]
    rows = []
    multi = Jt[Jt.formula.map(Jt.formula.value_counts()) >= 2]
    for nm, st in forms.items():
        cols = comp + st
        v = []
        for s in range(10, 30):
            tr, te = make_split("hoip", "group", 0, s)
            A = np.column_stack([np.ones(len(y)), H[cols].values])
            c = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
            v.append(r2_poly(y[te], A[te] @ c, g[te]))
        A = np.column_stack([np.ones(len(y)), H[cols].values])
        c = np.linalg.lstsq(A, y, rcond=None)[0]
        pj = np.column_stack([np.ones(len(Jt)), Jt[cols].values]) @ c
        rows.append(dict(law=nm, hoip_fresh_poly=np.mean(v),
                         jarvis_transfer_poly=r2_poly(Jt.gap_opt.values, pj, Jt.formula.values),
                         jarvis_lofo_poly=lofo(multi, st, "gap_opt")))
    R = pd.DataFrame(rows).round(3)
    R.to_csv(OUT / "ringdef_laws.csv", index=False)
    lines.append(R.to_string(index=False))
    txt = "\n".join(lines)
    print(txt)
    (OUT / "ringdef_test.txt").write_text(txt)


if __name__ == "__main__":
    main()
