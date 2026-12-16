"""Phase 8c: dimensionless (scale-aligned) ring persistence, developed on HOIP + JARVIS.

    python scripts/scalefree_test.py --jobs 12  -> results/phase8/scalefree_*.{csv,txt}

<p> is a length; lattice scale differs between functionals and between B/X pairs.
Candidates (all averaged over B-sublattice H1 classes):
  p        <pers>                       (current law, A)
  p_rel    <pers / death>               (scale-free per ring)
  p_bx     <pers> / mean bonded B-X     (bond-normalised)
  p_bb     <pers> / mean bridged B-B    (B-B-normalised)
Evaluation (development sets only): HOIP fresh group splits (seeds 10-29) polymorph R2;
JARVIS (OptB88vdW) transfer from HOIP and leave-one-formula-out within JARVIS.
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


def ring_stats(tok):
    from run_phase5 import GROUPS, _group_of
    from topo_sr import cycle_tokens as CT
    f = {n: i for i, n in enumerate(CT.FEATS)}
    tok = np.asarray(tok, float)
    if tok.ndim != 2 or not len(tok):
        return np.nan, np.nan, 0
    sel = _group_of(tok[None])[0] == GROUPS.index("B_H1")
    if not sel.any():
        return np.nan, np.nan, 0
    p = tok[sel, f["pers"]]
    d = np.maximum(tok[sel, f["death"]], 1e-6)
    return p.mean(), (p / d).mean(), int(sel.sum())


def jtok(path):
    from topo_sr import cycle_tokens as CT
    try:
        tok, _ = CT.cycles(path)
        return ring_stats(tok)
    except Exception:  # noqa: BLE001
        return np.nan, np.nan, 0


def r2_poly(y, p, g):
    s = pd.Series
    yc = y - s(y).groupby(g).transform("mean").values
    pc = p - s(p).groupby(g).transform("mean").values
    keep = s(g).map(s(g).value_counts()).values >= 2
    return 1 - ((yc[keep] - pc[keep]) ** 2).sum() / (yc[keep] ** 2).sum()


def lofo(D, cols, gap):
    yc = (D[gap] - D.groupby("formula")[gap].transform("mean")).values
    Xc = (D[cols] - D.groupby("formula")[cols].transform("mean")).values
    pred = np.zeros(len(D))
    for f_ in D.formula.unique():
        te = (D.formula == f_).values
        w = np.linalg.lstsq(Xc[~te], yc[~te], rcond=None)[0]
        pred[te] = Xc[te] @ w
    return 1 - ((yc - pred) ** 2).sum() / (yc ** 2).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    from consensus_law import terms
    from topo_sr.pipeline_real import make_split
    T, y, g = terms()
    z = np.load(ROOT / "data" / "processed" / "hoip_cycles.npz")
    hs = np.array([ring_stats(t[m]) for t, m in zip(z["tokens"], z["mask"])], float)
    HB = pd.read_csv(OUT / "connectivity_H_1.4.csv")
    JB = pd.read_csv(OUT / "connectivity_J_1.4.csv")
    J = pd.read_csv(ROOT / "results" / "phase7" / "jarvis_terms.csv")
    jp = [str(ROOT / "data" / "raw" / "jarvis" / "cifs" / f"{i}.cif") for i in J.id]
    with Pool(a.jobs) as pool:
        js = np.array(pool.map(jtok, jp), float)
    comp = ["sqrt(vol_fu/Z_X)", "EN_X", "EN_B"]

    def build(base, st, B):
        D = base[comp].reset_index(drop=True).copy()
        D["p"], D["p_rel"] = st[:, 0], st[:, 1]
        D["p_bx"] = st[:, 0] / B.bBX_mean.values
        D["p_bb"] = st[:, 0] / B.bBB_mean.values
        D["offc"] = B.bBX_offc.values
        D["bBXB_mean"], D["bBB_mean"] = B.bBXB_mean.values, B.bBB_mean.values
        D["BX_offc_old"], D["logBXBmin_old"] = base["BX_offc"].values, base["log(BXB_min)"].values
        return D
    H = build(T, hs, HB)
    Jt = build(J, js, JB)
    med = H.median()
    H, Jt = H.fillna(med), Jt.fillna(med)
    Jt["formula"], Jt["gap_opt"] = J.formula.values, J.gap_opt.values
    forms = {"geo A (old)": ["BX_offc_old", "logBXBmin_old"], "geo bridges+offc": ["bBXB_mean", "bBB_mean", "offc"],
             "p": ["p"], "p_rel": ["p_rel"], "p_bx": ["p_bx"], "p_bb": ["p_bb"],
             "p_rel+offc": ["p_rel", "offc"], "p_bx+offc": ["p_bx", "offc"], "p+offc": ["p", "offc"]}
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
        rows.append(dict(law=nm, hoip_fresh_poly=np.mean(v), hoip_fresh_sd=np.std(v),
                         jarvis_transfer_poly=r2_poly(Jt.gap_opt.values, pj, Jt.formula.values),
                         jarvis_lofo_poly=lofo(multi, st, "gap_opt")))
    R = pd.DataFrame(rows).round(3)
    R.to_csv(OUT / "scalefree_laws.csv", index=False)
    # within-formula Spearman with the gap, per dataset
    from scipy.stats import spearmanr
    lines = [R.to_string(index=False), ""]
    for nm, D, yy, gg in (("HOIP", H, y, g), ("JARVIS", Jt, Jt.gap_opt.values, Jt.formula.values)):
        for col in ("p", "p_rel", "p_bx", "p_bb", "bBXB_mean"):
            rr = []
            for f_ in pd.unique(gg):
                m = gg == f_
                if m.sum() >= 3 and D[col].values[m].std() > 0:
                    rr.append(spearmanr(D[col].values[m], yy[m])[0])
            rr = np.array(rr)
            lines.append(f"{nm:6s} within-formula rho({col:9s}, gap): median {np.nanmedian(rr):+.2f}, "
                         f"negative {np.sum(rr < 0)}/{np.sum(~np.isnan(rr))}")
    txt = "\n".join(lines)
    print(txt)
    (OUT / "scalefree_test.txt").write_text(txt)


if __name__ == "__main__":
    main()
