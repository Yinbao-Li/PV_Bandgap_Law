"""Phase 8b: is topology's edge in HOIP about connectivity changes between polymorphs?

    python scripts/connectivity_test.py --jobs 12   -> results/phase8/connectivity_*.{csv,txt}

* bond-aware geometry at two bond tolerances (1.25, 1.40 x shortest B-X; lone-pair check)
* connectivity class per structure (bridges per B: 0, 2, 4, 6+) by B element
* aligned geometric laws built on true bridges / connectivity vs the topological law,
  on HOIP fresh splits (seeds 10-29) and transferred to JARVIS
* HOIP stratified: formulas whose polymorphs share one connectivity class vs mixed
"""
import argparse
import sys
import warnings
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "phase8"


def job(path, tol):
    from topo_sr.geo_bonded import bonded_geo
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return bonded_geo(path, tol)
        except Exception:  # noqa: BLE001
            return np.full(8, np.nan)


def r2_poly(y, p, g):
    s = pd.Series
    yc = y - s(y).groupby(g).transform("mean").values
    pc = p - s(p).groupby(g).transform("mean").values
    keep = s(g).map(s(g).value_counts()).values >= 2
    return 1 - ((yc[keep] - pc[keep]) ** 2).sum() / (yc[keep] ** 2).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    from consensus_law import terms
    from topo_sr.geo_bonded import BONDED_NAMES
    from topo_sr.pipeline_real import load, make_split
    hoip, _, _ = load("hoip")
    hdir = ROOT / "data" / "raw" / "hoip_kim2017" / "cif" / "cif_merge"
    hp = [str(hdir / f"{int(i):04d}.cif") for i in hoip.id]
    J = pd.read_csv(ROOT / "results" / "phase7" / "jarvis_terms.csv")
    jp = [str(ROOT / "data" / "raw" / "jarvis" / "cifs" / f"{i}.cif") for i in J.id]
    lines = []
    G = {}
    with Pool(a.jobs) as pool:
        for tol in (1.25, 1.40):
            G[("H", tol)] = pd.DataFrame(pool.map(partial(job, tol=tol), hp, chunksize=8), columns=BONDED_NAMES)
            G[("J", tol)] = pd.DataFrame(pool.map(partial(job, tol=tol), jp, chunksize=4), columns=BONDED_NAMES)
    for (d, tol), df in G.items():
        df.to_csv(OUT / f"connectivity_{d}_{tol}.csv", index=False)
    for tol in (1.25, 1.40):
        cls = G[("H", tol)].links_B.round().clip(upper=6)
        tab = pd.crosstab(hoip.B, cls)
        lines.append(f"HOIP tol {tol}: bridges/B by metal\n{tab.to_string()}")
        lines.append(f"JARVIS tol {tol}: {G[('J', tol)].links_B.round().clip(upper=6).value_counts().sort_index().to_dict()}")
    T, y, g = terms()
    tol = 1.40
    HB, JB = G[("H", tol)], G[("J", tol)]
    comp = ["sqrt(vol_fu/Z_X)", "EN_X", "EN_B"]
    H = pd.concat([T[comp + ["<pers>_BH1", "BX_offc", "log(BXB_min)"]].reset_index(drop=True), HB], axis=1)
    Jt = pd.concat([J[comp + ["<pers>_BH1", "BX_offc", "log(BXB_min)"]].reset_index(drop=True), JB], axis=1)
    H = H.fillna(H.median())
    Jt = Jt.fillna(H.median())
    forms = {
        "geo A (old)": comp + ["BX_offc", "log(BXB_min)"],
        "geo bridges": comp + ["bBXB_mean", "bBB_mean"],
        "geo bridges+conn": comp + ["bBXB_mean", "bBB_mean", "links_B", "f_bridge"],
        "geo bridges+conn+offc": comp + ["bBXB_mean", "bBB_mean", "links_B", "f_bridge", "bBX_offc"],
        "topo <p>": comp + ["<pers>_BH1"],
        "topo + conn": comp + ["<pers>_BH1", "links_B", "f_bridge"],
        "topo + conn + offc": comp + ["<pers>_BH1", "links_B", "f_bridge", "bBX_offc"],
    }
    # HOIP fresh splits
    conn = HB.links_B.round().clip(upper=6)
    const = pd.Series(conn.values).groupby(g).transform("nunique").values == 1
    lines.append(f"\nHOIP structures in formulas with one connectivity class: {const.sum()} / {len(const)} "
                 f"({pd.Series(g[const]).nunique()} formulas)")
    res = []
    for nm, cols in forms.items():
        v, vc, vm = [], [], []
        for s in range(10, 30):
            tr, te = make_split("hoip", "group", 0, s)
            A = np.column_stack([np.ones(len(y)), H[cols].values])
            c = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
            p = A @ c
            v.append(r2_poly(y[te], p[te], g[te]))
            m = te[const[te]]
            vc.append(r2_poly(y[m], p[m], g[m]))
            m = te[~const[te]]
            vm.append(r2_poly(y[m], p[m], g[m]))
        A = np.column_stack([np.ones(len(y)), H[cols].values])
        c = np.linalg.lstsq(A, y, rcond=None)[0]
        pj = np.column_stack([np.ones(len(Jt)), Jt[cols].values]) @ c
        ok = J.gap_opt.notna().values
        res.append(dict(law=nm, hoip_poly=np.mean(v), hoip_poly_constconn=np.mean(vc), hoip_poly_mixedconn=np.mean(vm),
                        jarvis_transfer_poly=r2_poly(J.gap_opt.values[ok], pj[ok], J.formula.values[ok])))
    R = pd.DataFrame(res).round(3)
    R.to_csv(OUT / "connectivity_laws.csv", index=False)
    lines.append(R.to_string(index=False))
    txt = "\n".join(lines)
    print(txt)
    (OUT / "connectivity_test.txt").write_text(txt)


if __name__ == "__main__":
    main()
