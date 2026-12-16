"""Phase 8a: alignment audit between HOIP and JARVIS before any cross-dataset claim.

    python scripts/align_audit.py --jobs 12   -> results/phase8/align_*.csv, align_audit.txt

1. Bond-aware geometry for every HOIP and JARVIS structure (topo_sr/geo_bonded.py):
   connectivity (links per B), bridging fraction, true bridge angles.
2. Cell-size invariance of <p>_BH1: original vs 2x2x2 supercell (HOIP sample) and vs the
   primitive cell (JARVIS).
3. Functional: does the topo-vs-geometry ranking within HOIP change with GGA instead of HSE gaps?
"""
import argparse
import sys
import tempfile
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "phase8"
OUT.mkdir(parents=True, exist_ok=True)


def _hoip_cif(i):
    return str(ROOT / "data" / "raw" / "hoip_kim2017" / "cifs" / f"{i}.cif")


def pmean(path):
    from run_phase5 import GROUPS, _group_of
    from topo_sr import cycle_tokens as CT
    tok, _ = CT.cycles(path)
    tok = np.asarray(tok, float)
    if not len(tok):
        return np.nan, 0
    sel = _group_of(tok[None])[0] == GROUPS.index("B_H1")
    f = CT.FEATS.index("pers")
    return (tok[sel, f].mean() if sel.any() else np.nan), int(sel.sum())


def job_geo(path):
    from topo_sr.geo_bonded import bonded_geo
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return bonded_geo(path)
        except Exception:  # noqa: BLE001
            return np.full(8, np.nan)


def job_cell(args):
    path, mode = args
    from pymatgen.core import Structure
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = Structure.from_file(path)
        s2 = s * (2, 2, 2) if mode == "super" else s.get_primitive_structure(tolerance=0.1)
    with tempfile.NamedTemporaryFile(suffix=".cif", delete=False) as fh:
        tmp = fh.name
    s2.to(filename=tmp)
    p0, n0 = pmean(path)
    p1, n1 = pmean(tmp)
    Path(tmp).unlink()
    return p0, n0, p1, n1, len(s), len(s2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    from topo_sr.geo_bonded import BONDED_NAMES
    from topo_sr.pipeline_real import load
    hoip, _, _ = load("hoip")
    hdir = ROOT / "data" / "raw" / "hoip_kim2017" / "cif" / "cif_merge"
    hpaths = [str(hdir / f"{int(i):04d}.cif") for i in hoip.id]
    missing = sum(not Path(p).is_file() for p in hpaths)
    jar = pd.read_csv(OUT.parent / "phase7" / "jarvis_terms.csv")
    jpaths = [str(ROOT / "data" / "raw" / "jarvis" / "cifs" / f"{i}.cif") for i in jar.id]
    lines = [f"HOIP cif found {len(hpaths) - missing}/{len(hpaths)}"]
    with Pool(a.jobs) as pool:
        hg = np.array(pool.map(job_geo, hpaths, chunksize=8))
        jg = np.array(pool.map(job_geo, jpaths, chunksize=4))
        HG = pd.DataFrame(hg, columns=BONDED_NAMES).assign(id=hoip.id.values, formula=hoip.formula.values)
        JG = pd.DataFrame(jg, columns=BONDED_NAMES).assign(id=jar.id.values, formula=jar.formula.values)
        HG.to_csv(OUT / "align_hoip_bonded.csv", index=False)
        JG.to_csv(OUT / "align_jarvis_bonded.csv", index=False)
        for nm, G in (("HOIP", HG), ("JARVIS", JG)):
            lk = G.links_B.round()
            lines.append(f"{nm}: links per B distribution {lk.value_counts().sort_index().to_dict()}")
            lines.append(f"{nm}: f_bridge median {G.f_bridge.median():.2f}; true bridge angle median "
                         f"{G.bBXB_mean.median():.1f}, min-angle quartiles "
                         f"{np.nanpercentile(G.bBXB_min, [5, 25, 50, 75]).round(1).tolist()}; CN_B median {G.CN_B.median()}")
        rng = np.random.default_rng(0)
        samp = rng.choice(len(hpaths), 60, replace=False)
        sc = pool.map(job_cell, [(hpaths[i], "super") for i in samp])
        pc = pool.map(job_cell, [(p, "prim") for p in jpaths])
    for nm, res in (("HOIP 2x2x2 supercell", sc), ("JARVIS primitive cell", pc)):
        r = np.array(res, float)
        ok = ~np.isnan(r[:, 0]) & ~np.isnan(r[:, 2])
        d = np.abs(r[ok, 0] - r[ok, 2])
        lines.append(f"{nm}: n={ok.sum()} atoms {np.median(r[:, 4]):.0f}->{np.median(r[:, 5]):.0f}; "
                     f"|d<p>| median {np.median(d):.4f} max {d.max():.4f} A; corr {np.corrcoef(r[ok, 0], r[ok, 2])[0, 1]:.4f}; "
                     f"classes {np.median(r[:, 1]):.0f}->{np.median(r[:, 3]):.0f}")
    pd.DataFrame(sc, columns=["p0", "n0", "p1", "n1", "atoms0", "atoms1"]).to_csv(OUT / "align_supercell.csv", index=False)
    pd.DataFrame(pc, columns=["p0", "n0", "p1", "n1", "atoms0", "atoms1"]).assign(id=jar.id.values).to_csv(
        OUT / "align_primitive.csv", index=False)
    # 3. functional within HOIP
    from consensus_law import FORMS, terms
    from run_phase4 import metrics
    from topo_sr.pipeline_real import make_split
    T, _, g = terms()
    for tgt in ("gap_hse", "gap_gga"):
        y = hoip[tgt].values.astype(float)
        res = {}
        for nm in ("geo", "geo_angle_BB", "topo1", "hybrid"):
            v = []
            for s in range(10, 30):
                tr, te = make_split("hoip", "group", 0, s)
                A = np.column_stack([np.ones(len(y)), T[FORMS[nm]].values])
                c = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
                v.append(metrics(y[te], A[te] @ c, g[te])["r2_poly"])
            res[nm] = np.mean(v)
        lines.append(f"HOIP target {tgt}: poly R2 " + ", ".join(f"{k} {v:.3f}" for k, v in res.items()))
    lines.append(f"HOIP corr(gap_hse, gap_gga) {np.corrcoef(hoip.gap_hse, hoip.gap_gga)[0, 1]:.3f}; "
                 f"slope {np.polyfit(hoip.gap_gga, hoip.gap_hse, 1).round(3).tolist()}")
    txt = "\n".join(lines)
    print(txt)
    (OUT / "align_audit.txt").write_text(txt)


if __name__ == "__main__":
    main()
