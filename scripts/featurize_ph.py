"""Persistent-homology features for every HOIP structure (phase 4).

    python scripts/featurize_ph.py [--jobs 16]

Writes data/processed/hoip_ph.csv (id + interpretable PH summaries, constant
columns dropped) and data/processed/hoip_ph_tokens.npz (padded diagram tokens,
mask, ids), aligned with data/processed/hoip.csv by id.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from topo_sr import ph_features as F  # noqa: E402

CIF = ROOT / "data" / "raw" / "hoip_kim2017" / "cif" / "cif_merge"
PROC = ROOT / "data" / "processed"


def work(i):
    dg = F.diagrams(CIF / f"{i:04d}.cif")
    return i, F.summaries(dg), F.tokens(dg)


def work_geo(i):
    from topo_sr import geo_features as G
    p = CIF / f"{i:04d}.cif"
    return i, G.geo(p), G.rdf(p)


def main_geo(jobs):
    from topo_sr import geo_features as G
    ids = pd.read_csv(PROC / "hoip.csv")["id"].astype(int).tolist()
    with Pool(jobs) as p:
        res = sorted(p.map(work_geo, ids, chunksize=8))
    for k, names, fn in ((1, G.GEO_NAMES, "hoip_geo.csv"), (2, G.rdf_names(), "hoip_rdf.csv")):
        df = pd.DataFrame(np.array([r[k] for r in res]), columns=names)
        df = df.loc[:, df.std() > 1e-9]
        df.insert(0, "id", [r[0] for r in res])
        df.to_csv(PROC / fn, index=False)
        print(fn, df.shape[1] - 1, "features")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--geo", action="store_true", help="geometric + RDF control descriptors instead")
    a = ap.parse_args()
    if a.geo:
        return main_geo(a.jobs)
    ids = pd.read_csv(PROC / "hoip.csv")["id"].astype(int).tolist()
    with Pool(a.jobs) as p:
        res = sorted(p.map(work, ids, chunksize=8))
    S = np.array([r[1] for r in res])
    df = pd.DataFrame(S, columns=F.summary_names())
    df = df.loc[:, df.std() > 1e-9]
    df.insert(0, "id", [r[0] for r in res])
    df.to_csv(PROC / "hoip_ph.csv", index=False)
    T = max(len(r[2]) for r in res)
    tok = np.zeros((len(res), T, F.TOKEN_DIM), np.float32)
    mask = np.zeros((len(res), T), bool)
    for k, r in enumerate(res):
        tok[k, :len(r[2])] = r[2]
        mask[k, :len(r[2])] = True
    np.savez_compressed(PROC / "hoip_ph_tokens.npz", tokens=tok, mask=mask, ids=np.array([r[0] for r in res]))
    print(f"{len(res)} structures, {df.shape[1] - 1} PH summaries, tokens {tok.shape}, "
          f"mean tokens {mask.sum(1).mean():.0f}")


if __name__ == "__main__":
    main()
