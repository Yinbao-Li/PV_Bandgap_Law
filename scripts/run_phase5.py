"""Phase 5: representative-cycle Transformer on HOIP band gaps.

    python scripts/run_phase5.py --out results/phase5 --jobs 24

Methods
  ctf, ctf_nob, cds      cycle Transformer (distance-biased attention), without
                         the distance bias, DeepSets; context token = composition
  ctf_geo                cycle Transformer, context = composition + geometry
  gbm_cyc                GBM on composition + cycle tokens aggregated per
                         (cloud, dim): count, mean and max of every descriptor
                         (same information, no relations between cycles)
  gbm_<sets>             references: chem+geo, chem+ph, chem+geo+ph, chem+geo+cyc
Splits and metrics as in phase 4 (group / random / loo_Sn; R2, polymorph R2).
For ctf / ctf_geo on group and random splits also:
  occlusion by (cloud, dim) group; 'relations' = drop when the inter-cycle
  distances are shuffled within each structure; CLS attention per group and
  mean token-token attention by (group, group, distance bin) of the last layer.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from topo_sr import cycle_tokens as CT  # noqa: E402
from topo_sr.ph_features import CLOUDS  # noqa: E402
from topo_sr.pipeline_real import load, make_split  # noqa: E402
from run_phase4 import metrics  # noqa: E402

PROC = ROOT / "data" / "processed"
D = {}
NUM = [i for i, f in enumerate(CT.FEATS) if f not in ("H1", "H2") and not f.startswith("c_")]


def _group_of(tok):
    """(cloud index, dim) per token -> group id = ci * 2 + (dim - 1); -1 for padding."""
    ci = tok[..., 5:5 + len(CLOUDS)].argmax(-1)
    return ci * 2 + tok[..., 4].astype(int)


GROUPS = [f"{c}_H{d}" for c in CLOUDS for d in (1, 2)]


def _init():
    import torch
    torch.set_num_threads(2)
    df, chem, target = load("hoip")
    z = np.load(PROC / "hoip_cycles.npz")
    assert (z["ids"] == df["id"].astype(int).values).all()
    S = {"chem": (df[chem].values.astype(float), list(chem))}
    for nm in ("ph", "geo"):
        t = pd.read_csv(PROC / f"hoip_{nm}.csv")
        S[nm] = (t.drop(columns="id").values.astype(float), [c for c in t.columns if c != "id"])
    tok, mask, dist = z["tokens"], z["mask"], z["dist"]
    grp = np.where(mask, _group_of(tok), -1)
    agg, names = [], []
    for g, gn in enumerate(GROUPS):                      # cycle aggregates for GBM
        sel = (grp == g)[..., None]
        cnt = sel.sum(1)
        x = np.where(sel, tok[..., NUM], np.nan)
        with np.errstate(all="ignore"):
            agg += [cnt, np.nan_to_num(np.nanmean(x, 1)), np.nan_to_num(np.nanmax(x, 1))]
        names += [f"{gn}_n"] + [f"{gn}_mean_{CT.FEATS[i]}" for i in NUM] + [f"{gn}_max_{CT.FEATS[i]}" for i in NUM]
    S["cyc"] = (np.hstack(agg), names)
    D.update(S=S, y=df[target].values.astype(float), g=df["formula"].values, tok=tok, mask=mask, dist=dist, grp=grp)


def _gbm(seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, max_leaf_nodes=15,
                                         l2_regularization=1.0, early_stopping=False, random_state=seed)


def _X(parts):
    return np.hstack([D["S"][p][0] for p in parts.split("+")])


def _analyse(pred, te, ctx, y, g, seed):
    tok, mask, dist, grp = D["tok"][te], D["mask"][te], D["dist"][te], D["grp"][te]
    p0, att = pred(tok, mask, dist, ctx[te], keep_attn=True)
    base = metrics(y[te], p0, g[te])
    occ = {}
    for gi, gn in enumerate(GROUPS):
        occ[gn] = base["r2_poly"] - metrics(y[te], pred(tok, mask & (grp != gi), dist, ctx[te]), g[te])["r2_poly"]
    rng = np.random.default_rng(seed)
    dsh = dist.copy()
    for k in range(len(te)):                             # shuffle which cycle pairs are near each other
        n = int(mask[k].sum())
        p = rng.permutation(n)
        dsh[k, :n, :n] = dist[k][np.ix_(p, p)]
    sh = metrics(y[te], pred(tok, mask, dsh, ctx[te]), g[te])
    occ["relations_r2"] = base["r2"] - sh["r2"]
    occ["relations_r2_poly"] = base["r2_poly"] - sh["r2_poly"]
    a = att.mean(1)                                      # (B, T+2, T+2), heads averaged
    cls = a[:, 0, 2:]
    cls_g = {gn: float(cls[grp == gi].sum() / len(te)) for gi, gn in enumerate(GROUPS)}
    cls_g["composition"] = float(a[:, 0, 1].mean())
    pair = {}
    tt = a[:, 2:, 2:]
    bins = np.digitize(dist, [2, 4, 6, 8])
    for gi in range(len(GROUPS)):
        for gj in range(len(GROUPS)):
            for bb in range(5):
                m = (grp[:, :, None] == gi) & (grp[:, None, :] == gj) & (bins == bb) & mask[:, :, None] & mask[:, None, :]
                if m.sum() >= 20:
                    pair[f"{GROUPS[gi]}->{GROUPS[gj]}@{bb}"] = (float(tt[m].mean()), int(m.sum()))
    return dict(occlusion=occ, cls_attention=cls_g, pair_attention=pair)


def _work(c):
    try:
        t0 = time.time()
        tr, te = make_split("hoip", c["split"], 0, c["seed"])
        y, g, meth = D["y"], D["g"], c["method"]
        extra = {}
        if meth.startswith("gbm_"):
            X = _X(meth[4:])
            p = _gbm(c["seed"]).fit(X[tr], y[tr]).predict(X[te])
        else:
            from topo_sr.cycle_models import fit
            ctx = _X("chem+geo" if meth == "ctf_geo" else "chem")
            kind = "ctf" if meth == "ctf_geo" else meth
            pred = fit(kind, D["tok"][tr], D["mask"][tr], D["dist"][tr], ctx[tr], y[tr], seed=c["seed"])
            p = pred(D["tok"][te], D["mask"][te], D["dist"][te], ctx[te])
            extra["epochs"] = pred.epochs
            if meth in ("ctf", "ctf_geo") and c["split"] != "loo_Sn":
                extra.update(_analyse(pred, te, ctx, y, g, c["seed"]))
        return dict(c, **metrics(y[te], p, g[te]), time_s=time.time() - t0, **extra), None
    except Exception:  # noqa: BLE001
        return None, dict(c, error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase5")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--methods", nargs="*", default=["gbm_chem+geo", "gbm_chem+ph", "gbm_chem+geo+ph", "gbm_chem+cyc",
                                                     "gbm_chem+geo+cyc", "ctf", "ctf_nob", "cds", "ctf_geo"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_f, err_f = out / "results.jsonl", out / "errors.jsonl"
    done = set()
    if res_f.exists():
        done = {(r["split"], r["seed"], r["method"]) for r in map(json.loads, res_f.read_text().splitlines())}
    cfgs = [dict(split=sp, seed=s, method=m) for m in a.methods for sp in ("group", "random", "loo_Sn")
            for s in range(3 if sp == "loo_Sn" else a.seeds) if (sp, s, m) not in done]
    cfgs.sort(key=lambda c: c["method"].startswith("gbm"))
    print(f"{len(done)} done, {len(cfgs)} jobs on {a.jobs} procs", flush=True)
    t0, ok, bad = time.time(), 0, 0
    with Pool(a.jobs, initializer=_init) as pool, res_f.open("a") as fr, err_f.open("a") as fe:
        for row, err in pool.imap_unordered(_work, cfgs):
            if err:
                bad += 1
                fe.write(json.dumps(err) + "\n")
                fe.flush()
                print("ERROR", err["method"], err["split"], err["error"].splitlines()[-1], flush=True)
                continue
            ok += 1
            fr.write(json.dumps(row) + "\n")
            fr.flush()
            print(f"[{ok + bad}/{len(cfgs)}] {row['method']} {row['split']} s{row['seed']} r2 {row['r2']:.3f} "
                  f"poly {row['r2_poly']:.3f} ep {row.get('epochs')} | {(time.time() - t0) / 60:.1f}m", flush=True)
    print(f"done: {ok} ok, {bad} errors, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
