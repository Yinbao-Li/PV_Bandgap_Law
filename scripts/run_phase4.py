"""Phase 4: crystal-structure persistent homology + Transformer on HOIP band gaps.

    python scripts/run_phase4.py --out results/phase4 --jobs 14

Feature sets: chem (17 composition descriptors), ph (90 PH summaries),
geo (14 crystal-chemistry geometry descriptors) and rdf (partial RDFs), the
two non-topological structure controls; '+' joins sets, both = chem+ph.
Methods:
  gbm_<sets>               gradient boosting, e.g. gbm_chem+geo+ph
  tf_{ph,both}             persistence-diagram Transformer (tokens = bars;
                           'both' adds a composition token)
  ds_both                  DeepSets ablation (no attention)
  pysr_{chem,both}         PySR regression on the GBM top-10 of the feature set
Splits: group (20 % of formulas held out, seeds 0-9), random (seeds 0-9),
loo_Sn (all Sn compounds held out; seeds 0-2 vary the model only).
Metrics: test R2, MAE, and polymorph R2 = R2 after removing each formula's
test-set mean from both y and the prediction (formulas with >= 2 test rows):
how well the model ranks structures of the same composition, which
composition descriptors cannot do at all.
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
from topo_sr import ph_features as F  # noqa: E402
from topo_sr.pipeline_real import load, make_split  # noqa: E402

PROC = ROOT / "data" / "processed"
TOKEN_CAP = 8          # most persistent bars kept per (cloud, dim): <= 120 tokens
D = {}


def _init():
    import torch
    torch.set_num_threads(2)
    df, chem, target = load("hoip")
    ph = pd.read_csv(PROC / "hoip_ph.csv")
    assert (ph["id"].values == df["id"].astype(int).values).all()
    z = np.load(PROC / "hoip_ph_tokens.npz")
    assert (z["ids"] == ph["id"].values).all()
    tok, mask = F.cap_tokens(z["tokens"], z["mask"], TOKEN_CAP)
    D.update(df=df, y=df[target].values.astype(float), Xc=df[chem].values.astype(float),
             tok=tok, mask=mask, formula=df["formula"].values)
    D["sets"] = {"chem": (df[chem].values.astype(float), list(chem))}
    for nm in ("ph", "geo", "rdf"):
        f = PROC / f"hoip_{nm}.csv"
        if f.exists():
            t = pd.read_csv(f)
            assert (t["id"].values == df["id"].astype(int).values).all()
            D["sets"][nm] = (t.drop(columns="id").values.astype(float), [c for c in t.columns if c != "id"])


def metrics(y, p, g):
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    yc, pc, keep = y.copy(), p.copy(), np.zeros(len(y), bool)
    for f in np.unique(g):
        i = g == f
        if i.sum() >= 2:
            yc[i] -= y[i].mean()
            pc[i] -= p[i].mean()
            keep |= i
    r2p = 1 - ((yc[keep] - pc[keep]) ** 2).sum() / max((yc[keep] ** 2).sum(), 1e-12) if keep.any() else np.nan
    return dict(r2=float(r2), mae=float(np.abs(y - p).mean()), r2_poly=float(r2p), n_poly=int(keep.sum()))


def _X(fs):
    """'chem', 'ph', 'geo', 'rdf' or a '+'-joined combination; 'both' = chem+ph."""
    parts = ["chem", "ph"] if fs == "both" else fs.split("+")
    return (np.hstack([D["sets"][p][0] for p in parts]), sum((D["sets"][p][1] for p in parts), []))


def _gbm(seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, max_leaf_nodes=15,
                                         l2_regularization=1.0, early_stopping=False, random_state=seed)


def _work(c):
    try:
        t0 = time.time()
        tr, te = make_split("hoip", c["split"], 0, c["seed"])
        y, g = D["y"], D["formula"]
        meth = c["method"]
        extra = {}
        if meth.startswith("gbm_"):
            X, _ = _X(meth[4:])
            p = _gbm(c["seed"]).fit(X[tr], y[tr]).predict(X[te])
        elif meth.startswith(("tf_", "ds_")):
            from topo_sr.ph_models import fit
            chem = None
            if meth.endswith("both"):
                mu, sd = D["Xc"][tr].mean(0), D["Xc"][tr].std(0) + 1e-9
                chem = (D["Xc"] - mu) / sd
            tok, mask = D["tok"], D["mask"]
            pred = fit(meth[:2], tok[tr], mask[tr], chem[tr] if chem is not None else None, y[tr], seed=c["seed"])
            ch = lambda idx: chem[idx] if chem is not None else None  # noqa: E731
            p = pred(tok[te], mask[te], ch(te))
            extra["epochs"] = pred.epochs
            if meth == "tf_both" and c["split"] != "loo_Sn":       # group-occlusion importance
                base = metrics(y[te], p, g[te])["r2"]
                imp = {}
                for ci, cl in enumerate(F.CLOUDS):
                    for d in F.DIMS:
                        sel = (tok[te][..., 3 + d] == 1) & (tok[te][..., 3 + len(F.DIMS) + ci] == 1)
                        imp[f"{cl}_H{d}"] = base - metrics(y[te], pred(tok[te], mask[te] & ~sel, ch(te)), g[te])["r2"]
                imp["chem"] = base - metrics(y[te], pred(tok[te], mask[te], np.zeros_like(chem[te])), g[te])["r2"]
                imp["all_PH"] = base - metrics(y[te], pred(tok[te], np.zeros_like(mask[te]), ch(te)), g[te])["r2"]
                extra["occlusion"] = imp
        elif meth.startswith("pysr_"):
            from topo_sr.pysr_class import run_pysr_reg
            X, names = _X(meth[5:])
            imp = _gbm(c["seed"]).fit(X[tr], y[tr])
            from sklearn.inspection import permutation_importance
            sub = np.random.default_rng(c["seed"]).choice(tr, min(400, len(tr)), replace=False)
            pi = permutation_importance(imp, X[sub], y[sub], n_repeats=3, random_state=c["seed"]).importances_mean
            top = np.argsort(-pi)[:10]
            r = run_pysr_reg(X[tr][:, top], y[tr], X[:, top], [names[i] for i in top], c["pysr_iters"], c["seed"])
            p = r["f_all"][te]
            p = np.where(np.isfinite(p), p, y[tr].mean())
            extra.update(expr=r["expr"], used=r["used"], complexity=r["complexity"],
                         screened=[names[i] for i in top], pysr_time=r["time_s"])
        else:
            raise ValueError(meth)
        row = dict(c, **metrics(y[te], p, g[te]), n_train=len(tr), n_test=len(te), time_s=time.time() - t0, **extra)
        return row, None
    except Exception:  # noqa: BLE001
        return None, dict(c, error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase4")
    ap.add_argument("--jobs", type=int, default=14)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--pysr_seeds", type=int, default=5)
    ap.add_argument("--pysr_iters", type=int, default=300)
    ap.add_argument("--methods", nargs="*",
                    default=["gbm_chem", "gbm_geo", "gbm_ph", "gbm_chem+geo", "gbm_chem+rdf", "gbm_chem+ph",
                             "gbm_chem+geo+ph", "tf_ph", "tf_both", "ds_both",
                             "pysr_chem", "pysr_chem+geo", "pysr_chem+ph", "pysr_chem+geo+ph"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_f, err_f = out / "results.jsonl", out / "errors.jsonl"
    done = set()
    if res_f.exists():
        for line in res_f.read_text().splitlines():
            r = json.loads(line)
            done.add((r["split"], r["seed"], r["method"]))
    cfgs = []
    for m in a.methods:
        ns = a.pysr_seeds if m.startswith("pysr") else a.seeds
        for sp in ("group", "random", "loo_Sn"):
            for s in range(3 if sp == "loo_Sn" else ns):
                if (sp, s, m) not in done:
                    cfgs.append(dict(split=sp, seed=s, method=m, pysr_iters=a.pysr_iters))
    cfgs.sort(key=lambda c: (not c["method"].startswith("gbm"), not c["method"].startswith("pysr")))
    print(f"{len(done)} done, {len(cfgs)} jobs on {a.jobs} procs", flush=True)
    t0, ok, bad = time.time(), 0, 0
    with Pool(a.jobs, initializer=_init) as pool, res_f.open("a") as fr, err_f.open("a") as fe:
        for row, err in pool.imap_unordered(_work, cfgs):
            if err:
                bad += 1
                fe.write(json.dumps(err) + "\n")
                fe.flush()
                print("ERROR", err["method"], err["split"], err["seed"], err["error"].splitlines()[-1], flush=True)
                continue
            ok += 1
            fr.write(json.dumps(row) + "\n")
            fr.flush()
            print(f"[{ok + bad}/{len(cfgs)}] {row['method']} {row['split']} s{row['seed']} r2 {row['r2']:.3f} "
                  f"poly {row['r2_poly']:.3f} | {(time.time() - t0) / 60:.1f}m", flush=True)
    print(f"done: {ok} ok, {bad} errors, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
