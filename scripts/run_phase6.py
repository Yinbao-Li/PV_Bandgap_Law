"""Phase 6: is the HOIP band gap additive over topological cycles?  Distil the law.

    python scripts/run_phase6.py grid --out results/phase6 --jobs 24
    python scripts/run_phase6.py law  --out results/phase6 --jobs 20

grid: add_nc / add / add_pair (additive_models.py) on the phase-4/5 splits;
      compared in the report with phase 5's non-additive DeepSets (cds).
law:  for 5 group splits, fit add_nc on the training rows, take its learned
      parts (g(composition) and every cycle's contribution phi), choose the
      three groups whose mean contribution varies most between structures, and
      let PySR write phi_G(cycle descriptors) and g(composition) as formulas.
      The symbolic terms are assembled, their coefficients refitted by least
      squares on the training rows, and the law is scored on the test rows.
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
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from topo_sr import cycle_tokens as CT  # noqa: E402
from topo_sr.pipeline_real import load, make_split  # noqa: E402
from run_phase4 import metrics  # noqa: E402
from run_phase5 import GROUPS, NUM, _group_of  # noqa: E402

PROC = ROOT / "data" / "processed"
D = {}
TOKEN_UNITS = {"birth": "L", "death": "L", "pers": "L", "edge_mean": "L", "d_B": "L", "d_X": "L", "d_N": "L",
               "d_H": "L", "d_C": "L", "bridge_BX": "L", "copies": "L-3"}


def _init():
    import torch
    torch.set_num_threads(2)
    df, chem, target = load("hoip")
    z = np.load(PROC / "hoip_cycles.npz")
    tok, mask = z["tokens"], z["mask"]
    D.update(y=df[target].values.astype(float), g=df["formula"].values, chem=df[chem].values.astype(float),
             chem_names=list(chem), tok=tok, mask=mask, dist=z["dist"], grp=np.where(mask, _group_of(tok), 0))


def _fit(kind, tr, seed):
    from topo_sr.additive_models import fit
    return fit(kind, D["tok"][tr], D["mask"][tr], D["grp"][tr], D["dist"][tr], D["chem"][tr], D["y"][tr],
               len(GROUPS), seed=seed)


def _all(pred, idx=None, parts=False):
    i = slice(None) if idx is None else idx
    return pred(D["tok"][i], D["mask"][i], D["grp"][i], D["dist"][i], D["chem"][i], parts=parts)


def work_grid(c):
    try:
        t0 = time.time()
        tr, te = make_split("hoip", c["split"], 0, c["seed"])
        pred = _fit(c["method"], tr, c["seed"])
        yy, g, phi, gm, pt = _all(pred, te, parts=True)
        row = dict(c, **metrics(D["y"][te], yy, D["g"][te]), epochs=pred.epochs, time_s=time.time() - t0)
        if c["method"] == "add_pair":
            row["pair_sd"] = float(pt.std())                  # size of the coupling term (eV)
            row["pair_share"] = float(pt.var() / yy.var())
        row["group_sd"] = {GROUPS[k]: float(gm[:, k].std()) for k in range(len(GROUPS))}
        row["g_sd"] = float(g.std())
        return row, None
    except Exception:  # noqa: BLE001
        return None, dict(c, error=traceback.format_exc())


def _unit_of_factory(units):
    from audit_phase4 import L, O
    M3 = -3 * L

    def unit_of(name):
        u = units.get(name)
        return L if u == "L" else M3 if u == "L-3" else O
    return unit_of


def _sr(X, y, names, seed, iters, n_max=1500):
    from topo_sr.pysr_class import run_pysr_reg
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(y), min(n_max, len(y)), replace=False)
    rho = [abs(spearmanr(X[sub, j], y[sub])[0]) if X[sub, j].std() > 0 else 0 for j in range(X.shape[1])]
    top = list(np.argsort(-np.nan_to_num(np.array(rho)))[:6])
    r = run_pysr_reg(X[sub][:, top], y[sub], X[:, top], [names[j] for j in top], iters, seed, maxsize=20)
    f = np.where(np.isfinite(r["f_all"]), r["f_all"], np.nanmean(r["f_all"][np.isfinite(r["f_all"])]))
    fit_r2 = 1 - ((y - f) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return dict(expr=r["expr"], used=r["used"], complexity=r["complexity"], fit_r2=float(fit_r2)), f


def work_law(c):
    try:
        import audit_phase4
        t0 = time.time()
        s = c["seed"]
        tr, te = make_split("hoip", "group", 0, s)
        pred = _fit("add_nc", tr, s)
        yy, g, phi, gm, _ = _all(pred, parts=True)
        y, mask, grp, tok = D["y"], D["mask"], D["grp"], D["tok"]
        out = dict(seed=s, nn=metrics(y[te], yy[te], D["g"][te]))
        var = {GROUPS[k]: float(gm[tr, k].var()) for k in range(len(GROUPS))}
        var["composition"] = float(g[tr].var())
        out["variance"] = var
        chosen = sorted(range(len(GROUPS)), key=lambda k: -gm[tr, k].var())[:3]
        names = [CT.FEATS[i] for i in NUM]
        terms_sym, terms_nn, laws = [], [], {}
        for k in chosen:
            sel_tr = mask[tr] & (grp[tr] == k)
            Xt = tok[tr][sel_tr][:, NUM]
            info, _ = _sr(Xt, phi[tr][sel_tr], names, s, c["iters"])
            Xall = tok[mask & (grp == k)][:, NUM]
            _, f_all = _sr_eval(info, Xall, names)
            full = np.zeros(mask.shape)
            full[mask & (grp == k)] = f_all
            cnt = (mask & (grp == k)).sum(1)
            terms_sym.append(np.where(cnt > 0, full.sum(1) / np.maximum(cnt, 1), 0.0))
            terms_nn.append(gm[:, k])
            audit_phase4.unit_of = _unit_of_factory(TOKEN_UNITS)
            info["units_loose"] = audit_phase4.check_units(info["expr"], False)
            info["units_strict"] = audit_phase4.check_units(info["expr"], True)
            laws[GROUPS[k]] = info
        ginfo, g_sym = _sr(D["chem"][tr], g[tr], D["chem_names"], s, c["iters"])
        g_all = _sr_eval(ginfo, D["chem"], D["chem_names"])[1]
        laws["composition"] = ginfo
        out["laws"] = laws

        def refit(cols):
            A = np.column_stack([np.ones(len(y))] + cols)
            coef = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
            return coef, A @ coef

        coef, p = refit([g_all] + terms_sym)
        out["law"] = metrics(y[te], p[te], D["g"][te])
        out["law_coef"] = [float(x) for x in coef]
        out["law_terms"] = ["1", "g(composition)"] + [f"<phi_{GROUPS[k]}>" for k in chosen]
        _, p2 = refit([g_all])
        out["law_composition_only"] = metrics(y[te], p2[te], D["g"][te])
        _, p3 = refit([g] + terms_nn)
        out["nn_two_groups"] = metrics(y[te], p3[te], D["g"][te])
        out["time_s"] = time.time() - t0
        return out, None
    except Exception:  # noqa: BLE001
        return None, dict(c, error=traceback.format_exc())


def _sr_eval(info, X, names):
    """Evaluate a PySR expression string on a full matrix by name."""
    import sympy as sp
    syms = {n: sp.Symbol(n) for n in info["used"]}
    e = sp.sympify(info["expr"], locals=syms)
    f = sp.lambdify([syms[n] for n in info["used"]], e, "numpy")
    with np.errstate(all="ignore"):
        v = np.asarray(f(*[X[:, names.index(n)] for n in info["used"]]), float) * np.ones(len(X))
    v = np.where(np.isfinite(v), v, np.nanmean(v[np.isfinite(v)]) if np.isfinite(v).any() else 0.0)
    return info, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["grid", "law"])
    ap.add_argument("--out", default="results/phase6")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--law_seeds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "grid":
        cfgs = [dict(split=sp, seed=s, method=m) for m in ("add_nc", "add", "add_pair")
                for sp in ("group", "random", "loo_Sn") for s in range(3 if sp == "loo_Sn" else a.seeds)]
        fn, res_f = work_grid, out / "grid.jsonl"
    else:
        cfgs = [dict(seed=s, iters=a.iters) for s in range(a.law_seeds)]
        fn, res_f = work_law, out / "law.jsonl"
    print(f"{len(cfgs)} jobs", flush=True)
    t0 = time.time()
    with Pool(min(a.jobs, len(cfgs)), initializer=_init) as pool, res_f.open("w") as fr, \
            (out / f"errors_{a.mode}.jsonl").open("w") as fe:
        for k, (row, err) in enumerate(pool.imap_unordered(fn, cfgs)):
            if err:
                fe.write(json.dumps(err) + "\n")
                print("ERROR", err["error"].splitlines()[-1], flush=True)
                continue
            fr.write(json.dumps(row) + "\n")
            fr.flush()
            if a.mode == "grid":
                print(f"[{k + 1}/{len(cfgs)}] {row['method']} {row['split']} s{row['seed']} r2 {row['r2']:.3f} "
                      f"poly {row['r2_poly']:.3f} | {(time.time() - t0) / 60:.1f}m", flush=True)
            else:
                print(f"law s{row['seed']}: law r2 {row['law']['r2']:.3f} poly {row['law']['r2_poly']:.3f} | "
                      f"nn {row['nn']['r2']:.3f} | {(time.time() - t0) / 60:.1f}m", flush=True)
    print(f"done {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
