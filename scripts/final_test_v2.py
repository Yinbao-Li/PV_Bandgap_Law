"""Phase 13: v2 pre-registered final test on the self-computed sealed set.

    python scripts/final_test_v2.py -> results/phase13/final_test_v2.txt, .json

Run ONLY after preregistration_v2.json is frozen and the QE batch has finished.
Refuses to run if the pre-registration hash or this script's hash do not match.
"""
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from freeze_prereg_v2 import w_variant  # noqa: E402
from rework_stats import add_terms  # noqa: E402

import os  # noqa: E402

P12 = ROOT / "results" / "phase12"
SC = ROOT / "data" / "raw" / "selfcalc_sealed"
# dry-run hooks (synthetic gaps only): TOPO_DRYRUN_GAPS=<jsonl>, output goes to results/phase13_dryrun
GAPS = Path(os.environ.get("TOPO_DRYRUN_GAPS", SC / "qe_gaps.jsonl"))
OUT = ROOT / "results" / ("phase13_dryrun" if "TOPO_DRYRUN_GAPS" in os.environ else "phase13")
MARGIN = 0.05


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_sealed(pre):
    keep = set((SC / "retained_ids.txt").read_text().split())
    F = pd.read_csv(ROOT / "data" / "processed" / "unified_selfcalc.csv", dtype={"id": str})
    F = add_terms(F[F.ok & F.id.isin(keep)])
    G = pd.DataFrame([json.loads(x) for x in GAPS.read_text().splitlines() if x.strip()])
    G["id"] = G["id"].astype(str)
    G = G.drop_duplicates("id", keep="last")
    D = F.merge(G[["id", "ok", "gap"]].rename(columns={"ok": "qe_ok"}), on="id")
    n_all = len(D)
    D = D[D.qe_ok.astype(bool) & D.gap.notna() & (D.gap > 0)]
    D = D[D.formula.map(D.formula.value_counts()) >= 2].reset_index(drop=True)
    for spec in pre["sensitivity_grid"].values():
        name = spec["terms"][0]
        if name not in D:
            D[name] = w_variant(D, spec["m"], spec["n"], spec["bridge"])
    return D, n_all


def centred(D, cols, med):
    X = D[cols].fillna(pd.Series(med))
    Xc = (X - X.groupby(D.formula.values).transform("mean")).values
    yc = (D.gap - D.groupby("formula").gap.transform("mean")).values
    return Xc, yc


def r2_law(D, law):
    X, y = centred(D, law["terms"], law["fill_median"])
    p = X @ np.array([law["coef"][t] for t in law["terms"]])
    return 1 - ((y - p) ** 2).sum() / (y ** 2).sum(), (np.corrcoef(y, p)[0, 1] ** 2 if p.std() > 0 else 0.0)


def main():
    warnings.simplefilter("ignore")
    pj = P12 / "preregistration_v2.json"
    want = (P12 / "preregistration_v2.sha256").read_text().split()[0]
    assert sha(pj) == want, "pre-registration hash mismatch"
    pre = json.loads(pj.read_text())
    assert sha(Path(__file__)) == pre["analysis_script_sha256"], "analysis script changed after freezing"
    assert sha(SC / "retained_ids.txt") == pre["sealed"]["retained_ids_sha256"], "sealed id list changed"
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(pre["bootstrap"]["seed"])
    NB = pre["bootstrap"]["resamples"]

    D, n_all = load_sealed(pre)
    L = [f"v2 final test (pre-registration sha256 {want})",
         f"sealed: {n_all} retained with QE records -> {len(D)} structures / {D.formula.nunique()} formulas after inclusion"]
    groups = list(D.groupby("formula").indices.values())

    def boot():
        pick = rng.integers(0, len(groups), len(groups))
        Db = D.iloc[np.concatenate([groups[i] for i in pick])].reset_index(drop=True)
        Db["formula"] = np.concatenate([np.full(len(groups[i]), j) for j, i in enumerate(pick)])
        return Db

    BS = [boot() for _ in range(NB)]
    laws = pre["laws"]
    res = {}
    L.append("\nlaw  R2  [95% CI]  scale-free r2")
    for k, law in laws.items():
        a, b = r2_law(D, law)
        bs = np.array([r2_law(Db, law)[0] for Db in BS])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res[k] = dict(R2=a, r2_free=b, lo=lo, hi=hi, boot=bs)
        L.append(f"{k:3s} {a:6.3f} [{lo:6.3f}, {hi:6.3f}]  {b:.3f}   {'+'.join(law['terms'])}")

    out = {}
    h1 = res["P1"]["lo"] > 0.20
    out["H1"] = dict(R2=res["P1"]["R2"], CI95=[res["P1"]["lo"], res["P1"]["hi"]], pass_=bool(h1))
    rr = [spearmanr(g.W, g.gap)[0] for _, g in D.groupby("formula") if len(g) >= 3 and g.W.std() > 0 and g.gap.std() > 0]
    neg = int(sum(r < 0 for r in rr))
    pb = binomtest(neg, len(rr), 0.5, alternative="greater").pvalue if rr else np.nan
    out["H2"] = dict(neg=neg, n=len(rr), median_rho=float(np.nanmedian(rr)) if rr else None, p=float(pb), pass_=bool(pb < 0.05))
    X, y = centred(D, ["W"], laws["P2"]["fill_median"])
    slope = float(np.linalg.lstsq(X, y, rcond=None)[0][0])
    sb = []
    for Db in BS[:NB]:
        Xb, yb = centred(Db, ["W"], laws["P2"]["fill_median"])
        sb.append(np.linalg.lstsq(Xb, yb, rcond=None)[0][0])
    lo_pi, hi_pi = pre["dev_W_hierarchical"]["PI_lo"], pre["dev_W_hierarchical"]["PI_hi"]
    out["H3"] = dict(slope=slope, CI95=list(np.percentile(sb, [2.5, 97.5])), PI=[lo_pi, hi_pi], pass_=bool(lo_pi <= slope <= hi_pi))
    for a, b in (("C3", "C2"), ("C4", "P1")):
        d0 = res[a]["R2"] - res[b]["R2"]
        d = res[a]["boot"] - res[b]["boot"]
        l90, h90 = np.percentile(d, [5, 95])
        l95, h95 = np.percentile(d, [2.5, 97.5])
        v = "gain" if l95 > 0 else "loss" if h95 < 0 else ""
        if l90 > -MARGIN and h90 < MARGIN:
            v = (v + " no material gain").strip()
        out[f"H4_{a}-{b}"] = dict(dR2=d0, CI90=[l90, h90], CI95=[l95, h95], verdict=v or "inconclusive")
    L.append("\nhypotheses:")
    for k, v in out.items():
        L.append(f"{k}: {json.dumps(v, default=float)}")

    L.append("\nsecondary: sensitivity grid (R2)")
    G = sorted(((k, r2_law(D, s)[0]) for k, s in pre["sensitivity_grid"].items()), key=lambda x: -x[1])
    L += [f"  {k:32s} {v:.3f}" for k, v in G]
    nd = D.groupby("formula").dim.nunique()
    L.append(f"\nsecondary: regimes - fixed-dim formulas {int((nd == 1).sum())}, mixed {int((nd > 1).sum())}")
    for lab, sub in (("fixed-dim", D[D.formula.map(nd) == 1]), ("mixed-dim", D[D.formula.map(nd) > 1])):
        if sub.formula.nunique() >= 2:
            L.append(f"  {lab}: " + ", ".join(f"{k} {r2_law(sub, laws[k])[0]:.3f}" for k in laws))
    txt = "\n".join(L)
    print(txt)
    (OUT / "final_test_v2.txt").write_text(txt)
    (OUT / "final_test_v2.json").write_text(json.dumps(
        dict(hypotheses=out, laws={k: {kk: vv for kk, vv in v.items() if kk != "boot"} for k, v in res.items()}),
        indent=1, default=float))


if __name__ == "__main__":
    main()
