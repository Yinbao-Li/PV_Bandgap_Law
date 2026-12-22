"""Part I: ring law against the best geometric laws, held-out chemistry, polymorph short lists.

    python scripts/letter_numbers.py        -> results/phase15/letter/

Geometric comparison laws are chosen by exhaustive search over the 14 hand-crafted
descriptors (raw or log) on splits 0-9 only, for 1, 2 and 3 terms, then scored on
splits 10-59 and on held-out families, like the ring law.
"""
import json
import sys
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "phase15" / "letter"
OUT.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from consensus_law import FORMS, terms  # noqa: E402
from run_phase4 import metrics  # noqa: E402
from topo_sr.pipeline_real import load, make_split  # noqa: E402

df, _, _ = load("hoip"); T, y, g = terms(); g = np.asarray(g); n = np.arange(len(y))
emp = pd.read_csv(REPO / "data/processed/unified_hoip.csv").formula.values
geo = pd.read_csv(REPO / "data/processed/hoip_geo.csv").drop(columns="id")
G = {c: geo[c].fillna(geo[c].median()).values for c in geo}
G.update({f"log({c})": np.log(v) for c, v in list(G.items()) if (v > 0).all()})
C = FORMS["comp"]; BASE = np.column_stack([np.ones(len(y)), T[C].values])


def rpoly(yy, p, gg):
    s = pd.Series(gg); k = s.map(s.value_counts()).values >= 2
    a = yy - pd.Series(yy).groupby(gg).transform("mean").values
    b = p - pd.Series(p).groupby(gg).transform("mean").values
    return 1 - ((a - b)[k] ** 2).sum() / (a[k] ** 2).sum()


def score(X, tr, te):
    return X[te] @ np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]


dev = [make_split("hoip", "group", 0, s) for s in range(10)]
tr, te = dev[0]; X = np.column_stack([BASE, G["BX_offc"]]); p = score(X, tr, te)
assert abs(rpoly(y[te], p, g[te]) - metrics(y[te], p, g[te])["r2_poly"]) < 1e-9
N = {}; laws = {"comp": BASE, "ring": np.column_stack([BASE, T["<pers>_BH1"]])}
# fast scoring through normal equations on standardised columns
names = list(G); Z = np.column_stack([BASE] + [(G[c] - G[c].mean()) / G[c].std() for c in names]).astype(float)
pre = []
for tr, te in dev:
    s = pd.Series(g[te]); k = s.map(s.value_counts()).values >= 2
    cen = lambda M: (pd.DataFrame(M).groupby(g[te]).transform("mean").values)
    Zt = Z[te] - cen(Z[te]); yt = y[te] - cen(y[te])[:, 0]
    pre.append((Z[tr].T @ Z[tr], Z[tr].T @ y[tr], Zt[k], yt[k]))
for k in (1, 2, 3):
    best = []
    for c in combinations(range(len(names)), k):
        if len({names[i].replace("log(", "").replace(")", "") for i in c}) < k:
            continue
        ix = [0, 1, 2, 3] + [4 + i for i in c]; r = []
        for A, b, Zt, yt in pre:
            w = np.linalg.solve(A[np.ix_(ix, ix)], b[ix]); r.append(1 - ((yt - Zt[:, ix] @ w) ** 2).sum() / (yt ** 2).sum())
        best.append((np.mean(r), [names[i] for i in c]))
    best.sort(key=lambda t: -t[0]); print(k, "terms:", len(best), best[:4])
    N[f"geo{k}_terms"] = best[0][1]; N[f"geo{k}_dev"] = best[0][0]; N[f"geo{k}_nsearched"] = len(best)
    laws[f"geo{k}"] = np.column_stack([BASE] + [G[c] for c in best[0][1]])
laws["geoA"] = np.column_stack([BASE, T[["BX_offc", "log(BXB_min)"]].values])
laws["geo3+ring"] = np.column_stack([laws["geo3"], T["<pers>_BH1"]])
N["ring_dev"] = np.mean([rpoly(y[te], score(laws["ring"], tr, te), g[te]) for tr, te in dev])
S = [("formula", s, *make_split("hoip", "group", 0, s)) for s in range(10, 60)]
for col, t in (("X", "halide"), ("B", "metal"), ("cation", "cation")):
    S += [(t, v, n[df[col].values != v], n[df[col].values == v]) for v in sorted(df[col].unique())]
rows = []
for t, s, tr, te in S:
    for k, X in laws.items():
        p = score(X, tr, te)
        rows.append(dict(split=t, fold=s, law=k, r2_poly=rpoly(y[te], p, g[te]), r2=1 - ((y[te] - p) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()))
D = pd.DataFrame(rows); D.to_csv(OUT / "heldout.csv", index=False)
D["fam"] = D.split.where(~D.split.isin(["halide", "metal"]), "halide+metal")
for m in ("r2_poly", "r2"):
    print(m); print(D.groupby(["split", "law"])[m].agg(["mean", "std", "median"]).round(3).unstack("law").T.to_string())
print(D[D.split.isin(["halide", "metal"])].pivot(index="fold", columns="law", values="r2_poly").round(2)); print(D[D.split.isin(["halide", "metal"])].pivot(index="fold", columns="law", values="r2").round(2))
print(D[D.split == "cation"].pivot(index="fold", columns="law", values="r2_poly").round(2))
for f in ("formula", "halide+metal", "cation"):
    P = D[D.fam == f].pivot(index="fold", columns="law", values="r2_poly")
    for a, b in [("ring", k) for k in ("geo1", "geo2", "geo3", "geoA")] + [("geo3+ring", "geo3")]:
        d = P[a] - P[b]; N[f"{f}|{a}-{b}"] = dict(diff=d.mean(), wins=int((d > 0).sum()), n=len(d), p=wilcoxon(d).pvalue)
        print(f, a, b, N[f"{f}|{a}-{b}"])
# leave-one-formula-out ranking; formula = cation-B-X compound; training also drops isomeric formulas
P = pd.DataFrame(dict(id=df.id.values, formula=g, gap=y))
for k, X in laws.items():
    P[k] = 0.0
    for f in set(emp):
        t = emp == f; P.loc[t, k] = score(X, ~t, t)
P.to_csv(OUT / "lofo_predictions.csv", index=False)
sz = P.groupby("formula").gap.transform("size"); Q = P[sz >= 4]; N["rank_nf"] = Q.formula.nunique(); N["rank_n"] = len(Q)
N["spread_mean"] = Q.groupby("formula").gap.agg(np.ptp).mean(); c = lambda s: s - s.groupby(Q.formula).transform("mean")
R = {}; TASK = {}
for k in laws:
    r = []
    for f, q in Q.groupby("formula"):
        a, b = q.gap.values, q[k].values; j = b.argmin(); rk = (a < a[j]).sum()
        ia, ib = np.triu_indices(len(a), 1); h = np.isin(np.arange(len(a)), np.argsort(b)[:3])
        r.append(dict(top1=rk == 0, top3=rk < 3, in3=h[a.argmin()], regret=a[j] - a.min(), regret3=a[h].min() - a.min(), rho=spearmanr(a, b).statistic,
                      dgap=np.abs((a[ia] - a[ib]) - (b[ia] - b[ib])).mean(), c1=1 / len(a), c3=min(3, len(a)) / len(a), rand=a.mean() - a.min()))
    r = pd.DataFrame(r); R[k] = dict(r.mean().astype(float)); R[k].update(rho_med=r.rho.median(), regret_med=r.regret.median(), r=np.corrcoef(c(Q.gap), c(Q[k]))[0, 1],
        mae=np.abs(P.gap - P[k]).mean(), rall=np.corrcoef(P.gap, P[k])[0, 1])
    TASK[k] = r
print(pd.DataFrame(R).round(3).to_string()); N["ranking"] = R
for b in ("geoA", "geo2", "geo3"):
    for m in ("regret", "rho", "dgap"):
        d = TASK["ring"][m] - TASK[b][m]; print("ring -", b, m, round(d.mean(), 4), "p", wilcoxon(d).pvalue)
A = laws["ring"]; N["insample_mae"] = np.abs(y - score(A, n, n)).mean()
H = pd.read_json(REPO / "results/phase4/results.jsonl", lines=True); H = H[H.split == "group"].pivot_table(index="seed", columns="method", values="r2_poly")
d = H["gbm_chem+ph"] - H["gbm_chem+geo"]; print("PH vs geo GBM", d.mean(), (d > 0).sum(), len(d), wilcoxon(d).pvalue)
q = T["<pers>_BH1"].values; rh = []
for f in np.unique(g):
    i = g == f
    if i.sum() >= 3 and np.ptp(q[i]) > 0: rh.append(spearmanr(q[i], y[i]).statistic)
N["ring_neg"] = float((np.array(rh) < 0).mean()); N["ring_nf"] = len(rh); print(N["ring_neg"], len(rh))
for nm, k in laws.items(): print(nm, np.round(np.linalg.lstsq(k, y, rcond=None)[0], 3))
sp = pd.Series(y).groupby(g).agg(["size", np.ptp]); sp = sp[sp["size"] >= 2]["ptp"]; print("spread median", sp.median(), "compounds", len(set(g)), "empirical", len(set(emp)))
json.dump(N, open(OUT / "numbers.json", "w"), indent=1, default=float)

# ring law against every single geometric descriptor, and gap left after computing k candidates
W = []
for c in names:
    X = np.column_stack([BASE, G[c]]); row = dict(term=c)
    for f in ("formula", "halide+metal", "cation"):
        v = [(rpoly(y[te], score(X, tr, te), g[te]), rpoly(y[te], score(A, tr, te), g[te])) for t, s, tr, te in S
             if t == f or (f == "halide+metal" and t in ("halide", "metal"))]
        v = np.array(v); row[f] = v[:, 0].mean(); row[f + "_ringwins"] = int((v[:, 1] > v[:, 0]).sum())
    W.append(row)
W = pd.DataFrame(W).sort_values("formula", ascending=False); W.to_csv(OUT / "single_descriptors.csv", index=False)
print(W.round(3).to_string()); print("min ring wins", W[[c for c in W if "wins" in c]].min().to_dict())
K = []; rng = np.random.default_rng(0)
for k in range(1, 7):
    row = dict(k=k)
    for m in ("comp", "geo1", "geo2", "geo3", "ring", "geo3+ring", "random"):
        l, h = [], []
        for f, q in Q.groupby("formula"):
            a = q.gap.values
            sel = [rng.permutation(len(a))[:k] for _ in range(400)] if m == "random" else [np.argsort(q[m].values)[:k]]
            l.append(np.mean([a[i].min() - a.min() for i in sel])); h.append(np.mean([a.argmin() in i for i in sel]))
        row[m] = np.mean(l); row[m + "_hit"] = np.mean(h)
    K.append(row)
K = pd.DataFrame(K); K.to_csv(OUT / "candidates_curve.csv", index=False); print(K.round(3).T.to_string()); print("mean polymorphs", len(Q) / Q.formula.nunique())
