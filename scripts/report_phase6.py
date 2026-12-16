"""Phase 6 report: python scripts/report_phase6.py [results] -> results/phase6_report.md"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_phase4 import _md  # noqa: E402


def main(root):
    root = Path(root)
    g6 = pd.DataFrame([json.loads(x) for x in (root / "phase6" / "grid.jsonl").read_text().splitlines()])
    p5 = pd.DataFrame([json.loads(x) for x in (root / "phase5" / "results.jsonl").read_text().splitlines()])
    p5 = p5[p5.method.isin(["cds", "gbm_chem+geo+ph", "gbm_chem+geo"])]
    df = pd.concat([g6, p5[g6.columns.intersection(p5.columns)]], ignore_index=True)
    out = ["# Phase 6: additivity over topological cycles and the distilled law (HOIP HSE gap)\n",
           "Models: add_nc = g(composition) + sum over cycle groups of the mean per-cycle contribution "
           "phi(cycle); add = phi also sees composition; add_pair = add + a pairwise term over cycles "
           "closer than 6 A; cds = phase-5 non-additive DeepSets (mean+max pooling, nonlinear head).\n"]
    for metric in ("r2", "r2_poly"):
        t = df.groupby(["method", "split"])[metric].agg(["mean", "std"]).unstack("split")
        t.columns = [f"{s} {a}" for a, s in t.columns]
        t = t[[c for s in ("group", "random", "loo_Sn") for c in (f"{s} mean", f"{s} std")]]
        t.index.name = "method"
        out += [f"\n## {metric}\n", _md(t.sort_values(t.columns[0], ascending=False))]
    tests = []
    for a, b, q in [("add_nc", "cds", "fully separable vs non-additive"),
                    ("add", "cds", "additive (composition-aware) vs non-additive"),
                    ("add_pair", "add", "pairwise coupling added"),
                    ("add", "add_nc", "contributions depend on composition"),
                    ("add_nc", "gbm_chem+geo+ph", "separable cycle model vs phase-4 best")]:
        for sp in ("group", "random"):
            for m in ("r2", "r2_poly"):
                A = df[(df.method == a) & (df.split == sp)].set_index("seed")[m]
                B = df[(df.method == b) & (df.split == sp)].set_index("seed")[m]
                k = A.index.intersection(B.index)
                dlt = (A[k] - B[k]).values
                tests.append(dict(question=q, a=a, b=b, split=sp, metric=m, n=len(k), diff=float(dlt.mean()),
                                  p=float(wilcoxon(dlt).pvalue) if np.any(dlt) else 1.0))
    out += ["\n## Paired tests (Wilcoxon, two-sided)\n", _md(pd.DataFrame(tests), idx=False)]
    pr = g6[g6.method == "add_pair"]
    out.append(f"\nPair term in add_pair: standard deviation across test structures {pr.pair_sd.mean():.3f} eV "
               f"(share of prediction variance {pr.pair_share.mean():.3f}).")
    sd = pd.DataFrame(list(g6[g6.method == "add_nc"].group_sd)).mean().sort_values(ascending=False)
    out.append("\nadd_nc: spread (sd across test structures, eV) of each group's mean contribution: " +
               ", ".join(f"{k} {v:.3f}" for k, v in sd.items()) +
               f"; composition term g: {g6[g6.method == 'add_nc'].g_sd.mean():.3f}.")

    L = [json.loads(x) for x in (root / "phase6" / "law.jsonl").read_text().splitlines()]
    out.append("\n## Distilled laws (5 group splits)\n")
    rows = []
    for r in sorted(L, key=lambda x: x["seed"]):
        rows.append(dict(seed=r["seed"], nn_r2=r["nn"]["r2"], nn_poly=r["nn"]["r2_poly"],
                         nn_3groups_r2=r["nn_two_groups"]["r2"], nn_3groups_poly=r["nn_two_groups"]["r2_poly"],
                         law_r2=r["law"]["r2"], law_poly=r["law"]["r2_poly"],
                         comp_only_r2=r["law_composition_only"]["r2"], comp_only_poly=r["law_composition_only"]["r2_poly"]))
    t = pd.DataFrame(rows)
    out += [_md(t, idx=False), "\nMean: " + ", ".join(f"{c} {t[c].mean():.3f}" for c in t.columns if c != "seed")]
    freq, var_rows = Counter(), []
    for r in sorted(L, key=lambda x: x["seed"]):
        out.append(f"\n### split {r['seed']}\n")
        coef = r["law_coef"]
        out.append("gap = " + " + ".join(f"{c:.3f}*{t}" if t != "1" else f"{c:.3f}" for c, t in zip(coef, r["law_terms"])))
        for grp, info in r["laws"].items():
            u = "" if grp == "composition" else f", units {'ok' if info.get('units_loose') else 'X'}"
            out.append(f"\n- {grp}: `{info['expr']}` (fit R2 to the network's contribution {info['fit_r2']:.2f}, "
                       f"complexity {info['complexity']}{u})")
            if grp != "composition":
                freq[grp] += 1
        var_rows.append(r["variance"])
    v = pd.DataFrame(var_rows).mean().sort_values(ascending=False)
    out.append("\n**Variance of each part across training structures (eV^2, mean of splits):** " +
               ", ".join(f"{k} {x:.4f}" for k, x in v.items()))
    out.append("\n**Groups chosen for distillation (of 5 splits):** " + ", ".join(f"{k} {n}" for k, n in freq.most_common()))
    (root / "phase6_report.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
