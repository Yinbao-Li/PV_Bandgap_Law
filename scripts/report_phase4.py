"""Phase 4 report: python scripts/report_phase4.py [results/phase4] -> results/phase4_report.md"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CONTRASTS = [  # (a, b, question)
    ("gbm_chem+ph", "gbm_chem", "PH adds to composition"),
    ("gbm_chem+geo", "gbm_chem", "geometry adds to composition"),
    ("gbm_chem+ph", "gbm_chem+geo", "PH vs hand-made geometry"),
    ("gbm_chem+ph", "gbm_chem+rdf", "PH vs RDF"),
    ("gbm_chem+geo+ph", "gbm_chem+geo", "PH adds beyond geometry"),
    ("tf_both", "ds_both", "attention vs no attention"),
    ("tf_both", "gbm_chem+ph", "Transformer vs GBM on same information"),
    ("tf_ph", "gbm_ph", "Transformer vs GBM, PH only"),
    ("pysr_chem+ph", "pysr_chem", "PySR: PH adds to composition"),
    ("pysr_chem+geo+ph", "pysr_chem+geo", "PySR: PH adds beyond geometry"),
    ("pysr_chem+ph", "pysr_chem+geo", "PySR: PH vs geometry"),
]


def _md(df, idx=True):
    cols = ([df.index.name or ""] if idx else []) + [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, r in df.iterrows():
        cells = ([str(i)] if idx else []) + [f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main(d):
    d = Path(d)
    rows = [json.loads(x) for x in (d / "results.jsonl").read_text().splitlines()]
    df = pd.DataFrame(rows)
    out = ["# Phase 4: crystal-structure persistent homology + Transformer (HOIP HSE band gap)\n",
           f"{len(df)} runs. group = 20 % of formulas held out (10 seeds; PySR 5); random = 20 % of rows; "
           "loo_Sn = all Sn compounds held out (deterministic GBM rows repeat). "
           "Polymorph R2 removes each formula's test mean from y and prediction: it measures ranking of "
           "structures with identical composition.\n"]
    for metric in ("r2", "r2_poly", "mae"):
        t = df.groupby(["method", "split"])[metric].agg(["mean", "std"]).unstack("split")
        t.columns = [f"{s} {a}" for a, s in t.columns]
        t = t[[c for s in ("group", "random", "loo_Sn") for c in (f"{s} mean", f"{s} std") if c in t.columns]]
        t.index.name = "method"
        out += [f"\n## {metric}\n", _md(t.sort_values(t.columns[0], ascending=metric == "mae"))]
    out.append("\n## Paired tests (same split and seed; Wilcoxon, two-sided)\n")
    tests = []
    for a, b, q in CONTRASTS:
        for sp in ("group", "random"):
            for metric in ("r2", "r2_poly"):
                A = df[(df.method == a) & (df.split == sp)].set_index("seed")[metric]
                B = df[(df.method == b) & (df.split == sp)].set_index("seed")[metric]
                k = A.index.intersection(B.index)
                if len(k) < 3:
                    continue
                diff = (A[k] - B[k]).values
                p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                tests.append(dict(question=q, a=a, b=b, split=sp, metric=metric, n=len(k),
                                  diff=float(diff.mean()), p=float(p)))
    out.append(_md(pd.DataFrame(tests), idx=False))
    occ = [r["occlusion"] for r in rows if r.get("occlusion")]
    if occ:
        o = pd.DataFrame(occ).agg(["mean", "std"]).T.sort_values("mean", ascending=False)
        o.index.name = "occluded group (tf_both)"
        out += ["\n## Transformer occlusion importance (drop in test R2 when a token group is masked)\n", _md(o)]
    py = df[df.method.str.startswith("pysr")]
    if len(py):
        out.append("\n## PySR formulas (group and loo_Sn splits)\n")
        for _, r in py[py.split != "random"].sort_values(["method", "split", "seed"]).iterrows():
            out.append(f"- **{r.method}** {r.split} s{r.seed}: R2 {r.r2:.3f}, poly {r.r2_poly:.3f}, "
                       f"complexity {r.complexity}: `{r.expr}`")
        ph_used = py.apply(lambda r: any(("_H" in u) for u in r.used), axis=1)
        out.append("\nFraction of PySR formulas using a PH variable, by method: " +
                   ", ".join(f"{m} {v:.2f}" for m, v in ph_used.groupby(py.method).mean().items()))
    (d.parent / "phase4_report.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/phase4")
