"""Phase 5 report: python scripts/report_phase5.py [results/phase5] -> results/phase5_report.md"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_phase4 import _md  # noqa: E402

CONTRASTS = [
    ("ctf", "ctf_nob", "spatial relations (distance-biased attention)"),
    ("ctf", "cds", "attention vs DeepSets"),
    ("ctf", "gbm_chem+cyc", "Transformer vs GBM on the same cycle information"),
    ("ctf", "gbm_chem+ph", "cycle Transformer vs PH summaries (phase-4 GBM)"),
    ("gbm_chem+cyc", "gbm_chem+ph", "cycle descriptors vs PH summaries (both GBM)"),
    ("ctf_geo", "gbm_chem+geo", "cycle Transformer beyond geometry"),
    ("ctf_geo", "gbm_chem+geo+ph", "best Transformer vs phase-4 best"),
    ("gbm_chem+geo+cyc", "gbm_chem+geo+ph", "cycle descriptors vs PH summaries, with geometry"),
]


def main(d):
    d = Path(d)
    rows = [json.loads(x) for x in (d / "results.jsonl").read_text().splitlines()]
    df = pd.DataFrame(rows)
    out = ["# Phase 5: representative-cycle Transformer (HOIP HSE band gap)\n",
           f"{len(df)} runs; splits and metrics as in phase 4.\n"]
    for metric in ("r2", "r2_poly", "mae"):
        t = df.groupby(["method", "split"])[metric].agg(["mean", "std"]).unstack("split")
        t.columns = [f"{s} {a}" for a, s in t.columns]
        t = t[[c for s in ("group", "random", "loo_Sn") for c in (f"{s} mean", f"{s} std")]]
        t.index.name = "method"
        out += [f"\n## {metric}\n", _md(t.sort_values(t.columns[0], ascending=metric == "mae"))]
    tests = []
    for a, b, q in CONTRASTS:
        for sp in ("group", "random"):
            for metric in ("r2", "r2_poly"):
                A = df[(df.method == a) & (df.split == sp)].set_index("seed")[metric]
                B = df[(df.method == b) & (df.split == sp)].set_index("seed")[metric]
                k = A.index.intersection(B.index)
                diff = (A[k] - B[k]).values
                tests.append(dict(question=q, a=a, b=b, split=sp, metric=metric, n=len(k), diff=float(diff.mean()),
                                  p=float(wilcoxon(diff).pvalue) if np.any(diff) else 1.0))
    out += ["\n## Paired tests (Wilcoxon, two-sided)\n", _md(pd.DataFrame(tests), idx=False)]
    for meth in ("ctf", "ctf_geo"):
        sub = [r for r in rows if r["method"] == meth and r.get("occlusion")]
        if not sub:
            continue
        o = pd.DataFrame([r["occlusion"] for r in sub])
        res = o.agg(["mean", "std"]).T
        res["p (>0)"] = [wilcoxon(o[c]).pvalue if np.any(o[c]) else 1.0 for c in o.columns]
        res.index.name = f"{meth}: occluded part"
        out += [f"\n## {meth}: occlusion (drop in polymorph R2; 'relations' = distances shuffled), "
                f"{len(sub)} runs\n", _md(res.sort_values("mean", ascending=False))]
        c = pd.DataFrame([r["cls_attention"] for r in sub]).mean().sort_values(ascending=False)
        out.append("\nCLS attention mass (last layer, heads averaged): " +
                   ", ".join(f"{k} {v:.3f}" for k, v in c.items()))
        agg = defaultdict(lambda: [0.0, 0])
        for r in sub:
            for k, (v, n) in r["pair_attention"].items():
                agg[k][0] += v * n
                agg[k][1] += n
        bins = ["<2", "2-4", "4-6", "6-8", ">8"]
        P = pd.DataFrame([dict(pair=k.split("@")[0], dist_A=bins[int(k.split("@")[1])], attention=v / n, count=n)
                          for k, (v, n) in agg.items() if n >= 500])
        P["lift"] = P.attention / P.attention.mean()
        P = P.sort_values("lift", ascending=False)
        out += [f"\n### {meth}: strongest cycle-to-cycle attention (lift = mean attention / overall mean)\n",
                _md(P.head(15), idx=False)]
        # same group pair, does attention fall with distance?
        P["src"] = P.pair.str.split("->").str[0]
        dist_trend = P.groupby("dist_A").attention.mean().reindex(bins)
        out.append("\nMean attention by inter-cycle distance: " +
                   ", ".join(f"{k} A {v:.4f}" for k, v in dist_trend.items() if pd.notna(v)))
    (d.parent / "phase5_report.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/phase5")
