"""Learned screen: multi-head attention over descriptor tokens (phase 3a).

Each descriptor is a token whose features are its evidence vector
(evidence.py: every hand-made screen's score, order-specific synergy shares,
dataset context).  A permutation-equivariant Set Transformer (pre-LN encoder,
no positional encoding) outputs, per descriptor, the logit that it belongs to
the true formula.  Attention lets the weighting of the evidence depend on the
whole dataset - e.g. trust Walsh when several binaries share a parity signal,
SHAP when the signal is continuous - instead of shap_topo's fixed rank union.

Ablations: 'mlp' = same per-token network without attention (fusion that does
not look at the other descriptors), 'lr' = logistic regression on the
evidence (static linear fusion).

Trained only on synthetic tasks (synth_meta.py random grammar + synth_ops
seeds >= 1000); never on the evaluation seeds or on real data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def build(kind, F, d=48, heads=4, layers=2):
    torch = _torch()
    nn = torch.nn

    class SetScorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(F, d), nn.GELU(), nn.Linear(d, d))
            self.attn = kind == "attn"
            if self.attn:
                layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.2,
                                                   batch_first=True, norm_first=True)
                self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            else:
                self.enc = nn.Sequential(*[m for _ in range(layers) for m in
                                           (nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.2),
                                            nn.Linear(2 * d, d))])
            self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

        def forward(self, x, pad):            # x (B, T, F), pad (B, T) True = padding
            h = self.inp(x)
            h = self.enc(h, src_key_padding_mask=pad) if self.attn else h + self.enc(h)
            return self.out(h).squeeze(-1)

    return SetScorer()


def _batch(tasks, idx):
    torch = _torch()
    T = max(tasks[i]["E"].shape[0] for i in idx)
    F = tasks[idx[0]]["E"].shape[1]
    x = np.zeros((len(idx), T, F), np.float32)
    y = np.zeros((len(idx), T), np.float32)
    pad = np.ones((len(idx), T), bool)
    for b, i in enumerate(idx):
        P = tasks[i]["E"].shape[0]
        x[b, :P], y[b, :P], pad[b, :P] = tasks[i]["E"], tasks[i]["truth"], False
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(pad)


def train(tasks, kind="attn", epochs=150, bs=32, lr=1e-3, seed=0, val=None, log=print, inner=0.1):
    """Early stopping on an inner split of `tasks` (checked every 5 epochs, by
    validation AUC); the first full run overfit after ~50 epochs."""
    import copy
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tasks))
    ni = int(inner * len(tasks))
    stop_set = [tasks[i] for i in perm[:ni]]
    tasks = [tasks[i] for i in perm[ni:]]
    F = tasks[0]["E"].shape[1]
    model = build(kind, F)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    best = (-1.0, None, -1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    pos = np.mean([t["truth"].mean() for t in tasks])
    pw = torch.tensor((1 - pos) / pos)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(tasks))
        tot = 0.0
        for s in range(0, len(order), bs):
            x, y, pad = _batch(tasks, order[s:s + bs])
            logit = model(x, pad)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logit[~pad], y[~pad], pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(order[s:s + bs])
        sched.step()
        if ep % 5 == 0 or ep == epochs - 1:
            ms = evaluate(model, stop_set)
            if ms["auc"] > best[0]:
                best = (ms["auc"], copy.deepcopy(model.state_dict()), ep)
            if val is not None and ep % 25 == 0:
                m = evaluate(model, val)
                log(f"  [{kind}] ep {ep:3d} loss {tot / len(tasks):.4f} | stop-set auc {ms['auc']:.3f} | "
                    f"val recall@10 {m['recall@10']:.3f} auc {m['auc']:.3f}")
    model.load_state_dict(best[1])
    model.eval()
    log(f"  [{kind}] early stop: best stop-set auc {best[0]:.3f} at epoch {best[2]}")
    return model


def predict(model, E):
    torch = _torch()
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(E, np.float32))[None]
        pad = torch.zeros((1, x.shape[1]), dtype=torch.bool)
        return model(x, pad)[0].numpy()


def evaluate(model_or_fn, tasks, ks=(5, 10, 15)):
    from sklearn.metrics import roc_auc_score
    rec = {k: [] for k in ks}
    aucs = []
    for t in tasks:
        s = model_or_fn(t["E"]) if callable(model_or_fn) and not hasattr(model_or_fn, "parameters") \
            else predict(model_or_fn, t["E"])
        order = np.argsort(-s, kind="stable")
        tv = np.flatnonzero(t["truth"])
        for k in ks:
            rec[k].append(np.isin(tv, order[:k]).mean())
        if 0 < t["truth"].sum() < len(s):
            aucs.append(roc_auc_score(t["truth"], s))
    out = {f"recall@{k}": float(np.mean(v)) for k, v in rec.items()}
    out["auc"] = float(np.mean(aucs))
    return out


# ------------------------------------------------------------------ inference cache
_MODELS = {}


def load(kind, tag=""):
    sfx = f"_{tag}" if tag else ""
    key = (kind, tag)
    if key not in _MODELS:
        if kind == "lr":
            import pickle
            _MODELS[key] = pickle.load((MODEL_DIR / f"fuse_lr{sfx}.pkl").open("rb"))
        else:
            torch = _torch()
            ck = torch.load(MODEL_DIR / f"screen_{kind}{sfx}.pt", map_location="cpu", weights_only=False)
            m = build(kind, ck["F"])
            m.load_state_dict(ck["state"])
            m.eval()
            _MODELS[key] = m
    return _MODELS[key]


# phase 3b: which real dataset a design matrix comes from (by its descriptor count;
# the pipelines always pass every descriptor), for the leave-one-dataset-out models
P_TO_DATASET = {27: "bartel", 17: "hoip", 46: "expt_gap"}


def resolve_tag(variant, P):
    """variant '' = synthetic-only model; 'lodo' = trained without this dataset's X;
    'all' = trained with every real X (transductive: X only, never labels)."""
    if variant == "lodo":
        ds = P_TO_DATASET.get(P)
        return f"lodo_{ds}" if ds else "all"
    return variant


_EV = {}


def learned_scores(kind, X, y, seed=0, variant=""):
    """Evidence is cached per (X, y, seed): attn / attn_mlp / fuse_lr share it."""
    import hashlib
    from .evidence import evidence_matrix
    key = (hashlib.sha1(np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(y).tobytes()).hexdigest(), seed)
    if key not in _EV:
        _EV.clear()
        _EV[key] = evidence_matrix(X, y, seed=seed)
    E = _EV[key]
    m = load(kind, resolve_tag(variant, X.shape[1]))
    if kind == "lr":
        return m.decision_function(E)
    return predict(m, E)
