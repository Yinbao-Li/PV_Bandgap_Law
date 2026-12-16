"""Neural regressors on persistence-diagram tokens (phase 4).

PDTransformer: every bar of every element-specific diagram is a token
  [birth, death, persistence, onehot(dim), onehot(cloud)]; an optional extra
  token carries the composition descriptors.  A [CLS] token attends over all of
  them (pre-LN Transformer encoder) and a small head predicts the property.
  Attention lets the model relate bars across clouds and dimensions, e.g. a
  framework loop (BX, H1) with the cavity it surrounds (all, H2).
PDDeepSets: same token embedding, no attention (masked mean + max pooling);
  the ablation that isolates what attention adds.

fit() standardises the target, trains with AdamW and early stopping on an
inner 10 % validation split, and restores the best weights.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


class _Embed(nn.Module):
    def __init__(self, tok_dim, chem_dim, d):
        super().__init__()
        self.tok = nn.Sequential(nn.Linear(tok_dim, d), nn.GELU(), nn.Linear(d, d))
        self.chem = nn.Linear(chem_dim, d) if chem_dim else None
        self.chem_type = nn.Parameter(torch.zeros(d))

    def forward(self, tok, mask, chem):
        h = self.tok(tok)
        if self.chem is not None:
            c = (self.chem(chem) + self.chem_type).unsqueeze(1)
            h = torch.cat([c, h], 1)
            mask = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
        return h, mask


class PDTransformer(nn.Module):
    def __init__(self, tok_dim, chem_dim=0, d=64, heads=4, layers=3, dropout=0.1):
        super().__init__()
        self.emb = _Embed(tok_dim, chem_dim, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        lay = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(lay, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, tok, mask, chem=None):
        h, m = self.emb(tok, mask, chem)
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], 1)
        m = torch.cat([torch.ones_like(m[:, :1]), m], 1)
        h = self.enc(h, src_key_padding_mask=~m)
        return self.head(h[:, 0]).squeeze(-1)


class PDDeepSets(nn.Module):
    def __init__(self, tok_dim, chem_dim=0, d=64, dropout=0.1):
        super().__init__()
        self.emb = _Embed(tok_dim, chem_dim, d)
        self.phi = nn.Sequential(nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, tok, mask, chem=None):
        h, m = self.emb(tok, mask, chem)
        h = self.phi(h)
        mf = m.unsqueeze(-1).float()
        mean = (h * mf).sum(1) / mf.sum(1).clamp(min=1)
        mx = h.masked_fill(~m.unsqueeze(-1), -1e4).max(1).values
        return self.head(torch.cat([mean, mx], -1)).squeeze(-1)


def fit(kind, tok, mask, chem, y, seed=0, epochs=250, bs=64, lr=1e-3, patience=30):
    """kind in {'tf', 'ds'}; chem may be None.  Returns a predict(tok, mask, chem) closure."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(y)
    perm = rng.permutation(n)
    va, tr = perm[: max(10, n // 10)], perm[max(10, n // 10):]
    mu, sd = float(y[tr].mean()), float(y[tr].std() + 1e-9)
    T = lambda a: torch.as_tensor(a)  # noqa: E731
    tok_t, mask_t, y_t = T(tok), T(mask), T(((y - mu) / sd).astype(np.float32))
    chem_t = T(chem.astype(np.float32)) if chem is not None else None
    cdim = chem.shape[1] if chem is not None else 0
    net = (PDTransformer if kind == "tf" else PDDeepSets)(tok.shape[-1], cdim)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    def run(idx):
        return net(tok_t[idx], mask_t[idx], chem_t[idx] if chem_t is not None else None)

    best, best_state, bad, ep = np.inf, None, 0, 0
    for ep in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // bs)):
            loss = nn.functional.mse_loss(run(b), y_t[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(run(va), y_t[va]).item()
        if v < best - 1e-4:
            best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()

    def predict(tok2, mask2, chem2=None):
        with torch.no_grad():
            out = net(T(tok2), T(mask2), T(chem2.astype(np.float32)) if chem2 is not None else None)
        return out.numpy() * sd + mu

    predict.epochs = ep + 1
    return predict
