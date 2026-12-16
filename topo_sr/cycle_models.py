"""Representative-cycle Transformer (phase 5).

Tokens are cycle classes (cycle_tokens.py) plus one composition token (and
optionally the hand-made geometry descriptors in the same token) and a [CLS]
token.  Self-attention gets an additive, per-head bias that is a learned
function of the real-space distance between the two cycles (Gaussian radial
basis, 0-12 A), so heads can specialise in "loop next to cavity" type
relations.  The bias for pairs involving [CLS] / composition is a learned
constant per head.

Variants
  ctf         cycle Transformer, distance-biased attention
  ctf_nob     same without the distance bias (attention sees token content only)
  cds         DeepSets on the same tokens (no attention)
fit() standardises token features and target on the training rows, trains with
AdamW + cosine schedule, early-stops on an inner 10 % split, and returns a
predictor that can also return the last layer's attention maps.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

N_RBF = 16


class BiasedBlock(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_mask, bias, keep_attn=False):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        s = q @ k.transpose(-1, -2) / self.dk ** 0.5
        if bias is not None:
            s = s + bias
        s = s.masked_fill(~key_mask[:, None, None, :], -1e4)
        a = s.softmax(-1)
        x = x + self.drop(self.o((self.drop(a) @ v).transpose(1, 2).reshape(B, T, D)))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x, (a if keep_attn else None)


class CycleTransformer(nn.Module):
    def __init__(self, tok_dim, ctx_dim, d=64, heads=4, layers=3, dropout=0.1, use_bias=True):
        super().__init__()
        self.tok = nn.Sequential(nn.Linear(tok_dim, d), nn.GELU(), nn.Linear(d, d))
        self.ctx = nn.Linear(ctx_dim, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.blocks = nn.ModuleList([BiasedBlock(d, heads, dropout) for _ in range(layers)])
        self.use_bias, self.heads = use_bias, heads
        self.rbf = nn.Linear(N_RBF, heads * layers)
        self.special = nn.Parameter(torch.zeros(layers, heads))
        self.register_buffer("mu", torch.linspace(0, 12, N_RBF))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, tok, mask, dist, ctx, keep_attn=False):
        B, T, _ = tok.shape
        h = torch.cat([self.cls.expand(B, -1, -1), self.ctx(ctx)[:, None], self.tok(tok)], 1)
        m = torch.cat([torch.ones(B, 2, dtype=torch.bool), mask], 1)
        bias_all = None
        if self.use_bias:
            r = torch.exp(-((dist[..., None] - self.mu) ** 2) / 0.5)          # (B,T,T,R)
            bt = self.rbf(r).permute(0, 3, 1, 2)                               # (B,L*H,T,T)
            L = len(self.blocks)
            bias_all = self.special.view(1, L * self.heads, 1, 1).expand(B, -1, T + 2, T + 2).clone()
            bias_all[:, :, 2:, 2:] = bt
            bias_all = bias_all.view(B, L, self.heads, T + 2, T + 2)
        attn = None
        for li, blk in enumerate(self.blocks):
            h, a = blk(h, m, None if bias_all is None else bias_all[:, li], keep_attn and li == len(self.blocks) - 1)
            attn = a if a is not None else attn
        out = self.head(h[:, 0]).squeeze(-1)
        return (out, attn) if keep_attn else out


class CycleDeepSets(nn.Module):
    def __init__(self, tok_dim, ctx_dim, d=64, dropout=0.1):
        super().__init__()
        self.tok = nn.Sequential(nn.Linear(tok_dim, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.ctx = nn.Linear(ctx_dim, d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, tok, mask, dist, ctx, keep_attn=False):
        h = self.tok(tok)
        mf = mask[..., None].float()
        mean = (h * mf).sum(1) / mf.sum(1).clamp(min=1)
        mx = h.masked_fill(~mask[..., None], -1e4).max(1).values
        return self.head(torch.cat([mean, mx, self.ctx(ctx)], -1)).squeeze(-1)


def fit(kind, tok, mask, dist, ctx, y, seed=0, epochs=300, bs=64, lr=1e-3, patience=40):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(y)
    perm = rng.permutation(n)
    va, tr = perm[: max(10, n // 10)], perm[max(10, n // 10):]
    tm = tok[tr][mask[tr]]
    t_mu, t_sd = tm.mean(0), tm.std(0) + 1e-6
    c_mu, c_sd = ctx[tr].mean(0), ctx[tr].std(0) + 1e-6
    y_mu, y_sd = float(y[tr].mean()), float(y[tr].std())

    def prep(tk, mk, ds, cx):
        tk = np.where(mk[..., None], (tk - t_mu) / t_sd, 0).astype(np.float32)
        return (torch.as_tensor(tk), torch.as_tensor(mk), torch.as_tensor(ds.astype(np.float32)),
                torch.as_tensor(((cx - c_mu) / c_sd).astype(np.float32)))

    Tk, Mk, Ds, Cx = prep(tok, mask, dist, ctx)
    Y = torch.as_tensor(((y - y_mu) / y_sd).astype(np.float32))
    net = (CycleDeepSets(tok.shape[-1], ctx.shape[1]) if kind == "cds"
           else CycleTransformer(tok.shape[-1], ctx.shape[1], use_bias=(kind == "ctf")))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    run = lambda i: net(Tk[i], Mk[i], Ds[i], Cx[i])  # noqa: E731
    best, state, bad, ep = np.inf, None, 0, 0
    for ep in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // bs)):
            loss = nn.functional.mse_loss(run(b), Y[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(run(va), Y[va]).item()
        if v < best - 1e-4:
            best, state, bad = v, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    net.eval()

    def predict(tk, mk, ds, cx, keep_attn=False):
        a = prep(tk, mk, ds, cx)
        with torch.no_grad():
            if keep_attn and kind != "cds":
                out, att = net(*a, keep_attn=True)
                return out.numpy() * y_sd + y_mu, att.numpy()
            return net(*a).numpy() * y_sd + y_mu

    predict.epochs = ep + 1
    return predict
