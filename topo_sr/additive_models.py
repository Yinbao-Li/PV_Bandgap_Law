"""Additive cycle models for the additivity test and law distillation (phase 6).

    gap = g(composition) + sum_G  mean_{i in G} phi(cycle_i [, composition])
                         [ + mean_{i,j near} psi(cycle_i, cycle_j, d_ij) ]

G runs over the (cloud, dim) groups of cycle_tokens (B_H1, X_H2, ...), so each
group contributes the average of its cycles' contributions: an intensive
quantity, like the gap itself.

  add_nc    phi depends on the cycle only (fully separable: a law per cycle type)
  add       phi also sees composition (still additive over cycles)
  add_pair  add + pairwise term psi over cycle pairs closer than PAIR_CUT,
            the lowest-order departure from additivity
predict(..., parts=True) returns g, the per-token phi and the pair term, so the
contributions can be inspected and distilled into formulas.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

PAIR_CUT = 6.0
N_RBF = 12


def _mlp(i, h, o, p=0.05):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


class AdditiveCycles(nn.Module):
    def __init__(self, tok_dim, ctx_dim, n_groups, phi_ctx, pair, d=64):
        super().__init__()
        self.phi_ctx, self.pair, self.G = phi_ctx, pair, n_groups
        self.g = _mlp(ctx_dim, d, 1)
        self.phi = _mlp(tok_dim + (ctx_dim if phi_ctx else 0), d, 1)
        if pair:
            self.enc = _mlp(tok_dim, d, d)
            self.psi = _mlp(d + N_RBF + (ctx_dim if phi_ctx else 0), d, 1)
            self.register_buffer("mu", torch.linspace(0, PAIR_CUT, N_RBF))

    def forward(self, tok, mask, grp, dist, ctx, parts=False):
        B, T, _ = tok.shape
        g = self.g(ctx).squeeze(-1)
        inp = torch.cat([tok, ctx[:, None].expand(-1, T, -1)], -1) if self.phi_ctx else tok
        phi = self.phi(inp).squeeze(-1) * mask
        oh = nn.functional.one_hot(grp.clamp(min=0), self.G).float() * mask[..., None]   # (B,T,G)
        cnt = oh.sum(1)                                                                   # (B,G)
        grp_mean = (phi[..., None] * oh).sum(1) / cnt.clamp(min=1)                         # (B,G)
        y = g + grp_mean.sum(-1)
        pair_term = torch.zeros_like(g)
        if self.pair:
            e = self.enc(tok)
            s = e[:, :, None] + e[:, None, :]                                              # symmetric
            r = torch.exp(-((dist[..., None] - self.mu) ** 2) / 0.5)
            z = [s, r] + ([ctx[:, None, None].expand(-1, T, T, -1)] if self.phi_ctx else [])
            psi = self.psi(torch.cat(z, -1)).squeeze(-1)
            near = (mask[:, :, None] & mask[:, None, :] & (dist < PAIR_CUT) &
                    ~torch.eye(T, dtype=torch.bool)[None])
            pair_term = (psi * near).sum((1, 2)) / near.sum((1, 2)).clamp(min=1)
            y = y + pair_term
        if parts:
            return y, g, phi, grp_mean, pair_term
        return y


def fit(kind, tok, mask, grp, dist, ctx, y, n_groups, seed=0, epochs=300, bs=64, lr=1e-3, patience=40):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(y)
    perm = rng.permutation(n)
    va, tr = perm[: max(10, n // 10)], perm[max(10, n // 10):]
    tm = tok[tr][mask[tr]]
    t_mu, t_sd = tm.mean(0), tm.std(0) + 1e-6
    c_mu, c_sd = ctx[tr].mean(0), ctx[tr].std(0) + 1e-6
    y_mu, y_sd = float(y[tr].mean()), float(y[tr].std())

    def prep(tk, mk, gp, ds, cx):
        tk = np.where(mk[..., None], (tk - t_mu) / t_sd, 0).astype(np.float32)
        return (torch.as_tensor(tk), torch.as_tensor(mk), torch.as_tensor(gp.astype(np.int64)),
                torch.as_tensor(ds.astype(np.float32)), torch.as_tensor(((cx - c_mu) / c_sd).astype(np.float32)))

    A = prep(tok, mask, grp, dist, ctx)
    Y = torch.as_tensor(((y - y_mu) / y_sd).astype(np.float32))
    net = AdditiveCycles(tok.shape[-1], ctx.shape[1], n_groups, phi_ctx=(kind != "add_nc"), pair=(kind == "add_pair"))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    run = lambda i: net(*(a[i] for a in A))  # noqa: E731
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

    def predict(tk, mk, gp, ds, cx, parts=False):
        a = prep(tk, mk, gp, ds, cx)
        with torch.no_grad():
            if parts:                                  # all in eV (target units)
                yy, g, phi, gm, pt = net(*a, parts=True)
                return (yy.numpy() * y_sd + y_mu, g.numpy() * y_sd + y_mu, phi.numpy() * y_sd,
                        gm.numpy() * y_sd, pt.numpy() * y_sd)
            return net(*a).numpy() * y_sd + y_mu

    predict.epochs = ep + 1
    return predict
