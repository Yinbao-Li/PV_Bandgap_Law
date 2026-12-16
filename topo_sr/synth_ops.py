"""Phase-1c generator: formulas with operators beyond products (C3 screening).

Descriptors
-----------
* ``P - n_binary`` positive, radius-like descriptors x = exp(log_sd z), z block-
  correlated Gaussian (block size 5, rho ~ U(0.3, 0.9)).
  log_sd = 1.0 (x spans ~0.14-7): with a narrow spread (0.3) x ~ 1 + 0.3 z and
  every product / ratio is nearly linear, so different monomials fit almost
  equally well and term recovery is not identifiable.
* ``n_binary`` independent +-1 descriptors.

Ground truth (3 terms, each a monomial over "atoms" x_a or log(x_a)):
* ratio : c1 * x_a / x_b                         (Bartel-tau-like radius ratio)
* xlog  : c2 * x_c * log(x_d)
* template A (even seed): c3 * x_e * x_f * x_g   (continuous triple)
  template B (odd seed) : c3 * s_h * s_i * s_j   (parity over +-1 descriptors)

The candidate space (unary {sq, sqrt, log, inv}, binary {+, -, *, /}, rung 2)
has ~10^9 features at P = 100, so it cannot be enumerated: a symbolic
regressor has to search it, and screening the descriptors first is what the
topology score is for (contribution C3).
Every term is scaled to unit population std; noise = sigma * std(y_clean).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np


@dataclass
class OpsConfig:
    P: int = 20
    N: int = 300
    noise: float = 0.05
    seed: int = 0
    block_size: int = 5
    rho_low: float = 0.3
    rho_high: float = 0.9
    n_binary: int = 4
    log_sd: float = 1.0

    def to_dict(self):
        return asdict(self)

    @property
    def template(self):
        return "A" if self.seed % 2 == 0 else "B"


def _mono(*pairs):
    """Monomial as a frozenset of (atom, power)."""
    out = {}
    for atom, p in pairs:
        out[atom] = out.get(atom, 0.0) + p
    return frozenset((a, float(p)) for a, p in out.items() if p != 0)


class OpsProblem:
    def __init__(self, cfg: OpsConfig, n_ref: int = 20000):
        self.cfg = cfg
        rng = np.random.default_rng([cfg.seed, 4243])
        P, nb = cfg.P, cfg.n_binary
        ng = P - nb
        self.P, self.ng, self.nb = P, ng, nb
        sizes, r = [], ng
        while r > 0:
            s = min(cfg.block_size, r)
            sizes.append(s)
            r -= s
        self.block_sizes = sizes
        self.rhos = rng.uniform(cfg.rho_low, cfg.rho_high, size=len(sizes))
        self.is_binary = np.r_[np.zeros(ng, bool), np.ones(nb, bool)]

        cont = rng.permutation(ng)
        a, b, c, d = (int(v) for v in cont[:4])
        terms = [("ratio", (a, b), _mono((f"x{a}", 1), (f"x{b}", -1))),
                 ("xlog", (c, d), _mono((f"x{c}", 1), (f"log(x{d})", 1)))]
        if cfg.template == "A":
            e, f, g = (int(v) for v in cont[4:7])
            terms.append(("triple", (e, f, g), _mono((f"x{e}", 1), (f"x{f}", 1), (f"x{g}", 1))))
        else:
            h, i, j = (int(v) for v in rng.choice(np.arange(ng, P), 3, replace=False))
            terms.append(("parity", (h, i, j), _mono((f"x{h}", 1), (f"x{i}", 1), (f"x{j}", 1))))
        Xref = self.sample_X(n_ref, np.random.default_rng([cfg.seed, 104729]))
        signs = rng.choice([-1.0, 1.0], size=3)
        mags = rng.uniform(1.0, 2.0, size=3)
        self.terms = []
        for (kind, vs, mono), s, m in zip(terms, signs, mags):
            col = self._term(kind, vs, Xref)
            self.terms.append(dict(kind=kind, vars=vs, mono=mono, coef=s * m / col.std(),
                                   mean=float(col.mean())))
        self.true_vars = sorted({v for t in self.terms for v in t["vars"]})
        self.y_scale = float(self.f(Xref).std())

    @staticmethod
    def _term(kind, vs, X):
        if kind == "ratio":
            return X[:, vs[0]] / X[:, vs[1]]
        if kind == "xlog":
            return X[:, vs[0]] * np.log(X[:, vs[1]])
        return np.prod(X[:, list(vs)], axis=1)

    def sample_X(self, n, rng):
        X = np.empty((n, self.P))
        i = 0
        for s, rho in zip(self.block_sizes, self.rhos):
            z = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1 - rho) * rng.standard_normal((n, s))
            X[:, i:i + s] = np.exp(self.cfg.log_sd * z)
            i += s
        X[:, self.ng:] = rng.choice([-1.0, 1.0], size=(n, self.nb))
        return X

    def f(self, X):
        return sum(t["coef"] * self._term(t["kind"], t["vars"], X) for t in self.terms)

    def sample(self, n, rng):
        X = self.sample_X(n, rng)
        yc = self.f(X)
        return X, yc + self.cfg.noise * self.y_scale * rng.standard_normal(n), yc


def make_ops_dataset(cfg: OpsConfig, n_test=2000):
    prob = OpsProblem(cfg)
    X, y, yc = prob.sample(cfg.N, np.random.default_rng([cfg.seed, 11]))
    Xt, yt, yct = prob.sample(n_test, np.random.default_rng([cfg.seed, 12]))
    return dict(problem=prob, X=X, y=y, y_clean=yc, X_test=Xt, y_test=yt, y_test_clean=yct)
