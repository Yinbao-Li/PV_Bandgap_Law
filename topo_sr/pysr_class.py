"""PySR as a two-class descriptor search (phase 2b).

Labels y in {-1, +1}; PySR searches f(x) under the logistic margin loss
log(1 + exp(-y f)), so sign(f) is the classifier and f a tau-like descriptor.
Operators {+, -, *, /, log}: tau = rX/rB - nA (nA - (rA/rB)/ln(rA/rB)) is one
expression of size ~15.  Final equation: the most accurate (lowest loss) of
the Pareto front with complexity <= maxsize.
"""
from __future__ import annotations

import time

import numpy as np


def run_pysr_class(X, y, X_eval, names, niterations, seed, maxsize=25, timeout=1800):
    import pysr
    m = pysr.PySRRegressor(
        niterations=niterations, binary_operators=["+", "-", "*", "/"], unary_operators=["log"],
        elementwise_loss="LogitMarginLoss()", maxsize=maxsize, model_selection="accuracy",
        deterministic=True, parallelism="serial", random_state=int(seed), verbosity=0,
        progress=False, temp_equation_file=True, timeout_in_seconds=timeout)
    t = time.time()
    m.fit(X, y.astype(float))
    dt = time.time() - t
    expr = m.sympy()
    used = sorted({int(str(s)[1:]) for s in expr.free_symbols})
    with np.errstate(all="ignore"):
        f = np.asarray(m.predict(X_eval), float)
    hof = [f"c={r.complexity} loss={r.loss:.4f} {r.equation}" for r in m.equations_.itertuples()][-6:]
    import re
    readable = re.sub(r"x(\d+)", lambda mm: names[int(mm.group(1))], str(expr))
    return dict(expr=readable, used=used, f_all=f, time_s=dt, hof=hof)


def run_pysr_reg(X, y, X_eval, names, niterations, seed, maxsize=25, timeout=1200):
    """Plain least-squares PySR regression (phase 4); final equation by PySR's
    default 'best' rule (accuracy/complexity trade-off on the Pareto front)."""
    import re

    import pysr
    m = pysr.PySRRegressor(
        niterations=niterations, binary_operators=["+", "-", "*", "/"], unary_operators=["log", "sqrt"],
        maxsize=maxsize, model_selection="best", deterministic=True, parallelism="serial",
        random_state=int(seed), verbosity=0, progress=False, temp_equation_file=True,
        timeout_in_seconds=timeout,
        constraints={"sqrt": 5, "log": 5}, nested_constraints={"log": {"log": 0, "sqrt": 0}, "sqrt": {"sqrt": 0, "log": 0}})
    t = time.time()
    m.fit(X, y.astype(float))
    dt = time.time() - t
    expr = m.sympy()
    with np.errstate(all="ignore"):
        f = np.asarray(m.predict(X_eval), float)
    used = sorted({int(str(s)[1:]) for s in expr.free_symbols})
    readable = re.sub(r"x(\d+)", lambda mm: names[int(mm.group(1))], str(expr))
    best = m.get_best()
    return dict(expr=readable, used=[names[i] for i in used], f_all=f, time_s=dt,
                complexity=int(best["complexity"]))
