"""Check that PySR + its Julia backend work in the container (CPU, serial)."""
import os
import time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
t = time.time()
import numpy as np  # noqa: E402
import pysr  # noqa: E402

print("pysr", pysr.__version__, "import", round(time.time() - t), "s", flush=True)
X = np.random.default_rng(0).uniform(0.5, 2, size=(200, 3))
y = 2 * X[:, 0] / X[:, 1] + X[:, 2] * np.log(X[:, 0])
m = pysr.PySRRegressor(niterations=20, binary_operators=["+", "-", "*", "/"],
                       unary_operators=["log", "sqrt"], deterministic=True,
                       parallelism="serial", random_state=0, verbosity=0,
                       progress=False, temp_equation_file=True)
t = time.time()
m.fit(X, y)
print("fit", round(time.time() - t), "s; best:", m.sympy(), flush=True)
