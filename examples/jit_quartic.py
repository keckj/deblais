"""A weighted quartic transport cost in twelve dimensions, checked against the cost matrix."""

import deblais
import numpy as np

rng = np.random.default_rng(42)
dim = 12
x, y = rng.normal(size=(8, dim)), rng.normal(size=(6, dim))
weights = np.arange(1, dim + 1)

u, v = deblais.symbols(dim)
delta = u - v
plan = deblais.solve_jit(x, y, cost=weights @ (delta**2 + delta**4 / 4))

delta_xy = x[:, None, :] - y[None, :, :]
reference = deblais.solve_matrix(((delta_xy**2 + delta_xy**4 / 4) * weights).sum(-1))
np.testing.assert_allclose(plan.cost, reference.cost)
print(plan.cost)
