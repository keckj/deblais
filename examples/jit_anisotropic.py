"""Charge four times as much for horizontal motion as for vertical motion."""

import deblais
import numpy as np

x = np.array([[0.0, 0.0], [1.0, 1.0]])
y = np.array([[0.0, 1.0], [1.0, 0.0]])

u, v = deblais.symbols(2)
cost = np.array([4, 1]) @ (u - v) ** 2
plan = deblais.solve_jit(x, y, cost=cost)

np.testing.assert_array_equal(plan.assignment(), [0, 1])
np.testing.assert_allclose(plan.cost, 1.0)
print(plan.cost)  # 1.0
