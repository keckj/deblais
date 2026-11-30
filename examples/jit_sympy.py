"""Use SymPy to charge four times as much for motion along the first axis."""
import deblais
import numpy as np
import sympy as sp

x0, x1, y0, y1 = sp.symbols("x[0] x[1] y[0] y[1]")
expr = 4 * (x0 - y0)**2 + (x1 - y1)**2
cost = f"[](const double* x, const double* y) {{ return {sp.cxxcode(expr)}; }}"

x = np.array([[0., 0.], [1., 1.]])
y = np.array([[0., 1.], [1., 0.]])
plan = deblais.solve_jit(x, y, cost=cost)
np.testing.assert_array_equal(plan.assignment(), [0, 1])
np.testing.assert_allclose(plan.cost, 1.0)
print(plan.cost)  # 1.0
