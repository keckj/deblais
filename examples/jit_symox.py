"""Generate a weighted quartic cost with Symox in a dimension selected at runtime."""
import deblais
import numpy as np
import symox as sx

dim = 12
# Generate the scalar expression for one axis. The JIT specializes the loop
# over D, so the symbolic expression stays small as the dimension grows.
delta = sx.Symbol("delta")
term = sx.cxxcode(delta**2 + delta**4 / 4)
cost = f"""[](const double* x, const double* y) {{
    double sum = 0;
    for (int d = 0; d < D; ++d) {{
        const double delta = x[d] - y[d];
        sum += (d + 1) * ({term});
    }}
    return sum;
}}"""

rng = np.random.default_rng(42)
x, y = rng.normal(size=(8, dim)), rng.normal(size=(6, dim))
plan = deblais.solve_jit(x, y, cost=cost)
delta_xy = x[:, None, :] - y[None, :, :]
reference = deblais.solve_matrix(((delta_xy**2 + delta_xy**4 / 4) * np.arange(1, dim + 1)).sum(-1))
np.testing.assert_allclose(plan.cost, reference.cost)
print(plan.cost)
