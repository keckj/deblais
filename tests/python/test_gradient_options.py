# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compatibility of the requested derivatives with solver options."""
import numpy as np
import pytest

import deblais
from calls import solve_compiled

torch = pytest.importorskip("torch")


def test_geometric_mass_gradients_require_potentials_before_materialization(monkeypatch):
    x = np.broadcast_to(np.float32(0.0), (12_000_000, 1))
    y = np.zeros((1, 1))
    a = torch.ones(1, dtype=torch.float64, requires_grad=True)
    b = np.broadcast_to(np.float32(1.0), (len(x),))

    def unexpected(*args, **kwargs):
        pytest.fail("materialized a geometric problem with unavailable mass derivatives")

    monkeypatch.setattr("deblais._api._grid_points", unexpected)
    monkeypatch.setattr("deblais._api._input_views", unexpected)
    for solve in (deblais.solve, deblais.tune):
        for inputs in ((y, x, a, b), (x, y, b, a)):
            with pytest.raises(ValueError, match="mass gradients need potentials=True"):
                solve(*inputs, options=deblais.Options(potentials=np.bool_(False)))
    for inputs in ((a.reshape(1, 1), b.reshape(-1, 1)), (b.reshape(-1, 1), a.reshape(1, 1))):
        with pytest.raises(ValueError, match="mass gradients need potentials=True"):
            deblais.solve_grid(*inputs, options=deblais.Options(potentials=False))


def test_coordinate_and_cost_gradients_with_potentials_disabled():
    x = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    for solve in (deblais.solve, solve_compiled, deblais.tune):
        result = solve(x, [3.0], options=deblais.Options(potentials=False, threads=1))
        plan = result.plan if solve is deblais.tune else result
        assert plan.f is None and plan.g is None and plan.cost.item() == 4.0
        assert torch.autograd.grad(plan.cost, x)[0].item() == -4.0

    cost = torch.tensor([[2.0]], dtype=torch.float64, requires_grad=True)
    plan = deblais.solve_matrix(cost, options=deblais.Options(potentials=False))
    assert plan.f is None and plan.g is None
    assert torch.autograd.grad(plan.cost, cost)[0].item() == 1.0
