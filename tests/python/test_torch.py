# SPDX-License-Identifier: MIT OR Apache-2.0
"""PyTorch interface: types, devices and gradients."""

import numpy as np
import pytest

import deblais

torch = pytest.importorskip("torch")


def problem(n=40, m=30, dim=3, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    x, y = torch.rand(n, dim, generator=g, dtype=dtype), torch.rand(m, dim, generator=g, dtype=dtype) + 0.2
    a, b = torch.rand(n, generator=g, dtype=dtype) + 0.1, torch.rand(m, generator=g, dtype=dtype) + 0.1
    return x, y, a / a.sum(), b / b.sum()


def test_same_result_as_numpy():
    x, y, a, b = problem()
    plan = deblais.solve(x, y, a, b)
    ref = deblais.solve(x.numpy(), y.numpy(), a.numpy(), b.numpy())
    assert isinstance(plan.cost, torch.Tensor) and plan.cost.item() == ref.cost
    assert plan.source.dtype == torch.int64 and plan.mass.dtype == torch.float64
    np.testing.assert_array_equal(plan.source.numpy(), ref.source)
    np.testing.assert_array_equal(plan.target.numpy(), ref.target)
    np.testing.assert_array_equal(plan.mass.numpy(), ref.mass)
    np.testing.assert_array_equal(plan.f.numpy(), ref.f)
    np.testing.assert_array_equal(plan.dense().numpy(), ref.dense())
    np.testing.assert_array_equal(plan.sparse().to_dense().numpy(), ref.dense())
    np.testing.assert_allclose(plan.map().numpy(), ref.map(), atol=1e-14)
    assert not plan.cost.requires_grad


def test_dtype_follows_the_input():
    x, y, a, b = problem(dtype=torch.float32)
    plan = deblais.solve(x, y, a, b, mass_tolerance=1e-4)
    assert plan.cost.dtype == plan.mass.dtype == plan.g.dtype == plan.map().dtype == torch.float32
    assert plan.source.dtype == torch.int64
    mixed = deblais.solve(x.numpy(), y.double())  # a single tensor makes the outputs tensors
    assert isinstance(mixed.mass, torch.Tensor) and mixed.mass.dtype == torch.float64


def test_gradient_of_the_points():
    x, y, a, b = problem()
    x.requires_grad_(True)
    y.requires_grad_(True)
    plan = deblais.solve(x, y, a, b)
    gx, gy = torch.autograd.grad(plan.cost, (x, y))
    # envelope theorem: 2 a_i (x_i - T(x_i)), with T the barycentric map
    torch.testing.assert_close(gx, 2 * a[:, None] * (x.detach() - plan.map()), atol=1e-14, rtol=1e-12)
    # finite differences along a random direction, away from a change of plan
    d = torch.randn(x.shape, dtype=x.dtype, generator=torch.Generator().manual_seed(1))
    h = 1e-7
    up = deblais.wasserstein2(x.detach() + h * d, y.detach(), a, b)
    down = deblais.wasserstein2(x.detach() - h * d, y.detach(), a, b)
    assert ((up - down) / (2 * h)).item() == pytest.approx((gx * d).sum().item(), rel=1e-5)
    assert gy.shape == y.shape and gy.abs().sum() > 0


@pytest.mark.parametrize("p", [0.5, 1, 3])
def test_gradient_of_other_costs(p):
    x, y, a, b = problem()
    x.requires_grad_(True)
    plan = deblais.solve(x, y, a, b, p=p)
    plan.cost.backward()
    # envelope theorem: the plan is fixed, d/dx_i sum_k m_k |x_i - y_k|^p
    P = torch.as_tensor(deblais.solve(x.detach().numpy(), y.numpy(), a.numpy(), b.numpy(), p=p).dense())
    d = x.detach()[:, None, :] - y[None, :, :]
    r = d.norm(dim=-1, keepdim=True)
    expected = (P[:, :, None] * p * r ** (p - 2) * d).sum(1)
    torch.testing.assert_close(x.grad, expected)
    assert plan.cost.item() == pytest.approx(deblais.solve(x.detach().numpy(), y.numpy(), a.numpy(), b.numpy(), p=p).cost)
    # coinciding points: a zero gradient, not NaN
    z = torch.zeros(3, 2, dtype=torch.float64, requires_grad=True)
    deblais.solve(z, torch.zeros(3, 2, dtype=torch.float64), p=p).cost.backward()
    assert torch.isfinite(z.grad).all()


def test_gradient_of_the_masses():
    x, y, a, b = problem()
    a.requires_grad_(True)
    b.requires_grad_(True)
    plan = deblais.solve(x, y, a, b)
    ga, gb = torch.autograd.grad(plan.cost, (a, b))
    torch.testing.assert_close(ga, plan.f)
    torch.testing.assert_close(gb, plan.g)
    with pytest.raises(ValueError, match="potentials"):
        deblais.solve(x[:, :1], y[:, :1], a, b, potentials=False)


def test_gradient_descent_reaches_the_target():
    g = torch.Generator().manual_seed(3)
    x = torch.rand(200, 2, generator=g, dtype=torch.float64).requires_grad_(True)
    y = torch.rand(200, 2, generator=g, dtype=torch.float64) + 2
    for _ in range(3):
        cost = deblais.wasserstein2(x, y)
        (grad,) = torch.autograd.grad(cost, x)
        with torch.no_grad():
            x -= 0.5 * 200 * grad  # an exact step: every point lands on its target
    assert deblais.wasserstein2(x, y).item() < 1e-20


def test_openmp_runtime_is_shared_with_torch():
    info = deblais.openmp_info()
    if not info["enabled"] or info["runtime"] is None:
        pytest.skip("no OpenMP runtime")
    maps = open("/proc/self/maps").read()
    runtimes = {line.split()[-1] for line in maps.splitlines() if "libgomp" in line.split("/")[-1]}
    assert len(runtimes) == 1, runtimes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_tensors_come_back_on_their_device():
    x, y, a, b = (t.cuda() for t in problem())
    x.requires_grad_(True)
    plan = deblais.solve(x, y, a, b)
    assert plan.mass.is_cuda and plan.source.is_cuda and plan.f.is_cuda and plan.map().is_cuda
    plan.cost.backward()
    assert x.grad.is_cuda
