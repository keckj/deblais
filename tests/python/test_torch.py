# SPDX-License-Identifier: MIT OR Apache-2.0
"""PyTorch interface: types, devices and gradients."""

from decimal import Decimal

import numpy as np
import pytest

import deblais
from calls import solve_compiled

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


def test_bfloat16_inputs_and_assignment():
    x = torch.tensor([0.0, 2.0], dtype=torch.bfloat16, requires_grad=True)
    y = torch.tensor([3.0, 1.0], dtype=torch.bfloat16)
    a = torch.tensor([0.25, 0.75], dtype=torch.bfloat16)
    b = a.flip(0)
    for solve in (deblais.solve, solve_compiled):
        plan = solve(x, y, a, b)
        assert plan.cost.dtype == torch.bfloat16 and plan.cost.item() == 1
        torch.testing.assert_close(plan.assignment(), torch.tensor([1, 0]))
        (grad,) = torch.autograd.grad(plan.cost, x)
        torch.testing.assert_close(grad, -2 * a)

    c = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.bfloat16, requires_grad=True)
    plan = deblais.solve_matrix(c, a, b)
    assert plan.cost.dtype == torch.bfloat16 and plan.cost.item() == 1
    (grad,) = torch.autograd.grad(plan.cost, c)
    torch.testing.assert_close(grad, torch.tensor([[0, 0.25], [0.75, 0]], dtype=c.dtype))

    for supply, demand in (([1, 0], [0.5, 0.5]), ([0.5, 0.5], [1, 0])):
        with pytest.raises(ValueError, match="not an assignment"):
            deblais.solve(x.detach(), y, supply, demand).assignment()


def test_dtype_follows_the_input():
    x, y, a, b = problem(dtype=torch.float32)
    plan = deblais.solve(x, y, a, b, options=deblais.Options(mass_tolerance=1e-4))
    assert plan.cost.dtype == plan.mass.dtype == plan.g.dtype == plan.map().dtype == torch.float32
    assert plan.source.dtype == torch.int64
    mixed = deblais.solve(x.numpy(), y.double())  # a single tensor makes the outputs tensors
    assert isinstance(mixed.mass, torch.Tensor) and mixed.mass.dtype == torch.float64


@pytest.mark.parametrize("solve", [deblais.solve, solve_compiled])
def test_gradient_preserves_native_cost(solve):
    x = torch.tensor([1e8], dtype=torch.float32)
    y = torch.tensor([1e8 + 1], dtype=torch.float64, requires_grad=True)
    plan = solve(x, y)
    assert plan.cost.item() == solve(x, y.detach()).cost.item() == 1
    plan.cost.backward()
    assert y.grad.item() == 2

    # Squaring 300 in float16 overflows, while the weighted objective is finite.
    x = torch.tensor([300.0], dtype=torch.float16, requires_grad=True)
    y = torch.zeros_like(x)
    plan = solve(x, y, [0.001], [0.001])
    assert plan.cost.item() == 90
    plan.cost.backward()
    torch.testing.assert_close(x.grad, torch.tensor([0.6], dtype=x.dtype))


@pytest.mark.parametrize("distance", [1e-200, 1e200])
def test_gradient_of_extreme_linear_cost(distance):
    x = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    y = torch.tensor([distance], dtype=x.dtype)
    plan = deblais.solve(x, y, p=1)
    assert plan.cost.item() == deblais.solve(x.detach(), y, p=1).cost.item()
    plan.cost.backward()
    assert x.grad.item() == -1


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"))],
)
@pytest.mark.parametrize("solver", [deblais.solve, solve_compiled])
@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("record_solve", [False, True])
def test_default_map_differentiates_nonleaf_target_points(device, solver, dim, record_solve):
    coordinates = torch.tensor(
        [[0.0, 2.0, 4.0], [1.0, 1.0, 1.0]], device=device, dtype=torch.float64, requires_grad=True
    )
    target = 2 * coordinates[:dim].T + 0.25
    y = target[:, 0] if dim == 1 else target
    x = y.detach()[[0, 2]]
    with torch.set_grad_enabled(record_solve):
        plan = solver(x, y, [1.0, 3.0], [1.0, 1.0, 2.0], options=deblais.Options(threads=1))
    mapped = plan.map()
    torch.testing.assert_close(mapped, plan.map(target))
    direction = target.new_tensor([[1.0, 2.0], [3.0, 6.0]])[:, :dim]
    (grad,) = torch.autograd.grad(mapped, coordinates, grad_outputs=direction)
    # Row 0 moves to target 0; row 1 splits 1:2 between targets 1 and 2.
    expected = torch.zeros_like(coordinates)
    expected[:dim] = 2 * torch.stack((direction[0], direction[1] / 3, 2 * direction[1] / 3)).T
    torch.testing.assert_close(grad, expected)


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
    assert plan.cost.item() == pytest.approx(
        deblais.solve(x.detach().numpy(), y.numpy(), a.numpy(), b.numpy(), p=p).cost
    )
    # coinciding points: a zero gradient, not NaN
    z = torch.zeros(3, 2, dtype=torch.float64, requires_grad=True)
    deblais.solve(z, torch.zeros(3, 2, dtype=torch.float64), p=p).cost.backward()
    assert torch.isfinite(z.grad).all()


@pytest.mark.parametrize("solve", [deblais.solve, solve_compiled])
@pytest.mark.parametrize("source_tensor", [False, True])
def test_mixed_tensor_gradients_and_numpy_views(solve, source_tensor):
    t = torch.tensor([0.1, 1.2], dtype=torch.float64, requires_grad=True)
    swapped = np.array([0.0, 1.0], dtype=np.dtype(np.float64).newbyteorder("S"))
    extended = np.array([1, 0], dtype=np.dtype(np.longdouble).newbyteorder("S"))[::-1]
    decimals = np.array([Decimal(1), Decimal(0)], dtype=object)[::-1]
    for v in (np.array([1.0, 0.0])[::-1], swapped, extended, decimals):
        x, y = (t, v) if source_tensor else (v, t)
        plan = solve(x, y)
        assert plan.cost.item() == pytest.approx(0.025)
        (grad,) = torch.autograd.grad(plan.cost, t)
        torch.testing.assert_close(grad, torch.tensor([0.1, 0.2], dtype=t.dtype))
        torch.testing.assert_close(plan.map(v), torch.tensor([0.0, 1.0], dtype=t.dtype))


def test_map_rejects_nonnumeric_object_values():
    points = torch.tensor([0.0, 1.0])
    plan = deblais.solve(points, points)
    with pytest.raises(ValueError, match="real numeric"):
        plan.map(np.array([Decimal(0), object()], dtype=object))


def test_map_in_half_precision_keeps_finite_coordinates_and_native_masses():
    x = torch.tensor([1000.0], dtype=torch.float16)
    a = torch.tensor([100.0], dtype=x.dtype)
    torch.testing.assert_close(deblais.solve(x, x, a, a).map(), x[:, None])

    costs = torch.zeros(2, 2, dtype=torch.float16)
    plan = deblais.solve_matrix(costs, [1e120, 0.0], [2.5e119, 7.5e119])
    labels = torch.tensor([1000.0, 2000.0], dtype=torch.float64, requires_grad=True)
    mapped = plan.map(labels)
    torch.testing.assert_close(mapped, labels.new_tensor([1750.0, float("nan")]), equal_nan=True)
    (gradient,) = torch.autograd.grad(mapped[0], labels)
    torch.testing.assert_close(gradient, labels.new_tensor([0.25, 0.75]))


def test_weighted_squared_distance_with_unrepresentable_unit_cost():
    x = torch.tensor([1e200], dtype=torch.float64, requires_grad=True)
    y = torch.zeros_like(x, requires_grad=True)
    mass = [1e-200]
    plan = deblais.solve(x, y, mass, mass, options=deblais.Options(potentials=False))
    assert plan.cost.item() == pytest.approx(1e200)
    gx, gy = torch.autograd.grad(plan.cost, (x, y), create_graph=True)
    assert gx.item() == pytest.approx(2)
    assert gy.item() == pytest.approx(-2)
    (hxx,) = torch.autograd.grad(gx, x)
    assert hxx.item() == pytest.approx(2e-200, rel=1e-14, abs=0.0)


@pytest.mark.parametrize(
    "p,position,target,weight,value,slope",
    [
        (3, 1e120, 0.0, 1e-200, 1e160, 3e40),
        (3, 1e-115, 0.0, 1e100, 1e-245, 3e-130),
        (1, 1.6e308, -1.6e308, 1e-200, 3.2e108, 1e-200),
        (
            2,
            1.6e308,
            -1.6e308,
            1e-320,
            float(np.longdouble(1e-320) * (2 * np.longdouble(1.6e308)) ** 2),
            float(4 * np.longdouble(1.6e308) * np.longdouble(1e-320)),
        ),
    ],
)
def test_weighted_power_with_unrepresentable_unit_cost(p, position, target, weight, value, slope):
    x = torch.tensor([position], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([target], dtype=x.dtype, requires_grad=True)
    plan = deblais.solve(x, y, [weight], [weight], p=p, options=deblais.Options(potentials=False))
    assert plan.cost.item() == pytest.approx(value, rel=1e-14, abs=0)
    gx, gy = torch.autograd.grad(plan.cost, (x, y))
    assert gx.item() == pytest.approx(slope, rel=1e-14, abs=0)
    assert gy.item() == pytest.approx(-slope, rel=1e-14, abs=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"))],
)
@pytest.mark.parametrize(
    "position,mass,p,expected",
    [
        (2.0**-800, 2.0**500, 1.5, 1.5 * 2.0**100),
        (2.0**800, 2.0**-1000, 1.5, 1.5 * 2.0**-600),
        (2.0, 2.0**-512, 1024.0, 2.0**521),
    ],
)
def test_weighted_gradient_when_squared_radius_or_price_exceeds_range(device, position, mass, p, expected):
    x = torch.tensor([[position, 0.0]], dtype=torch.float64, device=device, requires_grad=True)
    y = torch.zeros_like(x, requires_grad=True)
    plan = deblais.solve(x, y, [mass], [mass], p=p, options=deblais.Options(potentials=False))
    gx, gy = torch.autograd.grad(plan.cost, (x, y))
    torch.testing.assert_close(gx, x.new_tensor([[expected, 0.0]]), rtol=2e-14, atol=0)
    torch.testing.assert_close(gy, -gx, rtol=2e-14, atol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"))],
)
def test_weighted_vjp_preserves_subnormal_axis_next_to_an_overflowing_difference(device):
    x = torch.tensor([[1e308, 5e-324]], dtype=torch.float64, device=device, requires_grad=True)
    y = x.new_tensor([[-1e308, 0.0]])
    plan = deblais.solve(x, y, [0.8], [0.8], p=1, options=deblais.Options(potentials=False))
    (gx,) = torch.autograd.grad(plan.cost, x, grad_outputs=x.new_tensor(1.7e308))
    torch.testing.assert_close(gx, x.new_tensor([[1.36e308, 5e-324]]), rtol=2e-14, atol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"))],
)
@pytest.mark.parametrize("p,dim", [(1.0, 1), (0.5, 2), (1.0, 2), (1.5, 2), (2.0, 2), (3.0, 2), (2.0**20, 2)])
def test_gradient_of_geometric_vjp_with_respect_to_its_weight(device, p, dim):
    x = torch.zeros(1, dim, device=device, dtype=torch.float64)
    x[0, 0] = 1.0
    x.requires_grad_()
    cost = deblais.solve(x, torch.zeros_like(x), p=p, options=deblais.Options(potentials=False)).cost
    for value in (0.0, -5e-324, 1e-300, -1.0, 1e290):
        weight = x.new_tensor(value, requires_grad=True)
        (gradient,) = torch.autograd.grad(cost, x, grad_outputs=weight, create_graph=True, retain_graph=True)
        dw, h = torch.autograd.grad(gradient[0, 0], (weight, x), retain_graph=True)
        assert dw.item() == pytest.approx(p, rel=2e-14)
        expected = torch.zeros_like(x)
        expected[0, 0] = (p * (p - 1)) * value
        torch.testing.assert_close(h, expected, rtol=2e-14, atol=5e-324)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"))],
)
def test_gradient_of_geometric_vjp_weight_keeps_a_cancelling_dot_product(device):
    x = torch.tensor([[2.0**700, 1.0, 2.0**700]], device=device, dtype=torch.float64, requires_grad=True)
    mass = [2.0**-600]
    cost = deblais.solve(x, torch.zeros_like(x), mass, mass, options=deblais.Options(potentials=False)).cost
    weight = x.new_tensor(1e-100, requires_grad=True)
    (gradient,) = torch.autograd.grad(cost, x, grad_outputs=weight, create_graph=True)
    direction = x.new_tensor([[2.0**930, 2.0**600, -(2.0**930)]])
    (dw,) = torch.autograd.grad(gradient, weight, grad_outputs=direction)
    assert dw.item() == 2.0


@pytest.mark.parametrize(
    "p,coordinates,mass,expected",
    [
        (1.0, [1e150, 1e-200], 1e130, [1e130, 1e-220]),
        (0.5, [1e150, 1e-200], 1e200, [5e124, 5e-226]),
        (1.5, [1e150, 1e-200], 1e50, [1.5e125, 1.5e-225]),
        (1.0, [1e-100, 1e-200], 1e-150, [1e-150, 1e-250]),
        (2.0, [1.0, 1e-200], 1.5e-124, [3e-124, 5e-324]),
    ],
)
def test_anisotropic_weighted_coordinate_gradients(p, coordinates, mass, expected):
    x = torch.tensor([coordinates], dtype=torch.float64, requires_grad=True)
    y = torch.zeros_like(x, requires_grad=True)
    plan = deblais.solve(x, y, [mass], [mass], p=p, options=deblais.Options(potentials=False))
    gx, gy = torch.autograd.grad(plan.cost, (x, y))
    torch.testing.assert_close(gx, x.new_tensor([expected]), rtol=2e-14, atol=0)
    torch.testing.assert_close(gy, -gx, rtol=2e-14, atol=0)


@pytest.mark.parametrize("displacement", [1e-300, -1e-310, 2.0])
def test_absolute_line_has_zero_curvature(displacement):
    x = torch.tensor([displacement], dtype=torch.float64, requires_grad=True)
    y = torch.zeros_like(x, requires_grad=True)
    plan = deblais.solve(x, y, p=1, options=deblais.Options(potentials=False))
    gx, gy = torch.autograd.grad(plan.cost, (x, y), create_graph=True)
    assert gx.item() == np.sign(displacement)
    assert gy.item() == -gx.item()
    for grad in (gx, gy):
        hxx, hxy = torch.autograd.grad(grad, (x, y), retain_graph=True)
        assert hxx.item() == hxy.item() == 0.0


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"))],
)
def test_radial_hessian_near_axis(device):
    # For p=1 in 2D the Hessian is [[b²,-a*b],[-a*b,a²]] / r³.
    a = 0.003
    ordinary = (np.array([[a * a, -a], [-a, 1.0]]) / (1 + a * a) ** 1.5).tolist()
    for point, expected in (
        ([1.0, a], ordinary),
        ([1.0, 1e-10], [[1e-20, -1e-10], [-1e-10, 1.0]]),
        ([1e-300, 0.0], [[0.0, 0.0], [0.0, 1e300]]),
        ([1e-310, 0.0], [[0.0, 0.0], [0.0, float("inf")]]),
    ):
        x = torch.tensor([point], dtype=torch.float64, device=device, requires_grad=True)
        y = torch.zeros_like(x, requires_grad=True)
        plan = deblais.solve(x, y, p=1.0, options=deblais.Options(potentials=False))
        (grad,) = torch.autograd.grad(plan.cost, x, create_graph=True)
        for k, row in enumerate(expected):
            hx, hy = torch.autograd.grad(grad[0, k], (x, y), retain_graph=True)
            torch.testing.assert_close(hx, x.new_tensor([row]), rtol=3e-15, atol=0)
            torch.testing.assert_close(hy, -hx, rtol=3e-15, atol=0)
        (radial,) = torch.autograd.grad((grad * x.detach()).sum(), x)
        torch.testing.assert_close(radial, torch.zeros_like(x), rtol=0, atol=0)


@pytest.mark.parametrize("p", [np.nextafter(1.0, 2.0), np.nextafter(1.0, 0.0)])
def test_radial_hessian_of_a_power_near_one(p):
    x = torch.tensor([[1.0, 1e-10]], dtype=torch.float64, requires_grad=True)
    plan = deblais.solve(x, torch.zeros_like(x), p=p, options=deblais.Options(potentials=False))
    (gx,) = torch.autograd.grad(plan.cost, x, create_graph=True)
    (row,) = torch.autograd.grad(gx[0, 0], x, retain_graph=True)
    assert row[0, 0].item() == pytest.approx(p * ((p - 1) + 1e-20), rel=3e-15, abs=0)
    (radial,) = torch.autograd.grad((gx * x.detach()).sum(), x)
    torch.testing.assert_close(radial, (p - 1) * gx.detach(), rtol=3e-15, atol=0)


def test_radial_second_order_graph_is_lazy(monkeypatch):
    from deblais import _torch_power

    def unexpected(*args):
        pytest.fail("first-order gradients must not prepare a radial Hessian")

    monkeypatch.setattr(_torch_power._RadialGradient, "apply", unexpected)
    x = torch.tensor([[1.0, 1e-10]], dtype=torch.float64, requires_grad=True)
    cost = deblais.solve(x, torch.zeros_like(x), p=1.0, options=deblais.Options(potentials=False)).cost
    (grad,) = torch.autograd.grad(cost, x)
    torch.testing.assert_close(grad, x.detach())


def test_anisotropic_hessian_with_subnormal_displacement():
    x = torch.tensor([[4.0, 1e-323]], dtype=torch.float64, requires_grad=True)
    plan = deblais.solve(x, torch.zeros_like(x), [1e306], [1e306], p=1.5, options=deblais.Options(potentials=False))
    (gx,) = torch.autograd.grad(plan.cost, x, create_graph=True)
    # m*p*r**(p-2) is 7.5e305. The subnormal component remains visible
    # after weighting, including in both symmetric cross derivatives.
    small_grad = 7.5e305 * 1e-323
    torch.testing.assert_close(gx, x.new_tensor([[3e306, small_grad]]), rtol=2e-14, atol=0)
    (hx,) = torch.autograd.grad(gx[0, 0], x, retain_graph=True)
    (hy,) = torch.autograd.grad(gx[0, 1], x)
    cross = -0.125 * small_grad
    torch.testing.assert_close(hx, x.new_tensor([[3.75e305, cross]]), rtol=2e-14, atol=0)
    torch.testing.assert_close(hy, x.new_tensor([[cross, 7.5e305]]), rtol=2e-14, atol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"))],
)
def test_shared_coordinate_gradient_is_invariant_to_arc_order(device):
    for method in (deblais.solve, solve_compiled):
        for flip in (False, True):
            for positions in ([-1e16, -1.0, 1e16], [-1e16, 1e16, -1.0]):
                point = torch.zeros(1, device=device, dtype=torch.float64, requires_grad=True)
                cloud = torch.tensor(positions, device=device, dtype=point.dtype, requires_grad=True)
                args = (cloud, point, [1.0] * 3, [3.0]) if flip else (point, cloud, [3.0], [1.0] * 3)
                plan = method(*args, options=deblais.Options(potentials=False))
                (grad,) = torch.autograd.grad(plan.cost, point, create_graph=True)
                assert grad.item() == 2.0
                hpoint, hcloud = torch.autograd.grad(grad, (point, cloud))
                assert hpoint.item() == 6.0
                torch.testing.assert_close(hcloud, torch.full_like(cloud, -2.0))


@pytest.mark.parametrize("p,expected", [(1.5, 1.5e-8), (2.0, 4.0), (3.0, 12e16)])
def test_shared_gradient_keeps_subtraction_residual(p, expected):
    x = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    plan = deblais.solve(x, [-1e16, 1e16], [2.0], [1.0, 1.0], p=p, options=deblais.Options(potentials=False))
    (gx,) = torch.autograd.grad(plan.cost, x)
    assert gx.item() == pytest.approx(expected, rel=1e-14, abs=0.0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"))],
)
def test_shared_gradient_cancels_individually_overflowing_contributions(device):
    x = torch.zeros(1, dtype=torch.float64, device=device, requires_grad=True)
    y = torch.tensor([-1.0, 1.0], dtype=x.dtype, device=device, requires_grad=True)
    plan = deblais.solve(x, y, [1e308], [5e307] * 2, p=10.0, options=deblais.Options(potentials=False))
    assert torch.autograd.grad(plan.cost, x, retain_graph=True)[0].item() == 0.0
    gx, gy = torch.autograd.grad(1e-200 * plan.cost, (x, y))
    assert gx.item() == 0.0
    torch.testing.assert_close(gy, y.new_tensor([-5e108, 5e108]), rtol=2e-14, atol=0)


def test_shared_gradient_sums_individually_unrepresentable_subnormal_components():
    x = torch.zeros((1, 2), dtype=torch.float64, requires_grad=True)
    y = [[-1.0, -1e-200], [-1.0, -1e-200]]
    plan = deblais.solve(x, y, [1.6e-124], [8e-125] * 2, options=deblais.Options(potentials=False))
    (gx,) = torch.autograd.grad(plan.cost, x)
    torch.testing.assert_close(gx, x.new_tensor([[3.2e-124, 5e-324]]), rtol=2e-14, atol=0)


def test_ordinary_shared_gradients_stay_on_device(monkeypatch):
    from deblais import _torch_reduce

    def unexpected_recovery(*args):
        pytest.fail("ordinary routes should use the device accumulation")

    monkeypatch.setattr(_torch_reduce, "recover_rows", unexpected_recovery)
    x = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    y = torch.tensor([1.0, 2.0, 3.0], dtype=x.dtype, requires_grad=True)
    plan = deblais.solve(x, y, [3.0], [1.0] * 3, p=3.0, options=deblais.Options(potentials=False))
    gx, gy = torch.autograd.grad(plan.cost, (x, y), create_graph=True)
    assert gx.item() == -42.0
    torch.testing.assert_close(gy, y.new_tensor([3.0, 12.0, 27.0]))
    assert torch.autograd.grad(gx, x)[0].item() == 36.0


def test_partial_exceptional_powered_gradient(monkeypatch):
    x = torch.tensor([0.0, 1e250], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([1.0, 2e250], dtype=x.dtype, requires_grad=True)
    mass = [1e-250, 1e-250]
    calls = []
    from deblais import _core

    original = _core.powered_arc_slopes

    def track(source, target, mass, p):
        calls.append(len(mass))
        return original(source, target, mass, p)

    monkeypatch.setattr(_core, "powered_arc_slopes", track)
    plan = deblais.solve(x, y, mass, mass, p=1.5, options=deblais.Options(potentials=False))
    assert plan.cost.item() == pytest.approx(1e125, rel=1e-14)
    gx, gy = torch.autograd.grad(plan.cost, (x, y))
    torch.testing.assert_close(gx, x.new_tensor([-1.5e-250, -1.5e-125]), rtol=1e-14, atol=0)
    torch.testing.assert_close(gy, -gx, rtol=1e-14, atol=0)
    assert calls == [1]


@pytest.mark.parametrize("positive_residual", [True, False])
def test_powered_derivative_at_sub_ulp_distance(positive_residual):
    p = float(2**68)
    d = 2 if positive_residual else 1
    x = torch.tensor([[1.0, 2.0**-34] if positive_residual else [1.0]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[0.0, 0.0] if positive_residual else [2.0**-68]], dtype=x.dtype, requires_grad=True)
    plan = deblais.solve(x, y, p=p, options=deblais.Options(potentials=False))
    expected = np.exp(0.5 if positive_residual else -1.0)
    assert plan.cost.item() == pytest.approx(expected, rel=1e-14)
    gx, gy = torch.autograd.grad(plan.cost, (x, y), create_graph=True)
    direction = x.detach() - y.detach()
    torch.testing.assert_close(gx, p * expected * direction, rtol=2e-14, atol=0)
    torch.testing.assert_close(gy, -gx)
    (hxx,) = torch.autograd.grad(gx[0, 0], x)
    assert hxx.shape == (1, d)
    assert hxx[0, 0].item() == pytest.approx(p * (p - 1) * expected, rel=2e-14)


@pytest.mark.parametrize("orthogonal", [False, True])
def test_powered_gradient_of_an_extreme_near_unit_radius(orthogonal):
    p = 2.0**1000 if orthogonal else 2.0**500
    x = torch.tensor([[1.0, 2.0**-500] if orthogonal else [2.0**-500, 0.0]], dtype=torch.float64, requires_grad=True)
    y = torch.zeros_like(x) if orthogonal else x.new_tensor([[1.0, 0.0]])
    mass = [1 / p]
    plan = deblais.solve(x, y, mass, mass, p=p, options=deblais.Options(potentials=False))
    (gx,) = torch.autograd.grad(plan.cost, x)
    expected = np.exp(0.5 if orthogonal else -1.0) * (x.detach() - y)
    torch.testing.assert_close(gx, expected, rtol=2e-14, atol=0)


def test_powered_hessian_on_a_zero_component():
    p = float(2**68)
    x = torch.tensor([[1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    plan = deblais.solve(x, torch.zeros_like(x), p=p, options=deblais.Options(potentials=False))
    (gx,) = torch.autograd.grad(plan.cost, x, create_graph=True)
    (hxy,) = torch.autograd.grad(gx[0, 1], x)
    torch.testing.assert_close(hxy, x.new_tensor([[0.0, p]]))


def test_high_power_of_a_unit_length_displacement():
    x = torch.zeros(1, 4, dtype=torch.float64, requires_grad=True)
    y = torch.full_like(x, 0.5)
    plan = deblais.solve(x, y, p=1024)
    assert plan.cost.item() == 1
    (grad,) = torch.autograd.grad(plan.cost, x)
    torch.testing.assert_close(grad, torch.full_like(x, -512))


def test_gradient_of_the_masses():
    x, y, a, b = problem()
    a.requires_grad_(True)
    b.requires_grad_(True)
    plan = deblais.solve(x, y, a, b)
    ga, gb = torch.autograd.grad(plan.cost, (a, b))
    torch.testing.assert_close(ga, plan.f)
    torch.testing.assert_close(gb, plan.g)
    # Scaling both balanced marginals scales the objective by the same factor.
    torch.testing.assert_close(ga @ a + gb @ b, plan.cost)
    with pytest.raises(ValueError, match="potentials"):
        deblais.solve(x[:, :1], y[:, :1], a, b, options=deblais.Options(potentials=False))


@pytest.mark.parametrize("method", ["solve", "solve_jit", "solve_matrix"])
@pytest.mark.parametrize("implicit", [None, "source", "target"])
def test_rescaled_mass_gradients(method, implicit):
    a = None if implicit == "source" else torch.tensor([0.60, 0.39], dtype=torch.float64, requires_grad=True)
    b = None if implicit == "target" else torch.tensor([0.35, 0.45], dtype=torch.float64, requires_grad=True)

    def cost(a, b):
        if method == "solve_matrix":
            return deblais.solve_matrix(
                [[0.0, 1.0], [1.0, 0.0]], a, b, options=deblais.Options(mass_tolerance=0.3)
            ).cost
        solve = deblais.solve if method == "solve" else solve_compiled
        return solve([0.0, 1.0], [0.0, 1.0], a, b, options=deblais.Options(mass_tolerance=0.3)).cost

    value = cost(a, b)
    value.backward()
    h = 1e-6
    for m in (a, b):
        if m is None:
            continue
        # Redistribute mass at fixed total, then vary the total.
        for direction in (torch.tensor([1.0, -1.0], dtype=m.dtype), m.detach()):
            plus, minus = m.detach() + h * direction, m.detach() - h * direction
            high, low = (cost(plus, b), cost(minus, b)) if m is a else (cost(a, plus), cost(a, minus))
            finite_difference = (high.detach() - low.detach()).item() / (2 * h)
            assert (m.grad @ direction).item() == pytest.approx(finite_difference, abs=1e-8)
        expected = float(value.detach()) if m is a else 0
        assert (m.grad @ m.detach()).item() == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("method", ["dense", "csr", "jit"])
def test_normalized_signed_mass_gradients_are_permutation_invariant(method):
    for order in ([0, 1, 2], [0, 2, 1]):
        prices = np.array([-1e16, -1.0, 1e16])[order]
        a = torch.tensor([3.75], dtype=torch.float64, requires_grad=True)
        b = torch.ones(3, dtype=a.dtype, requires_grad=True)
        if method == "jit":
            plan = deblais.solve(
                [0.0],
                prices,
                a,
                b,
                cost="[](auto x, auto y){ return y[0]; }",
                options=deblais.Options(mass_tolerance=0.3),
            )
        else:
            cost = prices[None, :]
            if method == "csr":
                cost = pytest.importorskip("scipy.sparse").csr_matrix(cost)
            plan = deblais.solve_matrix(cost, a, b, options=deblais.Options(mass_tolerance=0.3))
        ga, gb = torch.autograd.grad(plan.cost, (a, b))
        assert plan.cost.item() == -1.25
        assert ga.item() == pytest.approx(-1 / 3, rel=1e-14)
        expected = b.new_tensor([-1.25e16, -5 / 6, 1.25e16])[order]
        torch.testing.assert_close(gb, expected, rtol=2e-15, atol=0)


def test_normalized_mass_gradient_keeps_weight_times_price():
    a = torch.tensor([1.25e200], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([1e-200, 1e200], dtype=a.dtype, requires_grad=True)
    plan = deblais.solve_matrix([[1e200, 0.0]], a, b, options=deblais.Options(mass_tolerance=0.3))
    ga, gb = torch.autograd.grad(plan.cost, (a, b))
    assert ga.item() == pytest.approx(1e-200, rel=2e-15, abs=0)
    torch.testing.assert_close(gb, b.new_tensor([1.25e200, -1.25e-200]), rtol=2e-15, atol=0)


@pytest.mark.parametrize("binary64", [False, True])
def test_normalized_mass_gradient_keeps_centered_dual_residuals(monkeypatch, binary64):
    from deblais import _api

    if binary64:
        monkeypatch.setattr(_api.np, "longdouble", np.float64)
    # This mean is 1e16 + 1 and has no binary64 representation. Combining
    # the source or target potential with the rounded mean would lose a unit.
    f = np.array([-1e16, 1e16])
    g = np.array([1e16, 1e16 + 2.0])
    ga, gb = _api._mass_gradients(f, g, np.array([0.6, 0.65]), None)
    np.testing.assert_array_equal(ga, [1.0, 2e16])
    np.testing.assert_array_equal(gb, [-1.25, 1.25])
    # Division by the target total can also put the mean below binary64
    # before the source-to-target ratio restores a finite derivative.
    ga, gb = _api._mass_gradients(np.array([0.0]), np.array([1.0, 0.0]), np.array([1e300]), np.array([1e-300, 1e100]))
    np.testing.assert_allclose(gb, [1e200, -1e-200], rtol=3e-15, atol=0)


def test_mass_gradient_balanced_roundoff_convention():
    from deblais import _api

    f, g = np.array([0.0]), np.array([4.0])
    for ulps in (1, 4, 5, 12):
        b = np.array([1.0 + ulps * np.finfo(float).eps])
        ga, gb = _api._mass_gradients(f, g, None, b)
        if ulps <= 4:
            np.testing.assert_array_equal(ga, f)
            np.testing.assert_array_equal(gb, g)
        else:
            np.testing.assert_array_equal(ga, [4.0])
            np.testing.assert_array_equal(gb, [0.0])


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
    # A renamed copy (libgomp-<hash>.so.1) is private to the package that ships it, POT for instance.
    runtimes = {
        line.split()[-1]
        for line in maps.splitlines()
        if "libgomp" in line.split("/")[-1] and not line.split("/")[-1].startswith("libgomp-")
    }
    assert len(runtimes) == 1, runtimes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_tensors_come_back_on_their_device():
    x, y, a, b = (t.cuda() for t in problem())
    x.requires_grad_(True)
    plan = deblais.solve(x, y, a, b)
    assert plan.mass.is_cuda and plan.source.is_cuda and plan.f.is_cuda and plan.map().is_cuda
    plan.cost.backward()
    assert x.grad.is_cuda


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"))],
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("method,p", [(deblais.solve, 2.0), (deblais.solve, 3.0), (solve_compiled, 2.0)])
def test_shared_coordinate_hessian_preserves_residual(device, reverse, method, p):
    hub = torch.tensor([0.0], dtype=torch.float64, device=device, requires_grad=True)
    leaves = hub.new_tensor([1.0, 2.0, 3.0], requires_grad=True)
    args = (leaves, hub, [1.0] * 3, [3.0]) if reverse else (hub, leaves, [3.0], [1.0] * 3)
    plan = method(*args, **({"p": p} if method is deblais.solve else {}))
    (g,) = torch.autograd.grad(plan.cost, leaves, create_graph=True)
    for scale, residual in ((2.0**16, 0.1), (2.0**55, 1.0), (2.0**1022, 1.0)):
        direction = leaves.new_tensor([scale if p == 2 else 3 * scale, residual, -scale])
        (h,) = torch.autograd.grad(g, hub, direction, retain_graph=True)
        assert h.item() == (-2.0 if p == 2 else -12.0) * residual


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"))],
)
def test_hessian_scales_before_rounding_shared_and_joint_directions(device):
    x = torch.tensor([0.0], device=device, dtype=torch.float64, requires_grad=True)
    y = x.new_tensor([1.0, 2.0, 3.0], requires_grad=True)
    plan = deblais.solve(x, y, [0.375], [0.125] * 3)
    gx, gy = torch.autograd.grad(plan.cost, (x, y), create_graph=True)
    tiny = float.fromhex("0x1p-1074")
    (hx,) = torch.autograd.grad(gy, x, torch.full_like(y, tiny), retain_graph=True)
    assert hx.item() == -tiny  # three quarter-ulp contributions
    large = float.fromhex("0x1p1023")
    # Each direction difference exceeds binary64 before multiplication by 1/4.
    hx, hy = torch.autograd.grad((gx, gy), (x, y), (torch.full_like(x, large), torch.full_like(y, -large)))
    assert hx.item() == 1.5 * large
    assert hy.tolist() == [-0.5 * large] * 3


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"))],
)
@pytest.mark.parametrize("p", [1.5, 2.0, 3.0])
def test_multisite_hessian_matches_fixed_coupling(device, p):
    x = torch.tensor([[0.1, 0.2], [3.2, 0.4], [6.8, 0.3]], device=device, dtype=torch.float64, requires_grad=True)
    y = x.new_tensor([[0.5, 0.15], [2.4, 0.1], [4.1, 0.05], [7.6, 0.25]], requires_grad=True)
    plan = deblais.solve(x, y, [3.0, 4.0, 3.0], [2.0, 3.0, 3.0, 2.0], p=p)
    assert plan.status == "optimal" and len(plan.mass) > len(y)
    d = x[plan.source] - y[plan.target]
    expected = (plan.mass * d.square().sum(1).pow(p / 2)).sum()
    vx = x.new_tensor([[0.25, -0.8], [-0.3, 0.7], [0.55, 0.1]])
    vy = y.new_tensor([[0.65, 0.3], [-0.1, -0.25], [0.35, 0.9], [-0.6, 0.45]])

    def derivatives(cost):
        g = torch.autograd.grad(cost, (x, y), create_graph=True)
        return torch.autograd.grad(g, (x, y), (vx, vy), create_graph=p != 2)

    result, oracle = derivatives(plan.cost), derivatives(expected)
    for observed, reference in zip(result, oracle):
        torch.testing.assert_close(observed, reference, rtol=2e-13, atol=1e-14)
    if p != 2:
        for a, b in zip(torch.autograd.grad(result, (x, y), (vx, vy)), torch.autograd.grad(oracle, (x, y), (vx, vy))):
            torch.testing.assert_close(a, b, rtol=2e-12, atol=1e-13)
