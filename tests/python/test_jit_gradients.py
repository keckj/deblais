# SPDX-License-Identifier: MIT OR Apache-2.0
import deblais
import numpy as np
import pytest

torch = pytest.importorskip("torch")
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))]


@pytest.mark.parametrize("backend", [None, "symox"])  # left out, or as older code spells it
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("partial", [False, True])
def test_symbolic_coordinate_gradient_and_hessian(backend, device, partial):
    symbolic = pytest.importorskip("symox", minversion="0.1.2")
    u, v = deblais.symbols(2, backend)
    expression = 3 * (u[0] - v[0]) ** 2 + (u[1] - v[1]) ** 4 + u[0] * v[1] + symbolic.exp(u[1] / 10 + v[0] / 5)
    x = torch.tensor([[0.2, 0.3], [5.0, 7.0], [2.0, 1.0]], dtype=torch.float64, device=device, requires_grad=True)
    y = torch.tensor([[0.4, 1.0], [2.5, -1.0], [1.0, 3.0]], dtype=x.dtype, device=device, requires_grad=True)
    a, b = [1.5, 0.0, 1.0], [1.0, 0.5, 1.0]
    options = dict(a=a, b=b, cost=expression, potentials=False)
    if partial:
        options["m"] = 1.25
    plan = deblais.solve_jit(x, y, **options)
    plain = deblais.solve_jit(x.detach().cpu().numpy(), y.detach().cpu().numpy(), **options)
    assert plan.cost.item() == plain.cost and plan.p is None and plan.status == "optimal"
    assert plan.f is None
    i, j = plan.source, plan.target
    prices = (
        3 * (x[i, 0] - y[j, 0]) ** 2
        + (x[i, 1] - y[j, 1]) ** 4
        + x[i, 0] * y[j, 1]
        + torch.exp(x[i, 1] / 10 + y[j, 0] / 5)
    )
    reference = (plan.mass * prices).sum()
    # A nonlinear outer loss also differentiates the incoming gradient.
    actual = torch.autograd.grad(torch.sin(plan.cost), (x, y), create_graph=True)
    expected = torch.autograd.grad(torch.sin(reference), (x, y), create_graph=True)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want)
    directions = (torch.arange(6, device=device).reshape(3, 2) / 7, torch.ones_like(y) / 3)
    got = torch.autograd.grad(sum((g * d).sum() for g, d in zip(actual, directions)), (x, y))
    want = torch.autograd.grad(sum((g * d).sum() for g, d in zip(expected, directions)), (x, y))
    for value, reference in zip(got, want):
        torch.testing.assert_close(value, reference)


@pytest.mark.parametrize("backend", [None, "symox"])  # left out, or as older code spells it
def test_symbolic_numerical_gradcheck(backend):
    pytest.importorskip("symox", minversion="0.1.2")
    u, v = deblais.symbols(2, backend)
    expression = (u[0] - 2 * v[1]) ** 4 + u[1] * v[0] + v[0] ** 2
    x = torch.tensor([[0.2, 0.8]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[1.1, -0.4]], dtype=torch.float64, requires_grad=True)
    solve = lambda a, b: deblais.solve_jit(a, b, cost=expression, m=0.5).cost
    assert torch.autograd.gradcheck(solve, (x, y))
    assert torch.autograd.gradgradcheck(solve, (x, y))


@pytest.mark.parametrize("backend", [None, "symox"])  # left out, or as older code spells it
def test_piecewise_inactive_branches_are_not_evaluated(backend):
    symbolic = pytest.importorskip("symox", minversion="0.1.2")
    u, v = deblais.symbols(1, backend)
    expression = symbolic.Piecewise((symbolic.sqrt(-u[0]), u[0] < 0), (symbolic.sqrt(u[0]), True)) + v[0] ** 2
    x = torch.tensor([[-4.0], [9.0]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[2.0], [3.0]], dtype=x.dtype, requires_grad=True)
    p = deblais.solve_jit(x, y, cost=expression)
    gx, gy = torch.autograd.grad(p.cost, (x, y), create_graph=True)
    torch.testing.assert_close(gx, torch.tensor([[-1 / 8], [1 / 12]], dtype=x.dtype))
    torch.testing.assert_close(gy, y.detach())
    (h,) = torch.autograd.grad(gx.sum(), x)
    torch.testing.assert_close(h, torch.tensor([[-1 / 64], [-1 / 216]], dtype=x.dtype))


@pytest.mark.parametrize("backend", [None, "symox"])  # left out, or as older code spells it
def test_constant_and_linear_costs_have_zero_hessians(backend):
    symbolic = pytest.importorskip("symox", minversion="0.1.2")
    u, v = deblais.symbols(1, backend)
    for expression in (symbolic.Integer(7), 2 * u[0] + v[0], symbolic.floor(u[0]) + v[0]):
        x = torch.tensor([[0.3]], dtype=torch.float64, requires_grad=True)
        y = torch.tensor([[0.8]], dtype=x.dtype, requires_grad=True)
        p = deblais.solve_jit(x, y, cost=expression)
        g = torch.autograd.grad(p.cost, (x, y), create_graph=True)
        h = torch.autograd.grad(g[0].sum() + g[1].sum(), (x, y))
        assert all(torch.count_nonzero(value) == 0 for value in h)


def test_modulo_and_minmax_gradients():
    sp = pytest.importorskip("symox", minversion="0.1.2")
    u, v = deblais.symbols(1)
    expression = sp.Mod(u[0] - v[0], 3 + v[0] / 5) + sp.Max(0, u[0] - v[0]) + sp.Min(1, u[0] + v[0]) + sp.Abs(u[0])
    x = torch.tensor([[-1.3], [1.7]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[-0.4], [2.4]], dtype=x.dtype, requires_grad=True)
    p = deblais.solve_jit(x, y, cost=expression)
    a, b = x[p.source, 0], y[p.target, 0]
    reference = (
        p.mass * (torch.remainder(a - b, 3 + b / 5) + (a - b).clamp(min=0) + (a + b).clamp(max=1) + a.abs())
    ).sum()
    for got, want in zip(torch.autograd.grad(p.cost, (x, y)), torch.autograd.grad(reference, (x, y))):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("device", DEVICES)
def test_cpp_cost_with_explicit_derivatives(device):
    calls = []

    def gradient(x, y):
        calls.append(x.shape)
        d = x - y
        return 4 * d**3 + y, -4 * d**3 + x

    cost = "[](const double* x, const double* y) { return std::pow(x[0]-y[0], 4) + x[0]*y[0]; }"
    x = torch.tensor([[0.2], [3.0]], dtype=torch.float64, device=device, requires_grad=True)
    y = torch.tensor([[0.8], [4.0]], dtype=x.dtype, device=device, requires_grad=True)
    p = deblais.solve_jit(x, y, cost=cost, cost_grad=gradient, m=0.5)
    assert not calls
    reference = (p.mass * ((x[p.source] - y[p.target]) ** 4 + x[p.source] * y[p.target]).flatten()).sum()
    got = torch.autograd.grad(p.cost, (x, y), create_graph=True)
    want = torch.autograd.grad(reference, (x, y), create_graph=True)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b)
    assert calls == [(len(p), 1)]
    second = torch.autograd.grad(sum(g.sum() for g in got), (x, y))
    expected = torch.autograd.grad(sum(g.sum() for g in want), (x, y))
    for a, b in zip(second, expected):
        torch.testing.assert_close(a, b)


def test_custom_gradients_with_masses_zero_transport_and_one_tensor_side():
    pytest.importorskip("symox", minversion="0.1.2")
    u, v = deblais.symbols(1)
    expression = (u[0] - v[0]) ** 2
    for amount in (0.0, 0.5):
        x = torch.tensor([0.0], dtype=torch.float32, requires_grad=True)
        m = torch.tensor(amount, requires_grad=True)
        a = torch.tensor([1.0], requires_grad=True)
        p = deblais.solve_jit(x, np.array([2.0]), a=a, b=[2.0], m=m, cost=expression)
        p.cost.backward()
        torch.testing.assert_close(x.grad, torch.tensor([-4 * amount]))
        torch.testing.assert_close(a.grad, p.f)
        torch.testing.assert_close(m.grad, p.potential_mass)
    y = torch.tensor([[2.0]], dtype=torch.float64, requires_grad=True)
    p = deblais.solve_jit([[0.0]], y, cost=expression)
    p.cost.backward()
    assert y.grad.item() == 4


def test_symbolic_shared_and_overflowing_arc_gradients():
    pytest.importorskip("symox", minversion="0.1.2")
    u, v = deblais.symbols(1)
    x = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[1e200], [-1e200], [1.0]], dtype=x.dtype)
    p = deblais.solve_jit(x, y, a=[3e200], b=[1e200] * 3, cost=u[0] * v[0])
    p.cost.backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad.item() == pytest.approx(p.mass[-1].item(), rel=1e-14)


def test_nonfinite_outer_derivative_propagates():
    pytest.importorskip("symox", minversion="0.1.2")
    u, _ = deblais.symbols(1)
    x = torch.tensor([[1.0]], requires_grad=True)
    p = deblais.solve_jit(x, [[0.0]], cost=u[0])
    (gradient,) = torch.autograd.grad(p.cost, x, grad_outputs=torch.tensor(float("inf")))
    assert torch.isposinf(gradient).all()


@pytest.mark.parametrize(
    "bad",
    [
        lambda x, y: None,
        lambda x, y: (x, y[:0]),
        lambda x, y: (np.zeros(x.shape), y),
        lambda x, y: (x * float("nan"), y),
    ],
)
def test_explicit_derivative_validation(bad):
    x = torch.tensor([[1.0]], requires_grad=True)
    p = deblais.solve_jit(x, x, cost="[](auto x, auto y) { return x[0]*y[0]; }", cost_grad=bad)
    with pytest.raises(ValueError, match="cost_grad|gradients"):
        p.cost.backward()


def test_gradients_survive_native_cache_purge(tmp_path, monkeypatch):
    sp = pytest.importorskip("symox", minversion="0.1.2")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    u, v = deblais.symbols(1)
    x = torch.tensor([[0.4]], dtype=torch.float64, requires_grad=True)
    p = deblais.solve_jit(x, [[1.0]], cost=sp.exp(u[0] - v[0]))
    deblais.clear_jit_cache()
    p.cost.backward(retain_graph=True)
    first = x.grad.clone()
    x.grad = None
    p.cost.backward()
    torch.testing.assert_close(x.grad, first)
    with pytest.raises(ValueError, match="cost_grad"):
        deblais.solve_jit(x, [[1.0]], cost_grad=lambda x, y: (x, y))
