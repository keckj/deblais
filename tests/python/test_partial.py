# SPDX-License-Identifier: MIT OR Apache-2.0
import deblais
import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog
from calls import solve_compiled


@pytest.mark.parametrize("restricted", [False, True])
@pytest.mark.parametrize("fraction", [0.0, 0.25, 1.0])
@pytest.mark.parametrize("transpose", [False, True])
def test_partial_against_lp(restricted, fraction, transpose):
    rng = np.random.default_rng(42)
    n, q = 7, 5
    costs = rng.normal(size=(n, q))
    support = rng.random((n, q)) < 0.5 if restricted else np.ones((n, q), dtype=bool)
    i, j = np.nonzero(support)
    initial = rng.integers(1, 8, size=len(i)) / 4
    initial[(i == 0) | (j == 0)] = 0
    a = np.bincount(i, initial, minlength=n)
    b = np.bincount(j, initial, minlength=q)
    a[-1] += 2
    if transpose:
        costs, support, a, b = costs.T, support.T, b, a
        n, q = q, n
        i, j = np.nonzero(support)
    amount = fraction * min(a.sum(), b.sum())
    matrix = sparse.coo_array((costs[i, j], (i, j)), shape=(n, q)) if restricted else costs
    plan = deblais.solve_matrix(matrix, a, b, mass=amount, options=deblais.Options(threads=2))
    ref = linprog(
        costs[i, j],
        A_ub=np.vstack((np.eye(n)[i].T, np.eye(q)[j].T)),
        b_ub=np.r_[a, b],
        A_eq=np.ones((1, len(i))),
        b_eq=[amount],
    )
    assert ref.success and plan.status == "optimal"
    assert plan.cost == pytest.approx(ref.fun, abs=1e-12)
    assert plan.transported_mass == amount
    assert plan.shape == (n, q) and plan.p is None
    P = plan.dense()
    assert P.sum() == pytest.approx(amount)
    assert np.all(P.sum(1) <= a + 1e-12)
    assert np.all(P.sum(0) <= b + 1e-12)
    assert np.all(support[plan.source, plan.target])
    assert np.all(plan.f <= 0) and np.all(plan.g <= 0)
    assert np.max(plan.f[i] + plan.g[j] + plan.potential_mass - costs[i, j]) < 1e-12
    assert a @ plan.f + b @ plan.g + amount * plan.potential_mass == pytest.approx(plan.cost, abs=1e-11)
    np.testing.assert_allclose((a - P.sum(1)) * plan.f, 0, atol=1e-11)
    np.testing.assert_allclose((b - P.sum(0)) * plan.g, 0, atol=1e-11)


def test_partial_sparse_capacity_and_zero_cost_routes():
    # Explicit zero and duplicated costs survive; missing routes stay forbidden.
    C = sparse.coo_array(([0.0, 4.0, -2.0], ([0, 1, 1], [0, 1, 1])), shape=(2, 2))
    p = deblais.solve_matrix(C, [3, 1], [2, 4], mass=3)
    np.testing.assert_array_equal(p.dense(), [[2, 0], [0, 1]])
    assert p.cost == 2 and p.stats["integer_flows"]
    with pytest.raises(ValueError, match="infeasible"):
        deblais.solve_matrix(C, [3, 1], [2, 4], mass=3.5)
    empty = sparse.csr_array((2, 3))
    assert deblais.solve_matrix(empty, mass=0).cost == 0
    with pytest.raises(ValueError, match="infeasible"):
        deblais.solve_matrix(empty, mass=0.1)


@pytest.mark.parametrize("a,b", [(None, None), (None, [1.0, 2.0]), ([2.0, 1.0, 3.0], None)])
def test_partial_implicit_probabilities(a, b):
    C = np.array([[0.0, 3.0], [2.0, 1.0], [4.0, 5.0]])
    p = deblais.solve_matrix(C, a, b, mass=1)
    aa = np.full(3, 1 / 3) if a is None else np.array(a)
    bb = np.full(2, 1 / 2) if b is None else np.array(b)
    ref = linprog(
        C.ravel(),
        A_ub=np.vstack((np.kron(np.eye(3), np.ones((1, 2))), np.kron(np.ones((1, 3)), np.eye(2)))),
        b_ub=np.r_[aa, bb],
        A_eq=np.ones((1, 6)),
        b_eq=[1],
    )
    assert p.status == "optimal" and p.cost == pytest.approx(ref.fun)
    assert p.mass.sum() == pytest.approx(1)


@pytest.mark.parametrize("amount", [-1, np.inf, np.nan, 2.0, np.nextafter(1.0, 2.0), [0, 1], 1j])
def test_partial_invalid_amount(amount):
    with pytest.raises(ValueError):
        deblais.solve_matrix([[0.0]], mass=amount)


def test_partial_validation_and_balanced_default():
    for a in ([-1], [np.nan], [np.inf]):
        with pytest.raises(ValueError):
            deblais.solve_matrix([[0.0]], a, [1], mass=0)
    with pytest.raises(ValueError):
        deblais.solve_matrix([[np.nan]], mass=0)
    with pytest.raises(ValueError, match="integer"):
        deblais.solve_matrix([[1.0]], [2], [3], mass=0.5, options=deblais.Options(flows="integer"))
    with pytest.raises(ValueError):
        deblais.solve_matrix([[1.0]], [1], [2])
    p = deblais.solve_matrix([[1.0]], mass=0, a=[0.0], b=[0.0], options=deblais.Options(potentials=False))
    assert p.cost == 0 and len(p) == 0 and p.f is None and p.g is None and p.potential_mass is None
    balanced = deblais.solve_matrix([[1.0]])
    assert balanced.transported_mass is None and balanced.potential_mass is None


@pytest.mark.parametrize("exponent", [100, 600])
def test_partial_mass_survives_large_reservoirs(exponent):
    large, tiny = 2.0**exponent, 2.0**-exponent
    p = deblais.solve_matrix([[large]], [large], [large], mass=tiny)
    assert p.status == "optimal" and p.cost == 1 and p.mass[0] == tiny


def test_partial_gradients():
    torch = pytest.importorskip("torch")
    # Unique optimum in a neighbourhood: source 0 and target 0 saturated,
    # source 1 -> target 1 carries the remaining variable amount.
    C = torch.tensor([[0.0, 3.0], [4.0, 6.0]], dtype=torch.float64, requires_grad=True)
    a = torch.tensor([1.0, 3.0], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([0.5, 4.0], dtype=torch.float64, requires_grad=True)
    m = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    p = deblais.solve_matrix(C, a, b, mass=m)
    p.cost.backward()
    torch.testing.assert_close(C.grad, p.dense())
    torch.testing.assert_close(a.grad, torch.tensor([-3.0, 0.0], dtype=a.dtype))
    torch.testing.assert_close(b.grad, torch.tensor([-3.0, 0.0], dtype=b.dtype))
    assert m.grad == 6 and p.potential_mass == 6
    # Verify derivatives of the value function, independent of the reported dual.
    eps = 1e-6
    for value, gradient in ((a, a.grad), (b, b.grad), (m, m.grad)):
        for index in range(value.numel()):
            inputs = [a.detach().numpy().copy(), b.detach().numpy().copy(), m.item()]
            slot = 0 if value is a else 1 if value is b else 2
            if slot == 2:
                inputs[slot] += eps
            else:
                inputs[slot][index] += eps
            q = deblais.solve_matrix(C.detach().numpy(), inputs[0], inputs[1], mass=inputs[2])
            assert (q.cost - p.cost.item()) / eps == pytest.approx(gradient.flatten()[index].item(), abs=1e-7)
    with pytest.raises(ValueError, match="potentials"):
        deblais.solve_matrix(C.detach(), mass=m, options=deblais.Options(potentials=False))
    # A differentiable scalar m alone selects the tensor output backend.
    amount = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    q = deblais.solve_matrix([[2.0]], mass=amount)
    q.cost.backward()
    assert amount.grad == 2


def test_partial_jit_and_coordinate_gradients():
    torch = pytest.importorskip("torch")
    x = torch.tensor([[0.0], [10.0]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[1.0], [30.0]], dtype=torch.float64, requires_grad=True)
    p = solve_compiled(x, y, a=[1, 1], b=[1, 1], mass=0.5)
    assert p.status == "optimal" and p.cost.item() == 0.5 and p.transported_mass == 0.5
    p.cost.backward()
    torch.testing.assert_close(x.grad, torch.tensor([[-1.0], [0.0]], dtype=x.dtype))
    torch.testing.assert_close(y.grad, torch.tensor([[1.0], [0.0]], dtype=y.dtype))
    custom = deblais.solve(
        x.detach(),
        y.detach(),
        a=[1, 1],
        b=[1, 1],
        mass=0.5,
        cost="[](const double* x, const double* y) { return x[0] + y[0]; }",
    )
    assert custom.cost.item() == 0.5


def test_partial_uniform_sources_can_share_several_arcs():
    torch = pytest.importorskip("torch")
    # Four arcs do not imply four occupied sources in a partial plan. All
    # derivatives belong to source 0, including the small cancellation tail.
    x = torch.tensor([[0.0], [2.0**70], [2.0**71], [2.0**72]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[-(2.0**55)], [1.0], [2.0**55], [0.0]], dtype=torch.float64)
    p = solve_compiled(x, y, b=[0.0625] * 4, mass=0.25)
    assert p.status == "optimal"
    p.cost.backward()
    torch.testing.assert_close(x.grad, torch.tensor([[-0.125], [0.0], [0.0], [0.0]], dtype=x.dtype), rtol=0, atol=0)
