# SPDX-License-Identifier: MIT OR Apache-2.0
import deblais
import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog
from calls import solve_compiled


@pytest.mark.parametrize("restricted", [False, True])
def test_matrix_against_lp(restricted):
    rng = np.random.default_rng(42)
    n, m = 11, 8
    costs = rng.normal(size=(n, m))
    support = rng.random((n, m)) < 0.4 if restricted else np.ones((n, m), dtype=bool)
    i, j = np.nonzero(support)
    initial = rng.random(len(i))
    initial[(i == 0) | (j == 0)] = 0  # dual constraints also apply to zero-mass sites
    a = np.bincount(i, initial, minlength=n)
    b = np.bincount(j, initial, minlength=m)
    c = costs[i, j]
    matrix = sparse.coo_array((c, (i, j)), shape=(n, m)) if restricted else costs
    plan = deblais.solve_matrix(matrix, a, b, options=deblais.Options(threads=2))
    ref = linprog(c, A_eq=np.vstack((np.eye(n)[i].T, np.eye(m)[j].T)), b_eq=np.r_[a, b])
    assert ref.success and plan.status == "optimal" and plan.method == "simplex"
    assert plan.cost == pytest.approx(ref.fun)
    assert a @ plan.f + b @ plan.g == pytest.approx(ref.fun)
    assert np.max(plan.f[i] + plan.g[j] - c) < 1e-10
    assert np.all(support[plan.source, plan.target])
    assert np.all(plan.mass > 0)
    np.testing.assert_allclose(plan.dense().sum(0), b, atol=1e-14)
    np.testing.assert_allclose(plan.dense().sum(1), a, atol=1e-14)
    assert list(zip(plan.source, plan.target)) == sorted(zip(plan.source, plan.target))


def test_sparse_zero_duplicates_and_infeasible():
    # The only feasible solution uses two explicit zero costs and a duplicate.
    c = sparse.coo_array(([0.0, 0.0, -3.0, 1.0], ([0, 1, 2, 2], [1, 2, 0, 0])), shape=(3, 3))
    plan = deblais.solve_matrix(c)
    assert plan.cost == pytest.approx(-2 / 3)
    np.testing.assert_array_equal(plan.assignment(), [1, 2, 0])
    np.testing.assert_allclose(plan.map(np.array([1.0, 2.0, 3.0])), [2.0, 3.0, 1.0])
    with pytest.raises(ValueError, match="target values"):
        plan.map()
    for a, b in [([1, 1, 2], [1, 2, 1]), ([1, 1, 1], [1, 1 + 1e-10, 1 - 1e-10])]:
        with pytest.raises(ValueError, match="infeasible"):
            deblais.solve_matrix(c, a, b)
    with pytest.raises(ValueError, match="infeasible"):
        deblais.solve_matrix(sparse.csr_array((2, 2)))
    # Connected support, all vertices incident; the first two sources share one target.
    with pytest.raises(ValueError, match="infeasible"):
        deblais.solve_matrix(sparse.csr_array([[1, 0, 0], [1, 0, 0], [1, 1, 1]]))


@pytest.mark.parametrize("kind", [sparse.dia_array, sparse.dia_matrix])
def test_diagonal_storage_preserves_free_routes(kind):
    # The only minimum uses the two explicit zeros on the central diagonal.
    diagonal = sparse.diags([[1.0], [0.0, 0.0], [1.0]], [-1, 0, 1], format="dia")
    plan = deblais.solve_matrix(kind(diagonal), [1, 1], [1, 1])
    assert plan.status == "optimal" and plan.cost == 0.0
    np.testing.assert_array_equal(plan.assignment(), [0, 1])

    # The two offset bands have four in-shape prices. Padding, including
    # nonfinite sentinels, describes no route and must never enter the solve.
    data = [[np.nan, np.nan, 0.0, 3.0, np.nan], [0.0, 4.0, np.nan, np.nan, np.nan]]
    rect = kind((data, [2, -1]), shape=(3, 4))
    q = deblais.solve_matrix(rect, [1, 2, 1], [1, 1, 1, 1])
    assert q.status == "optimal" and q.cost == 7.0
    np.testing.assert_array_equal(q.dense(), [[0, 0, 1, 0], [1, 0, 0, 1], [0, 1, 0, 0]])

    # SciPy permits a band whose data stops before the end of the diagonal.
    # (0,0) is present and free; (2,2) has no stored price.
    short = kind(([[0.0, 2.0]], [0]), shape=(3, 3))
    assert deblais.solve_matrix(short, [1, 1, 0], [1, 1, 0]).cost == 2.0
    with pytest.raises(ValueError, match="infeasible"):
        deblais.solve_matrix(short, [1, 1, 1], [1, 1, 1])


def test_matrix_validation():
    for c in [np.ones(2), np.empty((1, 0)), np.ones((2, 2), dtype=complex), [[np.nan]], [[np.inf]]]:
        with pytest.raises(ValueError):
            deblais.solve_matrix(c)
    with pytest.raises(ValueError):
        deblais.solve_matrix([[1]], [1], [2])
    with pytest.raises(ValueError):
        deblais.solve_matrix([[1]], [1, 2])
    with pytest.raises(ValueError):
        deblais.solve_matrix([[1]], options=deblais.Options(mass_tolerance=np.nan))
    p = deblais.solve_matrix([[-2]], options=deblais.Options(potentials=False))
    assert p.p is None and p.f is None and p.g is None and p.cost == -2


def test_sparse_diagonal():
    n = 10000
    c = sparse.eye_array(n, format="csr")
    plan = deblais.solve_matrix(c, options=deblais.Options(threads=2))
    assert plan.stats["integer_flows"] and plan.cost == pytest.approx(1)
    np.testing.assert_array_equal(plan.assignment(), np.arange(n))


def test_many_sources_one_target():
    # Subtracting 1/n repeatedly can leave artificial flow on a balanced cut.
    n = 10000
    c = sparse.csr_array((np.ones(n), np.zeros(n, dtype=int), np.arange(n + 1)), shape=(n, 1))
    p = deblais.solve_matrix(c, options=deblais.Options(threads=2))
    assert p.cost == pytest.approx(1)
    np.testing.assert_allclose(p.mass, np.full(n, 1 / n))


def test_dense_tensor_gradient():
    torch = pytest.importorskip("torch")
    c = torch.tensor([[2.0, -3.0], [-1.0, 2.0]], requires_grad=True)
    a = torch.ones(2, requires_grad=True)
    plan = deblais.solve_matrix(c, a, torch.ones(2))
    plan.cost.backward()
    torch.testing.assert_close(c.grad, plan.dense())
    torch.testing.assert_close(a.grad, plan.f)


def test_offset_matrix_selects_exact_cost_gradient():
    torch = pytest.importorskip("torch")
    k = float(2**52)
    c = torch.tensor([[k, k + 1], [-k, -k]], dtype=torch.float64, requires_grad=True)
    plan = deblais.solve_matrix(c, a=[2.0, 4.0], b=[3.0, 3.0])
    plan.cost.backward()
    expected = torch.tensor([[2.0, 0.0], [1.0, 3.0]], dtype=c.dtype)
    assert plan.status == "optimal" and plan.cost.item() == -2 * k
    torch.testing.assert_close(c.grad, expected, rtol=0, atol=0)


def test_offset_assignment_between_disconnected_shipments():
    k = float(2**50)
    # The two positive basic arcs are in different support components.
    c = np.array([[4 * k + 7, 2 * k - 2], [k - 1, -k + 6]])
    plan = deblais.solve_matrix(c, a=[1.0, 1.0], b=[1.0, 1.0])
    assert plan.status == "optimal" and plan.cost == 3 * k - 3
    np.testing.assert_array_equal(plan.assignment(), [1, 0])


def test_signed_tensor_cost_keeps_native_objective():
    torch = pytest.importorskip("torch")
    c = torch.tensor([[300.0], [-300.0]], dtype=torch.float16, requires_grad=True)
    plan = deblais.solve_matrix(c, a=[300, 300], b=[600])
    assert plan.cost.item() == 0
    plan.cost.backward()
    torch.testing.assert_close(c.grad, torch.full_like(c, 300))


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_map_extreme_masses_and_empty_sources(backend):
    costs = np.zeros((2, 2))
    if backend == "torch":
        torch = pytest.importorskip("torch")
        costs = torch.as_tensor(costs)
    # The smaller normalized weight is 1e-600, but its contribution is representable.
    plan = deblais.solve_matrix(costs, [1e300, 0.0], [1e-300, 1e300])
    values = np.array([[1e300, 0.0], [0.0, 1e300]])
    result = np.asarray(plan.map(values))
    np.testing.assert_allclose(result[0], [1e-300, 1e300], atol=0, rtol=2e-15)
    assert np.isnan(result[1]).all()
    with pytest.raises(ValueError, match="one value per target"):
        plan.map([1.0])

    costs = np.zeros((1, 3)) if backend == "numpy" else torch.zeros(1, 3, dtype=torch.float64)
    equal = deblais.solve_matrix(costs, [3.0], [1.0, 1.0, 1.0])
    assert float(equal.map([-1e300, 1.0, 1e300])[0]) == 1 / 3


@pytest.mark.parametrize("exponent", [52, 200, 600])
def test_small_positive_marginals_on_restricted_routes(exponent):
    small = np.ldexp(1.0, -exponent)

    def free_routes(rows, cols, shape):
        return sparse.coo_array((np.zeros(len(rows)), (rows, cols)), shape=shape)

    a = [1.0, small]
    with pytest.raises(ValueError, match="infeasible"):
        deblais.solve_matrix(free_routes([0, 0], [0, 1], (2, 2)), a, a)
    # Target 2 can receive only half of its mass, although every vertex has a route.
    connected = free_routes([0, 0, 1, 1, 2, 2], [0, 1, 0, 1, 1, 2], (3, 3))
    with pytest.raises(ValueError, match="infeasible"):
        deblais.solve_matrix(connected, [1.0, 2 * small, small], [small, 1.0, 2 * small])
    feasible = free_routes([0, 0, 1], [0, 1, 0], (2, 2))
    p = deblais.solve_matrix(feasible, a, a)
    assert p.status == "optimal"
    assert p.dense()[0, 1] == p.dense()[1, 0] == small


def test_small_deficit_on_disconnected_components():
    larger = np.nextafter(1.0, 2.0)
    with pytest.raises(ValueError, match="infeasible"):
        deblais.solve_matrix(sparse.eye(2), [1.0, larger], [larger, 1.0])


def test_dual_gauge_on_low_price_arc():
    p = deblais.solve_matrix([[1e-5, 1.0], [0.7, 0.5]], [1.25, 0.75], [1.0, 1.0])
    assert p.status == "optimal"
    assert p.cost == pytest.approx(0.62501)
    np.testing.assert_array_equal(p.dense(), [[1.0, 0.25], [0.0, 0.75]])


@pytest.mark.parametrize("exponent", [-600, 600])
def test_normalized_marginals_outside_double_ratio(exponent):
    a = np.ldexp([1.0, 2.0], exponent)
    b = np.ldexp([1.0, 2.0], -exponent)
    p = deblais.solve_matrix(np.zeros((2, 2)), a, b, options=deblais.Options(mass_tolerance=1))
    assert p.status == "optimal"
    np.testing.assert_array_equal(p.dense().sum(axis=0), a)
    np.testing.assert_array_equal(p.dense().sum(axis=1), a)


@pytest.mark.parametrize("exponent", [-600, 600])
def test_mass_gradient_outside_double_ratio(exponent):
    torch = pytest.importorskip("torch")
    a = torch.from_numpy(np.ldexp([1.0, 2.0], exponent))
    b = torch.from_numpy(np.ldexp([1.0, 2.0], -exponent)).requires_grad_()
    price = np.ldexp(1.0, -exponent)
    plan = deblais.solve_matrix([[0.0, price], [0.0, price]], a, b, options=deblais.Options(mass_tolerance=1))
    plan.cost.backward()
    assert plan.cost.item() == pytest.approx(2)
    np.testing.assert_allclose(b.grad.numpy(), np.ldexp([-2 / 3, 1 / 3], exponent), rtol=2e-15, atol=0)


def test_unrepresentable_positive_normalized_target_mass():
    with pytest.raises(ValueError, match="positive normalized target mass"):
        deblais.solve_matrix(
            np.zeros((2, 2)), [1e-250, 2e-250], [1e-250, 1e250], options=deblais.Options(mass_tolerance=1)
        )


def test_invalid_matrix_dimensions_before_copy_or_csr(monkeypatch):
    # These shapes have at most one stored value, including the dense view.
    # Trap conversion to keep the test bounded even if validation regresses.
    def unexpected(*args, **kwargs):
        pytest.fail("matrix storage converted before rejecting its shape")

    for shape in ((1 << 29, 1), (1, 1 << 29), (1 << 30, 2), (0, 1), (1, 0)):
        matrices = [np.broadcast_to(np.float32(0.0), shape), sparse.coo_array(shape)]
        if min(shape):
            matrices.append(sparse.dia_matrix(([[0.0]], [0]), shape=shape))
            if shape[1] == 1:
                matrices.append(sparse.csc_matrix(([0.0], [0], [0, 1]), shape=shape))
        for cost in matrices:
            with monkeypatch.context() as patch:
                patch.setattr("deblais._api._numpy", unexpected)
                patch.setattr("deblais._api._dia_cost_csr", unexpected)
                if hasattr(cost, "tocsr"):
                    patch.setattr(type(cost), "tocsr", unexpected)
                with pytest.raises(ValueError, match=r"positive.*2\^29"):
                    deblais.solve_matrix(cost)


def test_torch_matrix_dimensions_before_device_or_dtype_copy(monkeypatch):
    torch = pytest.importorskip("torch")

    def unexpected(*args, **kwargs):
        pytest.fail("tensor copied before rejecting its shape")

    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        base = torch.zeros((), dtype=torch.float32, device=device)
        with monkeypatch.context() as patch:
            patch.setattr("deblais._api._numpy", unexpected)
            for shape in ((1 << 29, 1), (1, 1 << 29)):
                with pytest.raises(ValueError, match=r"2\^29"):
                    deblais.solve_matrix(base.expand(shape))
            with pytest.raises(ValueError, match="one mass per point"):
                deblais.solve_matrix(sparse.eye(2, format="csr"), a=base.expand(1 << 29))


def test_mismatched_marginals_before_materializing_any_input(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("storage converted before checking both marginal shapes")

    # A legitimate axis below the native limit; all fixtures use O(1) storage.
    n = (1 << 29) - 1
    mass = np.broadcast_to(np.float32(1.0), (n,))
    short = np.ones(1)
    wrong = np.ones(2)
    monkeypatch.setattr("deblais._api._numpy", unexpected)
    monkeypatch.setattr("deblais._api._dia_cost_csr", unexpected)
    monkeypatch.setattr(sparse.coo_array, "tocsr", unexpected)
    for count, other, a, b in ((n, 1, short, short), (n, 1, mass, wrong), (1, n, wrong, mass), (1, n, short, short)):
        shape = (count, other)
        for cost in (
            np.broadcast_to(np.float32(0.0), shape),
            sparse.coo_array(shape),
            sparse.dia_matrix(([[0.0]], [0]), shape=shape),
        ):
            with pytest.raises(ValueError, match="one mass per point"):
                deblais.solve_matrix(cost, a, b)
        x, y = (np.broadcast_to(np.float32(0.0), (size, 1)) for size in shape)
        for method in (deblais.solve, solve_compiled, deblais.tune):
            with pytest.raises(ValueError, match="one mass per point"):
                method(x, y, a, b)
