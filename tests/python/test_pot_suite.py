# SPDX-License-Identifier: MIT OR Apache-2.0
"""The tests of POT 0.9.7 that bear on what deblais solves, ported to the interface of deblais.

Each test names the POT test it ports, keeps its data (seeds, sizes, laws) and translates its assertions. Where POT
checks a property (marginals, identity, duality, errors), the property is checked on deblais alone. Where POT
compares two of its solvers, deblais is compared with POT: those tests take the fixture `ot` and are skipped without
POT. The tests of gradients take the fixture `torch`. `test_against_pot.py` compares deblais with POT on problems of
ours; this file follows the suite of POT.

Conventions, checked numerically against POT 0.9.7.post1:
  - `deblais.KL(w)` is w * sum(r log(r / a) - r + a): the `reg_m` of `mm_unbalanced` and `lbfgsb_unbalanced`, the
    `unbalanced` of `ot.solve`;
  - `deblais.L2(w)` is w / 2 * sum((r - a)^2): the same `reg_m` and `unbalanced`, which POT halves too;
  - `deblais.TV(w)` is w * sum(|r - a|): the `unbalanced` of `ot.solve`, the `reg_m` of `lbfgsb_unbalanced`, and
    half the `reg_m` of `ot.partial.partial_wasserstein_lagrange`;
  - POT wants masses in the simplex in `ot.partial`; deblais takes any nonnegative masses and never rescales them.

Not ported, with the reason:
  - test_ot.py: test_emd_num_threads_deprecation_warning (a warning of POT's own API); test_emd__dual_warmstart,
    test_emd_lazy_warmstart, test_emd_sparse_warmstart (no warm start in the public interface); test_lp_barycenter*,
    test_free_support_barycenter*, test_generalised_free_support_barycenter* (no barycenter of measures);
    test_north_west_mm_gluing*, test_clean_discrete_measure, test_to_int_array, test_warnings,
    test_batch_center_ot_dual (helpers of POT); test_emd2_jax_*, test_emd_emd2_devices_tf (jax and tensorflow);
    the sparse half of test_emd2_sparse_vs_dense_gradients (no sparse tensor of costs: SciPy matrices carry none).
  - test_1d_solver.py: test_wasserstein_1d_type_devices, test_emd1d_type_devices, test_emd1d_dual_type_devices and
    the tensorflow tests (backends of POT); test_emd1d_dual_with_weights, test_emd1d_dual_backprop_batch (batches of
    lines in one call); test_index_quantile_function (internal); the refusal of clouds of two dimensions by emd_1d
    (deblais solves them).
  - test_partial.py: every entropic_partial_* test (entropic); test_partial_gromov_wasserstein and its entropic
    variant (Gromov); the refusal of masses outside the simplex and of arrays of two dimensions in test_raise_errors
    (limits of POT that deblais does not have).
  - test_solvers.py: the cases with reg=0.1 of test_solve_grid, test_solve_last_step, test_solve_detach,
    test_solve_envelope, test_solve_sample_lazy, test_solve_sample_lazy_value, test_solve_sample_debias*,
    test_solve_sample_geomloss (entropic); test_solve_gromov* (Gromov); test_solve_sample_methods (Gaussian,
    factored, low rank, Nystroem, sliced: other models; its line case is covered by the tests of the line below);
    test_solve_sample_bsp, test_solve_sample_scaler, test_solvers_bad_method, test_solve_sample_NotImplemented
    (options of ot.solve_sample); test_solve_bary_sample* (barycenters); test_solve_jax_envelope_gradients (jax).
  - unbalanced/test_mm.py: test_mm_reference_measure (the reference of a regularization); test_mm_wrong_returnCost
    (an option of POT). The other tests run in POT with reg=1e-2; they are ported at reg=0, the exact problem.
  - unbalanced/test_lbfgs.py: test_lbfgsb_reference_measure, test_lbfgsb_wrong_returnCost (as above); the cases with
    reg=1 and the regularizations "kl", "l2", "entropy" (ported at reg=0, where the three are one problem).
  - unbalanced/test_1d_solver.py: test_uot_1d_batch (batches of lines), test_uot_1d_type_devices_backprop (backends).
  - Sinkhorn, Gromov, barycenters, sliced, Gaussian, low rank and the other files: outside what deblais solves.
"""
import math

import deblais
import numpy as np
import pytest
from penalties import sides

approx = pytest.approx


@pytest.fixture
def ot():
    return pytest.importorskip("ot")


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def unif(n):
    """ot.unif: n equal masses of total one."""
    return np.ones(n) / n


def dist(x, y):
    """ot.dist with its default metric: the squared Euclidean distances."""
    x, y = np.reshape(x, (len(x), -1)), np.reshape(y, (len(y), -1))
    return ((x[:, None] - y[None]) ** 2).sum(-1)


def gauss(n, m, s):
    """ot.datasets.make_1D_gauss: a Gaussian histogram on n bins."""
    h = np.exp(-((np.arange(n, dtype=np.float64) - m) ** 2) / (2 * s**2))
    return h / h.sum()


def gap(kind, r, a):
    """The divergence of deblais between a marginal r of the plan and the masses a, for a unit weight."""
    if kind == "KL":
        ratio = np.where(r > 0, r, 1) / np.where(a > 0, a, 1)
        return float(np.sum(r * np.log(ratio) - r + a))
    if kind == "L2":
        return float(np.sum((r - a) ** 2) / 2)
    return float(np.abs(r - a).sum())


def objective(kind, weight, plan, a, b, costs):
    """What an unbalanced solve minimizes, for a dense plan."""
    return float(np.sum(plan * costs)) + weight * (gap(kind, plan.sum(1), a) + gap(kind, plan.sum(0), b))


def check_duality_gap(a, b, costs, plan):
    """check_duality_gap of POT: the potentials give the cost and are tight on the routes of the plan."""
    np.testing.assert_almost_equal(np.vdot(a, plan.f) + np.vdot(b, plan.g), plan.cost)
    slack = costs - plan.f[:, None] - plan.g[None, :]
    np.testing.assert_array_almost_equal(slack[plan.source, plan.target], 0)


def check_marginals(plan, a, b, **tolerances):
    dense = plan.dense()
    np.testing.assert_allclose(dense.sum(1), a, **tolerances)
    np.testing.assert_allclose(dense.sum(0), b, **tolerances)
    return dense


# ---------------------------------------------------------------------------------------------------------------
# test/test_ot.py
# ---------------------------------------------------------------------------------------------------------------


# test_emd_dimension_and_mass_mismatch
def test_emd_dimension_and_mass_mismatch():
    n = 100
    x = np.random.RandomState(0).randn(n, 2)
    costs = dist(x, x)
    with pytest.raises(ValueError, match="one mass per point"):
        deblais.solve_matrix(costs, unif(n + 1), unif(n))
    a, b = unif(n), unif(n)
    a[0] = 100
    with pytest.raises(ValueError, match="total masses differ"):
        deblais.solve_matrix(costs, a, b)


def check_identity(plan, n):
    """A cloud sent on itself: the plan is the identity, with its marginals, and costs nothing."""
    assert plan.status == "optimal"
    dense = check_marginals(plan, unif(n), unif(n))
    np.testing.assert_allclose(dense, np.eye(n) / n)
    np.testing.assert_allclose(plan.cost, 0, atol=1e-12)


# test_emd_emd2
def test_emd_emd2():
    n = 100
    x = np.random.RandomState(0).randn(n, 2)
    check_identity(deblais.solve_matrix(dist(x, x), unif(n), unif(n)), n)
    check_identity(deblais.solve(x, x, unif(n), unif(n)), n)


# test_emd_empty
def test_emd_empty():
    # POT takes empty lists for uniform masses; deblais takes masses left out.
    n = 100
    x = np.random.RandomState(0).randn(n, 2)
    check_identity(deblais.solve_matrix(dist(x, x)), n)
    check_identity(deblais.solve(x, x), n)


# test_emd2_multi
def test_emd2_multi():
    # POT solves the histograms in one call; deblais takes them one by one.
    n = 500
    x = np.arange(n, dtype=np.float64)
    a = gauss(n, m=20, s=5)
    costs = dist(x, x)
    for mean in np.arange(20, 500, 100):
        # Masses of the tails go down to 1e-222 and below: nearly all the time of this file is spent here.
        b = gauss(n, m=mean, s=10)
        plan = deblais.solve_matrix(costs, a, b)
        assert plan.status == "optimal"
        check_duality_gap(a, b, costs, plan)


# test_dual_variables
def test_dual_variables():
    n, m = 500, 600
    x, y = np.arange(n, dtype=np.float64), np.arange(m, dtype=np.float64)
    a, b = gauss(n, m=300, s=5), gauss(m, m=400, s=10)
    costs = dist(x, y) ** 0.5
    plan = deblais.solve_matrix(costs, a, b)
    mirror = deblais.solve_matrix(costs.T, b, a)
    assert plan.status == mirror.status == "optimal"
    dense = plan.dense()
    cost = np.sum(dense * costs)
    # The two directions cost the same: the distance between the means, since the Gaussians do not cross.
    np.testing.assert_almost_equal(cost, np.sum(costs * mirror.dense().T))
    np.testing.assert_almost_equal(cost, abs(300 - 400))
    np.testing.assert_almost_equal(cost, plan.cost)
    check_duality_gap(a, b, costs, plan)
    assert (plan.f[:, None] + plan.g[None, :] - costs).max() < 1e-8


def sparse_test_matrices(n1, n2, k=2, seed=42):
    """_get_sparse_test_matrices of POT: random costs on k routes a row and a column, the same with 1e8 elsewhere."""
    sparse = pytest.importorskip("scipy.sparse")
    rng = np.random.RandomState(seed)
    costs = rng.rand(n1, n2)
    mask = np.zeros((n1, n2))
    for i in range(n1):
        mask[i, rng.choice(n2, min(k, n2), replace=False)] = 1
    for j in range(n2):
        mask[rng.choice(n1, min(k, n1), replace=False), j] = 1
    return sparse.csr_array(costs * mask), costs + 1e8 * (1 - mask)


# test_emd_sparse_vs_dense
def test_emd_sparse_vs_dense(ot):
    sparse = pytest.importorskip("scipy.sparse")
    n = 100
    stored, dense = sparse_test_matrices(n, n, k=2, seed=42)
    a, b = unif(n), unif(n)
    plan = deblais.solve_matrix(stored, a, b)
    full = deblais.solve_matrix(dense, a, b)
    assert plan.status == "optimal"
    np.testing.assert_allclose(plan.cost, full.cost, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(plan.cost, ot.emd2(a, b, dense), rtol=1e-5, atol=1e-7)
    for result in (plan, full):
        check_marginals(result, a, b, rtol=1e-5, atol=1e-7)
    assert sparse.issparse(plan.sparse()) and plan.sparse().shape == (n, n)
    assert plan.cost >= 0
    # No mass leaves the stored routes.
    assert np.all(stored.toarray()[plan.source, plan.target] > 0)


# test_emd2_sparse_vs_dense
def test_emd2_sparse_vs_dense(ot):
    stored, dense = sparse_test_matrices(100, 150, k=2, seed=43)
    a, b = unif(100), unif(150)
    plan = deblais.solve_matrix(stored, a, b)
    np.testing.assert_allclose(plan.cost, deblais.solve_matrix(dense, a, b).cost, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(plan.cost, ot.emd2(a, b, dense), rtol=1e-5, atol=1e-7)
    check_marginals(plan, a, b, rtol=1e-5, atol=1e-7)


# test_emd2_sparse_vs_dense, the status of the same solve: deblais 1 answered stalled on this optimal
# plan, whose potentials are far above its cost.
def test_emd2_sparse_vs_dense_status():
    stored, _ = sparse_test_matrices(100, 150, k=2, seed=43)
    assert deblais.solve_matrix(stored, unif(100), unif(150)).status == "optimal"


# test_emd2_lazy_returns_sparse_plan
def test_emd2_lazy_returns_sparse_plan(ot):
    # The lazy solver of POT works from the clouds, as deblais.solve does.
    sparse = pytest.importorskip("scipy.sparse")
    n_s, n_t = 12, 15
    rng = np.random.RandomState(42)
    x, y = rng.randn(n_s, 2), rng.randn(n_t, 2)
    a, b = unif(n_s), unif(n_t)
    plan = deblais.solve(x, y, a, b)
    assert plan.status == "optimal"
    np.testing.assert_allclose(plan.cost, ot.emd2(a, b, ot.dist(x, y)), rtol=1e-10, atol=1e-10)
    stored = plan.sparse()
    assert sparse.issparse(stored) and stored.shape == (n_s, n_t) and stored.nnz <= n_s + n_t
    check_marginals(plan, a, b, rtol=1e-6, atol=1e-8)


# test_emd2_num_threads_compatibility
def test_emd2_num_threads_compatibility():
    # POT checks its two spellings of the number of threads; here the number of threads leaves the answer alone.
    n = 100
    rng = np.random.RandomState(0)
    x, y = rng.randn(n, 2), rng.randn(n, 2)
    costs = dist(x, y)
    one = deblais.solve_matrix(costs, options=deblais.Options(threads=1))
    two = deblais.solve_matrix(costs, options=deblais.Options(threads=2))
    assert one.status == two.status == "optimal"
    np.testing.assert_allclose(one.cost, two.cost, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(deblais.solve(x, y, options=deblais.Options(threads=2)).cost, one.cost, rtol=1e-10)
    assert np.sum(dist(x, x) * deblais.solve_matrix(dist(x, x), options=deblais.Options(threads=2)).dense()) == 0


# test_emd2_gradients
def test_emd2_gradients(torch):
    n = 100
    rng = np.random.RandomState(0)
    x, y = rng.randn(n, 2), rng.randn(n, 2)
    double = {"dtype": torch.float64, "requires_grad": True}
    a, b, costs = torch.tensor(unif(n), **double), torch.tensor(unif(n), **double), torch.tensor(dist(x, y), **double)
    plan = deblais.solve_matrix(costs, a, b)
    plan.cost.backward()
    assert a.grad.shape == a.shape and b.grad.shape == b.shape and costs.grad.shape == costs.shape
    # POT centers each potential before giving it as the gradient of a mass; deblais gives its potentials as they
    # are. The two differ by a constant a side, and agree once centered.
    f, g = plan.f.detach(), plan.g.detach()
    torch.testing.assert_close(a.grad - a.grad.mean(), f - f.mean())
    torch.testing.assert_close(b.grad - b.grad.mean(), g - g.mean())
    torch.testing.assert_close(costs.grad, plan.dense().detach())
    # Ten times the value has ten times the gradients.
    scaled = [value.detach().clone().requires_grad_(True) for value in (costs, a, b)]
    (10 * deblais.solve_matrix(*scaled).cost).backward()
    for tenfold, value in zip(scaled, (costs, a, b)):
        torch.testing.assert_close(tenfold.grad, 10 * value.grad)


# test_emd2_sparse_gradients
def test_emd2_sparse_gradients(torch):
    # Sparse costs are a SciPy matrix in deblais: the gradients are those of the masses.
    sparse = pytest.importorskip("scipy.sparse")
    n = 10
    rows = np.repeat(np.arange(n), 3)
    cols = (rows + np.tile([0, 1, 2], n)) % n
    costs = sparse.csr_array((np.tile([0.1, 1.0, 2.0], n), (rows, cols)), shape=(n, n))
    a = torch.tensor(unif(n), dtype=torch.float64, requires_grad=True)
    b = torch.tensor(unif(n), dtype=torch.float64, requires_grad=True)
    plan = deblais.solve_matrix(costs, a, b)
    plan.cost.backward()
    assert a.grad is not None and b.grad is not None
    assert plan.cost.item() == approx(0.1, rel=1e-12)
    # POT checks that its centered gradients sum to opposite values. With potentials as they are, the cost is
    # their product with the masses.
    np.testing.assert_allclose((a.grad @ a + b.grad @ b).item(), plan.cost.item(), rtol=1e-5, atol=1e-7)


# test_emd2_sparse_vs_dense_gradients, its dense half
def test_emd2_sparse_vs_dense_gradients(torch):
    sparse = pytest.importorskip("scipy.sparse")
    n = 4
    masses = torch.tensor(unif(n), dtype=torch.float64)
    values = [[0.1, 1.0, 2.0, 3.0], [1.0, 0.1, 1.0, 2.0], [2.0, 1.0, 0.1, 1.0], [3.0, 2.0, 1.0, 0.1]]
    costs = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    plan = deblais.solve_matrix(costs, masses, masses)
    plan.cost.backward()
    np.testing.assert_allclose(costs.grad.numpy(), plan.dense().detach().numpy(), rtol=1e-7, atol=1e-10)
    # On the three diagonals alone, the plan, which is the gradient of the stored costs, is the same.
    banded = sparse.csr_array(np.triu(np.tril(values, 1), -1))
    stored = deblais.solve_matrix(banded, masses, masses).dense()
    assert stored.sum().item() > 0 and abs(stored.sum().item() - 1) < 1e-7
    np.testing.assert_allclose(stored.numpy(), costs.grad.numpy(), rtol=1e-7, atol=1e-10)


# test_emd_backends, test_emd2_backends, test_emd_emd2_types_devices
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_emd_emd2_backends_types_devices(torch, precision):
    n = 100
    rng = np.random.RandomState(0)
    x, y = rng.randn(n, 2), rng.randn(n, 2)
    costs = dist(x, y).astype(precision)
    reference = deblais.solve_matrix(costs)
    tensor = torch.tensor(costs)
    plan = deblais.solve_matrix(tensor)
    # The tensors of the answer have the type and the device of the costs.
    for value in (plan.cost, plan.mass, plan.f, plan.g, plan.dense()):
        assert isinstance(value, torch.Tensor) and value.dtype == tensor.dtype and value.device == tensor.device
    tolerance = 1e-5 if precision == "float32" else 1e-12
    np.testing.assert_allclose(plan.cost.item(), reference.cost, rtol=tolerance)
    np.testing.assert_allclose(plan.dense().numpy(), reference.dense(), rtol=tolerance, atol=tolerance / n)
    # Masses left out are uniform masses.
    masses = torch.tensor(unif(n).astype(precision))
    explicit = deblais.solve_matrix(tensor, masses, masses)
    np.testing.assert_allclose(explicit.cost.item(), plan.cost.item(), rtol=tolerance)


# ---------------------------------------------------------------------------------------------------------------
# test/test_1d_solver.py
# ---------------------------------------------------------------------------------------------------------------


# test_emd_1d_emd2_1d_with_weights
def test_emd_1d_emd2_1d_with_weights():
    stats = pytest.importorskip("scipy.stats")
    n, m = 20, 30
    rng = np.random.RandomState(0)
    u, v = rng.randn(n, 1), rng.randn(m, 1)
    w_u = rng.uniform(0.0, 1.0, n)
    w_u = w_u / w_u.sum()
    w_v = rng.uniform(0.0, 1.0, m)
    w_v = w_v / w_v.sum()
    line = deblais.solve(u, v, w_u, w_v)
    assert line.status == "optimal" and line.method == "line"
    # The solver of the line against the simplex on the matrix of the same costs.
    np.testing.assert_allclose(line.cost, deblais.solve_matrix(dist(u, v), w_u, w_v).cost)
    # The distance of the line is the Wasserstein-1 distance of SciPy.
    absolute = deblais.solve(u, v, w_u, w_v, p=1)
    np.testing.assert_allclose(absolute.cost, stats.wasserstein_distance(u.ravel(), v.ravel(), w_u, w_v))
    for plan in (line, absolute):
        check_marginals(plan, w_u, w_v)
    # POT refuses a metric it does not know; deblais an exponent that is none.
    with pytest.raises(ValueError, match="exponent p"):
        deblais.solve(u, v, w_u, w_v, p=0)


# test_emd_1d_emd2_1d
def test_emd_1d_emd2_1d():
    stats = pytest.importorskip("scipy.stats")
    n, m = 20, 30
    rng = np.random.RandomState(0)
    u, v = rng.randn(n, 1), rng.randn(m, 1)
    line = deblais.solve(u, v)
    matrix = deblais.solve_matrix(dist(u, v))
    assert line.status == matrix.status == "optimal" and line.method == "line"
    np.testing.assert_allclose(line.dense(), matrix.dense(), atol=1e-15)
    np.testing.assert_allclose(line.cost, matrix.cost)
    absolute = deblais.solve(u, v, p=1)
    np.testing.assert_allclose(absolute.cost, stats.wasserstein_distance(u.ravel(), v.ravel()))
    for plan in (line, absolute):
        check_marginals(plan, unif(n), unif(m))


# test_wasserstein_1d
def test_wasserstein_1d():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.RandomState(0)
    n = 100
    x = np.linspace(0, 5, n)
    rho_u = np.abs(rng.randn(n))
    rho_u /= rho_u.sum()
    rho_v = np.abs(rng.randn(n))
    rho_v /= rho_v.sum()
    # The Wasserstein-1 distance of SciPy.
    np.testing.assert_almost_equal(
        deblais.solve(x, x, rho_u, rho_v, p=1).cost, stats.wasserstein_distance(x, x, rho_u, rho_v)
    )
    # A support moved by one costs one.
    np.testing.assert_almost_equal(deblais.solve(x, x + 1).cost, 1.0)
    np.testing.assert_almost_equal(deblais.wasserstein2(x, x + 1), 1.0)
    # POT takes the two lines as two columns; ten times the lengths is a hundred times the squared distance.
    small, large = deblais.solve(x, x, rho_u, rho_v), deblais.solve(10 * x, 10 * x, rho_u, rho_v)
    np.testing.assert_almost_equal(100 * small.cost, large.cost, decimal=4)


# test_wasserstein_1d_plan
def test_wasserstein_1d_plan(ot):
    n, m = 10, 4
    rng = np.random.RandomState(0)
    x, y = rng.randn(n, 1), rng.randn(m, 1)
    a = rng.uniform(0, 1, n)
    a /= a.sum()
    b = rng.uniform(0, 1, m)
    b /= b.sum()
    plan = deblais.solve(x, y, a, b)
    assert plan.status == "optimal" and plan.method == "line"
    np.testing.assert_allclose(plan.dense(), ot.emd(a, b, ot.dist(x, y)), atol=1e-5)
    np.testing.assert_allclose(plan.sparse().toarray(), plan.dense(), atol=0)


# ---------------------------------------------------------------------------------------------------------------
# test/test_partial.py
# ---------------------------------------------------------------------------------------------------------------


def partial_problem():
    """The clouds of test_partial.py: 20 Gaussian samples and 20 outliers a side, uniform masses."""
    rng = np.random.RandomState(42)
    scale = np.sqrt([1.0, 2.0])  # ot.datasets.make_2D_samples_gauss with the covariance diag(1, 2), to the bit
    xs = np.append(rng.randn(20, 2) * scale, (rng.rand(20, 2) + 1) * 4).reshape((-1, 2))
    xt = np.append(rng.randn(20, 2) * scale, (rng.rand(20, 2) + 1) * -3).reshape((-1, 2))
    return xs, xt, dist(xs, xt), unif(40), unif(40)


# test_raise_errors
def test_raise_errors():
    xs, xt, costs, p, q = partial_problem()
    for solve in (
        lambda amount: deblais.solve_matrix(costs, p, q, mass=amount),
        lambda amount: deblais.solve(xs, xt, p, q, mass=amount),
    ):
        with pytest.raises(ValueError, match="exceeds a marginal total"):
            solve(2)
        with pytest.raises(ValueError, match="finite and nonnegative"):
            solve(-1)
    # POT refuses the masses p + 1 in partial_wasserstein_lagrange, which wants them in the simplex. Any
    # nonnegative masses are a problem for deblais: here a target is filled where a route costs less than the
    # two penalties it saves, and no further.
    plan = deblais.unbalanced.solve_matrix(costs, p + 1, q, deblais.TV(0.5))
    assert plan.status == "optimal" and 0 < plan.transported_mass <= q.sum() * (1 + 1e-12)
    assert plan.cost == approx(objective("TV", 0.5, plan.dense(), p + 1, q, costs), rel=1e-9)
    assert np.all(costs[plan.source, plan.target] <= 1 + 1e-12)


# test_partial_wasserstein_lagrange
@pytest.mark.parametrize("reg_m", [1, 100])
def test_partial_wasserstein_lagrange(ot, reg_m):
    # POT only runs the two solves. Its reg_m is the price of a unit left on both sides: twice the weight of TV.
    _, _, costs, p, q = partial_problem()
    expected = ot.partial.partial_wasserstein_lagrange(p, q, costs, reg_m)
    plan = deblais.unbalanced.solve_matrix(costs, p, q, deblais.TV(reg_m / 2))
    assert plan.status == "optimal"
    assert plan.cost == approx(objective("TV", reg_m / 2, expected, p, q, costs), rel=1e-9)
    assert plan.transported_mass == approx(expected.sum(), rel=1e-9)
    np.testing.assert_allclose(plan.dense(), expected, rtol=0, atol=1e-9)


# test_partial_wasserstein, without its entropic half
def test_partial_wasserstein():
    xs, xt, costs, p, q = partial_problem()
    m = 0.5
    plan = deblais.solve_matrix(costs, p, q, mass=m)
    assert plan.status == "optimal"
    dense = plan.dense()
    # The marginals are capacities, and the amount is the one asked.
    assert np.all(dense.sum(1) - p <= 1e-5) and np.all(dense.sum(0) - q <= 1e-5)
    np.testing.assert_allclose(dense.sum(), m, atol=1e-4)
    # partial_wasserstein2: the value is the cost of the plan.
    np.testing.assert_allclose(plan.cost, np.sum(dense * costs), rtol=1e-12)
    np.testing.assert_allclose(deblais.solve(xs, xt, p, q, mass=m).cost, plan.cost, rtol=1e-9)
    # Masses and amount left out: uniform masses, moved whole.
    whole = deblais.solve_matrix(costs)
    dense = whole.dense()
    assert whole.status == "optimal"
    assert np.all(dense.sum(1) - p <= 1e-5) and np.all(dense.sum(0) - q <= 1e-5)
    np.testing.assert_allclose(dense.sum(), 1, atol=1e-4)


# test_partial_wasserstein2_gradient
def test_partial_wasserstein2_gradient(torch):
    n = 40
    rng = np.random.RandomState(42)  # POT draws these clouds without a seed
    scale = np.sqrt([1.0, 2.0])
    x, y = rng.randn(n, 2) * scale, rng.randn(n, 2) * scale
    costs = torch.tensor(dist(x, y), dtype=torch.float64, requires_grad=True)
    p = q = torch.tensor(unif(n), dtype=torch.float64)
    plan = deblais.solve_matrix(costs, p, q, mass=0.5)
    plan.cost.backward()
    assert costs.grad is not None and costs.grad.shape == costs.shape
    # The gradient of the cost in the costs is the plan.
    torch.testing.assert_close(costs.grad, plan.dense().detach())


# test_partial_wasserstein_1d
def test_partial_wasserstein_1d(ot):
    n = 20
    rng = np.random.RandomState(42)
    xs, xt = rng.randn(n, 1), rng.randn(n, 1)
    _, _, marginal_costs_half = ot.partial.partial_wasserstein_1d(xs, xt, n_transported_samples=n // 2, p=1)
    _, _, marginal_costs = ot.partial.partial_wasserstein_1d(xs, xt, p=1)
    np.testing.assert_allclose(marginal_costs_half, marginal_costs[: n // 2], atol=1e-4)
    # POT counts samples and their costs one by one; deblais moves the amount k / n of uniform masses 1 / n.
    amounts = np.array([deblais.solve(xs, xt, mass=k / n, p=1).cost for k in range(1, n + 1)])
    np.testing.assert_allclose(n * amounts, np.cumsum(marginal_costs), atol=1e-8)
    # The same against the matrix solver of POT, with the points each plan takes.
    rng = np.random.RandomState(0)  # POT draws these points without a seed
    x, y = rng.rand(n), rng.rand(n)
    costs = np.abs(x[:, None] - y[None, :])
    indices_x, indices_y, marginal_costs = ot.partial.partial_wasserstein_1d(x, y, n_transported_samples=n)
    for i in (1, 5, 10):
        plan = deblais.solve(x, y, mass=i / n, p=1)
        assert plan.status == "optimal"
        np.testing.assert_allclose(plan.cost, np.cumsum(marginal_costs)[i - 1] / n, atol=1e-8)
        np.testing.assert_allclose(plan.cost, ot.partial.partial_wasserstein2([], [], costs, m=i / n), atol=1e-8)
        ind_x, ind_y = np.where(plan.dense() > 1e-6)
        np.testing.assert_array_equal(np.sort(indices_x[:i]), np.sort(ind_x))
        np.testing.assert_array_equal(np.sort(indices_y[:i]), np.sort(ind_y))


# ---------------------------------------------------------------------------------------------------------------
# test/test_solvers.py, without a regularization
# ---------------------------------------------------------------------------------------------------------------


def solvers_problem():
    rng = np.random.RandomState(0)
    x, y = rng.randn(10, 2), rng.randn(7, 2)
    return x, y, dist(x, y), unif(10), unif(7)


def solve_kind(kind, costs, a=None, b=None, weight=0.9):
    """The solve of ot.solve(costs, a, b, unbalanced=weight, unbalanced_type=kind), balanced when kind is None."""
    if kind is None:
        return deblais.solve_matrix(costs, a, b)
    return deblais.unbalanced.solve_matrix(costs, a, b, *sides(weight, kind))


# test_solve
def test_solve():
    sparse = pytest.importorskip("scipy.sparse")
    x, y, costs, a, b = solvers_problem()
    plan = deblais.solve_matrix(costs, a, b)
    np.testing.assert_allclose(deblais.solve(x, y, a, b).cost, plan.cost, rtol=1e-9)
    # What the result of ot.solve carries: value, plan, sparse plan, potentials, marginals, status.
    assert plan.status == "optimal"
    assert plan.f.shape == a.shape and plan.g.shape == b.shape
    assert sparse.issparse(plan.sparse()) and plan.sparse().shape == costs.shape
    dense = check_marginals(plan, a, b)
    np.testing.assert_allclose(plan.sparse().toarray(), dense, atol=0)
    np.testing.assert_allclose(plan.cost, np.sum(dense * costs))
    check_duality_gap(a, b, costs, plan)
    # POT refuses an unbalanced_type it does not know; deblais a penalty that is none.
    with pytest.raises(TypeError, match="penalty is"):
        deblais.unbalanced.solve_matrix(costs, a, b, "unknown")


# test_solve, its comparison of the backends
def test_solve_backends(torch):
    _, _, costs, a, b = solvers_problem()
    reference = deblais.solve_matrix(costs, a, b)
    plan = deblais.solve_matrix(torch.tensor(costs), torch.tensor(a), torch.tensor(b))
    assert plan.status == "optimal"
    np.testing.assert_allclose(plan.cost.item(), reference.cost, rtol=1e-12)
    np.testing.assert_allclose(plan.dense().numpy(), reference.dense(), atol=1e-12)
    np.testing.assert_allclose(plan.f.numpy(), reference.f, atol=1e-12)
    np.testing.assert_allclose(plan.g.numpy(), reference.g, atol=1e-12)


# test_solve_grid, the cases with reg=None
@pytest.mark.parametrize("kind", [None, "KL", "L2", "TV"])
def test_solve_grid(ot, kind):
    _, _, costs, a, b = solvers_problem()
    plan = solve_kind(kind, costs, a, b)
    assert plan.status == "optimal"
    dense = plan.dense()
    # Masses left out are uniform masses: the same solution.
    implicit = solve_kind(kind, costs)
    np.testing.assert_allclose(implicit.cost, plan.cost, rtol=1e-12)
    np.testing.assert_allclose(implicit.dense(), dense, atol=1e-12)
    np.testing.assert_allclose(implicit.f, plan.f, atol=1e-12)
    np.testing.assert_allclose(implicit.g, plan.g, atol=1e-12)
    # The same problem in POT.
    if kind is None:
        reference = ot.solve(costs, a, b)
        np.testing.assert_allclose(plan.cost, reference.value, rtol=1e-9)
        np.testing.assert_allclose(dense, reference.plan, atol=1e-9)
        np.testing.assert_allclose(a @ plan.f + b @ plan.g, a @ reference.potentials[0] + b @ reference.potentials[1])
        return
    reference = ot.solve(costs, a, b, unbalanced=0.9, unbalanced_type=kind)
    assert plan.cost == approx(objective(kind, 0.9, dense, a, b, costs), rel=1e-9)
    # POT minimizes the same objective by L-BFGS-B, from above: the exact value is at most its own.
    assert plan.cost <= float(reference.value) * (1 + 1e-9)
    if kind != "TV":
        # On the two smooth penalties L-BFGS-B converges, to its own tolerance.
        np.testing.assert_allclose(plan.cost, reference.value, rtol=1e-6)
        np.testing.assert_allclose(dense, reference.plan, atol=1e-5)


# test_solve_not_implemented
def test_solve_not_implemented():
    x, y, costs, a, b = solvers_problem()
    for wrong in ("unknown", 0.9, None):
        with pytest.raises(TypeError, match="penalty"):
            deblais.unbalanced.solve_matrix(costs, a, b, wrong)
        with pytest.raises(TypeError, match="penalty"):
            deblais.unbalanced.solve(x, y, a, b, wrong)


# test_solve_sample
def test_solve_sample():
    n = 20
    x = np.arange(n, dtype=np.float64).reshape((n, 1))
    a = b = unif(n)
    plan = deblais.solve(x, x)
    explicit = deblais.solve(x, x, a, b)
    matrix = deblais.solve_matrix(dist(x, x), a, b)
    # Uniform masses left out, the same given, and the matrix of the costs: one solution, the identity.
    for result in (plan, explicit, matrix):
        check_identity(result, n)
        check_duality_gap(a, b, dist(x, x), result)
    np.testing.assert_allclose(plan.cost, matrix.cost, atol=1e-12)
    np.testing.assert_allclose(explicit.dense(), plan.dense(), atol=0)


# test_solve_sample_lazy_emd
@pytest.mark.parametrize("p", [2, 1])
def test_solve_sample_lazy_emd(ot, p):
    n_s, n_t = 20, 25
    rng = np.random.RandomState(42)
    x, y = rng.rand(n_s, 2), rng.rand(n_t, 2)
    a, b = unif(n_s), unif(n_t)
    costs = ot.dist(x, y, metric="sqeuclidean" if p == 2 else "euclidean")
    plan = deblais.solve(x, y, a, b, p=p)
    assert plan.status == "optimal"
    np.testing.assert_allclose(plan.cost, ot.emd2(a, b, costs), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.sum(plan.dense() * costs), plan.cost, rtol=1e-10, atol=1e-10)
    check_marginals(plan, a, b, rtol=1e-6, atol=1e-8)


# test_solve_sample_lazy_emd_large
def test_solve_sample_lazy_emd_large(ot):
    n = 100
    rng = np.random.RandomState(42)
    x, y = rng.rand(n, 2), rng.rand(n, 2)
    a, b = unif(n), unif(n)
    plan = deblais.solve(x, y, a, b)
    assert plan.status == "optimal"
    np.testing.assert_allclose(plan.cost, ot.emd2(a, b, ot.dist(x, y)), rtol=1e-9, atol=1e-9)


# test_zero_mass_solvers
@pytest.mark.parametrize("kind", [None, "KL", "L2", "TV"])
def test_zero_mass_solvers(kind):
    # POT checks that its value is a number when a point of each side has no mass, in balanced transport. The same
    # holds for the three penalties, and nothing leaves or reaches a point without mass.
    rng = np.random.RandomState(42)
    x, y = rng.randn(10, 2), rng.randn(9, 2)
    a, b = unif(10), unif(9)
    a[0] = b[0] = 0.0
    a /= a.sum()
    b /= b.sum()
    costs = dist(x, y)
    if kind is None:
        plans = [deblais.solve(x, y, a, b), deblais.solve_matrix(costs, a, b)]
    else:
        plans = [deblais.unbalanced.solve(x, y, a, b, *sides(0.9, kind)), solve_kind(kind, costs, a, b)]
    for plan in plans:
        assert plan.status == "optimal" and math.isfinite(plan.cost)
        dense = plan.dense()
        assert dense[0].sum() == 0 and dense[:, 0].sum() == 0
    np.testing.assert_allclose(plans[0].cost, plans[1].cost, rtol=1e-9)


# ---------------------------------------------------------------------------------------------------------------
# test/unbalanced/test_mm.py and test/unbalanced/test_lbfgs.py, at reg=0
# ---------------------------------------------------------------------------------------------------------------


def mm_problem():
    n = 100
    x = np.random.RandomState(42).randn(n, 2)
    y = np.random.RandomState(75).randn(n, 2)
    costs = dist(x, y)
    return costs / costs.max(), unif(n), unif(n)


def lbfgsb_problem():
    rng = np.random.RandomState(42)  # the stream of np.random.seed(42)
    xs, xt = rng.randn(5, 2), rng.randn(6, 2)
    return dist(xs, xt), unif(5), unif(6)


# test_mm_convergence
@pytest.mark.parametrize("kind", ["KL", "L2"])
def test_mm_convergence(ot, kind):
    costs, a, b = mm_problem()
    weight = 100
    plan = deblais.unbalanced.solve_matrix(costs, a, b, *sides(weight, kind))
    assert plan.status == "optimal"
    # The marginals come close to the masses under a large weight.
    dense = check_marginals(plan, a, b, atol=1e-3)
    # mm_unbalanced2 returns the cost of its plan; the cost of deblais is the whole objective of its own.
    assert plan.cost == approx(objective(kind, weight, dense, a, b, costs), rel=1e-9)
    # deblais is exact and mm_unbalanced iterative, far from converged in its thousand steps at this weight: the
    # exact value is below its objective, and below the balanced cost, which no penalty burdens.
    reference = ot.unbalanced.mm_unbalanced2(a, b, costs, weight, div=kind.lower(), returnCost="total")
    assert plan.cost <= float(reference) * (1 + 1e-9)
    assert plan.cost <= float(ot.emd2(a, b, costs)) * (1 + 1e-9)
    # Masses left out are uniform masses.
    np.testing.assert_allclose(deblais.unbalanced.solve_matrix(costs, None, None, *sides(weight, kind)).dense(), dense)
    # Under a very large weight the plan is the balanced one, from which POT starts its solver there and hardly
    # moves: its tolerance is 1e-5. The exact L2 marginals leave the masses by a potential over the weight, 1e-4
    # for costs of at most one, and the plan with them; the KL ones by that times a mass, 1e-6.
    stiff = deblais.unbalanced.solve_matrix(costs, a, b, *sides(10000, kind))
    assert stiff.status == "optimal"
    np.testing.assert_allclose(stiff.dense(), ot.emd(a, b, costs), atol=1e-4 if kind == "L2" else 1e-5)


# test_mm_relaxation_parameters and test_lbfgsb_unbalanced_relaxation_parameters
@pytest.mark.parametrize(
    "problem,weight,kind",
    [
        (mm_problem, 100, "KL"),
        (mm_problem, 100, "L2"),
        (lbfgsb_problem, 10, "KL"),
        (lbfgsb_problem, 10, "L2"),
        (lbfgsb_problem, 10, "TV"),
    ],
)
def test_relaxation_parameters(problem, weight, kind):
    # POT takes reg_m as a number, a pair, a list or an array; deblais one penalty for both sides or one a side.
    costs, a, b = problem()
    (penalty,) = sides(weight, kind)
    single = deblais.unbalanced.solve_matrix(costs, a, b, penalty)
    pair = deblais.unbalanced.solve_matrix(costs, a, b, *sides((weight, weight), kind))
    named = deblais.unbalanced.solve_matrix(costs, a, b, penalty=penalty, penalty_target=penalty)
    assert single.status == pair.status == named.status == "optimal"
    for other in (pair, named):
        np.testing.assert_allclose(other.dense(), single.dense(), atol=1e-6)
        np.testing.assert_allclose(other.cost, single.cost, atol=1e-6)


# test_mm_marginals and test_lbfgsb_marginals
@pytest.mark.parametrize(
    "problem,weight,kind",
    [
        (mm_problem, 100, "KL"),
        (mm_problem, 100, "L2"),
        (lbfgsb_problem, 10, "KL"),
        (lbfgsb_problem, 10, "L2"),
        (lbfgsb_problem, 10, "TV"),
    ],
)
def test_marginals(problem, weight, kind):
    costs, a, b = problem()
    explicit = deblais.unbalanced.solve_matrix(costs, a, b, *sides(weight, kind))
    omitted = deblais.unbalanced.solve_matrix(costs, None, None, *sides(weight, kind))
    assert explicit.status == omitted.status == "optimal"
    np.testing.assert_allclose(omitted.dense(), explicit.dense(), atol=1e-6)
    np.testing.assert_allclose(omitted.cost, explicit.cost, atol=1e-6)


# test_mm_wrong_divergence, test_lbfgsb_wrong_divergence and test_lbfgsb_wrong_marginal_divergence
def test_wrong_divergence():
    costs, a, b = mm_problem()
    with pytest.raises(TypeError, match="penalty is"):
        deblais.unbalanced.solve_matrix(costs, a, b, "div_not_existed")
    with pytest.raises(TypeError, match="penalty"):
        deblais.unbalanced.solve_matrix(costs, a, b, deblais.KL(1.0), "div_not_existed")


# test_lbfgsb_unbalanced
@pytest.mark.parametrize("kind", ["KL", "L2", "TV"])
def test_lbfgsb_unbalanced(ot, kind):
    costs, a, b = lbfgsb_problem()
    weight = 10
    plan = deblais.unbalanced.solve_matrix(costs, a, b, *sides(weight, kind))
    assert plan.status == "optimal"
    dense = plan.dense()
    assert plan.cost == approx(objective(kind, weight, dense, a, b, costs), rel=1e-9)
    settings = {"reg_div": "kl", "regm_div": kind.lower()}
    reference = ot.unbalanced.lbfgsb_unbalanced(a, b, costs, 0, weight, **settings)
    total = ot.unbalanced.lbfgsb_unbalanced2(a, b, costs, 0, weight, returnCost="total", **settings)
    linear = ot.unbalanced.lbfgsb_unbalanced2(a, b, costs, 0, weight, returnCost="linear", **settings)
    assert float(total) == approx(objective(kind, weight, reference, a, b, costs), rel=1e-9)
    # deblais is exact, L-BFGS-B iterative: the exact value is at most that of POT.
    assert plan.cost <= float(total) * (1 + 1e-9)
    if kind != "TV":
        # It converges on the two smooth penalties, to its own tolerance; on TV it stays at its starting plan.
        np.testing.assert_allclose(plan.cost, total, rtol=1e-6)
        np.testing.assert_allclose(np.sum(dense * costs), linear, rtol=1e-4)
        np.testing.assert_allclose(dense, reference, atol=1e-5)


# ---------------------------------------------------------------------------------------------------------------
# test/unbalanced/test_1d_solver.py: uot_1d is the KL penalty on a line
# ---------------------------------------------------------------------------------------------------------------


def line_problem(n=20, m=20):
    rng = np.random.RandomState(42)
    return rng.randn(n, 1), rng.randn(m, 1)


# test_uot_1d
def test_uot_1d(ot):
    xs, xt = line_problem()
    a, b = unif(20), unif(20)
    costs = ot.dist(xs, xt)
    reference, log = ot.unbalanced.mm_unbalanced(a, b, costs, 1.0, div="kl", log=True)
    plan = deblais.unbalanced.solve(xs, xt, a, b, deblais.KL(1.0))
    assert plan.status == "optimal"
    dense = plan.dense()
    # The tolerances of POT, between its solver of the line and mm_unbalanced, both iterative.
    np.testing.assert_allclose(np.sum(dense * costs), log["cost"], atol=1e-2)
    np.testing.assert_allclose(dense.sum(0), reference.sum(0), atol=1e-2)
    np.testing.assert_allclose(dense.sum(1), reference.sum(1), atol=1e-2)
    # The exact value is at most the objective of mm_unbalanced.
    assert plan.cost == approx(objective("KL", 1.0, dense, a, b, costs), rel=1e-9)
    assert plan.cost <= objective("KL", 1.0, reference, a, b, costs) * (1 + 1e-9)


# test_uot_1d_convergence
def test_uot_1d_convergence():
    xs, xt = line_problem()
    balanced = deblais.solve(xs, xt)
    plan = deblais.unbalanced.solve(xs, xt, None, None, deblais.KL(1000))
    assert plan.status == balanced.status == "optimal"
    # Under a large weight the solution comes close to the balanced one.
    np.testing.assert_allclose(plan.cost, balanced.cost, atol=1e-2)
    check_marginals(plan, unif(20), unif(20), atol=1e-2)
    assert plan.cost <= balanced.cost * (1 + 1e-12)


# test_uot_1d_inf_reg_m_backprop
def test_uot_1d_inf_reg_m():
    # An infinite weight fixes a side. Both sides fixed is balanced transport, which deblais.unbalanced sends back
    # to deblais.solve, where POT falls back on its balanced solver of the line.
    xs, xt = line_problem()
    a, b = unif(20), unif(20)
    for penalties in ((deblais.Fixed(),), (deblais.Fixed(), deblais.Fixed()), sides(math.inf, "KL")):
        with pytest.raises(ValueError, match="two fixed sides"):
            deblais.unbalanced.solve(xs, xt, a, b, *penalties)
    plan = deblais.solve(xs, xt, a, b)
    assert plan.status == "optimal"
    check_marginals(plan, a, b)
    check_duality_gap(a, b, dist(xs, xt), plan)
    np.testing.assert_allclose(plan.cost, deblais.solve_matrix(dist(xs, xt), a, b).cost)


# test_semi_uot_1d_backprop
def test_semi_uot_1d():
    xs, xt = line_problem()
    a, b = unif(20), unif(20)
    plan = deblais.unbalanced.solve(xs, xt, a, b, deblais.Fixed(), deblais.KL(1.0))
    assert plan.status == "optimal"
    dense = plan.dense()
    np.testing.assert_allclose(dense.sum(1), a)
    np.testing.assert_allclose(dense.sum(), 1)
    plan = deblais.unbalanced.solve(xs, xt, a, b, deblais.KL(1.0), deblais.Fixed())
    assert plan.status == "optimal"
    dense = plan.dense()
    np.testing.assert_allclose(dense.sum(0), b)
    np.testing.assert_allclose(dense.sum(), 1)


# test_unbalanced_relaxation_parameters_backprop
def test_unbalanced_relaxation_parameters_line():
    # POT takes the two columns as two lines, and the weight in its several spellings.
    n = 100
    rng = np.random.RandomState(50)
    x, y = rng.randn(n, 2), rng.randn(n, 2)
    a = unif(n)
    b = rng.rand(n, 2)  # masses of another total
    for column in range(2):
        problem = (x[:, column], y[:, column], a, b[:, column])
        single = deblais.unbalanced.solve(*problem, deblais.KL(1.0))
        pair = deblais.unbalanced.solve(*problem, deblais.KL(1.0), deblais.KL(1.0))
        assert single.status == pair.status == "optimal"
        np.testing.assert_allclose(pair.cost, single.cost, atol=1e-5)
        # An infinite weight on both sides is balanced transport, which these masses do not allow.
        with pytest.raises(ValueError, match="two fixed sides"):
            deblais.unbalanced.solve(*problem, deblais.Fixed(), deblais.Fixed())
        with pytest.raises(ValueError, match="total masses differ"):
            deblais.solve(*problem)


# test_unbalanced_relaxation_parameters_pair_backprop
def test_unbalanced_relaxation_parameters_pair_line():
    n = 100
    rng = np.random.RandomState(50)
    x, y = rng.randn(n, 2), rng.randn(n, 2)
    a, b = unif(n), unif(n)
    for column in range(2):
        problem = (x[:, column], y[:, column], a, b)
        relaxed = deblais.unbalanced.solve(*problem, deblais.KL(1.0), deblais.KL(1.0))
        source = deblais.unbalanced.solve(*problem, deblais.Fixed(), deblais.KL(1.0))
        target = deblais.unbalanced.solve(*problem, deblais.KL(1.0), deblais.Fixed())
        balanced = deblais.solve(*problem)
        assert relaxed.status == source.status == target.status == balanced.status == "optimal"
        # A fixed side keeps its masses, and each side fixed can only raise the cost.
        np.testing.assert_allclose(source.dense().sum(1), a)
        np.testing.assert_allclose(target.dense().sum(0), b)
        for semi in (source, target):
            assert relaxed.cost <= semi.cost * (1 + 1e-12) and semi.cost <= balanced.cost * (1 + 1e-12)
        # The pair of the same penalty is that penalty for both sides.
        np.testing.assert_allclose(deblais.unbalanced.solve(*problem, deblais.KL(1.0)).cost, relaxed.cost, atol=1e-5)
