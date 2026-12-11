# SPDX-License-Identifier: MIT OR Apache-2.0
"""Public real-valued APIs reject complex storage before changing dtype."""
import numpy as np
import pytest

import deblais
from calls import keywords, solve_compiled


def check_rejected(v, plan):
    matrix = v.reshape(1, 1)
    for solve in (deblais.solve, solve_compiled, deblais.tune):
        for inputs in ((v, [0.0]), ([0.0], v), ([0.0], [1.0], v, [1.0]), ([0.0], [1.0], [1.0], v)):
            with pytest.raises(ValueError, match="real numeric"):
                solve(*inputs)
    for inputs in ((matrix,), ([[2.0]], v, [1.0]), ([[2.0]], [1.0], v)):
        with pytest.raises(ValueError, match="real numeric"):
            deblais.solve_matrix(*inputs)
    with pytest.raises(ValueError, match="real numeric"):
        plan.map(v)
    with pytest.raises(ValueError, match="real numeric"):
        deblais.solve_grid(v, [1.0])


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "value",
    [
        np.array([1 + 2j]),
        np.array([1 + 0j]),
        np.array([np.complex64(1 + 2j)], dtype=object),
        np.array([1 + 2j], dtype=object),
    ],
)
def test_numpy_complex_values(value):
    plan = deblais.solve_matrix([[1.0]])
    check_rejected(value, plan)
    boxed = np.empty(1, dtype=object)
    boxed[0] = np.asarray(value, dtype=object)
    check_rejected(boxed, plan)


@pytest.mark.filterwarnings("error")
def test_sparse_complex_prices():
    sparse = pytest.importorskip("scipy.sparse")
    for fmt in ("dia", "coo", "csr"):
        with pytest.raises(ValueError, match="real numeric"):
            deblais.solve_matrix(sparse.diags([0j, 2 + 3j], format=fmt))


@pytest.mark.filterwarnings("error")
def test_torch_complex_values():
    torch = pytest.importorskip("torch")
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        plan = deblais.solve_matrix(torch.ones(1, 1, device=device))
        for dtype in (torch.complex64, torch.complex128):
            v = torch.tensor([1 + 2j], dtype=dtype, device=device, requires_grad=True)
            check_rejected(v, plan)
            with pytest.raises(ValueError, match="real numeric"):
                deblais.solve_matrix([[1.0]]).map(v)
        boxed = np.empty(1, dtype=object)
        boxed[0] = v[0]
        with pytest.raises(ValueError, match="real numeric"):
            plan.map(boxed)


def record(value, dtype, nested):
    field = [("value", dtype)]
    result = np.empty(1, dtype=[("record", field)] if nested else field)
    leaf = result["record"] if nested else result
    leaf["value"][0] = value
    return result


def box(value):
    array = np.empty(1, dtype=object)
    array[0] = value
    return array


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("nested", [False, True])
def test_record_complex_dates_and_boxed_values(nested):
    plan = deblais.solve_matrix([[1.0]])
    for dtype, value in [
        ("c8", 3 + 0j),
        ("c16", 3 + 4j),
        ("O", np.complex128(3 + 4j)),
        ("O", box(np.complex64(3))),
        ("M8[D]", np.datetime64("2020-01-01")),
        ("m8[s]", np.timedelta64(2, "s")),
    ]:
        array = record(value, dtype, nested)
        for v in (array, box(array[0]), box(array)):
            check_rejected(v, plan)
            with pytest.raises(ValueError, match="origin"):
                deblais.solve_grid([1.0], [1.0], origin=v)
    for dtype in ([("a", "i4"), ("b", "f8")], [("a", "f8", (1,))], "V8", "M8[D]", "m8[s]"):
        check_rejected(np.zeros(1, dtype=dtype), plan)


@pytest.mark.parametrize("nested", [False, True])
def test_single_real_field_and_exact_label(nested):
    from decimal import Decimal

    for dtype, value in (("f8", 3.0), ("O", Decimal(3))):
        array = record(value, dtype, nested)
        for v in (array, box(array[0]), box(array)):
            assert deblais.solve(v, [0.0]).cost == 9.0
            assert deblais.solve_matrix(v.reshape(1, 1)).cost == 3.0
            assert deblais.solve_matrix([[1.0]], v, [3.0]).cost == 3.0
            assert deblais.solve_grid([1.0], [1.0], origin=v, target_origin=0.0).cost == 9.0
            assert deblais.solve_matrix([[1.0]]).map(v) == [3.0]
    labels = np.concatenate([record(Decimal(2**60 + 1), "O", nested), record(Decimal(-(2**60)), "O", nested)])
    plan = deblais.solve_matrix([[0.0, 0.0]])
    assert plan.map(labels).item() == 0.5
    torch = pytest.importorskip("torch")
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        target = torch.tensor([0.0], dtype=torch.float64, device=device, requires_grad=True)
        result = deblais.solve(array, target)
        assert result.cost.item() == 9.0
        assert torch.autograd.grad(result.cost, target)[0].item() == -6.0
        assert deblais.solve_matrix(torch.zeros((1, 2), device=device)).map(labels).item() == 0.5


def test_cross_input_dtypes_precede_materialization(monkeypatch):
    from deblais import _api

    sparse = pytest.importorskip("scipy.sparse")
    n = (1 << 29) - 1
    x = np.broadcast_to(np.float32(0.0), (n, 1))
    a = np.broadcast_to(np.float32(1.0), (n,))

    def unexpected(*args, **kwargs):
        pytest.fail("attempted to copy values or assemble a CSR index before rejection")

    monkeypatch.setattr(_api, "_numpy_data", unexpected)
    monkeypatch.setattr(sparse.coo_matrix, "tocsr", unexpected)
    for fn in (deblais.solve, solve_compiled, deblais.tune):
        for args in (
            (x, [[1j]]),
            (x, [[0.0]], a, box(record(1j, "c16", True)[0])),
            (np.broadcast_to(1j, (n, 1)), [[0.0]], a, [1.0]),
        ):
            with pytest.raises(ValueError, match="real numeric"):
                fn(*args)
    for v in ("coo", "csc", "dia"):
        mat = sparse.coo_matrix(([1j], ([0], [0])), shape=(n, 1)).asformat(v)
        with pytest.raises(ValueError, match="real numeric"):
            deblais.solve_matrix(mat, a, [1.0])
    with pytest.raises(ValueError, match="real numeric"):
        deblais.solve_matrix(sparse.coo_matrix(([1.0], ([0], [0])), shape=(n, 1)), a, [1j])


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("value", [np.complex128(2 + 1j), np.array(2 + 0j), box(np.complex64(2 + 3j))])
def test_numeric_options_reject_complex_before_solving(value, monkeypatch):
    from deblais import _api, _jit

    def unexpected(*args, **kwargs):
        pytest.fail("materialized solve inputs before rejecting a complex option")

    monkeypatch.setattr(_api, "_input_views", unexpected)
    monkeypatch.setattr(_jit, "_input_views", unexpected)
    for name in (
        "p",
        "threads",
        "potentials",
        "mass_tolerance",
        "sweeps",
        "cell",
        "auction",
        "reverse_bids",
        "pool",
        "helpers",
        "min_size",
        "race_auction",
    ):
        for solve in (deblais.solve, deblais.tune):
            with pytest.raises(ValueError, match="real numeric"):
                solve([0.0], [2.0], **keywords({name: value}))
    for name in ("max_seconds", "margin"):
        with pytest.raises(ValueError, match="real numeric"):
            deblais.tune([0.0], [2.0], **{name: value})
    for name in ("threads", "potentials", "mass_tolerance"):
        for solve, args in ((solve_compiled, ([0.0], [2.0])), (deblais.solve_matrix, ([[2.0]],))):
            with pytest.raises(ValueError, match="real numeric"):
                solve(*args, options={name: value})
    for index in range(4):
        args = [1, 2, 2, 2]
        args[index] = value
        with pytest.raises(ValueError, match="real numeric"):
            deblais.recipe(*args)
    with pytest.raises(ValueError, match="real numeric"):
        deblais.symbols(value)
    with pytest.raises(TypeError):  # the squared distance only
        deblais.wasserstein2([0.0], [2.0], p=value)


def test_real_scalar_settings_preserve_normal_results():
    from decimal import Decimal

    base = dict(threads=np.int64(1), mass_tolerance=Decimal("1e-6"), potentials=np.bool_(False))
    assert deblais.solve([0.0], [2.0], p=np.array(3.0), options=base).cost == 8.0
    assert deblais.solve([0.0], [2.0], options=deblais.Options(**base)).cost == 4.0
    assert deblais.solve_matrix([[2.0]], options=base).cost == 2.0
    assert deblais.tune([0.0], [2.0], max_seconds=np.float32(0.001), p=Decimal(3), options=base).plan.cost == 8.0
    assert deblais.recipe(np.int64(1), np.array(2), np.uint64(3), Decimal(2)) == deblais.recipe(1, 2, 3, 2)
    torch = pytest.importorskip("torch")
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        assert deblais.solve([0.0], [2.0], p=torch.tensor(3.0, device=device)).cost == 8.0
        for value in (torch.tensor(2 + 0j, device=device), torch.tensor(2 + 1j, device=device)):
            with pytest.raises(ValueError, match="real numeric"):
                deblais.solve([0.0], [2.0], p=value)


def test_symbolic_dimensions_match_jit_index_range(monkeypatch):
    from deblais import _jit

    def unexpected(*args, **kwargs):
        pytest.fail("tried to import a symbolic backend for an unusable JIT dimension")

    monkeypatch.setattr(_jit.importlib, "import_module", unexpected)
    for dim in (0, True, 1 + int(np.iinfo(np.intc).max)):
        with pytest.raises(ValueError, match=r"positive C\+\+ int"):
            deblais.symbols(dim)
