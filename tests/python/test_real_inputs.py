# SPDX-License-Identifier: MIT OR Apache-2.0
"""Public real-valued APIs reject complex storage before changing dtype."""
import numpy as np
import pytest

import deblais


def check_rejected(v, plan):
    matrix = v.reshape(1, 1)
    for solve in (deblais.solve, deblais.solve_jit, deblais.tune):
        for inputs in ((v, [0.]), ([0.], v), ([0.], [1.], v, [1.]), ([0.], [1.], [1.], v)):
            with pytest.raises(ValueError, match="real numeric"):
                solve(*inputs)
    for inputs in ((matrix,), ([[2.]], v, [1.]), ([[2.]], [1.], v)):
        with pytest.raises(ValueError, match="real numeric"):
            deblais.solve_matrix(*inputs)
    with pytest.raises(ValueError, match="real numeric"):
        plan.map(v)
    with pytest.raises(ValueError, match="real numeric"):
        deblais.solve_grid(v, [1.])


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("value", [np.array([1+2j]), np.array([1+0j]),
                                   np.array([np.complex64(1+2j)], dtype=object),
                                   np.array([1+2j], dtype=object)])
def test_numpy_complex_values(value):
    plan = deblais.solve_matrix([[1.]])
    check_rejected(value, plan)
    boxed = np.empty(1, dtype=object)
    boxed[0] = np.asarray(value, dtype=object)
    check_rejected(boxed, plan)


@pytest.mark.filterwarnings("error")
def test_sparse_complex_prices():
    sparse = pytest.importorskip("scipy.sparse")
    for fmt in ("dia", "coo", "csr"):
        with pytest.raises(ValueError, match="real numeric"):
            deblais.solve_matrix(sparse.diags([0j, 2+3j], format=fmt))


@pytest.mark.filterwarnings("error")
def test_torch_complex_values():
    torch = pytest.importorskip("torch")
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        plan = deblais.solve_matrix(torch.ones(1, 1, device=device))
        for dtype in (torch.complex64, torch.complex128):
            v = torch.tensor([1+2j], dtype=dtype, device=device, requires_grad=True)
            check_rejected(v, plan)
            with pytest.raises(ValueError, match="real numeric"):
                deblais.solve_matrix([[1.]]).map(v)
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
    plan = deblais.solve_matrix([[1.]])
    for dtype, value in [("c8", 3+0j), ("c16", 3+4j), ("O", np.complex128(3+4j)),
                         ("O", box(np.complex64(3))), ("M8[D]", np.datetime64("2020-01-01")),
                         ("m8[s]", np.timedelta64(2, "s"))]:
        array = record(value, dtype, nested)
        for v in (array, box(array[0]), box(array)):
            check_rejected(v, plan)
            with pytest.raises(ValueError, match="origin"):
                deblais.solve_grid([1.], [1.], origin=v)
    for dtype in ([("a", "i4"), ("b", "f8")], [("a", "f8", (1,))], "V8", "M8[D]", "m8[s]"):
        check_rejected(np.zeros(1, dtype=dtype), plan)


@pytest.mark.parametrize("nested", [False, True])
def test_single_real_field_and_exact_label(nested):
    from decimal import Decimal
    for dtype, value in (("f8", 3.0), ("O", Decimal(3))):
        array = record(value, dtype, nested)
        for v in (array, box(array[0]), box(array)):
            assert deblais.solve(v, [0.]).cost == 9.
            assert deblais.solve_matrix(v.reshape(1, 1)).cost == 3.
            assert deblais.solve_matrix([[1.]], v, [3.]).cost == 3.
            assert deblais.solve_grid([1.], [1.], origin=v, target_origin=0.).cost == 9.
            assert deblais.solve_matrix([[1.]]).map(v) == [3.]
    labels = np.concatenate([record(Decimal(2**60+1), "O", nested),
                             record(Decimal(-2**60), "O", nested)])
    plan = deblais.solve_matrix([[0., 0.]])
    assert plan.map(labels).item() == .5
    torch = pytest.importorskip("torch")
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        target = torch.tensor([0.], dtype=torch.float64, device=device, requires_grad=True)
        result = deblais.solve(array, target)
        assert result.cost.item() == 9.
        assert torch.autograd.grad(result.cost, target)[0].item() == -6.
        assert deblais.solve_matrix(torch.zeros((1, 2), device=device)).map(labels).item() == .5


def test_cross_input_dtypes_precede_materialization(monkeypatch):
    from deblais import _api
    sparse = pytest.importorskip("scipy.sparse")
    n = (1 << 29) - 1
    x = np.broadcast_to(np.float32(0.), (n, 1))
    a = np.broadcast_to(np.float32(1.), (n,))

    def unexpected(*args, **kwargs):
        pytest.fail("attempted to copy values or assemble a CSR index before rejection")

    monkeypatch.setattr(_api, "_numpy_data", unexpected)
    monkeypatch.setattr(sparse.coo_matrix, "tocsr", unexpected)
    for fn in (deblais.solve, deblais.solve_jit, deblais.tune):
        for args in ((x, [[1j]]), (x, [[0.]], a, box(record(1j, "c16", True)[0])),
                     (np.broadcast_to(1j, (n, 1)), [[0.]], a, [1.])):
            with pytest.raises(ValueError, match="real numeric"):
                fn(*args)
    for v in ("coo", "csc", "dia"):
        mat = sparse.coo_matrix(([1j], ([0], [0])), shape=(n, 1)).asformat(v)
        with pytest.raises(ValueError, match="real numeric"):
            deblais.solve_matrix(mat, a, [1.])
    with pytest.raises(ValueError, match="real numeric"):
        deblais.solve_matrix(sparse.coo_matrix(([1.], ([0], [0])), shape=(n, 1)), a, [1j])
