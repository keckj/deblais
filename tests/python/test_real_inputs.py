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
