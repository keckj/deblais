# SPDX-License-Identifier: MIT OR Apache-2.0
"""Known option and callback errors precede input copies, CSR assembly and JIT compilation."""
import sys

import numpy as np
import pytest

import deblais
from calls import solve_compiled


@pytest.fixture
def no_work(monkeypatch):
    from deblais import _api, _jit

    def unexpected(*args, **kwargs):
        pytest.fail("copied inputs, assembled a CSR index or compiled an invalid request")

    monkeypatch.setattr(_api, "_float_array", unexpected)
    monkeypatch.setattr(_jit, "_load", unexpected)
    return unexpected


@pytest.mark.parametrize(
    "option",
    [
        {"flows": "other"},
        {"threads": sys.maxsize + 1},
        {"mass_tolerance": -1.0},
        {"mass_tolerance": np.inf},
        {"mass_tolerance": np.nan},
    ],
)
def test_precomputed_and_jit_options_before_work(option, no_work, monkeypatch):
    sparse = pytest.importorskip("scipy.sparse")
    monkeypatch.setattr(sparse.coo_matrix, "tocsr", no_work)
    for solve, args in (
        (solve_compiled, ([[0.0]], [[1.0]])),
        (deblais.solve_matrix, ([[2.0]],)),
        (deblais.solve_matrix, (sparse.coo_matrix([[2.0]]),)),
    ):
        with pytest.raises((TypeError, ValueError, OverflowError)):
            solve(*args, options=option)


def test_invalid_jit_cost_before_copy(no_work):
    torch = pytest.importorskip("torch")
    for x, y in ((torch.tensor([0.0], requires_grad=True), [1.0]), ([0.0], torch.tensor([1.0], requires_grad=True))):
        with pytest.raises(ValueError, match="coordinate gradients"):
            deblais.solve(x, y, cost="[](auto x, auto y){return 1.;}")
    for invalid in ("   ", 2.0):
        with pytest.raises(ValueError, match="cost"):
            deblais.solve([0.0], [1.0], cost=invalid)
    pytest.importorskip("symox", minversion="0.1.2")
    u, _ = deblais.symbols(2)
    with pytest.raises(ValueError, match="symbol"):
        deblais.solve([0.0], [1.0], cost=u[1])


def test_cost_interfaces_check_mass_gradient_before_work(no_work, monkeypatch):
    torch = pytest.importorskip("torch")
    sparse = pytest.importorskip("scipy.sparse")
    monkeypatch.setattr(sparse.coo_matrix, "tocsr", no_work)
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        m = torch.ones(1, device=device, requires_grad=True)
        for solve, args in (
            (solve_compiled, ([[0.0]], [[1.0]])),
            (deblais.solve_matrix, ([[2.0]],)),
            (deblais.solve_matrix, (sparse.coo_matrix([[2.0]]),)),
        ):
            for a, b in ((m, [1.0]), ([1.0], m)):
                with pytest.raises(ValueError, match="mass gradients need potentials"):
                    solve(*args, a, b, options=deblais.Options(potentials=False))
