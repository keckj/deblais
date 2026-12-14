# SPDX-License-Identifier: MIT OR Apache-2.0
"""Exact optimal transport with geometric, custom, dense and sparse costs.

    import deblais
    plan = deblais.solve(x, y)          # NumPy arrays or PyTorch tensors
    plan.cost                           # squared Wasserstein-2 distance
    plan.source, plan.target, plan.mass  # sparse optimal plan

    deblais.solve(x, y, a, b, mass=0.5)                     # partial transport
    deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.1))   # unbalanced transport

The solver is a header-only C++ library (network simplex with column
generation, multiscale starts and domain decomposition), which can be used
without Python. Its twin project, remblais, computes the entropic (Sinkhorn)
counterpart on GPUs: https://github.com/keckj/remblais
"""

from . import _openmp

_openmp.preload()

try:
    from ._core import __version__, max_dim  # noqa: E402
except ImportError as error:  # pragma: no cover
    if "libgomp" in str(error):
        raise ImportError(
            "deblais needs the GNU OpenMP runtime (libgomp.so.1): install PyTorch, which ships one, "
            "or the libgomp1 (Debian, Ubuntu) or libgomp (Fedora, RHEL) package of your system"
        ) from error
    raise

from . import unbalanced  # noqa: E402
from ._api import Certificate, Plan, openmp_info  # noqa: E402
from ._jit import analyze_cost, clear_jit_cache, penalty_symbols, symbols  # noqa: E402
from ._options import KL, L2, TV, Divergence, Fixed, KLMixture, ExpSumDivergence, Options, Tuning  # noqa: E402
from ._public import certify, recipe, solve, solve_grid, solve_jit, solve_matrix, tune, wasserstein2  # noqa: E402

__all__ = [
    "solve",
    "solve_grid",
    "solve_matrix",
    "wasserstein2",
    "unbalanced",
    "TV",
    "KL",
    "L2",
    "KLMixture",
    "ExpSumDivergence",
    "Divergence",
    "Fixed",
    "Plan",
    "certify",
    "Certificate",
    "Options",
    "tune",
    "Tuning",
    "recipe",
    "symbols",
    "penalty_symbols",
    "analyze_cost",
    "clear_jit_cache",
    "openmp_info",
    "max_dim",
    "__version__",
]
