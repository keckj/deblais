# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compile a dimension-specialized cost kernel with the system C++ compiler."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import importlib
import json
import operator
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import weakref

import numpy as np

from . import _core
from ._api import Plan, _float_inputs, _input_views, _is_torch, _matrix_settings, _option_scalar, _plan


_SQUARED = """[](const double* x, const double* y) {
    double sum = 0;
    for (int d = 0; d < D; ++d) {
        const double delta = x[d] - y[d];
        sum += delta * delta;
    }
    return sum;
}"""

_TEMPLATE = """#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
static constexpr int D = DIMENSION;
extern "C" void deblais_cost_row(const double* x, const double* y, int count, double* out) noexcept {
    const auto cost = (
#line 1 "deblais_user_cost"
LAMBDA
#line 1 "deblais_cost_row"
    );
    try {
        for (int k = 0; k < count; ++k)
            out[k] = cost(x, y + static_cast<std::size_t>(k) * D);
    } catch (...) {
        std::fill_n(out, count, std::numeric_limits<double>::quiet_NaN());
    }
}
"""

# A penalty of unbalanced transport: the divergence D(r | a) of a marginal r from the mass a of
# its point, its derivative in r and its second derivative, in one call.
_PENALTY_TEMPLATE = """#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
extern "C" void deblais_penalty(double r, double a, double* out) noexcept {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    try {
        const auto value = (
#line 1 "deblais_user_penalty"
VALUE
#line 1 "deblais_penalty"
        );
        const auto slope = (
#line 1 "deblais_user_penalty_grad"
SLOPE
#line 1 "deblais_penalty"
        );
        out[0] = value(r, a);
        out[1] = slope(r, a);
CURVATURE
    } catch (...) {
        out[0] = out[1] = out[2] = nan;
    }
}
"""

_PENALTY_CURVATURE = """        const auto curvature = (
#line 1 "deblais_user_penalty_hess"
HESS
#line 1 "deblais_penalty"
        );
        out[2] = curvature(r, a);"""

# Without a second derivative: the slope, differenced over a hundred-thousandth of r (at zero,
# over a millionth of a, on its right). It sets the speed of the solve, not its result. A slope
# that such a step moves by less than its own rounding (a line, at a mass far under that of its
# point) is read over a wider one, a millionth of a at most, on the right of r past zero.
_PENALTY_DIFFERENCE = """        if (r > 0) {
            double h = 1e-5 * r, from = r - h, up = slope(r + h, a), down = slope(from, a);
            while (!(std::abs(up - down) > 1e-10 * (std::abs(up) + std::abs(down))) && h < 1e-6 * a) {
                h = std::min(100 * h, 1e-6 * a);
                from = r > h ? r - h : r;
                up = slope(r + h, a);
                down = r > h ? slope(from, a) : out[1];
            }
            out[2] = (up - down) / (r + h - from);
        } else {
            const double h = 1e-6 * a;
            out[2] = (slope(h, a) - out[1]) / h;
        }"""


def _backend(name: str, what: str):
    if name not in ("sympy", "symox"):
        raise ValueError("deblais: backend must be 'sympy' or 'symox'")
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        raise ImportError(f"deblais.{what} needs {name!r} for this backend. "
                          f"Install it with: python -m pip install {name}") from error


def symbols(dim: int, backend: str = "sympy") -> tuple[np.ndarray, np.ndarray]:
    """Return source and target coordinate vectors for a symbolic JIT cost.

    Each vector is a NumPy object array of shape ``(dim,)`` containing real
    symbols from the selected backend (``"sympy"`` or ``"symox"``). Install
    the selected package to use this function. Pass a scalar expression of
    these symbols directly to `solve_jit`, for example
    ``cost=((u - v)**2).sum()`` after ``u, v = deblais.symbols(2)``.
    """
    dim = _option_scalar(dim)
    if isinstance(dim, (bool, np.bool_)) or not 1 <= operator.index(dim) <= np.iinfo(np.intc).max:
        raise ValueError("deblais: dim must fit in a positive C++ int")
    symbolic = _backend(backend, "symbols")

    def coordinates(name):
        return np.array([symbolic.Symbol(f"{name}[{i}]", real=True) for i in range(dim)], dtype=object)

    return coordinates("x"), coordinates("y")


def penalty_symbols(backend: str = "sympy") -> tuple:
    """Return the symbols ``(r, a)`` of a symbolic penalty of unbalanced transport.

    ``r`` is the marginal of the plan at a point and ``a`` the mass given
    there, both positive, from the selected backend (``"sympy"`` or
    ``"symox"``). Pass an expression of them as ``penalty`` to `solve`, for
    example ``penalty=(sympy.sqrt(r) - sympy.sqrt(a))**2`` after
    ``r, a = deblais.penalty_symbols()``.
    """
    symbolic = _backend(backend, "penalty_symbols")
    return symbolic.Symbol("r", positive=True), symbolic.Symbol("a", positive=True)


def _expression_backend(expression):
    """The loaded symbolic backend an expression belongs to, with its name, or (None, None)."""
    # An expression's backend is already loaded. Leave the other backend optional.
    for name in ("sympy", "symox"):
        backend = sys.modules.get(name)
        if backend is not None and isinstance(expression, backend.Expr):
            return name, backend
    return None, None


def _penalty_lambda(expression, backend) -> str:
    """A C++ lambda of (r, a) that evaluates a symbolic expression of the penalty symbols."""
    code = backend.cxxcode(expression, assign_to="result", standard="c++17")
    body = "double result;\n" + code + "\nreturn result;"
    body = body.replace("std::min(", "std::min<double>(").replace("std::max(", "std::max<double>(")
    return "[](double r, double a) {\n(void)r; (void)a;\n" + body + "\n}"


def _penalty_sources(penalty, grad, hess) -> tuple:
    """The C++ lambdas of a penalty, of its derivative in r and of its second one (or None)."""
    name, backend = _expression_backend(penalty)
    if backend is not None:
        if grad is not None or hess is not None:
            raise ValueError("deblais: a symbolic penalty is differentiated symbolically: "
                             "leave penalty_grad and penalty_hess out")
        if getattr(penalty, "is_scalar", True) is False or penalty.is_real is False:
            raise ValueError("deblais: the symbolic penalty must be a real scalar")
        marginal = None
        for symbol in penalty.free_symbols:
            if not symbol.is_Symbol or str(symbol) not in ("r", "a"):
                raise ValueError(f"deblais: unexpected penalty symbol {symbol!s}. "
                                 "Use deblais.penalty_symbols() and substitute any other parameters.")
            if str(symbol) == "r":
                marginal = symbol
        if marginal is None:
            raise ValueError("deblais: the penalty must depend on the marginal r of deblais.penalty_symbols()")
        slope = backend.diff(penalty, marginal)
        return tuple(_penalty_lambda(e, backend) for e in (penalty, slope, backend.diff(slope, marginal)))
    if not isinstance(penalty, str):
        raise ValueError("deblais: penalty must be a SymPy or Symox expression of deblais.penalty_symbols(), "
                         "a C++ lambda string, or a Python function compiled by Numba")
    if not isinstance(grad, str):
        raise ValueError("deblais: a C++ penalty needs penalty_grad, the C++ lambda of its derivative in r")
    if hess is not None and not isinstance(hess, str):
        raise ValueError("deblais: penalty_hess must be a C++ lambda string, as the penalty")
    for source in (penalty, grad, hess):
        if source is not None and not source.strip():
            raise ValueError("deblais: a C++ penalty lambda must be nonempty")
    return penalty, grad, hess


class _NumbaKernel:
    """A penalty made of Python functions, compiled by Numba to the C function of a kernel."""

    def __init__(self, value, grad, hess):
        try:
            import numba
        except ModuleNotFoundError as error:
            if error.name != "numba":
                raise
            raise ImportError("deblais: a penalty given as Python functions needs 'numba'. Install it with: "
                              "python -m pip install numba, or give a symbolic expression or C++ lambdas") from error
        if not callable(grad):
            raise ValueError("deblais: a Python penalty needs penalty_grad, the function of its derivative in r")
        if hess is not None and not callable(hess):
            raise ValueError("deblais: penalty_hess must be a Python function, as the penalty")

        def compiled(function):
            # The model of NumPy: a division by zero gives an infinity, not an exception.
            return function if isinstance(function, numba.core.dispatcher.Dispatcher) else \
                numba.njit(error_model="numpy")(function)

        f, g = compiled(value), compiled(grad)
        signature = numba.types.void(numba.types.float64, numba.types.float64, numba.types.CPointer(numba.types.float64))
        if hess is not None:
            h = compiled(hess)

            def kernel(r, a, out):
                out[0] = f(r, a)
                out[1] = g(r, a)
                out[2] = h(r, a)
        else:
            def kernel(r, a, out):
                out[0] = f(r, a)
                out[1] = g(r, a)
                if r > 0:
                    step = 1e-5 * r
                    low = r - step
                    up, down = g(r + step, a), g(low, a)
                    while not abs(up - down) > 1e-10 * (abs(up) + abs(down)) and step < 1e-6 * a:
                        step = min(100 * step, 1e-6 * a)
                        low = r - step if r > step else r
                        up = g(r + step, a)
                        down = g(low, a) if r > step else out[1]
                    out[2] = (up - down) / (r + step - low)
                else:
                    step = 1e-6 * a
                    out[2] = (g(step, a) - out[1]) / step
        try:
            self._function = numba.cfunc(signature, nopython=True, error_model="numpy")(kernel)
        except numba.core.errors.NumbaError as error:
            raise ValueError(f"deblais: Numba could not compile the penalty\n{error}") from error
        self.address = self._function.address


@contextmanager
def _time_limit(seconds):
    """Ends the block with a TimeoutError after `seconds`.

    An alarm does it, which only the main thread of a POSIX system can set: elsewhere the block
    takes the time that it takes.
    """
    def expire(signum, frame):
        raise TimeoutError

    try:
        before = signal.signal(signal.SIGALRM, expire)
    except (AttributeError, ValueError):  # no alarm on this system, or not the main thread
        yield
        return
    pending = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, signal.SIG_DFL if before is None else before)
        if pending[0] > 0:  # an alarm that was already set goes on
            signal.setitimer(signal.ITIMER_REAL, *pending)


_LAW_SECONDS = 10.0  # the search of a law of terms gives up after this long: a second is its usual time
_LAWS = {}  # the laws already searched, by backend and expression: the search costs more than many a solve
_LAWS_KEPT = 64


def _symbolic_law(penalty, backend):
    """The law of terms of a symbolic penalty, or None when it has none that could be shown.

    The marginal that the penalty asks for at the price q solves D'(r | a) + q = 0, up to the
    price where it lets go of all the mass. When that marginal is a sum of polynomials of q times
    exponentials of q whose rates are numbers, the solver follows it exactly instead of
    approaching the penalty by quadratic ones. Returns
    (rates, degrees, coefficients), the coefficients being functions of the masses, one for
    each term and degree, lowest degree first.
    """
    key = (getattr(backend, "__name__", None), penalty)
    try:
        return _LAWS[key]
    except (KeyError, TypeError):  # not searched yet, or an expression that has no hash
        pass
    try:
        with _time_limit(_LAW_SECONDS):
            law = _law_of_terms(penalty, backend)
    except TimeoutError:  # too long a search this time, on a machine that may be busy: not remembered
        return None
    except Exception:  # no closed form, an unsupported function, a backend without solve or Poly
        law = None
    try:
        if len(_LAWS) >= _LAWS_KEPT:
            _LAWS.pop(next(iter(_LAWS)))
        _LAWS[key] = law
    except TypeError:
        pass
    return law


def _law_of_terms(penalty, backend):
    """The search of _symbolic_law, which bounds its time and takes any failure for a penalty without a law."""
    marginal, mass = sorted(penalty.free_symbols, key=str)[::-1] if len(penalty.free_symbols) == 2 else (None, None)
    if marginal is None or (str(marginal), str(mass)) != ("r", "a"):
        return None
    price = backend.Symbol("q", real=True)
    slope = backend.diff(penalty, marginal)
    # A root of the marginal beyond the degrees of the solver: no law, and no long search for one.
    for power in slope.atoms(backend.Pow):
        if power.base.has(marginal) and power.exp.is_Rational and max(abs(power.exp.p), power.exp.q) > 10:
            return None
    # An exponential of the marginal: the inverse has a logarithm of the price, which no term is.
    # The search of that inverse may also never end.
    if any(function.has(marginal) for function in slope.atoms(backend.exp)):
        return None
    found = backend.solve(slope + price, marginal)
    if len(found) != 1 or found[0].has(marginal):
        return None
    # A power of the price that the solver has no term for is seen before it is expanded:
    # (1 + q / n)^n has n + 1 terms, however large n.
    for power in found[0].atoms(backend.Pow):
        if power.base.has(price) and not (power.exp.is_Integer and 0 < power.exp <= 10):
            return None
    held = backend.expand(found[0])
    blocks = {}
    for term in backend.Add.make_args(held):
        exponent, factor = backend.S.Zero, backend.S.One
        for part in backend.Mul.make_args(term):
            if part.func == backend.exp:
                exponent += part.args[0]
            else:
                factor *= part
        rate = backend.simplify(backend.diff(exponent, price))
        shift = backend.simplify(exponent - rate * price)
        if rate.free_symbols or shift.has(price) or not rate.is_real:
            return None
        rate = float(rate)
        blocks[rate] = blocks.get(rate, 0) + factor * backend.exp(shift)
    rates, degrees, coefficients = [], [], []
    for rate, block in sorted(blocks.items()):
        poly = backend.Poly(block, price, domain="EX")
        if poly.is_zero:
            continue
        row = [poly.nth(k) for k in range(poly.degree() + 1)]
        if any(c.has(price) for c in row):
            return None
        rates.append(rate)
        degrees.append(len(row) - 1)
        coefficients.extend(row)
    if not rates or len(rates) > 8 or max(degrees) > 10:
        return None
    # The inverse is checked where it is used: at masses and prices where it is positive,
    # the slope of the penalty at the marginal found must be minus the price.
    # Its domain ends at the wall: the price from which the penalty lets go of all the mass.
    checked = 0
    end = -backend.limit(slope, marginal, 0, "+")
    for given in (0.3, 1.0, 2.5):
        wall = float(end.subs(mass, given))
        for at in (-1.5, -0.2, 0.05, 0.4, 3.0):
            if at >= wall:
                continue
            value = complex(held.subs({mass: given, price: at}).evalf())
            if abs(value.imag) > 1e-12 or not value.real > 1e-9:
                continue
            back = complex(slope.subs({mass: given, marginal: value.real}).evalf())
            if abs(back + at) > 1e-9 * (1 + abs(at)):
                return None
            checked += 1
    if checked < 3:
        return None
    return rates, degrees, [backend.lambdify(mass, c, "numpy") for c in coefficients]


def _law_values(law, masses):
    """The law of one side for the binding: (rates, degrees, coefficients of each point)."""
    if law is None:
        return None
    rates, degrees, coefficients = law
    masses = np.asarray(masses, dtype=np.float64)
    held = masses > 0
    safe = np.where(held, masses, 1.0)
    with np.errstate(all="ignore"):
        columns = [np.where(held, np.broadcast_to(np.asarray(c(safe) if callable(c) else c, dtype=np.float64), masses.shape), 0.0)
                   for c in coefficients]
    values = np.ascontiguousarray(np.stack(columns, axis=1))
    if values.shape != (masses.size, sum(degrees) + len(degrees)) or not np.isfinite(values).all():
        return None
    return [float(rate) for rate in rates], [int(degree) for degree in degrees], values


def _given_law(law):
    """A law of terms given by hand: {rate: coefficients by degree}, each a number, an array or a function of the masses."""
    if not isinstance(law, dict) or not law:
        raise ValueError("deblais: a penalty law is a dictionary {rate: coefficients by degree, lowest first}")
    rates, degrees, coefficients = [], [], []
    for rate, row in law.items():
        row = list(row) if isinstance(row, (tuple, list)) else [row]
        if not row or len(row) > 11:
            raise ValueError("deblais: each term of a penalty law takes 1 to 11 coefficients, degrees 0 to 10")
        rates.append(float(rate))
        degrees.append(len(row) - 1)
        coefficients.extend(row)
    if len(rates) > 8 or not np.isfinite(rates).all():
        raise ValueError("deblais: a penalty law takes 8 terms at most, of finite rates")
    return rates, degrees, coefficients


def _penalty_laws(penalty, given) -> tuple:
    """The laws of terms of the penalties of the sources and of the targets, None for a side without one.

    given: None to read them from symbolic penalties, False for none, or the laws themselves,
    one for both sides or a pair.
    """
    def pair(value):
        return tuple(value) if isinstance(value, (tuple, list)) and len(value) == 2 else (value, value)

    if given is False:
        return None, None
    if given is not None:
        return tuple(None if law is None or law is False else _given_law(law) for law in pair(given))
    laws = []
    for side in pair(penalty):
        if laws and side is pair(penalty)[0]:
            laws.append(laws[0])
            continue
        backend = _expression_backend(side)[1]
        laws.append(None if backend is None else _symbolic_law(side, backend))
    return tuple(laws)


def _penalty_kernels(penalty, grad, hess) -> tuple:
    """The compiled kernels of the penalty of the sources and of the targets.

    Each of the three arguments is one object for both sides or a pair. The
    kernels returned must stay alive during the solve.
    """
    def pair(value):
        if isinstance(value, (tuple, list)):
            if len(value) != 2:
                raise ValueError("deblais: a penalty is one function, or a pair: the sources' and the targets'")
            return tuple(value)
        return value, value

    sides = tuple(zip(pair(penalty), pair(grad), pair(hess)))
    kernels = []
    for side in sides:
        if kernels and side[0] is sides[0][0] and side[1] is sides[0][1] and side[2] is sides[0][2]:
            kernels.append(kernels[0])
        elif callable(side[0]) and _expression_backend(side[0])[1] is None:
            kernels.append(_NumbaKernel(*side))
        else:
            value, slope, curvature = _penalty_sources(*side)
            # One pass over the template: the sources of the user are not searched for its marks.
            parts = dict(VALUE=value, SLOPE=slope,
                         CURVATURE=_PENALTY_DIFFERENCE if curvature is None else
                         "".join(curvature if piece == "HESS" else piece
                                 for piece in re.split("(HESS)", _PENALTY_CURVATURE)))
            code = re.sub("VALUE|SLOPE|CURVATURE", lambda found: parts[found[0]], _PENALTY_TEMPLATE)
            compiler = _compiler_context(os.environ.get("CXX", "c++"), code)
            cache = _cache_dir()
            with _locked_cache(cache, exclusive=False):
                kernels.append(_load(0, code, compiler, cache, "deblais_penalty"))
    return tuple(kernels)


def _symbolic_source(cost, dim: int) -> str:
    name, backend = _expression_backend(cost)
    if backend is None:
        raise ValueError("deblais: cost must be a scalar SymPy or Symox expression or a C++ lambda string")

    if getattr(cost, "is_scalar", True) is False or cost.is_real is False:
        raise ValueError("deblais: the symbolic cost must be a real scalar")
    for symbol in cost.free_symbols:
        coord = re.fullmatch(r"[xy]\[(0|[1-9][0-9]*)\]", str(symbol))
        if not symbol.is_Symbol or coord is None or int(coord[1]) >= dim:
            raise ValueError(f"deblais: unexpected cost symbol {symbol!s} for dimension {dim}. "
                             "Use deblais.symbols(dim) and substitute any other parameters.")

    # SymPy's Mod follows the divisor's sign, including for nonintegral coordinates.
    # Its C++ printer otherwise emits fmod or the integer-only % operator.
    prelude = ""
    if name == "sympy" and cost.has(backend.Mod):
        from sympy.printing.cxx import CXX17CodePrinter

        class ModPrinter(CXX17CodePrinter):
            def _print_Mod(self, expr):
                a, b = map(self._print, expr.args)
                return f"deblais_floor_mod({a}, {b})"

        code = ModPrinter().doprint(cost, assign_to="result")
        prelude = """const auto deblais_floor_mod = [](double a, double b) {
    const double r = std::fmod(a, b);
    if (r == 0) return std::copysign(0.0, b);
    return std::signbit(r) == std::signbit(b) ? r : r + b;
};
"""
    else:
        code = backend.cxxcode(cost, assign_to="result", standard="c++17")
    # Assignment mode places declarations for named constants before the assignment.
    body = prelude + "double result;\n" + code + "\nreturn result;"
    # Both printers can mix integer literals and double coordinates in Min/Max.
    body = body.replace("std::min(", "std::min<double>(").replace("std::max(", "std::max<double>(")
    return "[](const double* x, const double* y) {\n" + body + "\n}"


def _cache_dir() -> Path:
    return (Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "deblais" / "jit").absolute()


@contextmanager
def _locked_cache(cache: Path, *, exclusive: bool):
    if not sys.platform.startswith("linux"):
        raise RuntimeError("deblais: JIT compilation currently supports Linux")
    import fcntl

    # Lock the directory itself; its inode stays in place across purges.
    cache.mkdir(parents=True, mode=0o700, exist_ok=True)
    fd = os.open(cache, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        os.close(fd)


def clear_jit_cache() -> int:
    """Clear this process's JIT cache and remove compiled kernels from the active disk cache.

    Return the number of compiled libraries removed. Running solves and kernels
    already loaded by other processes remain usable. A purge waits for concurrent
    loads and compilations in the same cache directory. Each evicted or cleared
    kernel releases its loader reference after its last active solve finishes.
    """
    cache = _cache_dir()
    with _locked_cache(cache, exclusive=True):
        _load.cache_clear()
        removed = 0
        for path in cache.iterdir():
            if re.fullmatch(r"[0-9a-f]{64}(?:\.lock|(?:\.[0-9]+)?\.so)", path.name) and not path.is_dir():
                path.unlink()
                removed += path.suffix == ".so"
        return removed


class _Kernel:
    """Own one loader reference until both the cache and active solves release the kernel."""

    def __init__(self, path: Path, symbol: str = "deblais_cost_row"):
        # Match dlopen and dlclose explicitly: dropping a ctypes.CDLL leaves its handle open.
        import _ctypes

        handle = _ctypes.dlopen(str(path), os.RTLD_LOCAL | os.RTLD_NOW)
        release = weakref.finalize(self, _ctypes.dlclose, handle)
        release.atexit = False  # live kernels can still be in use during interpreter shutdown
        try:
            self.address = _ctypes.dlsym(handle, symbol)
        except OSError:
            release()
            raise


_INCLUDE_VARS = ("CPATH", "CPLUS_INCLUDE_PATH")


def _compiler_context(cxx: str, source: str):
    """Resolve the compiler and its search paths before the in-memory cache lookup."""
    command = shlex.split(cxx)
    executable = shutil.which(command[0]) if command else None
    if not executable:
        raise RuntimeError(f"deblais: C++17 compiler {cxx!r} not found (set CXX)")
    command[0] = os.path.abspath(executable)
    # Compiler arguments (e.g. -include pricing.hpp) and preprocessor
    # directives in the user source may resolve paths from the current directory.
    includes = tuple((name, os.environ[name]) for name in _INCLUDE_VARS if name in os.environ)
    relative_search = any(not os.path.isabs(p) for _, search in includes if search for p in search.split(os.pathsep))
    cwd = os.getcwd() if len(command) > 1 or "#" in source or relative_search else None
    return tuple(command), os.stat(executable).st_mtime_ns, cwd, includes


@functools.lru_cache(maxsize=64)
def _load(dim: int, source: str, compiler, cache: Path, symbol: str = "deblais_cost_row"):
    # The kernel uses only a C ABI with double pointers and a block length.
    # It can be reused across Python processes and deblais wheels.
    # A penalty (symbol deblais_penalty) gives the whole code of its kernel as its source.
    import fcntl

    command, modified_ns, cwd, includes = compiler
    cost = symbol == "deblais_cost_row"
    code = _TEMPLATE.replace("DIMENSION", str(dim)).replace("LAMBDA", source) if cost else source
    flags = ["-std=c++17", "-O3", "-shared", "-fPIC"]
    identity = [code, command, flags, modified_ns, platform.machine(), sys.platform]
    if cwd is not None or includes:
        identity.extend((cwd, includes))
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    with (cache / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Keep older disk caches readable. Each new generation gets a distinct
        # loader pathname while an unlinked, previously loaded inode is alive.
        library = next(cache.glob(key + ".[0-9]*.so"), cache / (key + ".so"))
        if library.exists():
            try:
                return _Kernel(library, symbol)
            except OSError:
                # A truncated binary or a cache copied from another system.
                library.unlink()
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            output = Path(tmp) / "kernel.so"
            # Compile in the environment used to name the artifact, even if a
            # second caller has since switched projects or changed include paths.
            env = os.environ.copy()
            for name in _INCLUDE_VARS:
                env.pop(name, None)
            env.update(includes)
            build = subprocess.run([*command, *flags, "-x", "c++", "-", "-o", str(output)],
                                   input=code, capture_output=True, text=True, cwd=cwd, env=env)
            if build.returncode:
                raise ValueError(f"deblais: C++ {'cost' if cost else 'penalty'} compilation failed\n{build.stderr}")
            library = cache / f"{key}.{output.stat().st_ino}.so"
            os.replace(output, library)
        return _Kernel(library, symbol)


def solve_jit(x, y, a=None, b=None, *, cost=None, cost_grad=None, m=None, unbalanced=None,
              unbalanced_type: str = "TV", threads: int = 0,
              flows: str = "auto", potentials: bool = True, mass_tolerance: float = 1e-6) -> Plan:
    """Solve using a native C++17 cost specialized for the input point dimension.

    Pass a scalar expression built from `deblais.symbols`. For example,
    with ``u, v = deblais.symbols(2)``, use ``cost=4*(u[0]-v[0])**2 + (u[1]-v[1])**2``.
    A trusted C++ lambda string is also accepted. Its arguments are pointers
    to the two points and ``D`` is their compile-time dimension.
    The default cost is squared Euclidean distance. The matrix-free network
    simplex supports dimensions beyond ``deblais.max_dim``. It scans every
    pair for a cost bound, then evaluates blocks on demand during pricing.

    The lambda must be deterministic and thread-safe. Each price must be
    finite with absolute value at most ``np.finfo(float).max / (4 * (n + m))``.
    Its source runs as native code in the calling process. Linux and a C++17
    compiler (``CXX``, default ``c++``) are required. Compiled kernels are
    cached under ``$XDG_CACHE_HOME/deblais/jit`` (default ``~/.cache/deblais/jit``).
    Marginals and return values follow `solve`. PyTorch supports coordinate
    gradients for the default squared cost and for symbolic costs. Symbolic
    derivatives use tensor operations only on the returned plan's arcs;
    they do not build a dense cost matrix or change the native forward value.
    Second and higher coordinate derivatives hold the returned shipments fixed.
    They describe the objective locally while the same plan stays optimal.

    :param cost_grad: optional derivative callable for a custom cost, required
        for coordinate gradients of a C++ lambda string. It receives two
        float64 tensors of shape ``(arcs, dimension)`` on the result device,
        and returns ``(gradient_source, gradient_target)`` of the unit cost
        with the same shapes and device. Use differentiable PyTorch operations
        to support higher derivatives. It may also override symbolic
        differentiation for an operation unavailable in the tensor evaluator.
        The callback runs during backward, only on occupied arcs. Finite
        coordinate derivatives are required. At nonsmooth points the symbolic
        path uses PyTorch's derivative conventions (not distributional derivatives).

    Mass gradients remain available for all costs when potentials are enabled.

    ``m`` selects fixed-mass partial transport as in ``solve_matrix``:
    marginal masses are capacities, are not normalized, and the total shipped
    mass is ``m`` up to floating-point rounding. A request at the smaller
    marginal total is snapped within summation roundoff, as in ``solve_matrix``.
    The two reservoirs
    are internal; the custom kernel only sees real input points.
    ``unbalanced`` selects unbalanced transport with a total variation penalty,
    as in `solve_matrix`: the cost must then be nonnegative. ``unbalanced_type``
    takes ``"TV"`` only: the Kullback-Leibler and quadratic penalties are for
    the costs of `solve`.
    """
    settings = _matrix_settings(a, b, flows, threads, potentials, mass_tolerance, m, unbalanced, unbalanced_type)
    shapes, clouds, masses = _input_views(x, y, a, b, jit=True)
    (n, dim), (cols, _) = shapes
    source = _SQUARED
    variation = None
    if cost_grad is not None and (cost is None or not callable(cost_grad)):
        raise ValueError("deblais: cost_grad must be a callable supplied with a custom cost")
    if cost is not None:
        source = cost if isinstance(cost, str) else _symbolic_source(cost, dim)
        if not source.strip():
            raise ValueError("deblais: cost must be a nonempty C++ lambda string")
        if any(_is_torch(v) and v.requires_grad for v in (x, y)):
            if isinstance(cost, str) and cost_grad is None:
                raise ValueError("deblais: coordinate gradients for a C++ cost need cost_grad=callable")
            from ._torch_jit import coordinate_variation, symbolic_cost

            evaluator = None if cost_grad is not None else symbolic_cost(cost)
            variation = coordinate_variation(evaluator, cost_grad)
    compiler = _compiler_context(os.environ.get("CXX", "c++"), source)
    px, py, ma, mb = _float_inputs(shapes, clouds, masses)
    cache = _cache_dir()
    with _locked_cache(cache, exclusive=False):
        kernel = _load(dim, source, compiler, cache)
    r = _core.solve_jit(px, py, ma, mb, dim, kernel.address, settings)
    return _plan(r, x, y, a, b, (n, cols), py, 2.0 if cost is None else None, (ma, mb),
                 transported_mass=m, coordinate_variation=variation, unbalanced=unbalanced)
