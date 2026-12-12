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
import time
import types
import weakref

import numpy as np

from . import _core
from ._api import (
    Plan,
    _float_inputs,
    _input_views,
    _is_torch,
    _matrix_settings,
    _option_scalar,
    _penalty_function,
    _penalty_type,
    _plan,
    _solver_settings,
)


_SQUARED = """[](const double* x, const double* y) {
    double sum = 0;
    for (int d = 0; d < D; ++d) {
        const double delta = x[d] - y[d];
        sum += delta * delta;
    }
    return sum;
}"""

_HELPERS = """// What the printer of symbolic expressions calls: a power by products, the modulo of the divisor's sign.
static inline double deblais_power(double x, int n) noexcept {
    double result = 1;
    for (unsigned k = n < 0 ? 0u - static_cast<unsigned>(n) : static_cast<unsigned>(n); k; k >>= 1, x *= x)
        if (k & 1) result *= x;
    return n < 0 ? 1 / result : result;
}
static inline double deblais_floor_mod(double a, double b) noexcept {
    const double r = std::fmod(a, b);
    if (r == 0) return std::copysign(0.0, b);
    return std::signbit(r) == std::signbit(b) ? r : r + b;
}
"""

_TEMPLATE = """#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
static constexpr int D = DIMENSION;
HELPERSextern "C" void deblais_cost_row(const double* x, const double* y, int count, double* out) noexcept {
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
HELPERS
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
# point) is read over a wider one, a millionth of a at most, on the right of r past zero. A mass
# so small that the step is no number any more is read as zero is. A step that holds a corner of
# the slope, or the end of a line, would mix the two pieces of the divergence: the bend is read
# on the piece of r, as a second derivative would give it.
_PENALTY_DIFFERENCE = """        if (1e-5 * r > 0) {
            double h = 1e-5 * r, from = r - h, up = slope(r + h, a), down = slope(from, a);
            while (!(std::abs(up - down) > 1e-10 * (std::abs(up) + std::abs(down))) && h < 1e-6 * a) {
                h = std::min(100 * h, 1e-6 * a);
                from = r > h ? r - h : r;
                up = slope(r + h, a);
                down = r > h ? slope(from, a) : out[1];
            }
            out[2] = (up - down) / (r + h - from);
            if (r > 2 * h) {
                // A corner of the slope, or an end of a line, inside the step: the difference
                // mixes two pieces. Each half of the step is compared with the step beyond it,
                // and the half that agrees with its neighbour is on the piece of r.
                const double before = (down - slope(r - 2 * h, a)) / h, left = (out[1] - down) / h;
                const double right = (up - out[1]) / h, after = (slope(r + 2 * h, a) - up) / h;
                const double apart[2] = {std::abs(left - before), std::abs(right - after)};
                const double small = 1e-3 * std::abs(out[2]);
                if (apart[0] + apart[1] < HUGE_VAL && !(apart[0] <= small && apart[1] <= small)) {
                    const double near = apart[0] <= apart[1] ? left : right;
                    // Neither half agrees: the corner is at r itself.
                    out[2] = std::min(apart[0], apart[1]) <= std::abs(near) / 2 ? near : std::max(before, after);
                }
            }
        } else {
            const double h = std::max(1e-6 * a, 2.3e-308);  // a step that is a number, whatever the mass
            out[2] = (slope(r + h, a) - out[1]) / h;
        }"""

_TEMPLATE = _TEMPLATE.replace("HELPERS", _HELPERS)
_PENALTY_TEMPLATE = _PENALTY_TEMPLATE.replace("HELPERS\n", _HELPERS)


_SYMOX = (0, 1, 2)  # the oldest symox that prints, solves and expands what is asked of it here
_NO_SYMPY = (
    "deblais: SymPy is not read any more. Expressions are built with symox, which has the API of SymPy: "
    "deblais.symbols and deblais.penalty_symbols give its symbols, and 'import symox' its functions"
)


def _checked(symox):
    """symox, once its version is known to be one that deblais can use."""
    if getattr(symox, "_deblais_checked", False):
        return symox
    found = tuple(int(part) for part in re.findall(r"[0-9]+", getattr(symox, "__version__", "0"))[:3])
    if found < _SYMOX:
        raise ImportError(
            "deblais: symbolic expressions need symox {} or newer, and this one is {}. Update it with: "
            "python -m pip install -U symox".format(".".join(map(str, _SYMOX)), symox.__version__)
        )
    try:
        symox._deblais_checked = True
    except AttributeError:
        pass
    return symox


def _backend(name, what: str):
    """symox, the library of the symbolic expressions; `name` is what a caller asked for, None for nothing."""
    if name == "sympy":
        raise ValueError(_NO_SYMPY)
    if name not in (None, "symox"):
        raise ValueError("deblais: backend, when given, must be 'symox'")
    try:
        return _checked(importlib.import_module("symox"))
    except ModuleNotFoundError as error:
        if error.name != "symox":
            raise
        raise ImportError(
            f"deblais.{what} needs 'symox', which builds the symbolic expressions of deblais. "
            "Install it with: python -m pip install symox"
        ) from error


def symbols(dim: int, backend: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return source and target coordinate vectors for a symbolic JIT cost.

    Each vector is a NumPy object array of shape ``(dim,)`` containing real
    symbols of `symox <https://pypi.org/project/symox/>`_, a symbolic
    library with the API of SymPy: install it to use this function. Pass a
    scalar expression of these symbols directly to `solve_jit`, for example
    ``cost=((u - v)**2).sum()`` after ``u, v = deblais.symbols(2)``; the
    functions come from ``import symox``. ``backend`` is kept for older
    code: it takes ``"symox"`` only.
    """
    dim = _option_scalar(dim)
    if isinstance(dim, (bool, np.bool_)) or not 1 <= operator.index(dim) <= np.iinfo(np.intc).max:
        raise ValueError("deblais: dim must fit in a positive C++ int")
    symbolic = _backend(backend, "symbols")

    def coordinates(name):
        return np.array([symbolic.Symbol(f"{name}[{i}]", real=True) for i in range(dim)], dtype=object)

    return coordinates("x"), coordinates("y")


def penalty_symbols(backend: str | None = None) -> tuple:
    """Return the symbols ``(r, a)`` of a symbolic penalty of unbalanced transport.

    ``r`` is the marginal of the plan at a point and ``a`` the mass given
    there, both positive symbols of `symox <https://pypi.org/project/symox/>`_.
    Pass an expression of them as ``penalty`` to `solve`, for example
    ``penalty=(symox.sqrt(r) - symox.sqrt(a))**2`` after
    ``r, a = deblais.penalty_symbols()``. ``backend`` is kept for older
    code: it takes ``"symox"`` only.
    """
    symbolic = _backend(backend, "penalty_symbols")
    return symbolic.Symbol("r", positive=True), symbolic.Symbol("a", positive=True)


def _expression_backend(expression):
    """symox when the object is one of its expressions, None when it is no symbolic expression."""
    # An expression's library is already loaded.
    symbolic = sys.modules.get("symox")
    if symbolic is not None and isinstance(expression, symbolic.Expr):
        return _checked(symbolic)
    if type(expression).__module__.partition(".")[0] == "sympy":
        raise ValueError(_NO_SYMPY)
    return None


@functools.lru_cache(maxsize=1)
def _printer():
    """The C++ printer of symox, with the powers and the modulo that the kernels want.

    A power whose exponent is a small integer, or a half or a quarter of one, is products of the
    base or of its square roots: std::pow costs ten times as much. A third of an integer goes by
    the cube root when the base is known to be positive, where both agree. The modulo follows the sign
    of the divisor, as the expression does, where std::fmod follows the dividend.
    """
    from symox.printing.cxx import CXX17CodePrinter

    class Printer(CXX17CodePrinter):
        def _print_Pow(self, expr):
            base, power = expr.base, expr.exp
            if (
                power.is_Rational
                and power.q in (1, 2, 3, 4)
                and 0 < abs(power.p) <= 16
                and (power.p, power.q) != (1, 1)
                and (power.q != 3 or base.is_positive)
            ):
                root = self._print(base)
                root = {1: "({})", 2: "std::sqrt({})", 3: "std::cbrt({})", 4: "std::sqrt(std::sqrt({}))"}[
                    power.q
                ].format(root)
                return root if power.p == 1 else f"deblais_power({root}, {power.p})"
            return super()._print_Pow(expr)

        def _print_Mod(self, expr):
            return "deblais_floor_mod({}, {})".format(*map(self._print, expr.args))

    return Printer


def _statements(expression) -> str:
    """The C++ statements that leave the value of a symbolic expression in `result`."""
    # Assignment mode places declarations for named constants before the assignment.
    body = "double result;\n" + _printer()().doprint(expression, assign_to="result") + "\nreturn result;"
    # The printer can mix integer literals and doubles in Min/Max.
    return body.replace("std::min(", "std::min<double>(").replace("std::max(", "std::max<double>(")


def _penalty_lambda(expression) -> str:
    """A C++ lambda of (r, a) that evaluates a symbolic expression of the penalty symbols."""
    return "[](double r, double a) {\n(void)r; (void)a;\n" + _statements(expression) + "\n}"


_SIMPLIFY_SECONDS = 2.0  # a derivative that takes longer to simplify is printed as it is


def _same_values(one, other, marginal, mass) -> bool:
    """Whether two expressions of the penalty symbols agree where a penalty is read."""

    def value(expression, at):
        try:
            found = complex(expression.subs(at).evalf())
        except Exception:
            return None
        return found if found == found and abs(found) < float("inf") else None

    seen = 0
    for given in (0.3, 1.0, 2.5):
        for part in (0.02, 0.4, 1.0, 1.7, 6.0):
            at = {marginal: given * part, mass: given}
            x, y = value(one, at), value(other, at)
            if x is None and y is None:
                continue
            if x is None or y is None or abs(x - y) > 1e-11 * (1 + abs(x)):
                return False
            seen += 1
    return seen >= 8


def _simpler(expression, backend, marginal, mass):
    """A derivative of a penalty in fewer operations, when symox finds one that has its values.

    The derivative of an expression comes out as the rules of differentiation leave it: that of
    Jensen-Shannon's slope has seven divisions, for a / (r (a + r)). The simpler form is checked at
    fifteen points before it is taken, and an expression in pieces is left as it is.
    """
    if any(
        expression.has(getattr(backend, name))
        for name in ("Piecewise", "Abs", "sign", "Min", "Max", "Heaviside", "floor", "ceiling", "Mod")
        if hasattr(backend, name)
    ):
        return expression
    try:
        with _time_limit(_SIMPLIFY_SECONDS):
            found = backend.simplify(expression)
            if backend.count_ops(found) < backend.count_ops(expression) and _same_values(
                expression, found, marginal, mass
            ):
                return found
    except Exception:  # too long, or a function that the simplifier does not know
        pass
    return expression


_SOURCES = {}  # the C++ of the symbolic penalties already printed, by expression
_SOURCES_KEPT = 64


def _kept(cache: dict, kept: int, key, make):
    """make(), remembered under a key: the oldest of `kept` goes; a key without a hash is not remembered."""
    try:
        return cache[key]
    except KeyError:
        value = make()
        while len(cache) >= kept:
            cache.pop(next(iter(cache)), None)
        cache[key] = value
        return value
    except TypeError:
        return make()


def _symbolic_penalty(penalty, backend) -> tuple:
    """The C++ lambdas of a symbolic penalty, of its derivative in r and of its second one."""
    if getattr(penalty, "is_scalar", True) is False or penalty.is_real is False:
        raise ValueError("deblais: the symbolic penalty must be a real scalar")
    marginal = mass = None
    for symbol in penalty.free_symbols:
        if not symbol.is_Symbol or str(symbol) not in ("r", "a"):
            raise ValueError(
                f"deblais: unexpected penalty symbol {symbol!s}. "
                "Use deblais.penalty_symbols() and substitute any other parameters."
            )
        if str(symbol) == "r":
            marginal = symbol
        else:
            mass = symbol
    if marginal is None:
        raise ValueError("deblais: the penalty must depend on the marginal r of deblais.penalty_symbols()")
    if mass is None:
        mass = backend.Symbol("a", positive=True)
    derived = backend.diff(penalty, marginal)
    slope = _simpler(derived, backend, marginal, mass)
    curvature = backend.diff(derived, marginal)
    forms = [_simpler(curvature, backend, marginal, mass)]
    if slope is not derived:  # the derivative of the simpler slope may be simpler still
        other = backend.diff(slope, marginal)
        if _same_values(curvature, other, marginal, mass):
            forms.append(_simpler(other, backend, marginal, mass))
    return tuple(_penalty_lambda(e) for e in (penalty, slope, min(forms, key=backend.count_ops)))


def _penalty_sources(penalty, grad, hess) -> tuple:
    """The C++ lambdas of a penalty, of its derivative in r and of its second one (or None)."""
    backend = _expression_backend(penalty)
    if backend is not None:
        if grad is not None or hess is not None:
            raise ValueError(
                "deblais: a symbolic penalty is differentiated symbolically: " "leave penalty_grad and penalty_hess out"
            )
        # Derived, simplified and printed once: it costs as much as a small solve.
        return _kept(_SOURCES, _SOURCES_KEPT, penalty, lambda: _symbolic_penalty(penalty, backend))
    if not isinstance(penalty, str):
        raise ValueError(
            "deblais: the function of a divergence must be a symox expression of deblais.penalty_symbols(), "
            "a C++ lambda string, or a Python function compiled by Numba"
        )
    if not isinstance(grad, str):
        raise ValueError("deblais: a divergence in C++ needs grad, the C++ lambda of its derivative in r")
    if hess is not None and not isinstance(hess, str):
        raise ValueError("deblais: hess must be a C++ lambda string, as the function of the divergence")
    for source in (penalty, grad, hess):
        if source is not None and not source.strip():
            raise ValueError("deblais: a C++ penalty lambda must be nonempty")
    return penalty, grad, hess


_NUMBA = {}  # the kernels of the Python penalties already compiled, by function and by what it reads outside
_NUMBA_KEPT = 64


def _function_key(function):
    """What a Python function computes from, for the memory of the compiled kernels.

    Numba reads the variables outside a function when it compiles it. So a kernel is kept for a
    function and for the values it reads from its closure and its module: a parameter that
    changed makes another kernel, as a compilation at each solve did. A function compiled by its
    author (numba.njit) is kept as Numba keeps it, with what it read when it was compiled. Raises
    TypeError for what has no hash: that penalty is compiled at each solve.
    """
    if not isinstance(function, types.FunctionType):
        hash(function)
        return function
    read = (
        *(cell.cell_contents for cell in function.__closure__ or ()),
        *(function.__defaults__ or ()),
        *(function.__globals__.get(name, None) for name in function.__code__.co_names),
    )
    hash(read)
    return function, read


class _NumbaKernel:
    """A penalty made of Python functions, compiled by Numba to the C function of a kernel."""

    @classmethod
    def of(cls, value, grad, hess):
        """The kernel of these functions, compiled once."""
        try:
            key = tuple(None if function is None else _function_key(function) for function in (value, grad, hess))
        except (TypeError, ValueError):  # an array read from outside, say, or a cell not filled yet
            return cls(value, grad, hess)
        return _kept(_NUMBA, _NUMBA_KEPT, key, lambda: cls(value, grad, hess))

    def __init__(self, value, grad, hess):
        try:
            import numba
        except ModuleNotFoundError as error:
            if error.name != "numba":
                raise
            raise ImportError(
                "deblais: a penalty given as Python functions needs 'numba'. Install it with: "
                "python -m pip install numba, or give a symbolic expression or C++ lambdas"
            ) from error
        if not callable(grad):
            raise ValueError("deblais: a divergence in Python needs grad, the function of its derivative in r")
        if hess is not None and not callable(hess):
            raise ValueError("deblais: hess must be a Python function, as the function of the divergence")

        def compiled(function):
            # The model of NumPy: a division by zero gives an infinity, not an exception.
            return (
                function
                if isinstance(function, numba.core.dispatcher.Dispatcher)
                else numba.njit(error_model="numpy")(function)
            )

        f, g = compiled(value), compiled(grad)
        signature = numba.types.void(
            numba.types.float64, numba.types.float64, numba.types.CPointer(numba.types.float64)
        )
        if hess is not None:
            h = compiled(hess)

            def kernel(r, a, out):
                out[0] = f(r, a)
                out[1] = g(r, a)
                out[2] = h(r, a)

        else:
            unbounded = float("inf")

            def kernel(r, a, out):
                out[0] = f(r, a)
                out[1] = g(r, a)
                if 1e-5 * r > 0:
                    step = 1e-5 * r
                    low = r - step
                    up, down = g(r + step, a), g(low, a)
                    while not abs(up - down) > 1e-10 * (abs(up) + abs(down)) and step < 1e-6 * a:
                        step = min(100 * step, 1e-6 * a)
                        low = r - step if r > step else r
                        up = g(r + step, a)
                        down = g(low, a) if r > step else out[1]
                    out[2] = (up - down) / (r + step - low)
                    if r > 2 * step:  # a corner or the end of a line inside the step: the bend of the piece of r
                        before, left = (down - g(r - 2 * step, a)) / step, (out[1] - down) / step
                        right, after = (up - out[1]) / step, (g(r + 2 * step, a) - up) / step
                        apart_left, apart_right = abs(left - before), abs(right - after)
                        small = 1e-3 * abs(out[2])
                        if apart_left + apart_right < unbounded and not (apart_left <= small and apart_right <= small):
                            near = left if apart_left <= apart_right else right
                            out[2] = near if min(apart_left, apart_right) <= abs(near) / 2 else max(before, after)
                else:
                    step = max(1e-6 * a, 2.3e-308)  # a step that is a number, whatever the mass
                    out[2] = (g(r + step, a) - out[1]) / step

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
    # An alarm that was already set goes on: the block ends no later than it would have rung, and
    # it rings then, less the time spent here.
    started = time.monotonic()
    pending = signal.setitimer(signal.ITIMER_REAL, seconds)
    if 0 < pending[0] < seconds:
        signal.setitimer(signal.ITIMER_REAL, pending[0])
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, signal.SIG_DFL if before is None else before)
        if pending[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, max(pending[0] - (time.monotonic() - started), 1e-6), pending[1])


_LAW_SECONDS = 10.0  # the search of a law of terms gives up after this long: a second is its usual time
_LAWS = {}  # the laws already searched, by expression: the search costs more than many a solve
_LAWS_KEPT = 64


def _symbolic_law(penalty):
    """The law of terms of a symbolic penalty, or None when it has none that could be shown.

    The marginal that the penalty asks for at the price q solves D'(r | a) + q = 0, up to the
    price where it lets go of all the mass. When that marginal is a sum of polynomials of q times
    exponentials of q whose rates are numbers, the solver follows it exactly instead of
    approaching the penalty by quadratic ones. Returns
    (rates, degrees, coefficients), the coefficients being functions of the masses, one for
    each term and degree, lowest degree first.
    """
    try:
        return _LAWS[penalty]
    except (KeyError, TypeError):  # not searched yet, or an expression that has no hash
        pass
    try:
        with _time_limit(_LAW_SECONDS):
            law = _law_of_terms(penalty)
    except TimeoutError:  # too long a search this time, on a machine that may be busy: not remembered
        return None
    except Exception:  # no closed form, or a function that the solver does not know
        law = None
    try:
        while len(_LAWS) >= _LAWS_KEPT:
            _LAWS.pop(next(iter(_LAWS)), None)
        _LAWS[penalty] = law
    except TypeError:
        pass
    return law


class _InversePower:
    """The marginal a (1 + scale q)^(-power), power 1 or 2: no sum of terms, and four exponentials that follow it from near."""

    __slots__ = ("power", "scale")

    def __init__(self, power, scale):
        self.power, self.scale = int(power), float(scale)


def _inverse_power(backend, held, slope, marginal, mass, price):
    """The marginal `held` as a (1 + scale q)^(-power), or None when it is no such thing.

    The entropy of Burg, a log(a/r) + r - a, holds a / (1 + q); the squared distance of
    Hellinger, (sqrt(r) - sqrt(a))^2, holds a / (1 + q)^2. Neither is a sum of terms.
    """
    try:
        poly = backend.Poly(backend.expand(backend.simplify(mass / held)), price)
        row = [poly.nth(k) for k in range(poly.degree() + 1)]
    except Exception:  # no polynomial of the price
        return None
    if len(row) not in (2, 3) or any(c.free_symbols for c in row) or row[0] != 1:
        return None
    if len(row) == 3 and backend.simplify(row[1] ** 2 - 4 * row[2]) != 0:
        return None
    power, scale = len(row) - 1, float(row[1]) / (len(row) - 1)
    if not (scale > 0 and np.isfinite(scale)):
        return None
    # Checked as a law of terms is, where the marginal is one: 1 + scale q positive.
    for given in (0.3, 1.0, 2.5):
        for at in (-0.6 / scale, -0.2 / scale, 0.05 / scale, 0.4 / scale, 3.0 / scale):
            value = given / (1 + scale * at) ** power
            back = complex(slope.subs({mass: given, marginal: value}).evalf())
            if abs(back + at) > 1e-9 * (1 + abs(at)):
                return None
    return _InversePower(power, scale)


def _law_of_terms(penalty):
    """The search of _symbolic_law, which bounds its time and takes any failure for a penalty without a law."""
    backend = _expression_backend(penalty)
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
    near = _inverse_power(backend, found[0], slope, marginal, mass, price)
    if near is not None:
        return near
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
    """The law of one side for the binding: (rates, degrees, coefficients of each point, approximate)."""
    if law is None:
        return None
    masses = np.asarray(masses, dtype=np.float64)
    if isinstance(law, _InversePower):
        from . import _core

        return _core.inverse_power_law(law.power, law.scale, np.ascontiguousarray(masses))
    rates, degrees, coefficients, *approximate = law
    held = masses > 0
    safe = np.where(held, masses, 1.0)
    with np.errstate(all="ignore"):
        columns = [
            np.where(
                held, np.broadcast_to(np.asarray(c(safe) if callable(c) else c, dtype=np.float64), masses.shape), 0.0
            )
            for c in coefficients
        ]
    values = np.ascontiguousarray(np.stack(columns, axis=1))
    if values.shape != (masses.size, sum(degrees) + len(degrees)) or not np.isfinite(values).all():
        return None
    return (
        [float(rate) for rate in rates],
        [int(degree) for degree in degrees],
        values,
        bool(approximate and approximate[0]),
    )


def _given_law(law):
    """A law of terms given by hand: {rate: coefficients by degree}, each a number, an array or a function of the masses.

    The key "approximate", when true, says that the law follows the one of the penalty from near
    only: it is then the start of the tangent problems, and no more.
    """
    if not isinstance(law, dict) or not law:
        raise ValueError("deblais: a penalty law is a dictionary {rate: coefficients by degree, lowest first}")
    approximate = bool(law.get("approximate", False))
    law = {rate: row for rate, row in law.items() if not (isinstance(rate, str) and rate == "approximate")}
    if not law or any(isinstance(rate, str) for rate in law):
        raise ValueError('deblais: the keys of a penalty law are its rates, and "approximate" at most beside them')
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
    return rates, degrees, coefficients, approximate


class _NativePenalty:
    """A penalty of the package, "TV", "KL" or "L2", as the function of one side: for a plan whose sides differ.

    It stands where a compiled kernel does, with the function of the core in place of a compiled one.
    """

    _LAWS = {"KL": {-1.0: [lambda a: a]}, "L2": {0.0: [lambda a: a, -1.0]}}  # a exp(-q), and a - q

    def __init__(self, name: str):
        from . import _core

        self.name = name
        self.address = _core.penalty_kernel(name)
        self.law = _given_law(self._LAWS[name]) if name in self._LAWS else None  # the total variation has none


class _LawPenalty:
    """A divergence given by its law (ExpSumDivergence, KLMixture), as the function of one side.

    It stands where a compiled kernel does: the engine takes the law itself (address), evaluates the
    divergence from it natively and builds the marginals of the simplex from it, so it has no law of terms here.
    """

    law = None

    def __init__(self, core):
        self.address = core  # a _core.ExpSumDivergence

    def __repr__(self) -> str:
        core = self.address
        return f"ExpSumDivergence(rates={core.rates}, degrees={core.degrees}, scaled={core.scaled}, fixed={core.fixed})"


def _penalty_laws(penalty, given) -> tuple:
    """The laws of terms of the penalties of the sources and of the targets, None for a side without one.

    given, for both sides or as a pair: None to read the law of a symbolic penalty, "exponentials"
    to read it and take four exponentials for a marginal that is an inverse power (_InversePower),
    False for none, or the law itself.
    """

    def pair(value):
        return tuple(value) if isinstance(value, (tuple, list)) and len(value) == 2 else (value, value)

    def law_of(function, given):
        if given is False:
            return None
        if isinstance(given, str):
            if given != "exponentials":
                raise ValueError('deblais: the law of a penalty is a dictionary, False, or "exponentials"')
        elif given is not None:
            return _given_law(given)
        if isinstance(function, (_NativePenalty, _LawPenalty)):
            return function.law
        law = None if _expression_backend(function) is None else _symbolic_law(function)
        # Exponentials that follow a marginal from near are a start that the solver has no need
        # of (it starts from the problem seen from afar, which is faster): on request only.
        return None if isinstance(law, _InversePower) and given is None else law

    functions, givens = pair(penalty), pair(given)
    first = law_of(functions[0], givens[0])
    same = functions[1] is functions[0] and givens[1] is givens[0]
    return first, first if same else law_of(functions[1], givens[1])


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
        elif isinstance(side[0], (_NativePenalty, _LawPenalty)):
            kernels.append(side[0])
        elif _expression_backend(side[0]) is None and callable(side[0]):
            kernels.append(_NumbaKernel.of(*side))
        else:
            value, slope, curvature = _penalty_sources(*side)
            # One pass over the template: the sources of the user are not searched for its marks.
            parts = dict(
                VALUE=value,
                SLOPE=slope,
                CURVATURE=(
                    _PENALTY_DIFFERENCE
                    if curvature is None
                    else "".join(
                        curvature if piece == "HESS" else piece for piece in re.split("(HESS)", _PENALTY_CURVATURE)
                    )
                ),
            )
            code = re.sub("VALUE|SLOPE|CURVATURE", lambda found: parts[found[0]], _PENALTY_TEMPLATE)
            compiler = _compiler_context(os.environ.get("CXX", "c++"), code)
            cache = _cache_dir()
            with _locked_cache(cache, exclusive=False):
                kernels.append(_load(0, code, compiler, cache, "deblais_penalty"))
    return tuple(kernels)


_TINY = 5e-324  # a marginal read on the right of zero, for a divergence whose formula has no number at zero


class _DivergenceValues:
    """The divergence D(r | a) of one side and its derivative in a, at given points: for the gradients of a plan.

    A symbolic expression is differentiated in a symbolically; a C++ lambda or a Python function takes
    grad_a, its derivative in a, in its own form (None: the gradient of the masses of this side raises an error). A
    formula that has no number at r = 0 (r log r, say) is read on the right of zero, at the smallest
    positive double.
    """

    def __init__(self, function, grad_a, kernel):
        self.kernel = None  # a compiled kernel that writes D, and the derivative in a when there is one
        self.python = None
        self.law = None  # a divergence given by its law, which gives both
        self.has_grad_a = grad_a is not None
        if isinstance(function, _LawPenalty):
            self.native, self.law, self.has_grad_a = None, function.address, True
            return
        if isinstance(function, _NativePenalty):
            self.native = function.name
            self.has_grad_a = True
            return
        self.native = None
        backend = _expression_backend(function)
        if backend is not None:
            if grad_a is not None:
                raise ValueError("deblais: a symbolic divergence is differentiated symbolically: leave grad_a out")
            named = {str(symbol): symbol for symbol in function.free_symbols}
            marginal = named.get("r", backend.Symbol("r", positive=True))
            mass = named.get("a", backend.Symbol("a", positive=True))
            self.python = backend.lambdify((marginal, mass), [function, backend.diff(function, mass)], "numpy")
            self.has_grad_a = True
        elif callable(function):
            if grad_a is not None and not callable(grad_a):
                raise ValueError("deblais: grad_a must be a Python function, as the function of the divergence")
            self.python = lambda r, a: (
                np.array([function(u, v) for u, v in zip(r, a)], dtype=np.float64),
                None if grad_a is None else np.array([grad_a(u, v) for u, v in zip(r, a)], dtype=np.float64),
            )
        else:
            if grad_a is not None:
                if not isinstance(grad_a, str) or not grad_a.strip():
                    raise ValueError("deblais: grad_a must be a C++ lambda string, as the function of the divergence")
                zero = "[](double r, double a) { (void)r; (void)a; return 0.0; }"
                kernel = _penalty_kernels(function, grad_a, zero)[0]
            self.kernel = kernel

    def __call__(self, r, a):
        """D(r | a) and its derivative in a (None without grad_a), as arrays of doubles."""
        r, a = np.asarray(r, dtype=np.float64), np.asarray(a, dtype=np.float64)
        if self.native == "TV":
            return np.abs(r - a), None  # the derivative in a is the potential, a slope of the corner
        if self.native == "KL":
            with np.errstate(divide="ignore", invalid="ignore"):
                some = r > 0
                value = np.where(some, r * np.log(np.where(some, r, 1) / a) - r + a, a)
                return value, 1 - r / a
        if self.native == "L2":
            return (r - a) ** 2 / 2, a - r
        if self.law is not None:
            out = self.law.values(r.reshape(-1), a.reshape(-1))
            return out[:, 0].reshape(r.shape), out[:, 3].reshape(r.shape)
        with np.errstate(all="ignore"):
            value, slope = self._raw(r, a)
            missing = ~np.isfinite(value) & (r == 0)
            if slope is not None:
                missing |= ~np.isfinite(slope) & (r == 0)
            if missing.any():
                near = self._raw(np.full(int(missing.sum()), _TINY), a[missing])
                value = np.where(missing, 0.0, value)
                value[missing] = near[0]
                if slope is not None:
                    slope = np.where(missing, 0.0, slope)
                    slope[missing] = near[1]
        return value, slope

    def _raw(self, r, a):
        if self.python is not None:
            value, slope = self.python(r, a)
            value = np.broadcast_to(np.asarray(value, dtype=np.float64), r.shape).copy()
            if slope is not None:
                slope = np.broadcast_to(np.asarray(slope, dtype=np.float64), r.shape).copy()
            return value, slope
        import ctypes

        call = ctypes.CFUNCTYPE(None, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double))(
            self.kernel.address
        )
        out = (ctypes.c_double * 3)()
        value, slope = np.empty(r.shape), np.empty(r.shape)
        for k, (u, v) in enumerate(zip(r.tolist(), a.tolist())):
            call(u, v, out)
            value[k], slope[k] = out[0], out[1]
        return value, slope if self.has_grad_a else None


def _divergence_values(penalty, grad_a, kernels) -> tuple:
    """The values of the divergences of the sources and of the targets, for the gradients of a plan.

    penalty and grad_a are each one object for both sides or a pair, as in _penalty_kernels; kernels are
    the compiled kernels of the solve.
    """

    def pair(value):
        return tuple(value) if isinstance(value, (tuple, list)) else (value, value)

    sides = tuple(zip(pair(penalty), pair(grad_a)))
    first = _DivergenceValues(*sides[0], kernels[0])
    same = sides[1][0] is sides[0][0] and sides[1][1] is sides[0][1]
    return first, first if same else _DivergenceValues(*sides[1], kernels[1])


def _symbolic_source(cost, dim: int) -> str:
    if _expression_backend(cost) is None:
        raise ValueError("deblais: cost must be a scalar symox expression or a C++ lambda string")

    if getattr(cost, "is_scalar", True) is False or cost.is_real is False:
        raise ValueError("deblais: the symbolic cost must be a real scalar")
    for symbol in cost.free_symbols:
        coord = re.fullmatch(r"[xy]\[(0|[1-9][0-9]*)\]", str(symbol))
        if not symbol.is_Symbol or coord is None or int(coord[1]) >= dim:
            raise ValueError(
                f"deblais: unexpected cost symbol {symbol!s} for dimension {dim}. "
                "Use deblais.symbols(dim) and substitute any other parameters."
            )
    return "[](const double* x, const double* y) {\n" + _statements(cost) + "\n}"


_ANALYSES = {}  # what is proven of the symbolic costs already read, by expression and dimension
_ANALYSES_KEPT = 64


def _analysis(cost, dim: int):
    from ._cost_analysis import analyze

    def make():
        x, y = symbols(dim)
        return analyze(cost, dim, list(x), list(y), _expression_backend(cost))

    return _kept(_ANALYSES, _ANALYSES_KEPT, (cost, dim), make)


def analyze_cost(cost, dim: int):
    """Report what deblais proves of a symbolic cost, and how its solves will search.

    ``cost`` is a scalar expression of ``x, y = deblais.symbols(dim)``, as `solve_jit`
    takes it. A cost of the gaps x - y alone that grows with each |x_k - y_k|
    (|x - y|^p, Manhattan and Minkowski distances, weighted ones, a truncated
    or a logarithmic distance, ...) is least over a box of targets at its point
    nearest to the source: every solve, balanced, partial or unbalanced, then
    leaves out whole boxes, as for the costs |x - y|^p of two clouds. Any other
    cost is priced pair by pair at each full pricing pass, which is exact too,
    but takes time in the product of the sizes of the clouds. ``print`` the result for a readable
    report; where the proof stops, it names the subexpression and why. A C++
    lambda is not read: it is always priced pair by pair.

    The proof is a reading of the expression tree by composition rules: a cost
    it does not prove may still grow with the gaps, written differently (a
    product expanded, a function it has no rule for).
    """
    dim = _option_scalar(dim)
    if isinstance(dim, (bool, np.bool_)) or not 1 <= operator.index(dim) <= np.iinfo(np.intc).max:
        raise ValueError("deblais: dim must fit in a positive C++ int")
    dim = operator.index(dim)
    if isinstance(cost, str):
        raise ValueError(
            "deblais: a C++ lambda is not read, its solves price every pair; write the cost with "
            "deblais.symbols(dim) to have it analyzed"
        )
    _symbolic_source(cost, dim)
    return _analysis(cost, dim)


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
        _NUMBA.clear()
        _SOURCES.clear()
        _ANALYSES.clear()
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
    # No errno from the functions of <cmath>: nobody reads it, and a square root is then one
    # instruction, which a row of costs can take four at a time. The values are the same.
    flags = ["-std=c++17", "-O3", "-fno-math-errno", "-shared", "-fPIC"]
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
            build = subprocess.run(
                [*command, *flags, "-x", "c++", "-", "-o", str(output)],
                input=code,
                capture_output=True,
                text=True,
                cwd=cwd,
                env=env,
            )
            if build.returncode:
                raise ValueError(f"deblais: C++ {'cost' if cost else 'penalty'} compilation failed\n{build.stderr}")
            library = cache / f"{key}.{output.stat().st_ino}.so"
            os.replace(output, library)
        return _Kernel(library, symbol)


def solve_jit(
    x,
    y,
    a=None,
    b=None,
    *,
    cost=None,
    cost_grad=None,
    m=None,
    unbalanced=None,
    unbalanced_type: str = "TV",
    penalty=None,
    penalty_grad=None,
    penalty_hess=None,
    penalty_law=None,
    penalty_grad_a=None,
    threads: int = 0,
    flows: str = "auto",
    potentials: bool = True,
    mass_tolerance: float = 1e-6,
    start=None,
) -> Plan:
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
    ``unbalanced`` selects unbalanced transport, as in `solve_matrix`: the
    cost must then be nonnegative. ``unbalanced_type`` is ``"TV"``, the total
    variation, ``"KL"``, Kullback-Leibler, or ``"L2"``, quadratic; ``penalty``,
    ``penalty_grad``, ``penalty_hess`` and ``penalty_law`` give a divergence of
    one's own in its place, as in `solve`. The penalties other than the total
    variation evaluate every pair, row by row, at each full pricing pass of their
    solver, a few to a few tens per solve, and return real flows.
    """
    kernels, laws, unbalanced_type, divergences = _penalty_function(
        a, b, unbalanced, unbalanced_type, penalty, penalty_grad, penalty_hess, penalty_law, penalty_grad_a
    )
    # A penalty other than the total variation goes through the options of a solve of clouds, which hold it.
    smooth = None
    if unbalanced is not None and _penalty_type(unbalanced_type) != "TV":
        smooth = _solver_settings(
            a,
            b,
            threads=threads,
            potentials=potentials,
            flows=flows,
            mass_tolerance=mass_tolerance,
            m=m,
            unbalanced=unbalanced,
            unbalanced_type=unbalanced_type,
            kernels=kernels,
            start=start,
        )
    elif start is not None:
        _solver_settings(a, b, unbalanced=unbalanced, unbalanced_type=unbalanced_type, start=start)  # refuses it
    settings = _matrix_settings(
        a, b, flows, threads, potentials, mass_tolerance, m, unbalanced, unbalanced_type, smooth is not None
    )
    shapes, clouds, masses = _input_views(x, y, a, b, jit=True)
    (n, dim), (cols, _) = shapes
    source = _SQUARED
    variation = None
    if cost_grad is not None and (cost is None or not callable(cost_grad)):
        raise ValueError("deblais: cost_grad must be a callable supplied with a custom cost")
    # |x - y|^2 grows with each gap: boxes prune its pairs, and its coarse problems guide it
    # where the clusters are small next to the moves of the mass.
    monotone = cost is None
    native = (0.0, ())
    if cost is not None:
        source = cost if isinstance(cost, str) else _symbolic_source(cost, dim)
        if not isinstance(cost, str):
            # A cost that grows with the gaps is compiled in the form the proof read, and pruned by boxes.
            found = _analysis(cost, dim)
            if found.monotone:
                x_, y_ = symbols(dim)
                source = _symbolic_source(found.in_points(list(x_), list(y_)), dim)
                monotone = True
                if found.native is not None:
                    # |S (x - y)|^p: every solve starts from the plan of the clouds S x and S y.
                    native = (float(found.native[0]), tuple(float(w) for w in found.native[1]))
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
    if smooth is not None:
        if laws is not None and any(law is not None for law in laws):
            smooth.set_penalty_laws(_law_values(laws[0], ma), _law_values(laws[1], mb))
        settings.set_penalty(smooth)
    cache = _cache_dir()
    with _locked_cache(cache, exclusive=False):
        kernel = _load(dim, source, compiler, cache)
    r = _core.solve_jit(px, py, ma, mb, dim, kernel.address, settings, monotone, native[0], list(native[1]))
    return _plan(
        r,
        x,
        y,
        a,
        b,
        (n, cols),
        py,
        2.0 if cost is None else None,
        (ma, mb),
        transported_mass=m,
        coordinate_variation=variation,
        unbalanced=unbalanced,
        unbalanced_type=unbalanced_type,
        divergences=divergences,
    )
