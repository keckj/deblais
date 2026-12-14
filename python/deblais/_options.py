# SPDX-License-Identifier: MIT OR Apache-2.0
"""The settings of a solve, the result of `tune`, and the penalties of unbalanced transport."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Mapping
from typing import Any


@dataclasses.dataclass(frozen=True, kw_only=True, repr=False)
class Options:
    """The settings of a solve that do not change its result: threads, method, arithmetic.

    Every solve is exact whatever the settings; they only change how the
    plan is reached, and what is returned beside it. The defaults are the
    automatic mode, and `tune` returns the fastest settings measured for a
    given shape of problem.

    ```python
    options = deblais.Options(threads=8, potentials=False)
    plan = deblais.solve(x, y, options=options)
    faster = options.replace(method="multiscale")
    ```

    ``threads``, ``flows``, ``potentials`` and ``mass_tolerance`` apply to
    every solve. The other settings steer the geometric methods of `solve`
    and `solve_grid` for the cost \\(|x - y|^p\\); a solve that has no use for
    one refuses it when it is not at its default.

    :param threads: number of threads, 0 for the OpenMP default.
    :param method: ``"auto"`` chooses from the dimension and the sizes (see
        `recipe`): ``"line"`` (\\(d = 1\\), \\(p \\ge 1\\); closed form for
        balanced transport, Monge pricing from scratch for partial and
        unbalanced transport, which ``"auto"`` does not take),
        ``"simplex"``, ``"multiscale"`` or ``"decomposition"``. All of them
        are exact.
    :param flows: ``"auto"`` uses integer flows when the masses are integers,
        or uniform with as many sources as targets, within the supported range.
        For nonuniform integers the simplex perturbs the masses to break ties
        and recovers exact integer flows. Other masses use real flows.
        ``"integer"`` forces integer arithmetic throughout and ``"real"``
        solves the original problem with double arithmetic.
    :param potentials: also return the Kantorovich potentials.
    :param mass_tolerance: largest relative difference between the totals of
        ``a`` and ``b`` in balanced transport.
    :param sweeps: sweeps of the domain decomposition per level, < 0: automatic (2).
    :param cell: target number of sources per basic cell of the domain
        decomposition. With ``0``, `recipe` chooses 384 if the larger side has
        fewer than 300,000 points and 512 otherwise. When both sides have
        mass, `solve` counts only points with positive mass.
    :param auction: solve the levels of assignment problems by an auction.
    :param reverse_bids: alternate forward and reverse bids in the auctions
        (the targets bid for the sources too). It ends the price wars of a
        cloud concentrated against a spread out one (20 s instead of 300 s for
        a million points from a Gaussian against a million uniform ones in the
        plane), but can make the solve two to three times longer on clouds in
        clusters: off by default, tried by `tune`.
    :param pool: arcs kept per source by the simplex, 0: automatic (48).
    :param helpers: pricing helper threads of the simplex, < 0: automatic.
    :param min_size: size of the coarsest level of the multiscale start, 0:
        automatic (100 to 3000, a sixth of the points at most, 100 for a
        partial or unbalanced plan).
    :param orientation: which cloud the solver treats as the sources: ``"auto"``
        swaps the clouds of large assignment problems (same size, uniform
        masses, dimension 2 and above) when the sources are the more
        concentrated cloud; ``"as_given"`` or ``"swapped"`` force one. The
        plan is always returned for the problem as given.
    :param race_auction: run two decompositions concurrently on an assignment,
        one with auctions and one without. The first optimal plan stops the other
        solve. The branches split the OpenMP thread budget and each needs its own
        working memory. Requires enabled auctions, two or more available threads,
        and at least 64 positive masses per side. Their number must exceed the
        coarsest level size for the decomposition. The auction branch can try
        the finest-level auction even after repeated local auction aborts.
    """

    threads: int = 0
    method: str = "auto"
    flows: str = "auto"
    potentials: bool = True
    mass_tolerance: float = 1e-6
    sweeps: int = -1
    cell: int = 0
    auction: bool = True
    reverse_bids: bool = False
    pool: int = 0
    helpers: int = -1
    min_size: int = 0
    orientation: str = "auto"
    race_auction: bool = False

    def replace(self, **changes) -> Options:
        """These settings with some of them changed."""
        return dataclasses.replace(self, **changes)

    def _all(self) -> dict:
        """Every setting, by name."""
        return {field.name: getattr(self, field.name) for field in dataclasses.fields(self)}

    def _changed(self) -> dict:
        """The settings that are not at their default."""
        changed = {}
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            try:
                same = bool(value == field.default)
            except Exception:  # an array of several values: not a default, and the solve refuses it
                same = False
            if not same:
                changed[field.name] = value
        return changed

    def _only(self, names: tuple, where: str) -> dict:
        """The settings named, once no other one is set: `where` has no use for the others."""
        unused = sorted(set(self._changed()) - set(names))
        if unused:
            raise ValueError(
                f"deblais: {where} has no use for the option{'s' if len(unused) > 1 else ''} "
                f"{', '.join(unused)}; it takes {', '.join(names)}"
            )
        return {name: getattr(self, name) for name in names}

    def __repr__(self) -> str:
        return "Options({})".format(", ".join(f"{name}={value!r}" for name, value in self._changed().items()))


#: The settings that every solve takes; the others are those of the geometric methods.
COMMON = ("threads", "flows", "potentials", "mass_tolerance")


@dataclasses.dataclass(frozen=True)
class Tuning:
    """What `tune` measured.

    :ivar options: the fastest `Options` found, to give to the solves that follow.
    :ivar seconds: time of a solve with them.
    :ivar seconds_automatic: time of a solve in the automatic mode.
    :ivar trials: every configuration timed, as ``(options, seconds)`` pairs.
    :ivar plan: the `Plan` of the clouds given to `tune`.
    """

    options: Options
    seconds: float
    seconds_automatic: float
    trials: tuple
    plan: Any = dataclasses.field(repr=False)


def as_options(options) -> Options:
    """The Options of a solve: None for the defaults, an Options, or a mapping of its fields."""
    if options is None:
        return Options()
    if isinstance(options, Options):
        return options
    if isinstance(options, Tuning):
        return options.options
    if isinstance(options, Mapping):
        return Options(**options)
    raise TypeError(
        f"deblais: options is a deblais.Options, or a dictionary of its fields, not a {type(options).__name__}"
    )


class Penalty:
    r"""What a marginal of an unbalanced plan pays to differ from the masses given.

    With `TV`, `KL`, `L2`, `KLMixture`, `ExpSumDivergence` or `Divergence`,
    a side pays \(\mathrm{weight} \cdot \sum_i D(r_i \mid a_i)\) for its
    marginal \(r\) to differ from the masses \(a\). With `Fixed`, it keeps
    its masses.
    """

    __slots__ = ("weight",)
    name = None

    def __init__(self, weight):
        if weight is None or isinstance(weight, (Penalty, str, tuple, list, dict)):
            raise TypeError(f"deblais: the weight of {type(self).__name__} is a number, not {weight!r}")
        self.weight = weight

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.weight!r})"


class TV(Penalty):
    r"""Total variation: \(\mathrm{weight} \cdot \sum_i |r_i - a_i|\).

    With `TV` on both sides, a unit moves while it costs less than the
    two weights together. The cheaper side can create mass. With `TV` on
    both sides or paired with `Fixed`, the solver uses the methods of
    partial transport. Other pairs use the forest simplex.

    :param weight: price of a unit of mass created or destroyed, nonnegative.
        A PyTorch scalar is differentiated.
    """

    __slots__ = ()
    name = "TV"


class KL(Penalty):
    r"""Kullback-Leibler divergence: \(\mathrm{weight} \cdot \sum_i (r_i \log(r_i / a_i) - r_i + a_i)\).

    Every point with mass ships some, \(r_i = a_i e^{-f_i / \mathrm{weight}}\)
    with \(f\) the potential. Points without mass are left out. Solved
    exactly by a simplex on forests, for point clouds, grids and dense cost
    matrices.

    :param weight: weight of the divergence, nonnegative. A PyTorch scalar is
        differentiated.
    """

    __slots__ = ()
    name = "KL"


class L2(Penalty):
    r"""Quadratic penalty: \(\tfrac{\mathrm{weight}}{2} \sum_i (r_i - a_i)^2\).

    \(r_i = \max(a_i - f_i / \mathrm{weight}, 0)\) with \(f\) the potential:
    a point may ship more than it holds. Solved exactly by a simplex on
    forests, for point clouds, grids and dense cost matrices.

    :param weight: weight of the penalty, nonnegative. A PyTorch scalar is
        differentiated.
    """

    __slots__ = ()
    name = "L2"


class Fixed(Penalty):
    """A side that keeps its masses: its marginal is the masses given, as in balanced transport.

    The other side alone gains or loses mass, so one side at most is fixed.
    """

    __slots__ = ()
    name = "fixed"

    def __init__(self):
        super().__init__(math.inf)

    def __repr__(self) -> str:
        return "Fixed()"


class Divergence(Penalty):
    r"""A divergence of your own: \(\mathrm{weight} \cdot \sum_i D(r_i \mid a_i)\).

    ``function`` is \(D(r \mid a)\), in one of two forms:

    - a Symox expression of ``r, a = deblais.penalty_symbols()``,
      differentiated symbolically and compiled to native code;
    - a C++17 lambda string ``"[](double r, double a) { return ...; }"``,
      with ``grad`` its derivative in \(r\) in the same form.

    For every \(a > 0\), \(D\) must be convex in \(r\), with a derivative
    that does not decrease and becomes positive. The plan is exact: it is
    the fixed point of quadratic problems tangent to \(D\), each solved by
    the simplex on forests of `L2`. \(D\) may have linear pieces (a Huber
    function) and corners (give there a slope between those of the two
    sides), and a range of masses that starts above zero or ends at a
    ceiling, with an infinite value outside.

    A point without mass may receive mass when \(D(r \mid 0)\) is finite,
    as for total variation or a power of \(|r - a|\). The solver checks
    \(D(1 \mid 0)\) and leaves the point out if this value is not finite.

    Symox expressions and C++ lambdas need Linux and a C++17 compiler
    (``CXX``). Their kernels are cached on disk. The source runs as native
    code in the calling process.

    :param function: the divergence \(D(r \mid a)\).
    :param weight: what multiplies it, nonnegative.
    :param grad: derivative of ``function`` in \(r\), for a C++ lambda. A
        symbolic expression takes none.
    :param hess: optional second derivative in \(r\), in the form of
        ``grad``. It sets the speed of the solve, not its result: without it
        the derivative is differenced.
    :param grad_a: optional derivative of ``function`` in \(a\), in the form
        of ``grad``, for the gradients of the masses of a PyTorch plan with a
        C++ lambda. A symbolic expression takes none:
        its derivative in \(a\) is symbolic.
    """

    __slots__ = ("function", "grad", "hess", "grad_a", "_law")
    name = "custom"

    def __init__(self, function, weight=1.0, *, grad=None, hess=None, grad_a=None, **unknown):
        for name in unknown:
            if name == "law":
                raise TypeError(
                    "deblais: Divergence has no argument 'law': a divergence is given by its function alone, "
                    "deblais.Divergence(function, weight), and solved through its tangent quadratic problems"
                )
            raise TypeError(f"Divergence() got an unexpected keyword argument {name!r}")
        if function is None or isinstance(function, Penalty):
            raise TypeError(
                "deblais: Divergence takes the function D(r | a): a Symox expression, or a C++ lambda string "
                "with its derivative grad"
            )
        if any(isinstance(value, (tuple, list)) for value in (function, grad, hess, grad_a)):
            raise TypeError(
                "deblais: a Divergence is the penalty of one side: for two different sides give two, "
                "deblais.unbalanced.solve(x, y, a, b, penalty, penalty_target)"
            )
        super().__init__(weight)
        self.function, self.grad, self.hess, self.grad_a = function, grad, hess, grad_a
        # A law of terms for the simplex on forests, as the engine takes it (penalty_law). Not part of the
        # interface: the general path is as fast, and the plan is the same.
        self._law = False

    def __repr__(self) -> str:
        return f"Divergence({self.function!r}, {self.weight!r})"


def _law_terms(name: str, law) -> dict:
    """{rate: [coefficients by degree, lowest first]} as floats, from a dictionary of numbers or lists."""
    if not isinstance(law, dict) or not law:
        raise ValueError(f"deblais: {name} is a dictionary {{rate: coefficients by degree, lowest first}}")
    terms = {}
    for rate, row in law.items():
        row = list(row) if isinstance(row, (tuple, list)) else [row]
        if isinstance(rate, (str, bool)) or not row or len(row) > 11:
            raise ValueError(
                f"deblais: {name} maps each rate, a number, to 1 to 11 coefficients by degree, lowest first"
            )
        rate = float(rate)
        if rate in terms:
            raise ValueError(f"deblais: {name} gives the rate {rate} twice")
        terms[rate] = [float(value) for value in row]
    return terms


class ExpSumDivergence(Divergence):
    r"""A divergence given by its law: the marginal that a point holds at a price.

    At price \(q\) (potential divided by the weight of the side), a point
    of mass \(a > 0\) holds

    $$
    r(q) = a\,S(q) + F(q), \qquad
    S(q) = \sum_j P_j(q)\, e^{\mu_j q}, \quad F(q) = \sum_j Q_j(q)\, e^{\mu_j q},
    $$

    as long as this is positive, and nothing beyond. ``law`` gives \(S\) and
    ``offset`` gives \(F\), each as a dictionary ``{rate: coefficients by
    degree, lowest first}``: 8 rates at most between the two, degrees 10 at
    most. \(S(0) = 1\) and \(F(0) = 0\), so that a point holds its mass at the
    price zero, and \(r\) decreases in \(q\) while it is positive, for every
    positive mass (checked on a grid of prices and masses). At the price
    \(q\) where the point holds \(r\), the divergence is

    $$
    D(r \mid a) = \int_0^q \bigl(r(t) - r\bigr)\,dt .
    $$

    It is convex, zero at \(r = a\), with derivative \(-q\) in \(r\).
    Points without mass are left out, even with an offset.

    ``{-1: [1]}`` is `KL`; ``{0: [1]}`` with the offset ``{0: [0, -1]}``
    (\(a - q\)) is `L2`; `KLMixture` writes the mixtures of Kullback-Leibler
    divergences. The plan is exact and the solve needs no compiler: the
    simplex on forests follows the law itself, and the function that the
    law gives, evaluated natively, has the last word.

    :param law: \(S\), ``{rate: coefficients}``.
    :param weight: what multiplies the divergence, nonnegative. A PyTorch
        scalar is differentiated, and so are the masses.
    :param offset: \(F\), ``{rate: coefficients}``, or None for \(F = 0\).
    """

    __slots__ = ()

    def __init__(self, law, weight=1.0, *, offset=None):
        from . import _core
        from ._jit import _LawPenalty

        scaled = _law_terms("the law of an ExpSumDivergence", law)
        fixed = {} if offset is None else _law_terms("the offset of an ExpSumDivergence", offset)
        rates = list(scaled) + [rate for rate in fixed if rate not in scaled]
        degrees = [max(len(scaled.get(rate, [])), len(fixed.get(rate, []))) - 1 for rate in rates]

        def row(terms, rate, degree):
            values = terms.get(rate, [])
            return values + [0.0] * (degree + 1 - len(values))

        core = _core.ExpSumDivergence(
            rates,
            degrees,
            [value for rate, degree in zip(rates, degrees) for value in row(scaled, rate, degree)],
            [value for rate, degree in zip(rates, degrees) for value in row(fixed, rate, degree)] if fixed else [],
        )
        Penalty.__init__(self, weight)
        self.function, self.grad, self.hess, self.grad_a, self._law = _LawPenalty(core), None, None, None, False

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.function!r}, {self.weight!r})"


class KLMixture(ExpSumDivergence):
    r"""A mixture of Kullback-Leibler divergences, shifted by \(\delta\).

    At price \(q\) (potential divided by the weight), a point of mass
    \(a > 0\) holds

    $$
    r(q) = \max\left((a + \delta) \sum_k w_k\, e^{-c_k q} - \delta, 0\right).
    $$

    Points without mass are left out, even with a shift.
    Without a shift the divergence is
    \(\min \sum_k \mathrm{KL}(r_k \mid a w_k) / c_k\) over the \(r_k\) that
    add up to \(r\): the mass is split between divergences of different
    stiffness, cheap to move at first and dear further. One rate \(c\) gives
    \(\mathrm{KL}(r + \delta \mid a + \delta) / c\). With \(\delta > 0\)
    the slope at zero is finite and the marginal reaches zero at the
    potential \(\mathrm{weight} \cdot \log(1 + a / \delta) / c\).

    Solved exactly by the simplex on forests, which follows the law, for
    point clouds, grids, dense cost matrices and costs of your own; no
    compiler is needed. An `ExpSumDivergence` like the others.

    :param weight: weight of the divergence, nonnegative. A PyTorch scalar
        is differentiated, and so are the masses.
    :param shares: the shares \(w_k\), positive; divided by their sum.
    :param rates: the rates \(c_k\), positive, one per share: 8 at most, 7
        with a shift.
    :param shift: \(\delta \geq 0\).
    """

    __slots__ = ("shares", "rates", "shift")

    def __init__(self, weight, shares=(1.0,), rates=(1.0,), shift=0.0):
        from . import _core
        from ._jit import _LawPenalty

        shares = [float(share) for share in (shares if isinstance(shares, (tuple, list)) else [shares])]
        rates = [float(rate) for rate in (rates if isinstance(rates, (tuple, list)) else [rates])]
        core = _core.ExpSumDivergence.kl_mixture(shares, rates, float(shift))
        Penalty.__init__(self, weight)
        self.function, self.grad, self.hess, self.grad_a, self._law = _LawPenalty(core), None, None, None, False
        self.shares, self.rates, self.shift = tuple(shares), tuple(rates), float(shift)

    def __repr__(self) -> str:
        shift = f", shift={self.shift!r}" if self.shift else ""
        return f"KLMixture({self.weight!r}, shares={self.shares!r}, rates={self.rates!r}{shift})"


PENALTIES = (
    "deblais.TV(weight), deblais.KL(weight), deblais.L2(weight), deblais.KLMixture(weight, shares, rates), "
    "deblais.ExpSumDivergence(law, weight) or deblais.Divergence(function, weight)"
)


def renamed(function_name: str, table: dict, never: dict | None = None):
    """Refuse the keywords of deblais 1 with the spelling of deblais 2, in place of Python's 'unexpected keyword'.

    never: keywords the function never had and that one may look for there, with where they are.
    """
    never = never or {}

    def wrap(function):
        @functools.wraps(function)
        def checked(*args, **keywords):
            for name in keywords:
                if name in never:
                    raise TypeError(f"deblais: {function_name} has no argument {name!r}: {never[name]}")
                if name in table:
                    raise TypeError(f"deblais: {function_name} has no argument {name!r} since version 2: {table[name]}")
            return function(*args, **keywords)

        return checked

    return wrap


_OPTION_FIELDS = tuple(field.name for field in dataclasses.fields(Options))


def moved(call: str, unbalanced: str | None, mass: str | None = None) -> dict:
    """The table of `renamed` for a solve: where each keyword of deblais 1 went.

    call: the call that takes options; unbalanced: where an unbalanced solve of this kind is, None
    for a function that is one already; mass: what to say of m, None when it is renamed mass.
    """
    table = {
        name: f"it is a field of deblais.Options: {call}(..., options=deblais.Options({name}=...))"
        for name in _OPTION_FIELDS
    }
    table["m"] = mass or f"it is spelled mass: {call}(..., mass=...)"
    if unbalanced is None:
        penalty = f"the penalty is an object, {PENALTIES}: {call}(..., deblais.KL(weight))"
        table.update(
            unbalanced=penalty,
            unbalanced_type=penalty,
            penalty_grad="it goes in the divergence: deblais.Divergence(function, weight, grad=...)",
            penalty_hess="it goes in the divergence: deblais.Divergence(function, weight, hess=...)",
        )
    else:
        there = f"unbalanced transport is {unbalanced}(..., penalty) with penalty {PENALTIES}"
        for name in (
            "unbalanced",
            "unbalanced_type",
            "penalty",
            "penalty_target",
            "penalty_grad",
            "penalty_hess",
        ):
            table[name] = there
    return table
