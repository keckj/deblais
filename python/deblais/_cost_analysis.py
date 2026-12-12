# SPDX-License-Identifier: MIT OR Apache-2.0
"""What the solver can prove of a symbolic cost, and the search it draws from it.

A cost c(x, y) that depends on the points through the gaps |x_k - y_k| alone, and grows
with each of them, is least, over a box of points, at the point of the box nearest to x
(its projection): the solver then prices a box of targets by one evaluation of the
formula, and leaves out the boxes that hold no arc of interest, as it does for the costs
|x - y|^p. Any other cost is priced pair by pair.

The proof reads the expression tree once, after y_k = x_k - t_k: x must leave it, and each
node is classed by rules that hold for every real t (composition of monotone functions,
signs, parity). A rule that does not apply says so: the cost is then priced pair by pair,
which is exact as well, and the report names the subexpression that stopped the proof.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

# The functions that increase over the whole of their domain, and those that are odd as well.
_INCREASING = {"exp", "log", "atan", "tanh", "asinh", "erf", "sinh"}
_ODD = {"atan", "tanh", "asinh", "erf", "sinh"}


class _Unknown(Exception):
    """A node no rule classes: its text and why."""

    def __init__(self, node, why: str):
        super().__init__(why)
        self.node = node
        self.why = why


@dataclass(frozen=True)
class _Class:
    """What is known of a node, as a function of the gaps t.

    kind: "const" (no t), "odd" (odd and monotone in one gap t_k, in the direction `way`)
    or "even" (a function of the |t_k| only, monotone in each of them in the direction
    `way`: +1 nondecreasing, -1 nonincreasing). sign: +1 positive, 0 nonnegative, -1
    negative, None unknown; for a constant, its value.
    """

    kind: str
    way: int = 0
    var: object = None
    sign: int | None = None
    value: float | None = None


def _name(node) -> str:
    func = node.func
    return getattr(func, "__name__", str(func))


def _number(node) -> float | None:
    try:
        value = float(node)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _sign_of(value: float) -> int:
    return 1 if value > 0 else 0 if value == 0 else -1


def _nonnegative(c: _Class) -> bool:
    return c.sign is not None and c.sign >= 0


def _positive(c: _Class) -> bool:
    return c.sign == 1


def _scaled(sign: int | None, flip: int) -> int | None:
    """The sign of a term of sign `sign` times a constant of sign `flip`: a nonnegative term
    times a negative constant is nonpositive, which is not kept."""
    if sign is None or flip > 0:
        return sign
    return -1 if sign == 1 else 1 if sign == -1 else None


class _Prover:
    def __init__(self, gaps):
        self.gaps = list(gaps)
        self.zero = {t: 0 for t in self.gaps}

    def at_zero(self, node) -> float | None:
        """The value of a node at t = 0, where an even nondecreasing node is least."""
        try:
            return _number(node.subs(self.zero))
        except Exception:  # noqa: BLE001 - a value the backend cannot give is no value
            return None

    def even(self, node, way: int, sign: int | None) -> _Class:
        # An even node monotone in the gaps is least (nondecreasing) or largest (nonincreasing)
        # at t = 0: its value there may tell its sign where the rules do not.
        if sign is None or sign < 1:
            at = self.at_zero(node)
            if at is not None and way > 0 and at >= 0:
                sign = 1 if at > 0 else 0
            elif at is not None and way < 0 and at <= 0:
                sign = -1 if at < 0 else sign
        return _Class("even", way=way, sign=sign)

    def classify(self, node) -> _Class:
        if not (node.free_symbols & set(self.gaps)):
            value = _number(node)
            if value is None:
                raise _Unknown(node, "a constant that is not a finite real number")
            return _Class("const", sign=_sign_of(value), value=value)
        if node.is_Symbol:
            return _Class("odd", way=1, var=node)
        name = _name(node)
        if node.is_Add:
            return self.add(node)
        if node.is_Mul:
            return self.mul(node)
        if node.is_Pow:
            return self.power(node)
        if name == "Abs":
            return self.absolute(node)
        if name in ("Min", "Max"):
            return self.extreme(node, name)
        if name in _INCREASING and len(node.args) == 1:
            return self.increasing(node, name)
        if name == "cosh" and len(node.args) == 1:
            # Even, and increasing in |u|: of a signed gap, or of a nonnegative term.
            a = self.classify(node.args[0])
            if a.kind == "odd":
                return self.even(node, 1, 1)
            if _nonnegative(a):
                return self.even(node, a.way, 1)
            raise _Unknown(node, "cosh of a term of unknown sign")
        raise _Unknown(node, f"no rule for the function {name}")

    def add(self, node) -> _Class:
        parts = [self.classify(a) for a in node.args]
        moving = [p for p in parts if p.kind != "const"]
        if all(p.kind == "odd" for p in moving) and len(moving) == len(parts):
            if len({p.var for p in moving}) == 1 and len({p.way for p in moving}) == 1:
                return _Class("odd", way=moving[0].way, var=moving[0].var)
            raise _Unknown(node, "a sum of signed gaps, which does not grow with each |x_k - y_k|")
        if any(p.kind == "odd" for p in moving):
            raise _Unknown(node, "a signed gap x_k - y_k in a sum: the cost depends on its sign")
        ways = {p.way for p in moving}
        if len(ways) != 1:
            raise _Unknown(node, "a sum of terms that grow and terms that fall with the gaps")
        signs = [p.sign for p in parts]
        sign = None
        if all(s is not None and s >= 0 for s in signs):
            sign = 1 if any(s == 1 for s in signs) else 0
        elif all(s is not None and s < 0 for s in signs):
            sign = -1
        return self.even(node, ways.pop(), sign)

    def mul(self, node) -> _Class:
        parts = [self.classify(a) for a in node.args]
        scale = 1.0
        moving = []
        for p in parts:
            if p.kind == "const":
                scale *= p.value
            else:
                moving.append(p)
        if scale == 0:
            return _Class("const", sign=0, value=0.0)
        flip = 1 if scale > 0 else -1
        if len(moving) == 1:
            p = moving[0]
            sign = _scaled(p.sign, flip)
            if p.kind == "odd":
                return _Class("odd", way=p.way * flip, var=p.var)
            return self.even(node, p.way * flip, sign)
        if any(p.kind == "odd" for p in moving):
            raise _Unknown(node, "a product of signed gaps x_k - y_k")
        ways = {p.way for p in moving}
        if len(ways) == 1 and all(_nonnegative(p) for p in moving):
            # Nonnegative factors that move the same way move their product that way.
            sign = 1 if all(_positive(p) for p in moving) else 0
            return self.even(node, ways.pop() * flip, _scaled(sign, flip))
        raise _Unknown(node, "a product of factors whose signs or directions do not agree")

    def power(self, node) -> _Class:
        base, exponent = node.args
        b = self.classify(base)
        e = self.classify(exponent)
        if e.kind != "const":
            if b.kind == "const" and b.value > 0 and e.kind == "even":
                # c**u = exp(u log c): it follows u for c > 1, goes against it for c < 1.
                if b.value == 1:
                    return _Class("const", sign=1, value=1.0)
                return self.even(node, e.way * (1 if b.value > 1 else -1), 1)
            raise _Unknown(node, "a power whose exponent depends on the gaps")
        q = e.value
        whole = float(q).is_integer()
        if b.kind == "odd":
            if whole and q > 0 and int(q) % 2 == 0:
                return self.even(node, 1, 0)
            if whole and q > 0:
                return _Class("odd", way=b.way, var=b.var)
            raise _Unknown(node, "a power of a signed gap x_k - y_k, which is not even")
        if q == 0:
            return _Class("const", sign=1, value=1.0)
        if q > 0:
            if _nonnegative(b):
                return self.even(node, b.way, b.sign)
            if whole and int(q) % 2 == 0 and b.sign == -1:
                return self.even(node, -b.way, 1)
            raise _Unknown(node, "a power of a base that may be negative")
        if _positive(b):
            return self.even(node, -b.way, 1)
        raise _Unknown(node, "a negative power of a base that may vanish or be negative")

    def absolute(self, node) -> _Class:
        (arg,) = node.args
        a = self.classify(arg)
        if a.kind == "odd":
            return self.even(node, 1, 0)
        if _nonnegative(a):
            return a
        if a.sign == -1:
            return self.even(node, -a.way, 1)
        raise _Unknown(node, "the absolute value of a term of unknown sign")

    def extreme(self, node, name: str) -> _Class:
        parts = [self.classify(a) for a in node.args]
        if any(p.kind == "odd" for p in parts):
            raise _Unknown(node, f"{name} of a signed gap x_k - y_k")
        ways = {p.way for p in parts if p.kind != "const"}
        if len(ways) != 1:
            raise _Unknown(node, f"{name} of terms that grow and terms that fall with the gaps")
        signs = [p.sign for p in parts]
        sign = None
        if name == "Min" and all(s is not None and s >= 0 for s in signs):
            sign = 1 if all(s == 1 for s in signs) else 0
        if name == "Max" and any(s is not None and s >= 0 for s in signs):
            sign = 1 if any(s == 1 for s in signs) else 0
        return self.even(node, ways.pop(), sign)

    def increasing(self, node, name: str) -> _Class:
        (arg,) = node.args
        a = self.classify(arg)
        if name == "log" and not _positive(a):
            raise _Unknown(node, "the logarithm of a term not proven positive")
        if a.kind == "odd":
            if name in _ODD:
                return _Class("odd", way=a.way, var=a.var)
            raise _Unknown(node, f"{name} of a signed gap x_k - y_k")
        sign = 1 if name == "exp" else (a.sign if name in _ODD else None)
        return self.even(node, a.way, sign)


def _diagonal(node, gaps) -> list | None:
    """The weights w_k >= 0 of a node equal to the sum of the w_k t_k**2, or None."""
    try:
        node = node.expand()
        weights = []
        rest = node
        for t in gaps:
            w = _number(node.diff(t).diff(t) / 2)
            if w is None or w < 0:
                return None
            weights.append(w)
            rest = rest - w * t**2
        if _number(rest.expand()) != 0.0:
            return None
    except Exception:  # noqa: BLE001 - a form the backend cannot take apart is not recognized
        return None
    return weights if any(w > 0 for w in weights) else None


def _native(profile, gaps) -> tuple | None:
    """(p, scale) when the profile is |S t|_2^p exactly, S the diagonal of `scale`: a factor
    s > 0 times a power q > 0 of a sum of w_k t_k**2 (or of |t_k|). s folds into S, as
    s |S t|^p = |s^(1/p) S t|^p."""
    factor = 1.0
    node = profile
    if node.is_Mul:
        rest = []
        for a in node.args:
            value = _number(a) if not (a.free_symbols & set(gaps)) else None
            if value is not None:
                factor *= value
            else:
                rest.append(a)
        if len(rest) != 1 or not factor > 0:
            return None
        node = rest[0]
    q = 1.0
    weights = _diagonal(node, gaps)
    if weights is None and node.is_Pow:
        base, exponent = node.args
        q = _number(exponent)
        if q is None or not q > 0:
            return None
        node = base
        weights = _diagonal(node, gaps)
    # |t_k|**e, or t_k**e of an even e (the proof has turned the odd ones away).
    gap = node.args[0] if _name(node) == "Abs" and node.args else node
    if weights is None and gap in gaps:
        weights = [1.0 if t == gap else 0.0 for t in gaps]
        q /= 2
    if weights is None:
        return None
    p = 2 * q
    if not (math.isfinite(p) and p > 0):
        return None
    lift = factor ** (1 / p)
    return p, tuple(lift * math.sqrt(w) for w in weights)


@dataclass(frozen=True)
class CostAnalysis:
    """What deblais proves of a symbolic cost, from `analyze_cost`.

    Attributes:
        dim: The dimension of the points.
        gaps_only: Whether the cost depends on the points through x - y alone.
        monotone: Whether it is, moreover, an even function of each x_k - y_k that never
            decreases with |x_k - y_k|: its least over a box of targets is at the point of
            the box nearest to the source.
        search: ``"boxes"`` when every solve, balanced, partial or unbalanced, prices boxes
            of targets by that least value and leaves out those that hold no arc of interest;
            ``"pairs"`` when it prices every pair at each full pricing pass.
        profile: The cost as a function of the gaps t_k = x_k - y_k, or None.
        blocked_by: The subexpression the proof stopped at, or None.
        reason: Why it stopped there, or None.
        native: ``(p, scale)`` when the cost is exactly |S (x - y)|_2^p, S the diagonal matrix
            of `scale` (a positive factor folded into it): the solves then start from the plan
            of the scaled clouds under |x - y|^p, solved as two clouds are, and price the formula
            itself; the balanced, partial and total variation ones up to `deblais.max_dim`
            dimensions, the others in dimension 3 at most. None otherwise.
    """

    dim: int
    gaps_only: bool
    monotone: bool
    search: str
    profile: object = None
    blocked_by: object = None
    reason: str | None = None
    native: tuple | None = None

    def in_points(self, x, y):
        """The cost written with the gaps x_k - y_k, as the analysis read it (None if it found
        none): the form that is compiled when the solver prunes boxes with it, free of the
        cancellations of an expanded form."""
        if self.profile is None:
            return None
        gaps = {s: x[int(str(s)[1:])] - y[int(str(s)[1:])] for s in self.profile.free_symbols}
        return self.profile.subs(gaps)

    def __str__(self) -> str:
        lines = [f"symbolic cost in dimension {self.dim}"]
        if self.profile is not None:
            lines.append(f"  as a function of the gaps t_k = x_k - y_k: {self.profile}")
        lines.append(f"  depends on x - y alone: {'yes' if self.gaps_only else 'no'}")
        lines.append(f"  grows with each |x_k - y_k|: {'yes' if self.monotone else 'not proven'}")
        if self.blocked_by is not None:
            lines.append(f"  proof stopped at {self.blocked_by}: {self.reason}")
        elif self.reason:
            lines.append(f"  {self.reason}")
        if self.native is not None:
            p, scale = self.native
            weights = ", ".join(f"{w:.6g}" for w in scale)
            start = (
                "every solve starts from the plan of the clouds S x and S y"
                if self.dim <= 3
                else "balanced, partial and TV solves start from the plan of the clouds S x and S y"
            )
            lines.append(f"  is |S (x - y)|^{p:g}, S = diag({weights}): {start}")
        if self.search == "boxes":
            lines.append(
                "  every solve (balanced, partial, unbalanced): boxes of targets, priced at their point"
                " nearest to the source"
            )
        else:
            lines.append(
                "  every solve (balanced, partial, unbalanced): every pair at each full pricing pass"
                " (exact, slower on large clouds)"
            )
            if self.gaps_only:
                lines.append(
                    "  to have boxes, write the cost as a function of the |x_k - y_k| that never decreases"
                    " with any of them"
                )
        return "\n".join(lines)


def analyze(cost, dim: int, x, y, backend) -> CostAnalysis:
    """Proves what it can of `cost`, a scalar expression in the coordinates x[k], y[k]."""
    # The coordinates are named x[k] and y[k]: no t_k is among them.
    gaps = tuple(backend.Symbol(f"t{k}", real=True) for k in range(dim))
    profile = cost.subs({y[k]: x[k] - gaps[k] for k in range(dim)})
    points = {x[k] for k in range(dim)}
    if profile.free_symbols & points:
        # A cost written expanded, x**2 - 2 x y + y**2, loses x once expanded again.
        try:
            expanded = profile.expand()
        except Exception:  # noqa: BLE001 - what cannot be expanded keeps its form
            expanded = profile
        if not (expanded.free_symbols & points):
            profile = expanded
    if profile.free_symbols & points:
        return CostAnalysis(
            dim, False, False, "pairs", None, None, "the cost depends on the points, not on their gap x - y alone"
        )
    try:
        found = _Prover(gaps).classify(profile)
    except _Unknown as stop:
        return CostAnalysis(dim, True, False, "pairs", profile, stop.node, stop.why)
    except RecursionError:
        return CostAnalysis(dim, True, False, "pairs", profile, None, "an expression too deep to read")
    if found.kind == "const" or (found.kind == "even" and found.way > 0):
        native = _native(profile, gaps) if found.kind == "even" else None
        return CostAnalysis(dim, True, True, "boxes", profile, native=native)
    if found.kind == "odd":
        return CostAnalysis(dim, True, False, "pairs", profile, profile, "the cost depends on the sign of a gap")
    return CostAnalysis(dim, True, False, "pairs", profile, profile, "the cost falls as the gaps grow")
