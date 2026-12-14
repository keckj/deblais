# SPDX-License-Identifier: MIT OR Apache-2.0
"""Python interface of deblais: conversions and the Plan class."""

from __future__ import annotations

from math import fsum, prod
from typing import Any

import numpy as np

from . import _core, _openmp

__all__ = ["Plan", "solve", "solve_grid", "solve_matrix", "wasserstein2", "tune", "recipe", "openmp_info"]


def _is_torch(v: Any) -> bool:
    return type(v).__module__.partition(".")[0] == "torch" and hasattr(v, "detach")


def _scalar_field(array):
    """Select the only scalar field of nested single-field NumPy records, as a view."""
    while array.dtype.names:
        names = array.dtype.names
        if len(names) != 1 or array.dtype[names[0]].subdtype is not None:
            raise ValueError("deblais: expected real numeric values; select a scalar record field")
        array = array[names[0]]
    if array.dtype.kind not in "biufOUS":
        raise ValueError(f"deblais: expected real numeric values, got {array.dtype}")
    return array


def _object_scalar(value):
    """Unbox a scalar without rounding Decimal, large integer or extended float labels."""
    if isinstance(value, (np.void, np.ndarray)):
        visited = set()
        while isinstance(value, (np.void, np.ndarray)):
            if id(value) in visited:
                raise ValueError("deblais: expected real numeric values")
            visited.add(id(value))
            field = _scalar_field(np.asarray(value))
            if field.size != 1:
                raise ValueError("deblais: expected real numeric values")
            value = field.flat[0]
    if isinstance(value, np.generic):
        _scalar_field(value)
    elif _is_torch(value):
        if value.is_complex() or value.numel() != 1:
            raise ValueError("deblais: expected real numeric values")
    elif isinstance(value, complex) or not (
        isinstance(value, (str, bytes)) or hasattr(value, "__float__") or hasattr(value, "__index__")
    ):
        raise ValueError("deblais: expected real numeric values")
    return value


def _real_view(value):
    if value is None:
        return None
    if _is_torch(value):
        if value.is_complex():
            raise ValueError(f"deblais: expected real numeric values, got {value.dtype}")
        return value
    if hasattr(value, "tocsr"):
        if value.dtype.kind not in "biuf":
            raise ValueError(f"deblais: expected real numeric values, got {value.dtype}")
        return value
    return _scalar_field(np.asarray(value))


def _real_arrays(*values):
    """Check all storage dtypes before scanning boxed objects or converting any input."""
    arrays = list(map(_real_view, values))
    for k, array in enumerate(arrays):
        if not isinstance(array, np.ndarray) or array.dtype.kind != "O":
            continue
        for i, item in enumerate(array.flat):
            scalar = _object_scalar(item)
            if scalar is not item:
                if arrays[k] is array:
                    arrays[k] = array.copy()
                arrays[k].flat[i] = scalar
    return arrays


def _real_array(v):
    return _real_arrays(v)[0]


def _torch_input(v: Any):
    """Keep tensors and directly shareable NumPy views, adapting other NumPy layouts for PyTorch."""
    if _is_torch(v):
        return v
    array = _real_array(v)
    dtype = array.dtype.newbyteorder("=")
    # The native solver accepts real values convertible to float64. PyTorch
    # cannot import NumPy's extended precision, object or string storage.
    if dtype.kind in "OUS" or (dtype.kind == "f" and dtype.itemsize > 8):
        dtype = np.dtype(np.float64)
    elif dtype.kind not in "biuf":
        raise ValueError("deblais: expected real numeric values")
    itemsize = max(array.itemsize, 1)
    if dtype != array.dtype or any(stride < 0 or stride % itemsize for stride in array.strides):
        try:
            return array.astype(dtype, order="C", copy=True)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("deblais: expected real numeric values") from error
    return array


def _numpy(v: Any) -> np.ndarray:
    """Bring real floating tensors to the solver's dtype before crossing the NumPy boundary."""
    return _numpy_data(_real_array(v))


def _numpy_data(v):
    if _is_torch(v):
        t = v.detach().cpu()
        if t.is_floating_point():
            t = t.double()  # NumPy cannot import torch.bfloat16 directly.
        return t.resolve_neg().numpy()
    return v


def _with_shape(v):
    """Keep shape-bearing arrays on their device until dimensions are checked."""
    return v if hasattr(v, "shape") else np.asarray(v)


def _input_views(x, y, a, b, *, jit=False, settings=None):
    """Check the cloud and marginal shapes before copying any of their arrays."""
    inputs = (_with_shape(x), _with_shape(y))
    shapes = []
    for v, name in zip(inputs, ("x", "y")):
        shape = tuple(v.shape)
        if len(shape) not in (1, 2):
            raise ValueError(f"deblais: {name} must have shape (n, d) or (n,), got {shape}")
        if not 0 < shape[0] < 1 << 29:
            raise ValueError(f"deblais: {name} must have a positive number of points below 2^29")
        shapes.append((shape[0], 1 if len(shape) == 1 else shape[1]))
    dim = shapes[0][1]
    if dim != shapes[1][1]:
        raise ValueError(f"deblais: x and y must have the same dimension, got {shapes[0][1]} and {shapes[1][1]}")
    if jit:
        if not 1 <= dim <= np.iinfo(np.intc).max:
            raise ValueError("deblais: the JIT point dimension must fit in a positive C++ int")
    elif not 1 <= dim <= _core.max_dim:
        raise ValueError(
            f"deblais: solve supports dimensions 1 to {_core.max_dim}, got {dim}. "
            "Above it, give the cost yourself: solve(x, y, a, b, cost=...)."
        )
    if settings is not None:
        settings.check_dimension(dim)
    return shapes, inputs, _mass_views(a, b, shapes[0][0], shapes[1][0])


def _float_inputs(shapes, inputs, masses):
    x, y, a, b = _real_arrays(*inputs, *masses)
    px, py = (_float_array(v).reshape(s) for v, s in zip((x, y), shapes))
    return px, py, _float_array(a), _float_array(b)


def _mass_views(a, b, n, m):
    """Validate both marginal shapes before their dtype or device conversions."""
    masses = [None if v is None else _with_shape(v) for v in (a, b)]
    for v, size, name in zip(masses, (n, m), ("a", "b")):
        if v is not None and tuple(v.shape) != (size,):
            raise ValueError(f"deblais: {name} must have shape ({size},), one mass per point, got {tuple(v.shape)}")
    return masses


def _float_array(v):
    return None if v is None else np.ascontiguousarray(_numpy_data(v), dtype=np.float64)


def _cancelling_sums(total, magnitude, counts, epsilon):
    # For n rounded products, the absolute summation error scales as
    # (n+2)*eps*sum(abs(products)). Use wider arithmetic when cancellation
    # could amplify it beyond a few dozen binary64 ulps in the result.
    relative_bound = (counts[:, None] + 2) * (epsilon / (64 * np.finfo(float).eps))
    return (abs(total) < 0.5 * magnitude) & (abs(total) < relative_bound * magnitude)


def _extended_labels(dtype):
    return dtype.kind in "OUS" or (dtype.kind == "f" and dtype.itemsize > 8)


def _exact_label(value):
    """Keep the supplied real label until the weighted mean is rounded."""
    from fractions import Fraction

    if _is_torch(value):
        value = value.detach().item()
    if isinstance(value, (int, np.integer, bool, np.bool_)):
        return int(value)
    if isinstance(value, bytes):
        value = value.decode()
    try:
        if hasattr(value, "as_integer_ratio"):
            return Fraction(*value.as_integer_ratio())
        return Fraction(value)
    except (TypeError, ValueError, OverflowError):
        try:
            scalar = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("deblais: expected real numeric values") from error
        return Fraction(scalar) if np.isfinite(scalar) else scalar


def _recover_barycenter(result, suspect, source, target, mass, original):
    from fractions import Fraction

    for i in np.flatnonzero(suspect.any(axis=1)):
        start, end = source.searchsorted([i, i + 1])
        weights = [Fraction(float(m)) for m in mass[start:end]]
        total_weight = sum(weights)
        for d in np.flatnonzero(suspect[i]):
            labels = original[target[start:end], d]
            if original.dtype.kind == "O":  # already converted by _exact_label
                nonfinite = [v for v in labels if isinstance(v, float)]
                if nonfinite:
                    result[i, d] = sum(nonfinite)
                    continue
                prices = labels
            else:
                if not np.isfinite(labels).all():
                    continue
                prices = map(_exact_label, labels)
            mean = sum(w * z for w, z in zip(weights, prices)) / total_weight
            try:
                result[i, d] = float(mean)
            except OverflowError:
                result[i, d] = np.inf if mean > 0 else -np.inf


def _numpy_barycenter(source, target, mass, values, n):
    mass = np.asarray(mass, dtype=np.longdouble)
    original = np.asarray(values).reshape(len(values), -1)
    if _extended_labels(original.dtype):
        # Extended labels may straddle a binary64 midpoint; Decimal and
        # arbitrary integers can lose low bits even in NumPy long double.
        exact = np.asarray([_exact_label(v) for v in original.flat], dtype=object).reshape(original.shape)
        result = np.full((n, original.shape[1]), np.nan)
        occupied = np.bincount(source, minlength=n) > 0
        _recover_barycenter(result, np.broadcast_to(occupied[:, None], result.shape), source, target, mass, exact)
        return result
    flat = original.astype(np.longdouble, copy=False)
    out = np.zeros((n, flat.shape[1]), dtype=np.longdouble)
    magnitudes = np.zeros_like(out)
    row = np.zeros(n, dtype=np.longdouble)
    precision = np.finfo(np.longdouble)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        np.add.at(row, source, mass)
        moments = mass[:, None] * flat[target]
        np.add.at(out, source, moments)
        np.add.at(magnitudes, source, np.abs(moments))
        result = (out / row[:, None]).astype(np.float64)
        suspect = _cancelling_sums(out, magnitudes, np.bincount(source, minlength=n), precision.eps)
        suspect |= (~np.isfinite(result) | ~np.isfinite(row[:, None])) & (row[:, None] != 0)
        if original.dtype.kind in "iu" and original.dtype.itemsize >= 8:
            large = (original >= 2**53) | (original <= -(2**53))
            np.logical_or.at(suspect, source, large[target])
        if precision.maxexp == np.finfo(float).maxexp:
            # Even one product may underflow before division by the row mass.
            tiny = (np.abs(moments) < precision.tiny) & (flat[target] != 0) & (mass[:, None] != 0)
            np.logical_or.at(suspect, source, tiny)
    if suspect.any():
        _recover_barycenter(result, suspect, source, target, mass, original)
    return result


class Plan:
    r"""An optimal transport plan and its dual certificate.

    The plan is sparse: at most \(n + m - 1\) arcs for \(n\) sources and
    \(m\) targets. The arc ``k`` ships ``mass[k]`` from the point ``source[k]`` of
    ``x`` to the point ``target[k]`` of ``y``; the arcs are sorted by source,
    then by target.

    Results are NumPy arrays for NumPy or SciPy inputs, or PyTorch tensors
    on the device of the input points or dense cost tensor.

    :ivar cost: transport cost \(\sum_k \mathrm{mass}_k C_{\mathrm{source}_k,\mathrm{target}_k}\)
        plus the marginal penalties for unbalanced transport.
        For PyTorch the supported gradients depend on the input. Geometric
        and symbolic JIT costs support point gradients; custom C++ JIT costs
        need a ``cost_grad`` callback. Dense costs support cost-entry gradients,
        and mass gradients require potentials. Second coordinate derivatives
        use the returned shipments held fixed. They describe the objective
        locally wherever that coupling stays optimal and the arc costs are
        twice differentiable. Balanced mass variations use
        the dual potentials. When the solver rescales the target marginal,
        its gradients include the derivative of that rescaling.
    :ivar source: indices of the source points of the arcs (int64).
    :ivar target: indices of the target points of the arcs (int64).
    :ivar mass: masses shipped by the arcs.
    :ivar potential_source: Kantorovich potential \(f\) of the sources, or None.
    :ivar potential_target: Kantorovich potential \(g\) of the targets, or None.
        For balanced transport, \(f_i + g_j \le C_{ij}\) for every allowed pair, with equality on
        the arcs, and \(\mathrm{cost} = \sum_i a_i f_i + \sum_j \tilde b_j g_j\) with target masses rescaled to the source total.
    :ivar transported_mass: transported amount for partial or unbalanced transport, or None for balanced transport.
        A partial request within summation roundoff of the smaller capacity total uses
        that exact total internally; this field is its float64 representation.
        An unbalanced plan chooses how much to ship. In `deblais.unbalanced.solve`,
        ``penalty`` applies to both sides unless ``penalty_target`` gives the
        targets their own penalty. Let \(r\) and \(s\) be the row and column
        sums of the plan. The potentials satisfy \(f_i + g_j \le C_{ij}\)
        on every allowed pair.

        With ``deblais.TV(weight)`` on each side, let \(\lambda_a\) be the
        source weight and \(\lambda_b\) the target weight. The penalties add
        \(\lambda_a \sum_i |r_i - a_i| + \lambda_b \sum_j |s_j - b_j|\)
        to the transport cost. The potentials satisfy \(|f_i| \le \lambda_a\)
        and \(|g_j| \le \lambda_b\). They are subgradients of the cost in
        the masses, and \(\mathrm{cost} = a^T f + b^T g\).

        For positive weights, `deblais.KL` gives the source marginal
        \(r_i = a_i e^{-f_i/\lambda_a}\) and `deblais.L2` gives
        \(r_i = \max(a_i - f_i/\lambda_a, 0)\). For the targets use
        \(s_j, b_j, g_j, \lambda_b\) in place of \(r_i, a_i, f_i, \lambda_a\).
        `deblais.KLMixture` and `deblais.ExpSumDivergence` give the marginal
        as a function of the potential divided by that side's weight.
        `deblais.Divergence` gives the penalty function itself. A side with
        ``deblais.Fixed()`` keeps its masses and its potentials give the
        cost gradients in those masses.
    :ivar potential_mass: partial dual multiplier \(h\), or None. In partial mode,
        \(f\le0\), \(g\le0\), \(f_i+g_j+h\le C_{ij}\), and the dual
        objective is \(a^T f+b^T g+m h\). PyTorch differentiates the capacities
        using \(f,g\) and the prescribed mass using \(h\), without normalizing
        the marginals. At a nondifferentiable optimum these are subgradients.
        None for an unbalanced plan, which chooses the amount to ship.
    :ivar p: geometric cost exponent, or None for a matrix or custom JIT cost.
    :ivar status: ``"optimal"``, or ``"stalled"`` for a feasible plan whose optimality could not be confirmed.
    :ivar method: the method that ran: ``"line"``, ``"simplex"``,
        ``"multiscale"`` or ``"decomposition"``.
    :ivar shape: ``(n, m)``, the numbers \(n\) and \(m\) of source and target points.
    :ivar stats: counters of the solve (``seconds``, ``pivots``, ``passes``,
        ``levels``, ``local_problems``, ``auction_bids``, ``threads``,
        ``integer_flows``, ``swapped``, ``max_violation``). The pricing residual
        ``max_violation`` uses unit-cost units. A final geometric price check
        bounds positive dual violations on all routes and absolute slack on
        occupied routes. An unresolved bound is infinite. Use ``status`` to
        determine whether optimality was confirmed. In an auction race,
        ``auction_won`` is True when the returned plan used the auction branch
        and False when it used the simplex-only branch. It is None for a single solve.
    """

    __slots__ = (
        "cost",
        "source",
        "target",
        "mass",
        "potential_source",
        "potential_target",
        "p",
        "status",
        "method",
        "shape",
        "stats",
        "_y",
        "_map_mass",
        "transported_mass",
        "potential_mass",
    )

    def __init__(self, **fields: Any) -> None:
        for name, value in fields.items():
            setattr(self, name, value)

    def __len__(self) -> int:
        return int(self.mass.shape[0])

    def __repr__(self) -> str:
        return (
            f"Plan(cost={float(self.cost):.12g}, arcs={len(self)}, shape={self.shape}, "
            f"method='{self.method}', status='{self.status}')"
        )

    @property
    def f(self):
        """Alias of ``potential_source``."""
        return self.potential_source

    @property
    def g(self):
        """Alias of ``potential_target``."""
        return self.potential_target

    def sparse(self):
        """The plan as a sparse matrix of shape ``(n, m)``.

        :returns: a ``scipy.sparse.coo_array`` for NumPy inputs (SciPy is
            needed), a sparse COO tensor for PyTorch inputs.
        """
        if _is_torch(self.mass):
            import torch

            # the arcs are sorted and distinct: the tensor is already coalesced
            return torch.sparse_coo_tensor(
                torch.stack([self.source, self.target]),
                self.mass,
                self.shape,
                check_invariants=False,
                is_coalesced=True,
            )
        from scipy.sparse import coo_array

        return coo_array((self.mass, (self.source, self.target)), shape=self.shape)

    def dense(self):
        """The plan as a dense matrix of shape ``(n, m)``: small problems only."""
        if _is_torch(self.mass):
            return self.sparse().to_dense()
        p = np.zeros(self.shape, dtype=self.mass.dtype)
        p[self.source, self.target] = self.mass
        return p

    def map(self, y=None):
        r"""Barycentric projection of the plan: where the mass of each source goes on average.

        \[
        T(x_i) = \frac{\sum_j P_{ij} \, y_j}{\sum_j P_{ij}} .
        \]

        For an assignment (as
        many targets as sources, uniform masses) it is the optimal map itself.

        :param y: values carried by the targets, of shape ``(m,)`` or
            ``(m, ...)``. Defaults to the target points when available. For a matrix plan, pass these values explicitly.
        :returns: an array of shape ``(n, ...)``. A source that ships nothing
            (\(\sum_j P_{ij} = 0\)) has a row of NaNs, even if its input mass
            is positive. PyTorch uses the common floating dtype of the
            plan and the target values. On a PyTorch plan, both the default
            projection and explicit tensor labels propagate gradients with the
            shipments held fixed. A NumPy plan returns a NumPy array.
            Tensor labels on any device are detached and read on the CPU.
        """
        if y is None:
            y = self._y
            if y is None:
                raise ValueError("deblais: pass target values to map(y) for a matrix plan")
            if y.ndim == 1:
                y = y[:, None]  # coordinates of one-dimensional target points
        y = _with_shape(y)
        if len(y.shape) < 1 or y.shape[0] != self.shape[1]:
            raise ValueError("deblais: map needs one value per target")
        y = _real_array(y)
        if _is_torch(self.mass):
            import torch

            native_mass = getattr(self, "_map_mass", self.mass)
            if not _is_torch(y) and _extended_labels(y.dtype):
                raw = _numpy_barycenter(_numpy(self.source), _numpy(self.target), _numpy(native_mass), y, self.shape[0])
                return torch.as_tensor(raw, device=self.mass.device).reshape((self.shape[0],) + y.shape[1:])
            y = torch.as_tensor(_torch_input(y), device=self.mass.device)
            from ._torch_map import project_labels

            dtype = torch.promote_types(self.mass.dtype, y.dtype) if y.is_floating_point() else self.mass.dtype
            labels = y.reshape(y.shape[0], -1)
            mass = torch.as_tensor(native_mass, dtype=torch.float64, device=y.device)
            row = mass.new_zeros(self.shape[0]).index_add_(0, self.source, mass)
            out = project_labels(labels.double(), self.source, self.target, mass, row, mass / row[self.source], labels)
            return (
                out.masked_fill(row[:, None] == 0, float("nan"))
                .to(dtype)
                .reshape((self.shape[0],) + tuple(y.shape[1:]))
            )
        y = _numpy_data(y)
        out = _numpy_barycenter(self.source, self.target, self.mass, y, self.shape[0])
        return out.reshape((self.shape[0],) + y.shape[1:])

    def assignment(self):
        """The target of every source, when the plan is a one-to-one matching.

        :returns: ``sigma`` of shape ``(n,)`` with ``x[i]`` matched to ``y[sigma[i]]``.
        :raises ValueError: if the positive arcs do not pair every source and
            target exactly once.
        """
        n, m = self.shape
        matched = n == m and len(self) == n
        if matched:
            if _is_torch(self.target):
                import torch

                seen = torch.zeros(m, dtype=torch.bool, device=self.target.device)
            else:
                seen = np.zeros(m, dtype=bool)
            seen[self.target] = True
            # The arcs are sorted by source. A repeated row is adjacent.
            matched = bool((self.source[1:] != self.source[:-1]).all() & seen.all())
        if not matched:
            raise ValueError("deblais: the plan is not an assignment (each source and target must occur once)")
        return self.target


def _option_scalar(value):
    """Unbox a real option before int, float or bool can discard complex components."""
    if type(value) in (bool, int, float, str) or value is None:
        return value
    value = _with_shape(value)
    if prod(value.shape) != 1:
        raise ValueError("deblais: expected a real numeric scalar option")
    return _real_array(value).item()


def _check_mass_gradients(a, b, potentials):
    if not potentials and any(_is_torch(v) and v.requires_grad for v in (a, b)):
        raise ValueError("deblais: mass gradients need potentials=True")


def _penalty_type(unbalanced_type, clouds=True):
    """The penalty of an unbalanced solve: "TV", "KL", "L2", or "custom" for a penalty given by its function."""
    kind = unbalanced_type.upper() if isinstance(unbalanced_type, str) else None
    if kind == "CUSTOM":
        if not clouds:
            raise ValueError(
                "deblais: a Divergence applies to point clouds, grids, dense cost matrices and "
                "costs of your own; a sparse matrix takes the total variation, deblais.TV"
            )
        return "custom"
    if kind not in ("TV", "KL", "L2"):
        raise ValueError(
            "deblais: a penalty is TV (total variation), KL (Kullback-Leibler), L2 (quadratic) "
            f"or a Divergence, got {unbalanced_type!r}"
        )
    if kind != "TV" and not clouds:
        raise ValueError(
            f"deblais: the penalty {kind} applies to point clouds, grids, dense cost matrices and "
            "costs of your own; a sparse matrix takes the total variation, deblais.TV"
        )
    return kind


def _penalty_sides(unbalanced):
    """The penalties given: none, one for both sides, or one for the sources and one for the targets."""
    if unbalanced is None:
        return ()
    if isinstance(unbalanced, (tuple, list)):
        sides = tuple(unbalanced)
    else:
        shape = getattr(unbalanced, "shape", ())
        sides = (unbalanced[0], unbalanced[1]) if len(shape) == 1 and shape[0] == 2 else (unbalanced,)
    if len(sides) not in (1, 2) or any(v is None for v in sides):
        raise ValueError("deblais: unbalanced transport takes one penalty, or two: the sources' and the targets'")
    return sides


def _penalty(unbalanced, unbalanced_type, clouds=True):
    """The total variation penalties of an unbalanced solve, the sources' and the targets' (None when it is
    the same), or two None for another solve."""
    kind = _penalty_type(unbalanced_type, clouds)
    sides = _penalty_sides(unbalanced)
    if kind != "TV":
        if not sides:
            raise ValueError(f"deblais: the penalty {kind} needs its weight")
        return None, None
    values = [float(_option_scalar(v)) for v in sides]
    return (values + [None, None])[:2]


def _penalty_pair(unbalanced, unbalanced_type):
    """The penalties of the sources and of the targets, other than the total variation; None for another solve."""
    sides = _penalty_sides(unbalanced)
    if not sides or _penalty_type(unbalanced_type) == "TV":
        return None
    pair = tuple(float(_option_scalar(v)) for v in sides)
    return pair if len(pair) == 2 else pair * 2


def _matrix_settings(
    a,
    b,
    flows,
    threads,
    potentials,
    mass_tolerance,
    transported_mass=None,
    unbalanced=None,
    unbalanced_type="TV",
    clouds=False,
):
    precision = np.finfo(np.float64).eps
    if _is_torch(transported_mass) and transported_mass.is_floating_point():
        import torch

        precision = max(precision, torch.finfo(transported_mass.dtype).eps)
    elif transported_mass is not None:
        mass_dtype = np.asarray(transported_mass).dtype
        if np.issubdtype(mass_dtype, np.floating):
            precision = max(precision, np.finfo(mass_dtype).eps)
    settings = _core.MatrixOptions(
        flows,
        int(_option_scalar(threads)),
        bool(_option_scalar(potentials)),
        float(_option_scalar(mass_tolerance)),
        None if transported_mass is None else float(_option_scalar(transported_mass)),
        precision,
        *_penalty(unbalanced, unbalanced_type, clouds),
    )
    _check_mass_gradients(a, b, settings.potentials)
    _check_mass_gradients(transported_mass, None, settings.potentials)
    return settings


def _solver_settings(
    a,
    b,
    /,
    p=2,
    method="auto",
    threads=0,
    potentials=True,
    flows="auto",
    mass_tolerance=1e-6,
    sweeps=-1,
    cell=0,
    auction=True,
    reverse_bids=False,
    pool=0,
    helpers=-1,
    min_size=0,
    orientation="auto",
    race_auction=False,
    m=None,
    unbalanced=None,
    unbalanced_type="TV",
    kernels=None,
    start=None,
    **unknown,
):
    if unknown:
        if any(name.startswith("penalty") for name in unknown):
            raise TypeError("deblais: a Divergence is for solve, solve_grid and solve_matrix of deblais.unbalanced")
        raise TypeError(f"deblais: unknown options {sorted(unknown)}")
    if kernels is None and unbalanced is not None and _penalty_type(unbalanced_type) == "custom":
        raise ValueError("deblais: a Divergence needs its function")
    settings = _core.SolverOptions(
        method,
        _matrix_settings(a, b, flows, threads, potentials, mass_tolerance, m, unbalanced, unbalanced_type, True),
        int(_option_scalar(sweeps)),
        int(_option_scalar(cell)),
        bool(_option_scalar(auction)),
        bool(_option_scalar(reverse_bids)),
        int(_option_scalar(pool)),
        int(_option_scalar(helpers)),
        int(_option_scalar(min_size)),
        orientation,
        float(_option_scalar(p)),
        bool(_option_scalar(race_auction)),
        "TV" if unbalanced is None else _penalty_type(unbalanced_type),
        _penalty_pair(unbalanced, unbalanced_type),
        None if kernels is None else tuple(kernel.address for kernel in kernels),
    )
    if start is not None:
        if unbalanced is None or _penalty_type(unbalanced_type) == "TV":
            raise ValueError(
                "deblais: start is a plan for the unbalanced penalties other than the total variation: KL, L2, "
                "KLMixture, ExpSumDivergence, Divergence"
            )
        settings.set_start(*_start_arcs(start))
    return settings


def _start_arcs(start):
    """The sources and the targets of the arcs of a plan to start from, as two arrays of int32."""
    if not (hasattr(start, "source") and hasattr(start, "target")):
        raise TypeError(f"deblais: start is a Plan, whose arcs start the solve, not {type(start).__name__}")
    arcs = []
    for name in ("source", "target"):
        ends = np.asarray(_numpy_data(getattr(start, name)))
        if ends.ndim != 1 or not (ends.dtype.kind in "iu" or ends.size == 0):
            raise ValueError(f"deblais: the {name} of a plan to start from is one integer index for each arc")
        if ends.size and (ends.min() < 0 or ends.max() >= 1 << 31):
            raise ValueError("deblais: the arcs of a plan to start from join points of the problem, by their index")
        arcs.append(np.ascontiguousarray(ends, dtype=np.int32))
    if arcs[0].shape != arcs[1].shape:
        raise ValueError("deblais: a plan to start from needs as many targets as sources, one for each arc")
    return arcs


def _penalty_function(
    a,
    b,
    unbalanced,
    unbalanced_type,
    penalty,
    penalty_grad,
    penalty_hess,
    penalty_law,
    penalty_grad_a=None,
):
    """A penalty given by its function: its compiled functions (kept loaded until the solve returns), its laws,
    the type of the solve, "custom", and the values of the divergences for the gradients of a plan (None when
    nothing takes a gradient); without one, None, None, the type given and None."""
    if penalty is None and penalty_law is not None:
        raise ValueError("deblais: a law goes with the function of a Divergence")
    if penalty is None:
        if penalty_grad is not None or penalty_hess is not None or penalty_grad_a is not None:
            raise ValueError("deblais: grad, hess and grad_a go with the function of a Divergence")
        return None, None, unbalanced_type, None
    if unbalanced is None:
        raise ValueError("deblais: a Divergence needs its weight")
    if not isinstance(unbalanced_type, str) or unbalanced_type.upper() not in ("TV", "CUSTOM"):
        raise ValueError("deblais: a Divergence is a penalty by itself, not one of TV, KL, L2")
    from ._jit import _divergence_values, _penalty_kernels, _penalty_laws

    kernels = _penalty_kernels(penalty, penalty_grad, penalty_hess)
    values = None
    if any(_is_torch(v) and v.requires_grad for v in (a, b, *_penalty_sides(unbalanced))):
        values = _divergence_values(penalty, penalty_grad_a, kernels)
    return kernels, _penalty_laws(penalty, penalty_law), "custom", values


def _solve_prepared(
    x, y, a, b, settings, transported_mass=None, unbalanced=None, unbalanced_type="TV", laws=None, divergences=None
):
    px, py, ma, mb = _float_inputs(*_input_views(x, y, a, b, settings=settings))
    if laws is not None and any(law is not None for law in laws):
        from ._jit import _law_values

        settings.set_penalty_laws(_law_values(laws[0], ma), _law_values(laws[1], mb))
    r = _core.solve(px, py, ma, mb, settings)
    return _plan(
        r,
        x,
        y,
        a,
        b,
        (px.shape[0], py.shape[0]),
        py,
        settings.p,
        (ma, mb),
        transported_mass=transported_mass,
        unbalanced=unbalanced,
        unbalanced_type=unbalanced_type,
        divergences=divergences,
    )


class Certificate:
    r"""The measured optimality of a plan, computed from the plan and the problem alone.

    The potentials of the plan are made feasible first (each one of a side lowered by its largest
    violation over every pair), then the gap between the objective of the plan and the dual value
    of these potentials bounds the distance of the plan to the optimum. Relative values are over
    the objective when it is positive.

    :ivar primal: the objective of the plan, computed again: transport cost plus penalties.
    :ivar dual: the dual value of the repaired potentials, a lower bound of the optimum.
    :ivar gap: ``(primal - dual) / primal``, a bound of the relative distance to the optimum.
    :ivar transport_gap: the part of the gap on the arcs.
    :ivar source_gap: the part of the penalty of the sources (with the transported mass of a
        partial plan).
    :ivar target_gap: the part of the penalty of the targets.
    :ivar marginal_error: largest break of a hard constraint (a fixed side, a capacity, the
        transported mass) over the total mass of its side; infinite for a negative flow.
    :ivar local_marginal_error: the same break over the mass of its point.
    :ivar dual_violation: largest violation of the dual constraint by the potentials of the plan,
        relative to the largest cost; NaN when the pairs were not checked.
    :ivar cost_error: ``|plan.cost - primal| / primal``, past the rounding of the plan.
    :ivar strict_gap: what :meth:`optimal` compares to its tolerance: ``primal - dual`` with no
        allowance for rounding, plus ``repair_cost``, over the primal when it is positive.
    :ivar repair_cost: a bound of what completing the plan to its hard constraints would cost,
        over the primal; infinite where it cannot be priced, zero for a plan that meets them.
    :ivar strict_cost_error: ``|plan.cost - primal| / primal`` with no allowance for rounding.
    :ivar conditional: the check relied on the values and slopes of a divergence function.
    """

    __slots__ = (
        "primal",
        "dual",
        "gap",
        "transport_gap",
        "source_gap",
        "target_gap",
        "marginal_error",
        "local_marginal_error",
        "dual_violation",
        "cost_error",
        "strict_gap",
        "repair_cost",
        "strict_cost_error",
        "conditional",
    )

    def __init__(self, fields: dict):
        for name in self.__slots__:
            setattr(self, name, fields[name])

    def optimal(self, tol: float = 1e-9) -> bool:
        """Whether the pairs were checked, ``strict_gap``, the marginal errors and ``strict_cost_error`` are
        at most ``tol``, and no part of the gap is below ``-tol``: each one is nonnegative, so one below its
        rounding says that the primal or the dual is wrong. The allowance for rounding of ``gap`` and
        ``cost_error`` is never used: a plan whose optimum is near zero against its rounding is refused."""
        return bool(
            np.isfinite(self.primal)
            and np.isfinite(self.dual)
            and self.strict_gap <= tol
            and self.gap >= -tol
            and self.transport_gap >= -tol
            and self.source_gap >= -tol
            and self.target_gap >= -tol
            and self.marginal_error <= tol
            and self.local_marginal_error <= tol
            and self.strict_cost_error <= tol
            and not np.isnan(self.dual_violation)
        )

    def __repr__(self) -> str:
        return (
            f"Certificate(gap={self.gap:.3g}, marginal_error={self.marginal_error:.3g}, "
            f"local_marginal_error={self.local_marginal_error:.3g}, dual_violation={self.dual_violation:.3g}, "
            f"cost_error={self.cost_error:.3g}, strict_gap={self.strict_gap:.3g}, optimal={self.optimal()})"
        )


def certify(
    x,
    y,
    a,
    b,
    plan,
    *,
    m=None,
    unbalanced=None,
    unbalanced_type: str = "TV",
    p: float = 2,
    threads: int = 0,
    penalty=None,
    penalty_grad=None,
    penalty_hess=None,
    penalty_law=None,
    penalty_grad_a=None,
    all_pairs: bool = True,
) -> Certificate:
    """The certificate of a plan of the geometric cost, under the problem of its solve."""
    if plan.potential_source is None or plan.potential_target is None:
        raise ValueError("deblais: certify needs the potentials of the plan (options potentials=True)")
    kernels, _, unbalanced_type, _ = _penalty_function(
        None, None, unbalanced, unbalanced_type, penalty, penalty_grad, penalty_hess, penalty_law, penalty_grad_a
    )
    settings = _solver_settings(
        None, None, p=p, threads=threads, m=m, unbalanced=unbalanced, unbalanced_type=unbalanced_type, kernels=kernels
    )
    px, py, ma, mb = _float_inputs(*_input_views(x, y, a, b, settings=settings))

    def array(v, dtype):
        return np.ascontiguousarray(_numpy_data(v), dtype=dtype)

    if plan.potential_mass is None and m is not None:
        raise ValueError("deblais: certify needs the potential of the transported mass of a partial plan")
    r = _core.certify(
        px,
        py,
        ma,
        mb,
        array(plan.source, np.int32),
        array(plan.target, np.int32),
        array(plan.mass, np.float64),
        float(_numpy_data(plan.cost)),
        array(plan.potential_source, np.float64),
        array(plan.potential_target, np.float64),
        None if plan.potential_mass is None else float(_numpy_data(plan.potential_mass)),
        settings,
        bool(all_pairs),
    )
    return Certificate(r)


def solve(
    x,
    y,
    a=None,
    b=None,
    *,
    m=None,
    unbalanced=None,
    unbalanced_type: str = "TV",
    p: float = 2,
    method: str = "auto",
    threads: int = 0,
    potentials: bool = True,
    flows: str = "auto",
    mass_tolerance: float = 1e-6,
    sweeps: int = -1,
    cell: int = 0,
    auction: bool = True,
    reverse_bids: bool = False,
    pool: int = 0,
    helpers: int = -1,
    min_size: int = 0,
    orientation: str = "auto",
    race_auction: bool = False,
    penalty=None,
    penalty_grad=None,
    penalty_hess=None,
    penalty_law=None,
    penalty_grad_a=None,
    start=None,
) -> Plan:
    r"""Exact optimal transport between two weighted point clouds, cost \(|x - y|^p\).

    Solves

    \[
    \min_{P \ge 0} \; \sum_{i,j} P_{ij} \, |x_i - y_j|^p
    \quad \text{subject to} \quad
    \sum_j P_{ij} = a_i, \qquad \sum_i P_{ij} = b_j .
    \]

    with marginals \(a\) and \(b\). The result is an optimal vertex of the
    transport polytope, not an approximation: there is no regularization and
    no tolerance to tune. The cost matrix is never stored, so the memory is
    linear in the number of points.

    :param x: source points, shape ``(n, d)`` or ``(n,)``: a NumPy array (or
        anything ``numpy.asarray`` accepts) or a PyTorch tensor, on any device.
        The solve itself runs on the CPU in double precision.
    :param y: target points, shape ``(m, d)`` or ``(m,)``.
    :param a: masses of the sources, shape ``(n,)``, non negative. By default
        the uniform probability measure.
    :param b: masses of the targets, shape ``(m,)``. The totals of ``a`` and
        ``b`` must agree up to ``mass_tolerance`` in balanced mode; ``b`` is
        then rescaled to the total of ``a``.
    :param m: optional total mass for partial transport, in
        ``[0, min(sum(a), sum(b))]``. The row and column sums are bounded by
        ``a`` and ``b``, without normalization, and sum to ``m`` up to rounding.
        Near the smaller marginal total, summation roundoff in ``a.sum()`` or
        ``b.sum()`` is snapped to that exact total without increasing capacities.
        Zero returns an empty plan, including for all-zero capacities.
        All methods support partial transport. The line path uses ordered
        Monge pricing; multiscale and decomposition retain unused capacities
        in reservoirs through their coarse and local problems. The auctions
        do not apply to a partial plan. Atoms without capacity are left out of
        the solve and receive the largest feasible potentials afterwards.
        Unit costs must fit the matrix solver's floating-point range.
        ``flows="integer"`` requires integer capacities and integer ``m``.
        A PyTorch scalar supports a first derivative when potentials are enabled.
    :param unbalanced: optional penalty \(\lambda \ge 0\) for unbalanced transport.
        The plan minimizes \(\sum_{ij} P_{ij} C_{ij} + \lambda \sum_i |\sum_j P_{ij} - a_i|
        + \lambda \sum_j |\sum_i P_{ij} - b_j|\): the masses are not normalized,
        a unit moves while it costs less than \(2\lambda\), and the plan
        chooses its amount, returned as ``transported_mass``. ``cost`` includes
        the penalties. Excludes ``m``. The methods of partial transport
        apply, with the same rules for ``"auto"``. A PyTorch scalar supports a first derivative.
        A pair ``(penalty of the sources, penalty of the targets)`` gives
        each side its own, and ``math.inf`` fixes a side: its marginal is then
        its masses, and the other side alone gains or loses mass. One penalty
        at least must be finite. A side whose penalty is 0 is free of charge.
        With the total variation, the side that pays more never holds more
        than its masses; the side that pays less may: a unit that the other
        side would leave is shipped to or from its nearest point, when the
        cost to it plus the smaller penalty is less than the larger one.
        Every point of that side may hold such mass, the ones without mass
        included: remove them from the cloud if they must not.
    :param unbalanced_type: what ``unbalanced`` multiplies, with \(r\) a marginal
        of the plan and \(a\) the masses given on that side:

        - ``"TV"``, the total variation \(\lambda \sum_i |r_i - a_i|\) above: mass
          moves or stays, the plan is sparse and the unmatched mass is whole.
        - ``"KL"``, the Kullback-Leibler divergence
          \(\lambda \sum_i (r_i \log(r_i / a_i) - r_i + a_i)\): every point
          with mass ships some, \(r_i = a_i e^{-f_i/\lambda}\). Points without
          mass are left out.
        - ``"L2"``, the quadratic penalty \(\tfrac{\lambda}{2} \sum_i (r_i - a_i)^2\):
          \(r_i = \max(a_i - f_i/\lambda, 0)\), and a point may ship more than it holds.

        ``"KL"`` and ``"L2"`` are solved exactly too, by a simplex on forests,
        with ``method="auto"`` and real flows; the other options of the
        methods are not used. They are fastest for ``p=2`` in dimension
        1 to 3. ``cost`` includes the penalty, the potentials are the dual
        solution, and PyTorch differentiates the cost with respect to the
        points, the masses and \(\lambda\).
    :param penalty: a divergence
        \(D(r \mid a)\) of your own, in place of the
        three of ``unbalanced_type``: the plan pays
        \(\lambda \sum_i D(r_i \mid a_i)\) on each side, with \(\lambda\) given by
        ``unbalanced`` (one weight or a pair, ``math.inf`` fixing a side). It
        is given in one of two forms:

        - a Symox expression of ``r, a = deblais.penalty_symbols()``,
          differentiated symbolically and compiled to native code;
        - a C++17 lambda string ``"[](double r, double a) { return ...; }"``,
          with ``penalty_grad`` its derivative in \(r\) in the same form.

        A pair gives the sources and the targets each their divergence. For
        every \(a > 0\), \(D\) must be convex in \(r\), with a derivative
        that does not decrease and becomes positive. The plan is exact: it
        is the fixed point of quadratic problems tangent to \(D\), each
        solved by the simplex on forests of ``"L2"``. \(D\) may have linear
        pieces (a Huber function) and corners (the total variation: give
        there a slope between those of the two sides), and a range of
        masses that starts above zero or ends at a ceiling, with an
        infinite value outside. Two sides whose ranges hold no total mass
        in common have no plan: a ``ValueError`` says so. A point without
        mass may receive mass if \(D(1 \mid 0)\) is finite. Otherwise it is
        left out. See `deblais.Divergence` for compilation and derivatives.
    :param penalty_grad: derivative of ``penalty`` in \(r\), for a C++
        lambda. A symbolic penalty takes none.
    :param penalty_hess: optional second derivative in \(r\), in the form of
        ``penalty_grad``. It sets the speed of the solve, not its result:
        without it the derivative is differenced.
    :param penalty_law: experimental. The law of ``penalty``: the marginal
        \(r\) that it asks for at the price \(q\), solution of
        \(D'(r \mid a) + q = 0\), when it is a sum of polynomials of
        \(q\) times exponentials of \(q\) (\(a e^{-q}\) for the
        Kullback-Leibler divergence, \(a - q\) for the quadratic one,
        \(a (1 - q / k)^k\) for the power divergences). The simplex on
        forests then follows the law itself, as it does for ``"KL"`` and
        ``"L2"``, instead of solving tangent quadratic problems. By default
        the law of a symbolic ``penalty`` is read from the expression, when it
        has one, and the other forms have none. A dictionary gives it by
        hand: ``{rate: coefficients}``, the coefficients by increasing degree
        of \(q\), each a number, an array over the points, or a function of
        the masses, for example ``{-1.0: [lambda a: a]}`` for
        \(a e^{-q}\) and ``{0.0: [lambda a: a, -1.0]}`` for \(a - q\); at
        most 8 rates and degree 10. A pair gives the sources and the targets
        each their law, and both sides must have one (or be fixed). The key
        ``"approximate"``, when true, marks a law that follows the one of
        ``penalty`` from near only (a sum of exponentials fitted to it): the
        simplex of that law is then the start of the tangent problems.
        ``False`` uses no law. A law speeds up the solve and never changes
        the plan: the potentials it leads to are checked against
        ``penalty``, and a law that is not the one of ``penalty`` is given
        up (``stats["penalty_law"]`` tells whether the plan comes from it).
        ``"exponentials"`` reads the laws as the default does and, for a
        symbolic ``penalty`` whose marginal is \(a (1 + \kappa q)^{-s}\) with
        \(s\) 1 or 2 (Burg's entropy, the squared Hellinger distance), which
        is no such sum, takes four exponentials that follow it from near: the
        simplex of that law is then the start of the tangent problems. It is
        not the default because the solver's own start, the problem seen
        from afar, is the faster one on every case measured.
    :param p: exponent of the cost, positive. The default, 2, is the squared
        Euclidean cost of the Wasserstein-2 distance, on which the automatic
        mode was tuned. Any other exponent is solved exactly, but the
        automatic mode is not always the fastest there: `tune` finds better
        options for a given shape of problem.
    :param method: ``"auto"`` chooses from the dimension and the sizes (see
        `recipe`): ``"line"`` (\(d = 1\), \(p \ge 1\); closed form for
        balanced transport, Monge pricing from scratch for partial and
        unbalanced transport, which ``"auto"`` does not take),
        ``"simplex"``, ``"multiscale"`` or ``"decomposition"``. All of them
        are exact.
    :param threads: number of threads, 0 for the OpenMP default.
    :param potentials: also return the Kantorovich potentials.
    :param flows: ``"auto"`` uses integer flows when the masses are integers,
        or uniform with as many sources as targets, within the supported range.
        For nonuniform integers the simplex perturbs the masses to break ties
        and recovers exact integer flows. Other masses use real flows.
        ``"integer"`` forces integer arithmetic throughout and ``"real"``
        solves the original problem with double arithmetic.
    :param mass_tolerance: largest relative difference between the totals of ``a`` and ``b``.
    :param sweeps: sweeps of the domain decomposition per level, < 0: automatic (2).
    :param cell: target number of sources per basic cell. With ``0``, `recipe`
        chooses 384 below 300,000 points on the larger side and 512 otherwise.
    :param auction: solve the levels of assignment problems by an auction.
    :param reverse_bids: alternate forward and reverse bids in the auctions
        (the targets bid for the sources too). It ends the price wars of a
        cloud concentrated against a spread out one (20 s instead of 300 s for
        a million points from a Gaussian against a million uniform ones in the
        plane), but can make the solve two to three times longer on clouds in clusters: off by
        default, tried by `tune`.
    :param pool: arcs kept per source by the simplex, 0: automatic (48).
    :param helpers: pricing helper threads of the simplex, < 0: automatic.
    :param min_size: size of the coarsest level of the multiscale start, 0: automatic (100 to 3000, a sixth of the points at most, 100 for a partial or unbalanced plan).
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
    :returns: the optimal `Plan`.
    :raises ValueError: on invalid shapes, masses or options.
    """
    kernels, laws, unbalanced_type, divergences = _penalty_function(
        a, b, unbalanced, unbalanced_type, penalty, penalty_grad, penalty_hess, penalty_law, penalty_grad_a
    )
    settings = _solver_settings(
        a,
        b,
        p,
        method,
        threads,
        potentials,
        flows,
        mass_tolerance,
        sweeps,
        cell,
        auction,
        reverse_bids,
        pool,
        helpers,
        min_size,
        orientation,
        race_auction,
        m,
        unbalanced,
        unbalanced_type,
        kernels,
        start=start,
    )
    return _solve_prepared(x, y, a, b, settings, m, unbalanced, unbalanced_type, laws, divergences)


def _dia_cost_csr(cost):
    """Preserve zero-priced routes inside each stored SciPy DIA band."""
    from scipy.sparse import csr_matrix

    n, m = cost.shape
    rows, cols, prices = [], [], []
    for offset, band in zip(cost.offsets, cost.data):
        # DIA uses column-aligned storage: band[j] prices (j - offset, j).
        # Columns beyond the band buffer and out-of-shape padding are absent.
        offset = int(offset)
        start = max(0, offset)
        stop = min(m, band.size, n + offset)
        if start < stop:
            j = np.arange(start, stop, dtype=np.intp)
            rows.append(j - offset)
            cols.append(j)
            prices.append(band[start:stop])
    if not prices:
        return csr_matrix(cost.shape, dtype=cost.dtype)
    return csr_matrix((np.concatenate(prices), (np.concatenate(rows), np.concatenate(cols))), shape=cost.shape)


def solve_matrix(
    cost,
    a=None,
    b=None,
    *,
    m=None,
    unbalanced=None,
    unbalanced_type: str = "TV",
    flows: str = "auto",
    threads: int = 0,
    potentials: bool = True,
    mass_tolerance: float = 1e-6,
    penalty=None,
    penalty_grad=None,
    penalty_hess=None,
    penalty_law=None,
    penalty_grad_a=None,
    start=None,
) -> Plan:
    """Solve balanced, fixed-mass partial or unbalanced transport with a rectangular cost matrix.

    Pass a dense real array, a dense PyTorch tensor, or a SciPy sparse matrix
    or sparse array. Costs may be negative. Their absolute values must be
    finite and at most ``np.finfo(float).max / (4 * (n + m))``. For sparse
    inputs the coordinates list the allowed routes. A route listed with
    price zero is free. An omitted route cannot carry mass.
    Duplicate entries are summed following SciPy convention. The network
    simplex prices the stored arcs directly. An infeasible support raises ValueError.

    The marginals, flow units, threads and potentials follow `solve`. Omitted
    marginals are uniform probabilities. The returned plan has `p=None` and
    its cost is the sum of shipped mass times the supplied arc cost. For a
    dense PyTorch cost, its gradient is the transport plan.

    :param m: optional total mass to transport, finite and between zero and
        the smaller marginal total. With this argument, row sums are at most
        ``a``, column sums at most ``b``, and their total is ``m``. Capacities
        are not normalized and ``mass_tolerance`` does not relax these bounds.
        A request within summation roundoff of the smaller total uses that
        exact total, so ``m=b.sum()`` can fill all targets despite a rounded sum.
        Zero returns an empty plan. Sparse support can make a positive ``m``
        infeasible even when the marginal totals suffice. A PyTorch scalar
        supports gradients when ``potentials=True``.
        In partial mode, ``flows="integer"`` requires integer capacities and
        an integer ``m`` within the native flow range.
    :param unbalanced: optional penalty for unbalanced transport, finite and
        nonnegative, as in `solve`: each unit of mass that a source keeps or
        that a target misses pays it. The costs must then be nonnegative.
        With sparse costs, mass without a stored route stays and pays the
        penalty. Excludes ``m``. A pair ``(penalty of the sources, penalty of
        the targets)`` gives each side its own, as in `solve`, and
        ``math.inf`` fixes a side: each of its points with mass then needs a
        stored route.
    :param unbalanced_type: the penalty of ``unbalanced``, as in `solve`:
        ``"TV"``, the total variation, ``"KL"``, Kullback-Leibler, or
        ``"L2"``, quadratic. The last two take a dense matrix, read every
        pair of it, and return real flows.
    :param penalty: a divergence of one's own in place of ``unbalanced_type``,
        on a dense matrix, with ``penalty_grad``, ``penalty_hess`` and
        ``penalty_law`` as in `solve`.
    """
    kernels, laws, unbalanced_type, divergences = _penalty_function(
        a, b, unbalanced, unbalanced_type, penalty, penalty_grad, penalty_hess, penalty_law, penalty_grad_a
    )
    # A penalty other than the total variation goes through the options of a solve of clouds, which hold it.
    smooth = None
    if unbalanced is not None and _penalty_type(unbalanced_type) != "TV":
        if hasattr(cost, "tocsr"):
            raise ValueError(
                f"deblais: the penalty {_penalty_type(unbalanced_type)} takes a dense cost matrix; "
                "a sparse one takes the total variation, deblais.TV"
            )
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
    matrix = _with_shape(cost)
    if len(matrix.shape) != 2:
        raise ValueError("deblais: cost must be a two-dimensional real matrix")
    n, cols = matrix.shape
    if not (0 < n < 1 << 29 and 0 < cols < 1 << 29):
        raise ValueError("deblais: matrix dimensions must be positive and below 2^29")

    matrix, ma, mb = _real_arrays(matrix, *_mass_views(a, b, n, cols))
    ma, mb = _float_array(ma), _float_array(mb)
    sparse = hasattr(matrix, "tocsr")
    if sparse:
        matrix = _dia_cost_csr(matrix) if getattr(matrix, "format", None) == "dia" else matrix.tocsr()
        if not matrix.has_canonical_format:
            matrix = matrix.copy()
            matrix.sum_duplicates()
        values = matrix.data
    else:
        matrix = _numpy_data(matrix)
        values = matrix
    if unbalanced is not None and values.size and values.min() < 0:
        raise ValueError("deblais: unbalanced transport needs nonnegative costs")
    if smooth is not None:
        if laws is not None and any(law is not None for law in laws):
            from ._jit import _law_values

            smooth.set_penalty_laws(_law_values(laws[0], ma), _law_values(laws[1], mb))
        settings.set_penalty(smooth)
    if sparse:
        r = _core.solve_csr(values, matrix.indptr, matrix.indices, n, cols, ma, mb, settings)
    else:
        r = _core.solve_dense(matrix, ma, mb, settings)
    return _plan(
        r,
        cost,
        None,
        a,
        b,
        (n, cols),
        None,
        None,
        (ma, mb),
        transported_mass=m,
        unbalanced=unbalanced,
        unbalanced_type=unbalanced_type,
        divergences=divergences,
    )


def _grid_parameters(shape: tuple, spacing, origin, name: str):
    d = len(shape)

    def as_axes(value):
        if isinstance(value, (list, tuple, range)):
            if len(value) not in (1, d) or any(
                isinstance(v, (list, tuple, range)) or getattr(v, "shape", ()) != () for v in value
            ):
                raise ValueError
        else:
            value = _with_shape(value)
            if tuple(value.shape) not in ((), (1,), (d,)):
                raise ValueError
        return np.broadcast_to(np.asarray(_numpy(value), dtype=np.float64), (d,))

    try:
        sp, org = as_axes(spacing), as_axes(origin)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"deblais: the spacing and the origin of {name} must be numbers or one per axis ({d})"
        ) from None
    if not (np.all(sp > 0) and np.all(np.isfinite(sp)) and np.all(np.isfinite(org))):
        raise ValueError(f"deblais: the spacing of {name} must be positive and finite, and its origin finite")
    for n, step, start in zip(shape, sp, org):
        _core.check_grid_axis(n, step, start)
    return sp, org


def _grid_points(shape: tuple, spacing, origin) -> np.ndarray:
    """The points of the cells of a grid, row-major, shape (cells, ndim)."""
    axes = [_core.grid_axis(n, step, start) for n, step, start in zip(shape, spacing, origin)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(shape))


def solve_grid(
    a,
    b,
    *,
    spacing=1.0,
    origin=0.0,
    target_spacing=None,
    target_origin=None,
    penalty=None,
    penalty_grad=None,
    penalty_hess=None,
    penalty_law=None,
    penalty_grad_a=None,
    **options,
) -> Plan:
    r"""Exact optimal transport between two grids of masses: images, volumes.

    ``a`` and ``b`` hold one mass per cell, as arrays of the same number of
    dimensions \(d\) (shapes may differ). The cell of index
    \((k_0, \dots, k_{d-1})\) is the point
    \(x_\ell = \mathrm{origin}_\ell + k_\ell \, \mathrm{spacing}_\ell\).
    The problem is the one of `solve` between these points; the arcs and the
    potentials of the plan index the cells by their row-major flat index
    (``np.unravel_index(plan.source, a.shape)`` gives the cells, and
    ``plan.potential_source.reshape(a.shape)`` the potential as an image).

    In balanced transport empty cells are left out of the solve and their
    potentials completed afterwards: images with large empty regions cost
    what their non empty cells cost. For the squared cost, this completion
    uses the separable c-transform of the grids (linear in the number of
    cells). For unbalanced transport, whether an empty cell can take
    part depends on its penalty, as in `deblais.unbalanced.solve_grid`.

    :param a: masses of the source cells, a NumPy array or a PyTorch tensor
        of shape ``(n_0, ..., n_{d-1})``, non negative.
    :param b: masses of the target cells, ``d`` dimensions as well. The
        totals must agree up to ``mass_tolerance``, as in `solve`, unless
        ``m`` prescribes the transported mass: the masses of the cells are
        then capacities, and the empty cells are left out in the same way.
    :param spacing: distance between two cells of ``a``, a number or one per axis.
    :param origin: position of the cell of index zero of ``a``, a number or one per axis.
    :param target_spacing: spacing of ``b``, by default that of ``a``.
    :param target_origin: origin of ``b``, by default that of ``a``.
    :param options: the options of `solve` (``p``, ``threads``, ``potentials`` ...).
    :returns: the optimal `Plan`, in the type of ``a`` and ``b``.
    :raises ValueError: on invalid shapes, masses or options.
    """
    kernels, laws, kind, divergences = _penalty_function(
        a,
        b,
        options.get("unbalanced"),
        options.get("unbalanced_type", "TV"),
        penalty,
        penalty_grad,
        penalty_hess,
        penalty_law,
        penalty_grad_a,
    )
    if kernels is not None:
        options = dict(options, unbalanced_type=kind, kernels=kernels)
    settings = _solver_settings(a, b, **options)
    a, b = _with_shape(a), _with_shape(b)
    sa, sb = tuple(a.shape), tuple(b.shape)
    if len(sa) != len(sb) or len(sa) == 0:
        raise ValueError(f"deblais: a and b must be grids of the same number of dimensions, got shapes {sa} and {sb}")
    if len(sa) > _core.max_dim:
        raise ValueError(f"deblais: solve_grid supports dimensions 1 to {_core.max_dim}, got {len(sa)}")
    for name, shape in (("a", sa), ("b", sb)):
        if min(shape) <= 0:
            raise ValueError(f"deblais: {name} must have at least one cell per axis, got shape {shape}")
        if prod(shape) >= 1 << 29:
            raise ValueError("deblais: grid shapes must have fewer than 2^29 cells each")
    settings.check_dimension(len(sa))
    source_axes = _grid_parameters(sa, spacing, origin, "a")
    target_axes = _grid_parameters(
        sb,
        spacing if target_spacing is None else target_spacing,
        origin if target_origin is None else target_origin,
        "b",
    )
    a, b = _real_arrays(a, b)
    x = _grid_points(sa, *source_axes)
    y = _grid_points(sb, *target_axes)
    return _solve_prepared(
        x,
        y,
        a.reshape(-1),
        b.reshape(-1),
        settings,
        options.get("m"),
        options.get("unbalanced"),
        options.get("unbalanced_type", "TV"),
        laws,
        divergences,
    )


def _exact_mass_gradients(f, g, a, b, grad_a, grad_b, repair_a, repair_b):
    from fractions import Fraction

    def total(m):
        return sum(map(Fraction, m)) if m is not None else Fraction(1)

    a_total, b_total = total(a), total(b)
    if b is None:
        mean = sum(map(Fraction, g)) / len(g)
    else:
        mean = sum(Fraction(w) * Fraction(price) for w, price in zip(b, g) if w) / b_total
    scale = a_total / b_total

    def rounded(value):
        try:
            return float(value)
        except OverflowError:
            return np.inf if value > 0 else -np.inf

    for prices, result, repair, is_source in ((f, grad_a, repair_a, True), (g, grad_b, repair_b, False)):
        if repair.any():
            unique, inverse = np.unique(prices[repair], return_inverse=True)
            values = [rounded(Fraction(t) + mean if is_source else scale * (Fraction(t) - mean)) for t in unique]
            result[repair] = np.asarray(values)[inverse]


def _mass_gradients(f, g, a, b):
    """Differentiate target normalization, keeping the balanced dual representative at equal totals."""
    total_a = np.longdouble(1) if a is None else a.sum(dtype=np.longdouble)
    total_b = np.longdouble(1) if b is None else b.sum(dtype=np.longdouble)
    # Keep the balanced convention at equal totals up to double roundoff.
    da, db = float(total_a), float(total_b)
    if abs(da - db) <= 4 * np.finfo(float).eps * max(da, db):
        return f, g
    if np.all(g == g[0]):
        with np.errstate(over="ignore"):
            return f + g[0], np.zeros_like(g)

    wide = np.finfo(np.longdouble)
    prices = np.asarray(g, dtype=np.longdouble)
    denominator = len(g) if b is None else total_b
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        # Weight prices before dividing. A tiny normalized weight can round
        # to zero while its contribution to the mean remains representable.
        terms = prices if b is None else b * prices
        mean = terms.sum(dtype=np.longdouble) / denominator
        magnitude = np.abs(terms).sum(dtype=np.longdouble) / denominator
        ratio = total_a / total_b
        source = f + mean
        centered = prices - mean
        grad_a = source.astype(np.float64)
        grad_b = (centered * ratio).astype(np.float64)
        # When contributions almost cancel, neither an intermediate mean nor
        # a change of dual gauge may determine which bits survive. Recover
        # only the affected returned entries from the original binary inputs.
        threshold = min(0.01, 4 * wide.eps / np.finfo(float).eps)
        repair_a = ~np.isfinite(grad_a) | (np.abs(source) < threshold * (np.abs(f) + magnitude))
        repair_b = ~np.isfinite(grad_b) | (np.abs(centered) < threshold * (np.abs(prices) + magnitude))
        # Also works on ABIs where long double has binary64 range.
        lost_terms = b is not None and ((b != 0) & (prices != 0) & (np.abs(terms) < wide.tiny)).any()
        if not np.isfinite(magnitude) or lost_terms or (magnitude < wide.tiny and terms.any()):
            repair_a[:] = repair_b[:] = True
        if not np.isfinite(ratio) or ratio < wide.tiny:
            repair_b[:] = True
    if repair_a.any() or repair_b.any():
        _exact_mass_gradients(f, g, a, b, grad_a, grad_b, repair_a, repair_b)
    return grad_a, grad_b


def _smooth_penalty(kind, penalties, r, shape, raw_masses):
    """Derivatives of the cost of a Kullback-Leibler or quadratic plan: by the masses, and by the penalty of each side."""
    grads, left = [], []
    for side, n, potential, given, penalty in zip(
        ("source", "target"), shape, (r["potential_source"], r["potential_target"]), raw_masses, penalties
    ):
        masses = np.full(n, 1.0 / n) if given is None else np.asarray(given, dtype=np.float64)
        held = np.bincount(r[side], weights=r["mass"], minlength=n)
        if potential is None:
            grads.append(None)
        elif penalty == np.inf:  # a fixed marginal, as in balanced transport
            grads.append(potential)
        elif penalty == 0:  # a marginal free of charge: its masses do not count
            grads.append(np.zeros(n))
        elif kind == "KL":
            # d/da of penalty * KL(r | a) at r = a exp(-f / penalty)
            with np.errstate(over="ignore"):
                grads.append(-penalty * np.expm1(-potential / penalty))
        else:
            # d/da of penalty / 2 * (r - a)^2 at r = max(a - f / penalty, 0)
            grads.append(np.minimum(potential, penalty * masses))
        if penalty == np.inf:
            left.append(0.0)
        elif kind == "KL":
            some = held > 0
            left.append(fsum(held[some] * np.log(held[some] / masses[some])) - fsum(held) + fsum(masses))
        else:
            left.append(fsum((held - masses) ** 2) / 2)
    return grads[0], grads[1], left


def _divergence_penalty(divergences, penalties, r, shape, raw_masses, wanted):
    """Derivatives of the cost of a plan whose penalties are divergences, as _smooth_penalty gives them.

    By the envelope theorem, at the marginal r that the plan holds: weight * dD(r | a)/da for the masses
    (the potential, for the total variation and for a fixed side), and sum D(r | a) for the weight of each
    side. The sums include points with positive input mass or positive marginal.
    """
    grads, left = [], []
    for side, n, potential, given, penalty, values, needed in zip(
        ("source", "target"),
        shape,
        (r["potential_source"], r["potential_target"]),
        raw_masses,
        penalties,
        divergences,
        wanted,
    ):
        masses = np.full(n, 1.0 / n) if given is None else np.asarray(given, dtype=np.float64).reshape(-1)
        held = np.bincount(r[side], weights=r["mass"], minlength=n)
        some = masses > 0
        counted = some | (held > 0)
        value, slope = values(held[counted], masses[counted]) if np.isfinite(penalty) else (None, None)
        if not needed or potential is None:
            grads.append(None)
        elif penalty == np.inf:
            grads.append(np.asarray(potential, dtype=np.float64))
        elif values.native == "TV":
            # Off its corner, weight * sign(a - r); at the corner, where the plan holds the mass given, a slope
            # between -weight and weight: the potential, held there.
            corner = np.abs(held - masses) <= 1e-12 * np.maximum(held, masses)
            slope = np.where(corner, np.clip(potential, -penalty, penalty), penalty * np.sign(masses - held))
            grads.append(slope)
        elif penalty == 0:
            grads.append(np.zeros(n))
        elif values.native is not None:  # Kullback-Leibler and quadratic, from the potential as in their own solve
            grads.append(
                _smooth_penalty(values.native, (penalty, penalty), _one_side(r, side), (n, n), (given, given))[0]
            )
        else:
            if slope is None:
                raise ValueError(
                    "deblais: the gradient of the masses of a divergence in C++ or Python needs grad_a, "
                    "its derivative in a: deblais.Divergence(function, weight, grad=..., grad_a=...)"
                )
            if not some.all():
                # Left out of the solve: what a little mass there would cost depends on D near (0, 0) as a whole.
                raise ValueError(
                    "deblais: the masses of a divergence take a gradient where they are positive; "
                    f"{int((~some).sum())} {side} points have no mass"
                )
            grads.append(penalty * slope)
        left.append(0.0 if not np.isfinite(penalty) else fsum(value))
    return grads[0], grads[1], left


def _one_side(r, side):
    """The arcs and the potential of one side of a result, as the source side of _smooth_penalty reads them."""
    return {
        "source": r[side],
        "mass": r["mass"],
        "potential_source": r[f"potential_{side}"],
        "target": r[side],
        "potential_target": r[f"potential_{side}"],
    }


def _plan(
    r: dict,
    x,
    y,
    a,
    b,
    shape: tuple,
    py: np.ndarray | None,
    p: float | None,
    raw_masses: tuple,
    transported_mass=None,
    coordinate_variation=None,
    unbalanced=None,
    unbalanced_type="TV",
    divergences=None,
) -> Plan:
    """The Plan of a result of the core, in the type of the inputs."""
    fields = dict(
        status=r["status"],
        method=r["method"],
        shape=shape,
        stats=r["stats"],
        p=p,
        transported_mass=r["transported_mass"],
        potential_mass=r["potential_mass"],
    )
    source, target = r["source"].astype(np.int64), r["target"].astype(np.int64)

    sides = _penalty_sides(unbalanced)
    like = next((v for v in (x, y, a, b, transported_mass, *sides) if _is_torch(v)), None)
    if like is None:
        return Plan(
            cost=r["cost"],
            source=source,
            target=target,
            mass=r["mass"],
            potential_source=r["potential_source"],
            potential_target=r["potential_target"],
            _y=py,
            **fields,
        )

    import torch

    ref = x if _is_torch(x) else like
    dtype = ref.dtype if ref.dtype.is_floating_point else torch.get_default_dtype()
    to = dict(device=ref.device, dtype=dtype)
    src = torch.as_tensor(source, device=ref.device)
    tgt = torch.as_tensor(target, device=ref.device)
    mass = torch.as_tensor(r["mass"], **to)
    f = None if r["potential_source"] is None else torch.as_tensor(r["potential_source"], **to)
    g = None if r["potential_target"] is None else torch.as_tensor(r["potential_target"], **to)
    if r["potential_mass"] is not None:
        fields["potential_mass"] = torch.as_tensor(r["potential_mass"], **to)

    kind = "TV" if unbalanced is None else _penalty_type(unbalanced_type)
    smooth = None
    if kind != "TV" and any(_is_torch(v) and v.requires_grad for v in (a, b, *sides)):
        if divergences is None:
            smooth = _smooth_penalty(kind, _penalty_pair(unbalanced, unbalanced_type), r, shape, raw_masses)
        else:
            wanted = tuple(_is_torch(v) and v.requires_grad for v in (a, b))
            smooth = _divergence_penalty(
                divergences, _penalty_pair(unbalanced, unbalanced_type), r, shape, raw_masses, wanted
            )

    # Envelope theorem: the plan and the potentials are constants of the
    # derivative. The cost is differentiated through the points on the arcs,
    # and through the masses with the potentials as gradients.
    cost = torch.as_tensor(r["cost"], **to)
    # Keep the native objective in the forward pass. Zero-valued differences on
    # the active arcs carry the envelope derivatives at the solver's precision.
    double = dict(device=ref.device, dtype=torch.float64)
    if any(_is_torch(v) and v.requires_grad for v in (x, y)):
        if coordinate_variation is not None:
            tx = torch.as_tensor(_torch_input(x), **double).reshape(shape[0], -1)
            ty = torch.as_tensor(y if _is_torch(y) else py, **double).reshape(py.shape)
            variation = coordinate_variation(tx, ty, src, tgt, r["mass"])
        elif p is None:  # dense cost entries
            arc_mass = torch.as_tensor(r["mass"], **double)
            prices = x[src, tgt].to(**double)
            variation = ((prices - prices.detach()) * arc_mass).sum()
        else:
            tx = torch.as_tensor(_torch_input(x), **double).reshape(shape[0], -1)
            ty = torch.as_tensor(y if _is_torch(y) else py, **double).reshape(py.shape)
            from ._torch_power import geometric_variation

            variation = geometric_variation(tx, ty, src, tgt, r, p, raw_masses)
        cost = cost + variation.to(dtype)
    if any(_is_torch(v) and v.requires_grad for v in (a, b)):
        _check_mass_gradients(a, b, f is not None)
        if smooth:
            grad_a, grad_b = smooth[:2]
        elif r["transported_mass"] is not None:
            grad_a, grad_b = r["potential_source"], r["potential_target"]
        else:
            grad_a, grad_b = _mass_gradients(r["potential_source"], r["potential_target"], *raw_masses)
        for weights, grad in ((a, grad_a), (b, grad_b)):
            if _is_torch(weights) and weights.requires_grad:
                if not np.all(np.isfinite(grad)):
                    raise OverflowError("deblais: mass gradient exceeds the numeric range")
                mm = weights.to(**double)
                cost = cost + ((mm - mm.detach()) * torch.as_tensor(grad, **double)).sum().to(dtype)
    if _is_torch(transported_mass) and transported_mass.requires_grad:
        _check_mass_gradients(transported_mass, None, f is not None)
        mm = transported_mass.to(**double)
        cost = cost + ((mm - mm.detach()) * r["potential_mass"]).sum().to(dtype)
    for k, weight in enumerate(sides):
        if not (_is_torch(weight) and weight.requires_grad) or not bool(torch.isfinite(weight).all()):
            continue
        # Each unit that stays on either side pays the penalty once; a smooth penalty is linear in its weight.
        if smooth:
            left = smooth[2][k] if len(sides) == 2 else fsum(smooth[2])
        elif len(sides) == 2:  # the total variation of the marginal of this side
            index, count = (source, shape[0]) if k == 0 else (target, shape[1])
            held = np.bincount(index, weights=r["mass"], minlength=count)
            given = (
                np.full(count, 1.0 / count) if raw_masses[k] is None else np.asarray(raw_masses[k], dtype=np.float64)
            )
            left = float(np.abs(held - given.reshape(-1)).sum())
        else:
            left = fsum((*(fsum(v) if v is not None else 1.0 for v in raw_masses), -2 * r["transported_mass"]))
        mm = weight.to(**double)
        cost = cost + ((mm - mm.detach()) * left).sum().to(dtype)
    if dtype != torch.float64:
        # A positive arc may round to zero (or infinity) in the public tensor.
        fields["_map_mass"] = r["mass"]
    target_values = y if _is_torch(y) else py
    return Plan(
        cost=cost, source=src, target=tgt, mass=mass, potential_source=f, potential_target=g, _y=target_values, **fields
    )


def wasserstein2(x, y, a=None, b=None, **options):
    r"""Squared Wasserstein-2 distance \(W_2^2\) between two weighted point clouds.

    Shorthand for ``solve(x, y, a, b, **options).cost``: a float for NumPy
    inputs, a differentiable scalar tensor for PyTorch inputs. With masses
    that sum to one, its square root is the Wasserstein-2 distance \(W_2\).
    The gradient with respect to the points is that of the envelope theorem,
    \(\nabla_{x_i} W_2^2 = 2 a_i \, (x_i - T(x_i))\) with \(T\) the
    barycentric projection of `Plan.map`.

    For the cost \(|x - y|^p\) with another exponent, use
    ``solve(x, y, a, b, p=p).cost``.
    """
    if _option_scalar(options.get("p", 2)) != 2:
        raise ValueError("deblais: wasserstein2 is the cost p = 2; use solve(x, y, a, b, p=p).cost")
    return solve(x, y, a, b, **options).cost


def tune(x, y, a=None, b=None, *, max_seconds: float = 0, margin: float = 0.03, **options) -> dict:
    """The fastest options of `solve` for these clouds on this machine, found by timing solves.

    `recipe` predicts what ``method="auto"`` does from the dimension and the
    sizes alone; `tune` measures instead. It solves the problem in the
    automatic mode, then changes one choice at a time and keeps a change
    when the solve gets faster by at least ``margin``: the method, the number
    of threads (halved while the time does not grow by more than ``margin``,
    to free the rest of the machine), the coarsest level of the multiscale
    start, the auctions of assignment problems and their reverse bids, which cloud is treated as
    the sources, and the sweeps and cell size of the domain decomposition.

    A typical search tries 10 to 25 configurations. Each is timed with
    one to seven exact solves and the fastest time is kept.

    ```python
    t = deblais.tune(x, y)
    for x, y in batches:
        loss = deblais.wasserstein2(x, y, options=t.options)
    ```

    :param x: source points, as in `solve`.
    :param y: target points.
    :param a: masses of the sources.
    :param b: masses of the targets.
    :param max_seconds: no new configuration is tried after this time, 0: no limit.
    :param margin: relative gain needed to change a choice.
    :param options: starting options of `solve`, among them the exponent
        ``p`` of the cost. An explicit ``method`` is kept, a positive
        ``threads`` is the largest number of threads tried.
    :returns: ``options`` (keyword arguments of `solve`, with ``p`` when it
        is not 2), ``seconds`` (time of
        a solve with them), ``seconds_automatic`` (time in the automatic mode),
        ``trials`` (every configuration timed, with its ``options`` and
        ``seconds``) and ``plan`` (the `Plan` of the clouds).
    """
    settings = _solver_settings(a, b, **options)
    max_seconds, margin = float(_option_scalar(max_seconds)), float(_option_scalar(margin))
    px, py, ma, mb = _float_inputs(*_input_views(x, y, a, b, settings=settings))
    r = _core.tune(px, py, ma, mb, settings, max_seconds, margin)
    if options.get("m") is not None:
        # A plain float in the reusable options loses a float32 m's precision
        # metadata. Export the canonical float64 amount used by these solves.
        for config in [r["options"], *(trial["options"] for trial in r["trials"])]:
            config["m"] = r["result"]["transported_mass"]
    return dict(
        options=r["options"],
        seconds=r["seconds"],
        seconds_automatic=r["seconds_automatic"],
        trials=r["trials"],
        plan=_plan(
            r["result"],
            x,
            y,
            a,
            b,
            (px.shape[0], py.shape[0]),
            py,
            settings.p,
            (ma, mb),
            transported_mass=options.get("m"),
            unbalanced=options.get("unbalanced"),
            unbalanced_type=options.get("unbalanced_type", "TV"),
        ),
    )


def recipe(dim: int, n: int, m: int, p: float = 2, *, partial: bool = False, unbalanced: bool = False) -> dict:
    r"""What ``method="auto"`` chooses for ``n`` sources and ``m`` targets of dimension ``dim``.

    It is a prediction from the sizes alone, measured for the cost ``p = 2``;
    `tune` measures on the clouds, for any cost. The exponent ``p`` only
    matters on the line, where the closed form needs \(p \ge 1\).

    :param partial: predict a fixed-mass partial solve: the multiscale
        start on a line and below 4000 points, the decomposition above.
    :param unbalanced: predict an unbalanced solve, with the rules of a
        partial solve.

    :returns: ``{"method": ..., "sweeps": ..., "cell": ..., "min_size": ...}``.
    """
    dim, n, m = (int(_option_scalar(k)) for k in (dim, n, m))
    return _core.recipe(
        dim, n, m, float(_option_scalar(p)), bool(_option_scalar(partial)), bool(_option_scalar(unbalanced))
    )


def openmp_info() -> dict:
    """The parallel runtime of the compiled core.

    :returns: ``enabled`` (built with OpenMP), ``threads`` (default number of
        threads) and ``runtime`` (path of the OpenMP library in use: the one of
        PyTorch when it is installed, see the installation guide).
    """
    return {"enabled": bool(_core.openmp), "threads": int(_core.max_threads()), "runtime": _openmp.runtime()}
