# SPDX-License-Identifier: MIT OR Apache-2.0
"""Recover coordinate gradients when summing active arcs loses their residual."""

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import torch


class _RoundedValue(torch.autograd.Function):
    """Use a more accurate value while preserving its existing derivative."""

    @staticmethod
    def forward(ctx, original, corrected):
        return corrected

    @staticmethod
    def backward(ctx, upstream):
        return upstream, None


def recover_scalar_product(total, terms, x, y, exponent, upstream):
    """Retain a small residual when contracting an arc derivative with a direction."""
    with torch.no_grad():
        nonzero = (x != 0) & (y != 0) & (upstream != 0)
        small = (terms.abs() < torch.finfo(terms.dtype).tiny) & nonzero
        suspect = ~torch.isfinite(total) | (terms.abs().amax() * 1e-8 > total.abs()) | small.any()
        if not bool(suspect):
            return total
        args = torch.broadcast_tensors(x, y, upstream, exponent)
        a, b, d, powers = (t.detach().cpu().numpy().ravel() for t in args)
        if not (np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(d).all()):
            return total
        value = sum(
            Fraction(u) * Fraction(v) * Fraction(w) * Fraction(2) ** int(e)
            for u, v, w, e in zip(a, b, d, powers)
            if u and v and w
        )
        corrected = torch.full_like(total, _round_fraction(value))
    return _RoundedValue.apply(total, corrected)


def _round_fraction(value):
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _quadratic_sum(x, y, mass, upstream):
    scale = 2 * Fraction(upstream)
    weights = [scale * Fraction(w) for w in mass]
    return [
        _round_fraction(sum(w * (Fraction(a) - Fraction(b)) for w, a, b in zip(weights, u, v)))
        for u, v in zip(x.T, y.T)
    ]


def _powered_sum(x, y, mass, p, upstream):
    p = Decimal(p)
    upstream = Decimal(upstream)
    points = [(tuple(map(Decimal, u)), tuple(map(Decimal, v)), Decimal(w)) for u, v, w in zip(x, y, mass)]
    # Nonintegral radial powers are evaluated with extra digits for the
    # amplification by p and for the cancellation observed in each component.
    power_digits = max(0, p.adjusted())
    precision = 40 + power_digits
    while True:
        with localcontext() as ctx:
            ctx.prec = precision
            sums = [Decimal(0)] * x.shape[1]
            largest = [-1000] * x.shape[1]
            for u, v, w in points:
                d = [a - b for a, b in zip(u, v)]
                sq = sum(t * t for t in d)
                if not sq:
                    continue
                slope = upstream * w * p * sq ** (p / 2 - 1)
                for k, t in enumerate(d):
                    term = slope * t
                    sums[k] += term
                    if term:
                        largest[k] = max(largest[k], term.adjusted())
            # Below half the least positive double the result rounds to zero.
            needed = (
                32
                + power_digits
                + max(e - max(-325, value.adjusted() if value else -325) for e, value in zip(largest, sums))
            )
            if needed <= precision:
                return list(map(float, sums))
            precision = needed + 8


def _hessian_sum(x, y, directions, mass, p, upstream):
    """Sum radial Hessian products for one endpoint before rounding its coordinates."""
    vx, vy = directions
    if vx is None:
        vx = np.zeros_like(vy)
    if vy is None:
        vy = np.zeros_like(vx)
    if p == 2:
        return _quadratic_sum(vx, vy, mass, upstream)

    # For each squared radius S, the vector multiplying S**(p/2-2) is
    # m*p*[S*v + (p-2)*d*(d.v)]. Group equal radii and cancel these
    # rational numerators exactly, including terms outside binary64 range.
    power = Fraction(p)
    grouped = {}
    for a, b, u, v, m in zip(x, y, vx, vy, mass):
        d = [Fraction(u) - Fraction(z) for u, z in zip(a, b)]
        squared = sum(z * z for z in d)
        if not squared:
            continue
        vector = [Fraction(t) - Fraction(z) for t, z in zip(u, v)]
        radial = (power - 2) * sum(z * t for z, t in zip(d, vector))
        weight = Fraction(m) * power * Fraction(upstream)
        row = grouped.setdefault(squared, [0] * len(d))
        for j, (z, t) in enumerate(zip(d, vector)):
            row[j] += weight * (squared * t + z * radial)

    # For modest integer powers with rational radii the entire contraction
    # can be rational, including an exact midpoint between adjacent doubles.
    exponent = power / 2 - 2
    exact = [0] * x.shape[1]
    if power.denominator == 1 and abs(exponent) <= 16:
        for squared, row in list(grouped.items()):
            base = squared
            if exponent.denominator == 2:
                u, v = math.isqrt(squared.numerator), math.isqrt(squared.denominator)
                if u * u != squared.numerator or v * v != squared.denominator:
                    continue
                base = Fraction(u, v)
            scale = base**exponent.numerator
            exact = [a + scale * b for a, b in zip(exact, row)]
            del grouped[squared]
        if not grouped:
            return [_round_fraction(a) for a in exact]

    def dec(q):
        return Decimal(q.numerator) / Decimal(q.denominator)

    power = Decimal(p)
    power_digits = max(0, power.adjusted())
    precision = 48 + power_digits
    while True:
        with localcontext() as ctx:
            ctx.prec = precision
            sums = [dec(a) for a in exact]
            largest = [v.adjusted() if v else -325 for v in sums]
            for squared, row in grouped.items():
                if not any(row):
                    continue
                scale = dec(squared) ** (power / 2 - 2)
                for j, q in enumerate(row):
                    if q:
                        term = scale * dec(q)
                        sums[j] += term
                        if term:
                            largest[j] = max(largest[j], term.adjusted())
            needed = 32 + power_digits + max(e - max(-325, v.adjusted() if v else -325) for e, v in zip(largest, sums))
            if needed <= precision:
                return list(map(float, sums))
            precision = needed + 8


def recover_rows(result, indices, suspect, x, y, mass, p, sign, upstream, directions=None):
    with torch.no_grad():
        rows = torch.zeros(result.shape[0], device=result.device, dtype=torch.bool)
        rows[indices[suspect]] = True
        selected = rows[indices]
        labels = indices[selected].cpu().numpy()
        order = np.argsort(labels, kind="stable")
        row_ids, counts = np.unique(labels, return_counts=True)
        a = x[selected].cpu().numpy()[order]
        b = y[selected].cpu().numpy()[order]
        m = mass[selected.cpu().numpy()][order]
        if directions is not None:
            vectors = [v[selected].cpu().numpy()[order] if v is not None else None for v in directions]
        scale = sign * upstream.item()
        corrected = []
        start = 0
        for count in counts:
            end = start + count
            xs, ys, weights = a[start:end], b[start:end], m[start:end]
            if directions is not None:
                pair = [v[start:end] if v is not None else None for v in vectors]
                row = _hessian_sum(xs, ys, pair, weights, p, scale)
            elif p == 2:
                row = _quadratic_sum(xs, ys, weights, scale)
            else:
                row = _powered_sum(xs, ys, weights, p, scale)
            corrected.append(row)
            start = end
        values = torch.as_tensor(np.asarray(corrected), device=result.device)
        row_ids = torch.as_tensor(row_ids, device=result.device)
    return result.index_copy(0, row_ids, _RoundedValue.apply(result[row_ids], values))
