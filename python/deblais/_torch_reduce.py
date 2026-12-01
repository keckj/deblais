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
        value = sum(Fraction(u) * Fraction(v) * Fraction(w) * Fraction(2)**int(e)
                    for u, v, w, e in zip(a, b, d, powers) if u and v and w)
        try:
            rounded = float(value)
        except OverflowError:
            rounded = math.inf if value > 0 else -math.inf
        corrected = torch.full_like(total, rounded)
    return _RoundedValue.apply(total, corrected)


def _quadratic_sum(x, y, mass, upstream):
    def as_float(value):
        try:
            return float(value)
        except OverflowError:
            return math.inf if value > 0 else -math.inf

    scale = 2 * Fraction(upstream)
    weights = [scale * Fraction(w) for w in mass]
    return [as_float(sum(w * (Fraction(a) - Fraction(b)) for w, a, b in zip(weights, u, v)))
            for u, v in zip(x.T, y.T)]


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
                sq = sum(t*t for t in d)
                if not sq:
                    continue
                slope = upstream * w * p * sq**(p / 2 - 1)
                for k, t in enumerate(d):
                    term = slope * t
                    sums[k] += term
                    if term:
                        largest[k] = max(largest[k], term.adjusted())
            # Below half the least positive double the result rounds to zero.
            needed = 32 + power_digits + max(
                e - max(-325, value.adjusted() if value else -325) for e, value in zip(largest, sums))
            if needed <= precision:
                return list(map(float, sums))
            precision = needed + 8


def recover_rows(result, indices, suspect, x, y, mass, p, sign, upstream):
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
        scale = sign * upstream.item()
        corrected = []
        start = 0
        for count in counts:
            end = start + count
            args = a[start:end], b[start:end], m[start:end]
            row = _quadratic_sum(*args, scale) if p == 2 else _powered_sum(*args, p, scale)
            corrected.append(row)
            start = end
        values = torch.as_tensor(np.asarray(corrected), device=result.device)
        row_ids = torch.as_tensor(row_ids, device=result.device)
    return result.index_copy(0, row_ids, _RoundedValue.apply(result[row_ids], values))
