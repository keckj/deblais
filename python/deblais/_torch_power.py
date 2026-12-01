# SPDX-License-Identifier: MIT OR Apache-2.0
"""Coordinate derivatives of the geometric objective on its active arcs."""

import math

import numpy as np

import torch

from . import _core


class _BinaryProduct(torch.autograd.Function):
    """Compute x*y*2**exponent without rounding a scaled operand out of range."""

    @staticmethod
    def forward(ctx, x, y, exponent):
        ctx.save_for_backward(x, y, exponent)
        x_frac, x_pow = torch.frexp(x)
        y_frac, y_pow = torch.frexp(y)
        total_power = x_pow + y_pow + exponent
        # torch.ldexp multiplies by a floating power of two. Split the scale
        # when this intermediate power overflows although the product fits.
        total_power = torch.where((x != 0) & (y != 0), total_power, torch.zeros_like(total_power))
        first = total_power.clamp(-1020, 1023)
        return torch.ldexp(torch.ldexp(x_frac * y_frac, first), total_power - first)

    @staticmethod
    def backward(ctx, upstream):
        x, y, exponent = ctx.saved_tensors
        gx = _BinaryProduct.apply(upstream, y, exponent).sum_to_size(x.shape) if ctx.needs_input_grad[0] else None
        gy = _BinaryProduct.apply(upstream, x, exponent).sum_to_size(y.shape) if ctx.needs_input_grad[1] else None
        return gx, gy, None


class _PoweredVariation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, source, target, mass, p):
        if p == 1 and x.shape[1] == 1:
            mantissa = torch.as_tensor(mass, device=x.device, dtype=x.dtype)
            exponent = None
        elif p == 2 and np.max(mass, initial=0.) <= np.finfo(float).max / 2:
            # Twice a binary weight is exact throughout this range, including
            # subnormals. Only exceptional displacements need binary rescaling.
            mantissa = 2 * torch.as_tensor(mass, device=x.device, dtype=x.dtype)
            exponent = None
        else:
            ax = x if source is None else x[source]
            ay = y if target is None else y[target]
            mantissa, exponent = _arc_slopes(ax, ay, mass, p)
        ctx.save_for_backward(x, y, source, target, mantissa, exponent)
        ctx.mass = mass
        ctx.p = p
        # The public forward value has already been computed by the solver.
        return x.new_zeros(())

    @staticmethod
    def backward(ctx, upstream):
        x, y, source, target, mantissa, exponent = ctx.saved_tensors
        ax = x if source is None else x[source]
        ay = y if target is None else y[target]
        delta = ax - ay
        absolute_line = ctx.p == 1 and delta.shape[1] == 1
        if absolute_line:
            # The derivative of |x-y| is locally constant. Form it directly
            # so higher derivatives do not subtract two terms of order 1/r.
            diff = delta
            gradient = delta.sign() * mantissa[:, None] * upstream
        elif exponent is None and not upstream.requires_grad and bool(torch.isfinite(delta).all() & (upstream == 1)):
            diff = delta
            gradient = diff * mantissa[:, None]
        else:
            if exponent is None:
                mantissa, exponent = torch.frexp(mantissa)
            # If x-y overflows, halve the displacements and double their scale.
            halve = (~torch.isfinite(delta)).any(-1, keepdim=True)
            diff = torch.where(halve, ax * .5 - ay * .5, delta)
            exponent = exponent[:, None] + halve.to(exponent.dtype)
            weight_frac, weight_exp = torch.frexp(upstream)
            gradient = _BinaryProduct.apply(diff, mantissa[:, None] * weight_frac, exponent + weight_exp)
        if ctx.p != 2 and not absolute_line and torch.is_grad_enabled():
            # Restore the dependence of the radial coefficient on distance
            # when autograd is constructing a higher-order derivative.
            scale = diff.detach().abs().amax(dim=-1)
            _, power = torch.frexp(scale)
            sq = _BinaryProduct.apply(diff, diff, -2 * power[:, None]).sum(-1)
            sq = torch.where(sq > 0, sq, torch.ones_like(sq))
            relative = sq / sq.detach()
            gradient = gradient * relative.pow(ctx.p / 2 - 1)[:, None]
        def accumulate(indices, n, sign):
            raw = gradient if sign == 1 else -gradient
            if indices is None:
                return raw
            result = gradient.new_zeros(n, gradient.shape[1]).index_add(0, indices, raw)
            # Detect significant cancellation, overflow or rounding to a
            # subnormal before the sum. Most rows stay entirely on device.
            with torch.no_grad():
                summed = result[indices]
                low = (raw.abs() < torch.finfo(raw.dtype).tiny) & (diff != 0) & (mantissa[:, None] != 0) & (upstream != 0)
                suspect = (~torch.isfinite(summed) | (raw.abs() * 1e-8 > summed.abs()) | low).any(-1)
            if bool(suspect.any()):
                from ._torch_reduce import recover_rows

                result = recover_rows(result, indices, suspect, ax, ay, ctx.mass, ctx.p, sign, upstream)
            return result

        gx = accumulate(source, x.shape[0], 1) if ctx.needs_input_grad[0] else None
        gy = accumulate(target, y.shape[0], -1) if ctx.needs_input_grad[1] else None
        return gx, gy, None, None, None, None


def _extended_slopes(x, y, mass, p):
    mantissa, exponent = _core.powered_arc_slopes(x.cpu().numpy(), y.cpu().numpy(), mass, p)
    return torch.as_tensor(mantissa, device=x.device), torch.as_tensor(exponent, device=x.device)


@torch.no_grad()
def _arc_slopes(x, y, raw_mass, p):
    """Return m*p*r**(p-2) in binary parts without rounding intermediate powers to zero."""
    if _core.sensitive_power(p):
        return _extended_slopes(x, y, raw_mass, p)
    mass = torch.as_tensor(raw_mass, device=x.device, dtype=x.dtype)
    mass_frac, mass_pow = torch.frexp(mass)
    if p == 2:
        return mass_frac, mass_pow + 1
    delta = x - y
    scale = delta.abs().amax(dim=-1)
    nonzero = scale > 0
    safe_scale = torch.where(nonzero, scale, torch.ones_like(scale))
    radius = safe_scale * (delta / safe_scale[:, None]).square().sum(-1).sqrt()
    # Use the zero coordinate derivative for coincident atoms, also for p <= 1.
    radius = torch.where(nonzero, radius, torch.ones_like(radius))
    prices = torch.where(nonzero, radius.pow(p), torch.zeros_like(radius))
    radius_frac, radius_pow = torch.frexp(radius)
    price_frac, price_pow = torch.frexp(prices)
    p_frac, p_pow = math.frexp(p)
    # Differentiate in Cartesian coordinates: m*p*r**p/r² * (x-y).
    # Differentiating a vector normalized by radius loses tiny components
    # before mass and radial factors can restore their representable gradients.
    coeff = mass_frac * price_frac * p_frac / radius_frac.square()
    mantissa, shift = torch.frexp(coeff)
    exponent = mass_pow + price_pow + p_pow - 2 * radius_pow + shift
    tiny = torch.finfo(delta.dtype).tiny
    exceptional = ~torch.isfinite(prices) | (nonzero & ((prices < tiny) | (scale < tiny)))
    if bool(exceptional.any()):
        ext_frac, ext_pow = _extended_slopes(x[exceptional], y[exceptional], raw_mass[exceptional.cpu().numpy()], p)
        mantissa[exceptional], exponent[exceptional] = ext_frac, ext_pow
    return mantissa, exponent


def geometric_variation(x, y, source, target, result, p, raw_masses):
    def occupied(values, indices, raw, marginal):
        # A feasible uniform marginal touches every point. If it has exactly
        # one arc per point there is no need to count the incidences.
        uniform_once = marginal is None and len(raw) == len(values) and result["status"] == "optimal"
        if values.requires_grad and not uniform_once and (len(raw) > len(values) or (np.bincount(raw) > 1).any()):
            return values, indices
        # A one-to-one gather needs no per-row reduction or accuracy check.
        return values[indices], None

    x, source = occupied(x, source, result["source"], raw_masses[0])
    y, target = occupied(y, target, result["target"], raw_masses[1])
    return _PoweredVariation.apply(x, y, source, target, result["mass"], p)
