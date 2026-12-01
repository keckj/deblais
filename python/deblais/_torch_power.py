# SPDX-License-Identifier: MIT OR Apache-2.0
"""Coordinate derivatives of the geometric objective on its active arcs."""

import math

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
    def forward(ctx, x, y, mantissa, exponent, p):
        ctx.save_for_backward(x, y, mantissa, exponent)
        ctx.p = p
        # The public forward value has already been computed by the solver.
        return x.new_zeros(())

    @staticmethod
    def backward(ctx, upstream):
        x, y, mantissa, exponent = ctx.saved_tensors
        delta = x - y
        # A common factor within an arc cancels in the ratio of norms below.
        halve = (~torch.isfinite(delta)).any(-1, keepdim=True)
        diff = torch.where(halve, x * .5 - y * .5, delta)
        exponent = exponent[:, None] + halve.to(exponent.dtype)
        gradient = _BinaryProduct.apply(diff, mantissa[:, None], exponent)
        if ctx.p != 2 and torch.is_grad_enabled():
            # Restore the dependence of the radial coefficient on distance
            # when autograd is constructing a higher-order derivative.
            scale = diff.detach().abs().amax(dim=-1)
            _, power = torch.frexp(scale)
            sq = _BinaryProduct.apply(diff, diff, -2 * power[:, None]).sum(-1)
            sq = torch.where(sq > 0, sq, torch.ones_like(sq))
            relative = sq / sq.detach()
            gradient = gradient * relative.pow(ctx.p / 2 - 1)[:, None]
        gradient = upstream * gradient
        return gradient, -gradient, None, None, None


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


def geometric_variation(x, y, raw_mass, p):
    mantissa, exponent = _arc_slopes(x, y, raw_mass, p)
    return _PoweredVariation.apply(x, y, mantissa, exponent, p)
