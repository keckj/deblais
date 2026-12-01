# SPDX-License-Identifier: MIT OR Apache-2.0
"""Coordinate derivatives of the geometric objective on its active arcs."""

import torch

from . import _core


class _BinaryScale(torch.autograd.Function):
    """Multiply by a fixed binary coefficient, including on zero coordinates."""

    @staticmethod
    def forward(ctx, value, mantissa, exponent):
        ctx.save_for_backward(mantissa, exponent)
        fraction, power = torch.frexp(value)
        total_power = power + exponent
        # torch.ldexp multiplies by a floating power of two. Split the scale
        # when this intermediate power overflows although the product fits.
        total_power = torch.where(value != 0, total_power, torch.zeros_like(total_power))
        first = total_power.clamp(-1022, 1023)
        return torch.ldexp(torch.ldexp(fraction * mantissa, first), total_power - first)

    @staticmethod
    def backward(ctx, upstream):
        mantissa, exponent = ctx.saved_tensors
        return _BinaryScale.apply(upstream, mantissa, exponent), None, None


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
        gradient = _BinaryScale.apply(diff, mantissa[:, None], exponent)
        if torch.is_grad_enabled():
            # Restore the dependence of the radial coefficient on distance
            # when autograd is constructing a higher-order derivative.
            scale = diff.detach().abs().amax(dim=-1)
            scale = torch.where(scale > 0, scale, torch.ones_like(scale))
            sq = (diff / scale[:, None]).square().sum(-1)
            sq = torch.where(sq > 0, sq, torch.ones_like(sq))
            relative = sq / sq.detach()
            gradient = gradient * relative.pow(ctx.p / 2 - 1)[:, None]
        gradient = upstream * gradient
        return gradient, -gradient, None, None, None


def _powered_variation(x, y, mass, p):
    mantissa, exponent = _core.powered_arc_slopes(x.detach().cpu().numpy(), y.detach().cpu().numpy(), mass, p)
    return _PoweredVariation.apply(x, y, torch.as_tensor(mantissa, device=x.device),
                                   torch.as_tensor(exponent, device=x.device), p)


def _prices(delta, p):
    scale = delta.detach().abs().amax(dim=-1)
    nonzero = scale > 0
    safe_scale = torch.where(nonzero, scale, torch.ones_like(scale))
    unit_sq = (delta / safe_scale[:, None]).square().sum(-1)
    # Select a finite derivative at coincident points, also for p <= 1.
    unit_sq = torch.where(nonzero, unit_sq, torch.ones_like(unit_sq))
    prices = torch.where(nonzero, (safe_scale * unit_sq.sqrt()).pow(p), torch.zeros_like(scale))
    return prices, scale


def geometric_variation(x, y, raw_mass, p):
    mass = torch.as_tensor(raw_mass, device=x.device, dtype=x.dtype)
    delta = x - y
    if p == 2:
        # m*(z²-z0²) = (z-z0)*(m*z) + (z-z0)*(m*z0). Neither square is
        # needed, and both first and second derivatives survive.
        overflow = ~torch.isfinite(delta)
        diff = torch.where(overflow, x * .5 - y * .5, delta)
        weighted = mass[:, None] * diff
        weighted = torch.where(overflow, 2 * weighted, weighted)
        change = (x - x.detach()) - (y - y.detach())
        return (change * weighted + change * weighted.detach()).sum()
    if _core.sensitive_power(p):
        return _powered_variation(x, y, raw_mass, p)
    prices, scale = _prices(delta, p)
    tiny = torch.finfo(delta.dtype).tiny
    exceptional = ~torch.isfinite(prices) | ((scale > 0) & ((prices < tiny) | (scale < tiny)))
    if not bool(exceptional.any()):
        return ((prices - prices.detach()) * mass).sum()
    # Rebuild the ordinary autograd graph with finite arcs only. Masking an
    # already overflowing power would propagate NaNs through its backward.
    prices, _ = _prices(delta[~exceptional], p)
    ordinary = ((prices - prices.detach()) * mass[~exceptional]).sum()
    return ordinary + _powered_variation(x[exceptional], y[exceptional], raw_mass[exceptional.cpu().numpy()], p)
