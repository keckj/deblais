# SPDX-License-Identifier: MIT OR Apache-2.0
"""Coordinate derivatives of the geometric objective on its active arcs."""

import math

import numpy as np

import torch

from . import _core


class _BinaryProduct(torch.autograd.Function):
    """Compute a binary-scaled product, including an optional upstream weight."""

    @staticmethod
    def forward(ctx, x, y, exponent, weight=None):
        ctx.save_for_backward(x, y, exponent, weight)
        x_frac, x_pow = torch.frexp(x)
        y_frac, y_pow = torch.frexp(y)
        total_power = x_pow + y_pow + exponent
        if weight is not None:
            weight_frac, weight_pow = torch.frexp(weight)
            y_frac = y_frac * weight_frac
            total_power = total_power + weight_pow
        # torch.ldexp first forms a floating power of two. Split the scale
        # and keep the product of up to three fractions normal until the end.
        total_power = torch.where((x != 0) & (y_frac != 0), total_power, torch.zeros_like(total_power))
        first = total_power.clamp(-1019, 1023)
        return torch.ldexp(torch.ldexp(x_frac * y_frac, first), total_power - first)

    @staticmethod
    def backward(ctx, upstream):
        x, y, exponent, weight = ctx.saved_tensors
        factors = () if weight is None else (weight,)
        gx = gy = None
        if ctx.needs_input_grad[0]:
            gx = _BinaryProduct.apply(upstream, y, exponent, *factors).sum_to_size(x.shape)
        if ctx.needs_input_grad[1]:
            gy = _BinaryProduct.apply(upstream, x, exponent, *factors).sum_to_size(y.shape)
        if weight is None:
            return gx, gy, None
        # Differentiate the product itself. Differentiating the frexp fraction
        # would materialize an inverse power of two that can be out of range.
        gw = None
        if ctx.needs_input_grad[3]:
            terms = _BinaryProduct.apply(x, y, exponent, upstream)
            gw = terms.sum_to_size(weight.shape)
            if gw.numel() == 1 and terms.numel() > 1:
                from ._torch_reduce import recover_scalar_product

                gw = recover_scalar_product(gw, terms, x, y, exponent, upstream)
        return gx, gy, None, gw


def _sum_at_endpoint(raw, indices, n, sign, nonzero, x, y, mass, p, upstream, directions=None):
    if sign < 0:
        raw = -raw
    if indices is None:
        return raw
    result = raw.new_zeros(n, raw.shape[1]).index_add(0, indices, raw)
    # Detect cancellation, overflow or subnormal rounding before the sum.
    with torch.no_grad():
        summed = result[indices]
        low = (raw.abs() < torch.finfo(raw.dtype).tiny) & nonzero & (upstream != 0)
        # A Hessian contraction has already multiplied and projected each arc.
        threshold = 1e-8 if directions is None else 0.01
        suspect = (~torch.isfinite(summed) | (raw.abs() * threshold > summed.abs()) | low).any(-1)
    if bool(suspect.any()):
        from ._torch_reduce import recover_rows

        result = recover_rows(result, indices, suspect, x, y, mass, p, sign, upstream, directions)
    return result


class _RadialGradient(torch.autograd.Function):
    """Apply the coordinate Hessian of the fixed shipments on the second backward."""

    @staticmethod
    def forward(ctx, x, y, gx, gy, upstream, mantissa, exponent, mass, p, source, target):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, y, upstream, mantissa, exponent, source, target)
        ctx.mass = mass
        ctx.p = p
        return gx, gy

    @staticmethod
    def backward(ctx, ux, uy):
        endpoints_x, endpoints_y, upstream, mantissa, exponent, source, target = ctx.saved_tensors
        x = endpoints_x if source is None else endpoints_x[source]
        y = endpoints_y if target is None else endpoints_y[target]
        vx = ux if ux is None or source is None else ux[source]
        vy = uy if uy is None or target is None else uy[target]
        directions = (vx, vy)
        if vx is None:
            direction = -vy
        elif vy is None:
            direction = vx
        else:
            direction = vx - vy
        if ctx.p == 2:
            h = _BinaryProduct.apply(direction, mantissa[:, None], exponent[:, None], upstream)
            nonzero = direction != 0
            suspect = (~torch.isfinite(direction)).any(-1)
        else:
            h, nonzero, suspect = _radial_hvp(x, y, direction, ctx.p, mantissa, exponent, upstream)

        if bool(suspect.any()):
            from ._torch_reduce import _RoundedValue, _hessian_sum

            with torch.no_grad():
                xs, ys = (v[suspect].cpu().numpy() for v in (x, y))
                vectors = [v[suspect].cpu().numpy() if v is not None else None for v in directions]
                masses = ctx.mass[suspect.cpu().numpy()]
                values = []
                weight = upstream.item()
                for i, m in enumerate(masses):
                    pair = [v[i : i + 1] if v is not None else None for v in vectors]
                    values.append(_hessian_sum(xs[i : i + 1], ys[i : i + 1], pair, [m], ctx.p, weight))
                values = torch.as_tensor(np.asarray(values), device=x.device)
            h = h.index_copy(0, torch.where(suspect)[0], _RoundedValue.apply(h[suspect], values))
            nonzero = nonzero | suspect[:, None]

        def accumulate(indices, n, sign):
            return _sum_at_endpoint(h, indices, n, sign, nonzero, x, y, ctx.mass, ctx.p, upstream, directions)

        gx = accumulate(source, len(endpoints_x), 1) if ctx.needs_input_grad[0] else None
        gy = accumulate(target, len(endpoints_y), -1) if ctx.needs_input_grad[1] else None
        # The input gradients carry the dependence on the incoming scalar loss weight.
        return gx, gy, ux, uy, None, None, None, None, None, None, None


def _radial_hvp(x, y, direction, p, mantissa, exponent, upstream):
    delta = x - y
    halve = (~torch.isfinite(delta)).any(-1, keepdim=True)
    d = torch.where(halve, x * 0.5 - y * 0.5, delta)
    scale = d.detach().abs().amax(-1, keepdim=True)
    scaled = d / torch.where(scale > 0, scale, torch.ones_like(scale))
    norm = scaled.square().sum(-1, keepdim=True).sqrt()
    norm = torch.where(norm > 0, norm, torch.ones_like(norm))
    unit = scaled / norm
    products = unit * direction
    dot = products.sum(-1, keepdim=True)
    correction = (p - 2) * dot * unit
    projection = direction + correction
    h = _BinaryProduct.apply(projection, mantissa[:, None], exponent[:, None], upstream)
    if torch.is_grad_enabled():
        # The saved coefficient is its value at this point. Restore its
        # dependence on distance for ordinary third and higher derivatives.
        h = h * (norm / norm.detach()).pow(p - 2)

    with torch.no_grad():
        tiny = torch.finfo(d.dtype).tiny
        # Re-evaluate components that lose more than two decimal digits
        # in either the radial projection or its underlying dot product.
        cancel = (direction.abs() + correction.abs()) * 0.01 > projection.abs()
        lost = (
            ((x != y) & (unit.abs() < tiny))
            | ((unit != 0) & (direction != 0) & (products.abs() < tiny))
            | ((unit != 0) & (dot != 0) & (correction.abs() < tiny))
        )
        suspect = (cancel | lost | ~torch.isfinite(h)).any(-1)
        suspect |= dot.squeeze(-1).abs() < 0.01 * products.abs().sum(-1)
        suspect &= (direction != 0).any(-1)
    return h, (projection != 0) & (mantissa[:, None] != 0), suspect


class _PoweredVariation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, source, target, mass, p):
        if p == 1 and x.shape[1] == 1:
            mantissa = torch.as_tensor(mass, device=x.device, dtype=x.dtype)
            exponent = None
        elif p == 2 and np.max(mass, initial=0.0) <= np.finfo(float).max / 2:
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
        radial_graph = torch.is_grad_enabled() and not absolute_line
        if absolute_line:
            # The derivative of |x-y| is locally constant. Form it directly
            # so higher derivatives do not subtract two terms of order 1/r.
            diff = delta
            if torch.is_grad_enabled() and upstream.requires_grad:
                fraction, power = torch.frexp(mantissa)
                gradient = _BinaryProduct.apply(delta.sign(), fraction[:, None], power[:, None], upstream)
            else:
                gradient = delta.sign() * mantissa[:, None] * upstream
        elif exponent is None and not upstream.requires_grad and bool(torch.isfinite(delta).all() & (upstream == 1)):
            diff = delta
            gradient = (diff.detach() if radial_graph else diff) * mantissa[:, None]
        else:
            if exponent is None:
                mantissa, exponent = torch.frexp(mantissa)
            # Halve only overflowing components: halving a different axis
            # can erase a subnormal displacement before its VJP is scaled.
            halve = ~torch.isfinite(delta)
            diff = torch.where(halve, ax * 0.5 - ay * 0.5, delta)
            scaled_exponent = exponent[:, None] + halve.to(exponent.dtype)
            gradient = _BinaryProduct.apply(
                diff.detach() if radial_graph else diff, mantissa[:, None], scaled_exponent, upstream
            )

        def accumulate(indices, n, sign):
            if indices is None:
                return gradient if sign == 1 else -gradient
            nonzero = (diff != 0) & (mantissa[:, None] != 0)
            return _sum_at_endpoint(gradient, indices, n, sign, nonzero, ax, ay, ctx.mass, ctx.p, upstream)

        gx = accumulate(source, x.shape[0], 1) if ctx.needs_input_grad[0] else None
        gy = accumulate(target, y.shape[0], -1) if ctx.needs_input_grad[1] else None
        if radial_graph:
            if exponent is None:
                mantissa, exponent = torch.frexp(mantissa)
            gx, gy = _RadialGradient.apply(x, y, gx, gy, upstream, mantissa, exponent, ctx.mass, ctx.p, source, target)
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
        uniform_once = (
            marginal is None
            and result.get("transported_mass") is None
            and len(raw) == len(values)
            and result["status"] == "optimal"
        )
        if values.requires_grad and not uniform_once and (len(raw) > len(values) or (np.bincount(raw) > 1).any()):
            return values, indices
        # A one-to-one gather needs no per-row reduction or accuracy check.
        return values[indices], None

    x, source = occupied(x, source, result["source"], raw_masses[0])
    y, target = occupied(y, target, result["target"], raw_masses[1])
    return _PoweredVariation.apply(x, y, source, target, result["mass"], p)
