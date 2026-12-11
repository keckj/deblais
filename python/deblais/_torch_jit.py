# SPDX-License-Identifier: MIT OR Apache-2.0
"""Coordinate derivatives of custom costs, evaluated only on occupied arcs."""

import functools
from fractions import Fraction
import operator

import numpy as np
import torch

from ._torch_power import _BinaryProduct
from ._torch_reduce import _RoundedValue, _round_fraction


@functools.lru_cache(maxsize=64)
def symbolic_cost(expression):
    """Translate the scalar Symox expression graph to tensor operations.

    Piecewise branches receive only their selected coordinates. Evaluating
    both branches with torch.where would differentiate invalid expressions
    on inactive points (for example sqrt(x) when x is negative).
    """
    unary = {
        name: getattr(torch, name)
        for name in (
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "sinh",
            "cosh",
            "tanh",
            "asinh",
            "acosh",
            "atanh",
            "exp",
            "log",
            "floor",
            "ceil",
            "erf",
            "erfc",
            "sign",
        )
    }
    unary.update(Abs=torch.abs, ceiling=torch.ceil, loggamma=torch.lgamma)
    binary = {
        "Pow": torch.pow,
        "Mod": torch.remainder,
        "atan2": torch.atan2,
        "Equality": torch.eq,
        "Unequality": torch.ne,
        "StrictLessThan": torch.lt,
        "LessThan": torch.le,
        "StrictGreaterThan": torch.gt,
        "GreaterThan": torch.ge,
        "Rel(==)": torch.eq,
        "Rel(!=)": torch.ne,
        "Rel(<)": torch.lt,
        "Rel(<=)": torch.le,
        "Rel(>)": torch.gt,
        "Rel(>=)": torch.ge,
    }
    fold = {
        "Add": operator.add,
        "Mul": operator.mul,
        "Min": torch.minimum,
        "Max": torch.maximum,
        "And": torch.logical_and,
        "Or": torch.logical_or,
        "Xor": torch.logical_xor,
    }
    nodes = {}

    def compile_node(expr):
        if expr in nodes:
            return nodes[expr]
        name = getattr(getattr(expr, "func", None), "__name__", "")
        args = getattr(expr, "args", ())
        if expr is True or name == "BooleanTrue":
            evaluate = lambda x, y, cache: torch.ones((), dtype=torch.bool, device=x.device)
        elif expr is False or name == "BooleanFalse":
            evaluate = lambda x, y, cache: torch.zeros((), dtype=torch.bool, device=x.device)
        elif getattr(expr, "is_Symbol", False):
            text = str(expr)
            side, index = text[0], int(text[2:-1])  # validated by _symbolic_source
            evaluate = lambda x, y, cache: (x if side == "x" else y)[:, index]
        elif not getattr(expr, "free_symbols", set()):
            value = float(expr)
            evaluate = lambda x, y, cache: x.new_tensor(value)
        elif name == "Piecewise":
            # Some versions of Symox store ExprCondPair nodes, as SymPy does; others expose a flat sequence.
            pairs = (
                args
                if getattr(getattr(args[0], "func", None), "__name__", "") == "ExprCondPair"
                else zip(args[::2], args[1::2])
            )
            branches = [(compile_node(value), compile_node(condition)) for value, condition in pairs]

            def evaluate(x, y, cache):
                result = x.new_full((len(x),), float("nan"))
                remaining = torch.arange(len(x), device=x.device)
                for value, condition in branches:
                    if not len(remaining):
                        break
                    xx, yy = x[remaining], y[remaining]
                    selected = torch.broadcast_to(condition(xx, yy, {}), (len(remaining),)).bool()
                    indices = remaining[selected]
                    if len(indices):
                        values = torch.broadcast_to(value(x[indices], y[indices], {}), (len(indices),))
                        result = result.index_copy(0, indices, values)
                    remaining = remaining[~selected]
                return result

        else:
            children = [compile_node(arg) for arg in args]
            if name in unary:
                operation = unary[name]
            elif name in binary:
                operation = binary[name]
            elif name in fold:
                combine = fold[name]
                operation = lambda *values: functools.reduce(combine, values)
            elif name == "Not":
                operation = torch.logical_not
            elif name == "Heaviside":

                def operation(value, at_zero=None):
                    at_zero = value.new_tensor(0.5) if at_zero is None else at_zero
                    return torch.where(value == 0, at_zero, (value > 0).to(value.dtype)) + value * 0

            else:
                raise ValueError(
                    f"deblais: symbolic operation {name!r} is unsupported for coordinate gradients; "
                    "supply cost_grad=callable for this cost"
                )
            evaluate = lambda x, y, cache: operation(*(child(x, y, cache) for child in children))

        key = len(nodes)

        def cached(x, y, cache):
            if key not in cache:
                cache[key] = evaluate(x, y, cache)
            return cache[key]

        nodes[expr] = cached
        return cached

    root = compile_node(expression)
    return lambda x, y: torch.broadcast_to(root(x, y, {}), (len(x),))


def _accumulate(unit, mass, upstream, indices, count):
    weights = torch.as_tensor(mass, dtype=unit.dtype, device=unit.device)
    fraction, exponent = torch.frexp(weights)
    terms = _BinaryProduct.apply(unit, fraction[:, None], exponent[:, None], upstream)
    result = unit.new_zeros((count, unit.shape[1])).index_add(0, indices, terms)
    with torch.no_grad():
        if not bool(torch.isfinite(upstream)):
            return result  # propagate a nonfinite outer-loss derivative
        summed = result[indices]
        tiny = torch.finfo(unit.dtype).tiny
        lost = (terms.abs() < tiny) & (unit != 0) & (weights[:, None] != 0) & (upstream != 0)
        suspect = (~torch.isfinite(summed) | (terms.abs() * 1e-8 > summed.abs()) | lost).any(-1)
        if not bool(suspect.any()):
            return result
        rows = torch.unique(indices[suspect]).cpu().numpy()
        index = indices.cpu().numpy()
        values = unit.detach().cpu().numpy()
        weight = Fraction(upstream.item())
        corrected = result.detach().clone()
        for row in rows:
            arcs = np.flatnonzero(index == row)
            scales = [Fraction(float(mass[k])) * weight for k in arcs]
            exact = [
                _round_fraction(sum(s * Fraction(float(values[k, d])) for s, k in zip(scales, arcs)))
                for d in range(unit.shape[1])
            ]
            corrected[row] = torch.as_tensor(exact, device=unit.device, dtype=unit.dtype)
    return _RoundedValue.apply(result, corrected)


class _JitVariation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, source, target, mass, cost, cost_grad):
        ctx.save_for_backward(x, y, source, target)
        ctx.mass, ctx.cost, ctx.cost_grad = mass, cost, cost_grad
        return x.new_zeros(())  # preserve the solver's forward objective

    @staticmethod
    def backward(ctx, upstream):
        x, y, source, target = ctx.saved_tensors
        needed = ctx.needs_input_grad[:2]
        graph = torch.is_grad_enabled()
        if not len(source):
            gx = x * 0 + (y * 0).sum() if needed[0] else None
            gy = y * 0 + (x * 0).sum() if needed[1] else None
            return gx, gy, None, None, None, None, None

        # Build the coordinate graph only for a backward that requests one.
        # The automatic evaluator needs autograd even for a first derivative.
        with torch.set_grad_enabled(graph or ctx.cost_grad is None):
            ax, ay = x[source], y[target]
            if ctx.cost_grad is None:
                prices = ctx.cost(ax, ay)
                if not bool(torch.isfinite(prices).all()):
                    raise ValueError("deblais: symbolic coordinate evaluation produced nonfinite costs")
                inputs = tuple(v for v, need in zip((ax, ay), needed) if need)
                gradients = (
                    torch.autograd.grad(
                        prices, inputs, grad_outputs=torch.ones_like(prices), create_graph=graph, allow_unused=True
                    )
                    if prices.requires_grad
                    else (None,) * len(inputs)
                )
                selected = iter(gradients)
                gradients = tuple(next(selected) if need else None for need in needed)
            else:
                gradients = ctx.cost_grad(ax, ay)
                if not isinstance(gradients, (tuple, list)) or len(gradients) != 2:
                    raise ValueError("deblais: cost_grad must return (gradient_source, gradient_target)")

        outputs = []
        for gradient, arc, indices, points, need in zip(gradients, (ax, ay), (source, target), (x, y), needed):
            if not need:
                outputs.append(None)
                continue
            if gradient is None and ctx.cost_grad is None:
                gradient = torch.zeros_like(arc)
            if (
                not isinstance(gradient, torch.Tensor)
                or gradient.shape != arc.shape
                or gradient.device != arc.device
                or not gradient.is_floating_point()
            ):
                raise ValueError(
                    "deblais: cost_grad must return floating tensors of shape (arcs, dimension) " "on the input device"
                )
            if not bool(torch.isfinite(gradient).all()):
                raise ValueError("deblais: cost coordinate gradients must be finite")
            gradient = gradient.to(arc.dtype)
            if graph:
                # Constant derivatives still have zero coordinate Hessians.
                gradient = gradient + ax * 0 + ay * 0
            outputs.append(_accumulate(gradient, ctx.mass, upstream, indices, len(points)))
        return *outputs, None, None, None, None, None


def coordinate_variation(cost=None, cost_grad=None):
    def variation(x, y, source, target, mass):
        return _JitVariation.apply(x, y, source, target, mass, cost, cost_grad)

    return variation
