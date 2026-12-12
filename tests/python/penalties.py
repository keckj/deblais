# SPDX-License-Identifier: MIT OR Apache-2.0
"""The penalties of an unbalanced solve, for tests that draw their weights and kinds from parameters."""
import math

import deblais

KINDS = {"TV": deblais.TV, "KL": deblais.KL, "L2": deblais.L2}


def sides(weight, function="TV", *, grad=None, hess=None, grad_a=None, law=False):
    """The penalties of the sources and of the targets, to pass after the masses: `*sides(weight, "KL")`.

    `weight` is one weight for both sides or a pair; an infinite one fixes its side. `function` is "TV", "KL",
    "L2", or the function of a divergence, with its `grad`, `hess` and `grad_a`; each may be a pair, one a side. `law` is
    the law of terms of the engine, which the interface does not take: False is none, as a `deblais.Divergence`
    has it, None reads the law of a symbolic expression, and a dictionary gives it by hand.
    """
    values = (weight, function, grad, hess, grad_a, law)
    count = 2 if any(isinstance(value, (tuple, list)) for value in values) else 1

    def at(value, side):
        return value[side] if isinstance(value, (tuple, list)) else value

    def one(side):
        w, k = at(weight, side), at(function, side)
        if isinstance(w, (int, float)) and w == math.inf:
            return deblais.Fixed()
        if isinstance(k, str) and k.upper() in KINDS:
            return KINDS[k.upper()](w)
        divergence = deblais.Divergence(k, w, grad=at(grad, side), hess=at(hess, side), grad_a=at(grad_a, side))
        divergence._law = at(law, side)
        return divergence

    return tuple(one(side) for side in range(count))
