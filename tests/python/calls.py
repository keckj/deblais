"""Calls of the package that several tests make the same way."""

import dataclasses

import deblais
from deblais import _jit
from deblais._options import COMMON, as_options

FIELDS = {field.name for field in dataclasses.fields(deblais.Options)}


def keywords(settings):
    """The keywords of a solve from one dictionary: the fields of `deblais.Options` go in `options`, `m` is `mass`."""
    fields = {name: value for name, value in settings.items() if name in FIELDS}
    call = {{"m": "mass"}.get(name, name): value for name, value in settings.items() if name not in FIELDS}
    return dict(call, options=fields) if fields else call


def solve_compiled(x, y, a=None, b=None, *, mass=None, cost=None, cost_grad=None, options=None):
    """`deblais.solve` through a compiled kernel, with the squared distance when no cost is given.

    The package takes this path by itself for a cost of one's own and above `deblais.max_dim` dimensions; the
    tests take it in small dimensions too, where the geometric methods answer and the two can be compared.
    """
    settings = as_options(options)._only(COMMON, "the compiled path")
    return _jit.solve_jit(x, y, a, b, cost=cost, cost_grad=cost_grad, m=mass, **settings)
