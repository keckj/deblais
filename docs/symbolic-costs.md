# Compiled costs from a formula

Pass `cost` to `solve` when you have a formula for the cost of moving one unit
from one point to another: deblais compiles it into a kernel, just in time.
`u, v = deblais.symbols(d)` returns two NumPy
object arrays of shape `(d,)` holding [Symox](https://github.com/keckj/symox) symbols. Use indexing, vector
arithmetic and reductions to build one scalar cost and pass it directly as
`cost=`. Functions such as `sqrt`, `log` or `Max` come from `import symox`,
which has the API of [SymPy](https://www.sympy.org/).

Both examples need Linux, a C++17 compiler (`$CXX`, default `c++`) and
Symox 0.1.2 or later: `python -m pip install symox`. Calling `symbols`
without it raises `ImportError`. The squared distance above
`deblais.max_dim` dimensions and C++ lambda strings work without it.

!!! note "SymPy expressions"
    Up to deblais 1.4 the symbols were those of SymPy unless
    `backend="symox"` was given. deblais now reads Symox expressions only,
    and an expression of SymPy raises an error that says so. Code written
    for SymPy changes in one line, `import symox` in place of
    `import sympy`; `backend="symox"` is still accepted.

The formula is compiled as you would have written it by hand: with `-O3`, a
power such as `**2`, `**(3/2)` or `**(-1/2)` as products and square roots
in place of `std::pow`, and a modulo that follows the sign of its divisor.

## Different prices for horizontal and vertical motion

Consider the two diagonals of a unit square. Each source supplies half the
total mass. A horizontal move costs four per unit and a vertical move costs
one. The optimal assignment therefore moves both sources vertically, for a
total cost of one. Squaring the coordinate differences gives a vector of two prices. The dot
product with `[4, 1]` turns it into the scalar price for a route.

```python
--8<-- "examples/jit_anisotropic.py"
```

[Download this example](../examples/jit_anisotropic.py)

## A weighted quartic in any dimension

For coordinate difference \(\delta_d=x_d-y_d\), charge
\((d+1)(\delta_d^2+\delta_d^4/4)\), with axes numbered from zero. The Symox arrays represent the 12 axes. The dot product with
`weights` sums their contributions to the price.
The example checks the result against the same formula evaluated independently
with NumPy and passed to the dense matrix solver.

```python
--8<-- "examples/jit_quartic.py"
```

[Download this example](../examples/jit_quartic.py)

## Position gradients with PyTorch

Symbolic costs support gradients of the optimal cost with respect to the
source and target positions. The solver still computes its objective with
the native kernel. Backward evaluates tensor expressions only on the arcs
of its sparse plan, without constructing a dense cost matrix.

```python
import torch

u, v = deblais.symbols(2)
cost = 4*(u[0]-v[0])**2 + (u[1]-v[1])**4
x = torch.tensor([[0., 0.], [2., 1.]], requires_grad=True)
y = torch.tensor([[1., 0.], [3., 2.]], requires_grad=True)
plan = deblais.solve(x, y, cost=cost)
plan.cost.backward()
print(x.grad, y.grad)
```

This also works with partial transport (`mass=...`), on CPU or CUDA, and with
`options=deblais.Options(potentials=False)` when no mass gradients are requested. Higher coordinate
derivatives keep the returned shipments fixed, as in the geometric solver;
they apply locally while this coupling remains optimal. At nonsmooth points,
the tensor evaluator uses PyTorch's derivative conventions. Piecewise branches
are evaluated only where their conditions hold.

The evaluator supports scalar arithmetic, elementary trigonometric and
hyperbolic functions, exponentials, logarithms, absolute value, min/max,
comparisons, piecewise expressions, floor/ceiling, modulo, erf/erfc,
loggamma, sign and Heaviside. An unsupported symbolic operation raises an
error when coordinate gradients are requested; supply explicit derivatives
to cover additional functions.

For a C++ lambda, provide `cost_grad(x, y)`, returning the two **unit-cost**
derivatives as tensors of shape `(arcs, dimension)`. The arguments are
float64 tensors on the result device. Deblais supplies the transported-mass
weights and accumulates the contributions at each original point.

```python
cost = """[](const double* x, const double* y) {
    double total = 0;
    for (int d = 0; d < D; ++d) total += std::pow(x[d]-y[d], 4);
    return total;
}"""

def cost_grad(x, y):
    derivative = 4*(x-y)**3
    return derivative, -derivative

plan = deblais.solve(x, y, cost=cost, cost_grad=cost_grad)
plan.cost.backward()
```

The callback must return finite floating tensors on the input device.
Implement it with differentiable PyTorch operations, without detaching
the coordinates, to retain higher derivatives. A C++ cost without this
callback still supports solves and mass gradients, but rejects a request
for position gradients.

## Evaluation and cache

`solve(..., cost=cost, mass=amount)` selects [partial transport](partial-transport.md)
with fixed transported mass and marginal capacity bounds, and
`deblais.unbalanced.solve(x, y, a, b, deblais.TV(weight), cost=cost)`
[unbalanced transport](unbalanced-transport.md) under the total variation.
Both use the same compiled cost kernel, evaluated only on original point
pairs. The other penalties take point clouds, grids and dense cost matrices.

The kernel sees the original coordinates as float64. It must return a finite,
deterministic unit cost for each pair and support concurrent calls. Use
trusted expressions because the generated code runs inside your Python process.
The solver visits all pairs once to find a cost bound, then computes rows in
blocks during pricing. This path uses neither W₂ centering nor the geometric
float32 filter. Above `deblais.max_dim` dimensions, `solve(x, y)` without
`cost` compiles the squared Euclidean distance the same way; another exponent
`p` there needs its formula in `cost`.

Changing the point values, numbers of points or masses reuses the compiled
kernel. Changing the dimension or generated source compiles a separate
kernel. The in-memory and disk caches track the resolved compiler executable,
its modification time and arguments, and the include search paths in `CPATH`
and `CPLUS_INCLUDE_PATH`. Additional compiler arguments and preprocessor
directives in the supplied source can refer to files in the current working
directory, so these kernels also distinguish working directories. With the
same compilation settings, later Python processes reuse the library under
`$XDG_CACHE_HOME/deblais/jit` (default `~/.cache/deblais/jit`).

Clear the cache after changing an external header's contents or other inputs
at the same location, such as a compiler wrapper's configuration or a linked
library. The cache checks the compiler identity and search paths on each solve;
it does not read or hash external headers on a cache hit.

```python
removed = deblais.clear_jit_cache()  # number of compiled libraries removed
```

The purge clears this process's cache and the shared files. A running solve
keeps its kernel loaded until it finishes. Clearing the cache or evicting an
unused kernel releases that kernel's loader reference. With PyTorch, custom
costs support mass gradients when potentials are enabled. Symbolic costs
and C++ costs with `cost_grad` also support coordinate gradients.
[Python API](python.md) · [Native C++ callable costs](cpp.md#callable-costs)
