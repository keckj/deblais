# Compiled costs from a formula

Pass `cost` to `solve` when you have a formula for the cost of moving one unit
from one point to another: deblais compiles it into a kernel, just in time.
`u, v = deblais.symbols(d)` returns two NumPy object arrays of shape `(d,)`
holding [Symox](https://github.com/keckj/symox) symbols. Build one scalar
cost from them with indexing, vector arithmetic and reductions, and pass it
as `cost=`. Functions such as `sqrt`, `log` or `Max` come from
`import symox`, which has the API of [SymPy](https://www.sympy.org/).

Both examples need Linux, a C++17 compiler (`$CXX`, default `c++`) and
Symox 0.1.2 or later: `python -m pip install symox`. Without Symox,
`symbols` raises `ImportError`; the squared distance above
`deblais.max_dim` dimensions and C++ lambda strings still work.

deblais reads Symox expressions only, and a SymPy expression raises an
error that says so. Code written for SymPy needs one change: `import symox`
in place of `import sympy`.

The formula is compiled as you would write it by hand: with `-O3`, powers
such as `**2`, `**(3/2)` or `**(-1/2)` as products and square roots rather
than `std::pow`, and a modulo that follows the sign of its divisor.

## Different prices for horizontal and vertical motion

Consider the two diagonals of a unit square. Each source supplies half the
total mass. A horizontal move costs four per unit and a vertical move costs
one, so the optimal assignment moves both sources vertically, for a total
cost of one. Squaring the coordinate differences gives a vector of two
prices; the dot product with `[4, 1]` turns it into the price of a route.

```python
--8<-- "examples/jit_anisotropic.py"
```

[Download this example](../examples/jit_anisotropic.py)

## A weighted quartic in any dimension

For coordinate difference \(\delta_d=x_d-y_d\), charge
\((d+1)(\delta_d^2+\delta_d^4/4)\), with axes numbered from zero. The Symox
arrays hold the 12 axes, and the dot product with `weights` sums their
contributions. The example checks the result against the same formula
evaluated with NumPy and passed to the dense matrix solver.

```python
--8<-- "examples/jit_quartic.py"
```

[Download this example](../examples/jit_quartic.py)

## Position gradients with PyTorch

Symbolic costs support gradients of the optimal cost with respect to the
source and target positions. The solver computes its objective with the
native kernel; the backward pass evaluates tensor expressions only on the
arcs of the sparse plan, without building a dense cost matrix.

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

This also works with partial transport (`mass=...`), on CPU or CUDA, and
with `options=deblais.Options(potentials=False)` when no mass gradients are
requested. Higher coordinate derivatives keep the returned shipments fixed,
as in the geometric solver: they hold locally, while this coupling remains
optimal. At nonsmooth points the tensor evaluator follows PyTorch's
derivative conventions, and piecewise branches are evaluated only where
their conditions hold.

The evaluator supports scalar arithmetic, elementary trigonometric and
hyperbolic functions, exponentials, logarithms, absolute value, min/max,
comparisons, piecewise expressions, floor/ceiling, modulo, erf/erfc,
loggamma, sign and Heaviside. Any other symbolic operation raises an error
when coordinate gradients are requested; supply explicit derivatives to
cover it.

For a C++ lambda, provide `cost_grad(x, y)`, returning the two **unit-cost**
derivatives as tensors of shape `(arcs, dimension)`. The arguments are
float64 tensors on the result device. deblais weights them by the
transported mass and accumulates the contributions at each original point.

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

The callback must return finite floating tensors on the input device. To
keep higher derivatives, write it with differentiable PyTorch operations and
do not detach the coordinates. A C++ cost without this callback still
supports solves and mass gradients, but refuses position gradients.

## Which formulas are solved faster

deblais reads the formula and takes the fastest exact method it can prove
correct, and `deblais.analyze_cost(cost, dim)` says which. No method stores
the costs: **memory stays linear in the number of points**.

![Which formulas are solved faster](tables/formulas-light.png#only-light)
![Which formulas are solved faster](tables/formulas-dark.png#only-dark)

Here `TV` includes two different `TV` weights or one fixed side. The
column of other unbalanced penalties covers the [forest simplex](unbalanced-transport.md#source-and-target),
including mixed penalties, laws and functions. Above dimension 32 the
network simplex prices pairs directly.

## Costs that grow with the distance

Take a cost that depends on the gaps \(x_k - y_k\) alone and never
decreases when any \(|x_k - y_k|\) grows. Over a box of targets, it is
least at the point of the box nearest to the source. Within the dimension
limits above, a full pricing pass prices whole boxes of targets at that point,
skips the boxes that hold no arc of interest, and certifies its plan the
same way. No cost is stored: memory stays linear in the number of points.

deblais proves this property from the formula itself. `deblais.analyze_cost`
tells you whether your cost has it, and where the proof stops when it does
not:

```python
import deblais
import symox

x, y = deblais.symbols(2)
print(deblais.analyze_cost(symox.log(1 + ((x - y) ** 2).sum()), 2))
```

```text
symbolic cost in dimension 2
  as a function of the gaps t_k = x_k - y_k: log(t0**2 + t1**2 + 1)
  depends on x - y alone: yes
  grows with each |x_k - y_k|: yes
  every solve (balanced, partial, unbalanced): boxes of targets, priced at their point nearest to the source
```

The result is a `CostAnalysis`: `gaps_only`, `monotone`, `search`
(`"boxes"` or `"pairs"`), `profile` (the cost in the gaps), and, when the
proof stops, `blocked_by` (the subexpression) and `reason`.

The proof walks the expression tree with composition rules: sums and
products of nonnegative terms, powers, `Abs`, `Min` and `Max`, and the
increasing functions `sqrt`, `exp`, `log` of a positive argument, `atan`,
`tanh`, `asinh`, `sinh`, `erf`, plus `cosh`. It proves:

- the squared, Euclidean, Manhattan, Chebyshev and Minkowski distances and
  their weighted forms, \(|x - y|^p\), a truncated distance `Min(d, c)` and
  \(\log(1 + d)\);
- a square written expanded, \(x^2 - 2xy + y^2\), which deblais then
  compiles in the gaps, \((x - y)^2\), to keep its values monotone to the
  last bit.

It does not prove a cost of the points themselves, a signed gap such as
\((x_0 - y_0)^3\), or a cost that falls with distance, \(e^{-|x - y|^2}\):
their solves price every pair, and are exact all the same. A C++ lambda
string is not read either.

### Scaled Euclidean powers

A formula that is exactly \(|S(x - y)|_2^p\), with \(S\) a diagonal matrix,
goes further. Examples are \(|x - y|^2\), `5 * (x[0] - y[0])**2`,
\(\sqrt{t_0^2 + 4 t_1^2}\) and \(3 |x - y|^3\) (the factor goes into
\(S\)); a sum such as \(|t_0| + |t_1|\), a constant added, or
\(\log(1 + d)\) is not of this form. `analyze_cost` reports it as
`native = (p, scale)`. The solve starts from the plan between the clouds
\(S x\) and \(S y\), computed as for two plain clouds, then prices and
certifies the formula itself. This applies to balanced, partial and total
variation solves up to `deblais.max_dim` dimensions, and to the forest
simplex in dimension 3 at most. With 20,000 uniform points a side in
the plane, balanced, the squared distance written as a formula went from
141 s to 0.4 s (0.3 s as two clouds).

### Coarse starts for other growing costs

When there is no scaled geometric start, a growing formula can use
coarse problems in balanced, partial and total variation solves. This
applies through dimension 32, past 1,024 points on the larger side,
including the default squared cost above `deblais.max_dim`. The points of each cloud, in the spatial order of the boxes, are
grouped by four, each group placed at its point nearest to the barycenter
of its masses. The plan of the same formula between the groups is solved
the same way. The solver keeps the coarse plan as a start only when the
groups are small compared with the moves of the mass, also after
discounting the shift between the two barycenters. Each coarse arc then
hands its mass to pairs of points in increasing order of cost. This start stores
nothing per pair, and the solve still prices and certifies the formula
itself: only the time changes, not the plan. With 20,000 uniform points a
side in the plane, the targets shifted by 0.3 on each axis, and 4 threads,
\(\log(1 + 10\,|x - y|^2)\) takes 4.8 s balanced instead of 122 s.

A Manhattan distance gains less when balanced, because most balanced plans
tie: between these clouds, every pair whose target lies above and to the
right of its source costs the difference of their coordinate sums. The
costs, rounded to doubles, break these ties in their last bit, and reaching
the exact optimum of the rounded costs takes most of the time. A dense
matrix of the same costs is no faster. Partial and `TV` solves escape the
tie.

## Evaluation and cache

`solve(..., cost=cost, mass=amount)` selects [partial transport](partial-transport.md),
with a fixed transported mass and the marginals as capacity bounds.
`deblais.unbalanced.solve(x, y, a, b, penalty, cost=cost)` selects
[unbalanced transport](unbalanced-transport.md), under any of its penalties.
Unbalanced costs must be nonnegative. For a forest solve, `start=plan`
is accepted with a formula proved monotone. A C++ lambda string or a
formula without that proof refuses a nonempty starting plan. Leave `p`
at its default and pass only `threads`, `flows`, `potentials` and
`mass_tolerance` in `options`. The last applies only to balanced transport.

The kernel sees the original coordinates as float64. It must return a
finite, deterministic unit cost for each pair and support concurrent calls.
Use trusted expressions only: the generated code runs inside your Python
process. Without boxes, the solver visits all pairs once to find a cost
bound, then computes rows in blocks during pricing; with boxes, the bound
is the cost across the bounding box of both clouds. The formula is priced in
double precision on the original coordinates. Above `deblais.max_dim`
dimensions, `solve(x, y)` without `cost` compiles the squared Euclidean
distance the same way; any other exponent `p` there needs its formula in
`cost`.

New point values, numbers of points or masses reuse the compiled kernel. A
new dimension or generated source compiles a separate kernel. The in-memory
and disk caches track the resolved compiler executable, its modification
time and arguments, and the include search paths in `CPATH` and
`CPLUS_INCLUDE_PATH`. Extra compiler arguments and preprocessor directives
in the supplied source can refer to files in the current working directory,
so kernels are also keyed by working directory. With the same compilation
settings, later Python processes reuse the library under
`$XDG_CACHE_HOME/deblais/jit` (default `~/.cache/deblais/jit`).

Clear the cache after changing the contents of an external header, or any
other input at the same location, such as a compiler wrapper's
configuration or a linked library. The cache checks the compiler identity
and search paths on each solve; it does not read or hash external headers
on a cache hit.

```python
removed = deblais.clear_jit_cache()  # number of compiled libraries removed
```

This clears the cache of the current process and the shared files. A
running solve keeps its kernel loaded until it finishes. Clearing the cache,
or evicting an unused kernel, releases that kernel's loader reference.

With PyTorch, custom costs support mass gradients when potentials are
enabled. Symbolic costs and C++ costs with `cost_grad` also support
coordinate gradients.
[Python API](python.md) - [Native C++ callable costs](cpp.md#callable-costs)
