# Partial transport

Balanced transport moves all of the mass of the sources onto the targets.
Partial transport moves a prescribed amount \(m\) and leaves the rest in
place. The solver chooses which mass moves: the \(m\) units that cost the
least.

\[
\min_{P \ge 0} \; \sum_{i,j} P_{ij} \, C_{ij}
\quad \text{subject to} \quad
\sum_j P_{ij} \le a_i, \qquad \sum_i P_{ij} \le b_j, \qquad \sum_{i,j} P_{ij} = m .
\]

The masses \(a\) and \(b\) are capacities: a source ships at most \(a_i\)
and a target receives at most \(b_j\). Their totals need not agree, and they
are not normalized.

Use it when the two sides do not hold the same mass, or when a part of the
data has no counterpart: outliers, the hidden part of a shape, particles that
appear or vanish between two frames, a cut that is larger than the fill.
The result is exact, as for balanced transport: an optimal vertex with its
dual certificate, without regularization.

## A first plan

Pass `mass` to `solve`. The fourth source is far from every target:

```python
import numpy as np
import deblais

x = np.array([0., 1., 2., 10.])
y = np.array([0.1, 1.3, 2.6])
a, b = np.ones(4), np.ones(3)

plan = deblais.solve(x, y, a, b, mass=3.)
plan.dense()
# [[1., 0., 0.],
#  [0., 1., 0.],
#  [0., 0., 1.],
#  [0., 0., 0.]]   the outlier ships nothing
plan.cost              # 0.46 = 0.01 + 0.09 + 0.36
plan.transported_mass  # 3.0
```

The balanced problem has no solution here: the totals are 4 and 3. With
`mass=3.` the targets are filled and one unit of source mass stays. A smaller
amount keeps only the cheapest shipments:

```python
deblais.solve(x, y, a, b, mass=2.).cost   # 0.1 = 0.01 + 0.09
deblais.solve(x, y, a, b, mass=1.5).dense()
# [[1. , 0. , 0. ],
#  [0. , 0.5, 0. ],
#  [0. , 0. , 0. ],
#  [0. , 0. , 0. ]]
```

The same keyword selects partial transport everywhere:

| Call | Costs |
| --- | --- |
| `solve(x, y, a, b, mass=...)`, `tune(x, y, a, b, mass=...)` | \(\lvert x - y \rvert^p\) between two point clouds |
| `wasserstein2(x, y, a, b, mass=...)` | squared distance, returns the cost alone |
| `solve_grid(a, b, mass=...)` | \(\lvert x - y \rvert^p\) between two grids of masses |
| `solve_matrix(C, a, b, mass=...)` | a dense or sparse matrix of prices: [dense costs](dense-costs.md#partial-transport), [sparse costs](sparse-costs.md) |
| `solve(x, y, a, b, mass=..., cost=...)` | a compiled formula: [symbolic costs](symbolic-costs.md) |
| `Options::transported_mass`, `MatrixOptions::transported_mass` | the [C++ interface](cpp.md) |

Without `mass`, every call solves the balanced problem.

## The transported amount

The amount must be finite and satisfy \(0 \le m \le \min(\sum_i a_i, \sum_j b_j)\).

- Omitted capacities are uniform probabilities, of total one on each side.
- `mass=0` returns an empty plan, also when a side has no capacity at all.
- The option `mass_tolerance` belongs to the balanced problem. It does not
  relax the capacities.
- An amount that matches the smaller total up to the rounding of a
  floating-point sum is set to that exact total. When `b` is the smaller
  side, `mass=b.sum()` fills every target. The allowance accounts for
  the precision of the supplied scalar and for both pairwise summation
  and summation in a loop, as with `std::accumulate`. No capacity increases.
- `plan.transported_mass` holds the amount that was used, as a float64.
- `deblais.Options(flows="integer")` needs integer capacities and an integer
  amount within the supported flow range. The default, `flows="auto"`, uses integer flows for such inputs and
  real flows otherwise.

## Which mass moved

The plan holds the shipments only. The mass that each source shipped, and
what is left of its capacity:

```python
shipped = np.bincount(plan.source, plan.mass, minlength=len(x))  # [1., 1., 1., 0.]
left = a - shipped                                               # [0., 0., 0., 1.]
```

`plan.map()` gives the barycentre of the targets of each source. It is NaN
for a source that ships nothing.

## Potentials and the price of mass

The dual problem has one potential per atom and one multiplier \(h\) for the
amount:

\[
\max_{f \le 0,\; g \le 0,\; h} \; \sum_i a_i f_i + \sum_j b_j g_j + m\,h
\quad \text{subject to} \quad
f_i + g_j + h \le C_{ij} .
\]

The plan returns them as `plan.f`, `plan.g` and `plan.potential_mass`. At
the optimum the two objectives are equal, and the three terms read as
prices:

- \(h\) is the cost of the last unit of mass: the derivative of the optimal
  cost with respect to \(m\). The optimal cost is a convex function of
  \(m\), so \(h\) grows with \(m\).
- \(f_i \le 0\) is the derivative with respect to the capacity \(a_i\): more
  capacity can only lower the cost. It is zero for a source that keeps a part
  of its capacity: only a source that ships all of it can have a negative
  potential. The same holds for \(g_j\) and the targets. Where
  the optimal cost has a corner, as with the unit capacities below, the
  potentials are subgradients, and several choices are valid.
- A pair that ships mass satisfies \(C_{ij} = f_i + g_j + h \le h\): no
  shipment costs more than \(h\) per unit.

The last point makes \(h\) a threshold. The plan is also optimal for the
problem without a prescribed amount, where each shipped unit earns \(h\):
it minimizes \(\sum_{ij} P_{ij} (C_{ij} - h)\) under the capacities alone.

```python
for amount in (1., 2., 3.):
    plan = deblais.solve(x, y, a, b, mass=amount)
    print(amount, plan.potential_mass, plan.f, plan.g)
# 1.0 0.01 [0. 0. 0. 0.] [0. 0. 0.]
# 2.0 0.09 [0. 0. 0. 0.] [-0.08 0. 0.]
# 3.0 0.36 [0. 0. 0. 0.] [-0.35 -0.27 0.]
```

With `mass=3.` the first target is full, and its shipment costs 0.01 while the
last unit costs 0.36: its potential holds the difference.

An atom without capacity ships nothing and is left out of the solve: a
problem with many empty atoms, such as two images with large empty regions,
costs what its other atoms cost. Its potential is completed afterwards with
the largest feasible value, the rate at which the cost would decrease if
capacity appeared there.

With `options=deblais.Options(potentials=False)` the three fields are `None`.

## A price instead of an amount

Often the amount is not known, but a price is: a unit is worth shipping
while it costs less than some value, the largest displacement of a particle
between two frames or the distance past which a haul stops paying.
[Unbalanced transport](unbalanced-transport.md) solves this problem
directly: `deblais.unbalanced.solve(x, y, a, b, deblais.TV(price / 2))`
returns the plan and its amount in one solve.

The partial solver reaches the same plan by bisection, which shows how the
two problems relate. Since \(h\) grows with \(m\), the bisection finds the
amount whose last unit has that price:

```python
def at_price(price, steps=40):
    lo, hi = 0., min(a.sum(), b.sum())
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        h = deblais.solve(x, y, a, b, mass=mid).potential_mass
        lo, hi = (mid, hi) if h <= price else (lo, mid)
    return deblais.solve(x, y, a, b, mass=lo)
```

The plan it returns minimizes \(\sum_{ij} P_{ij} (C_{ij} - \text{price})\)
under the capacities alone. With unit capacities the cost has a corner at
every integer, and the price of the \(m\)-th pair,
\(\text{cost}(m) - \text{cost}(m - 1)\), is the multiplier of a plan that
ships \(m - 1/2\).

## Gradients with PyTorch

`plan.cost` is differentiable with respect to the positions, the capacities
and the amount. The gradients of the capacities are the potentials, and the
gradient of the amount is \(h\):

```python
import torch

x = torch.tensor([0., 1., 2., 10.], requires_grad=True)
y = torch.tensor([0.1, 1.3, 2.6])
a = torch.ones(4, requires_grad=True)
m = torch.tensor(2., requires_grad=True)

plan = deblais.solve(x, y, a, torch.ones(3), mass=m)
plan.cost.backward()
x.grad  # [-0.2, -0.6, 0., 0.]: 2 (x - y) on the sources that ship
a.grad  # plan.f
m.grad  # plan.potential_mass
```

The gradients of the masses need the potentials, which the option
`potentials` returns by default. Where the optimal cost has a corner, they
are subgradients. Second derivatives with
respect to the positions hold the shipments fixed.

## Methods

Every method of the balanced solver has a partial version, and all of them
are exact:

- `"line"`, for points on a line and \(p \ge 1\), prices the arcs along the
  sorted points (the Monge property);
- `"simplex"` solves the whole problem by the network simplex;
- `"multiscale"` starts the simplex from the plans of coarser clouds;
- `"decomposition"` also improves the start in spatial cells. The local
  problems are partial too: they can replace an atom that is used by one that
  is not.

The default, `deblais.Options(method="auto")`, chooses from the dimension and
the sizes, as `recipe(dim, n, m, partial=True)` reports: `"multiscale"` on a
line or below 4,000 active points on the larger side, `"decomposition"`
otherwise. A partial plan has no
closed form on the line, and `"line"` and `"simplex"` start without a plan:
they are as fast as the others when the mass stays where it is, and take many
more pivots when it has to travel. On two clouds of 2000 points on a line,
one shifted by 0.3, with 90% of the mass to move, `"line"` takes 12.7 s,
`"simplex"` 4.6 s and `"multiscale"` 0.016 s, on 4 threads.

The cost matrix is never stored: the distances are computed from the
original coordinates, and their values must fit the
[numeric range of unit costs](dense-costs.md#numeric-range-of-unit-costs).
A partial plan chooses its atoms, so the solver skips the assignment
auctions and the race between two starts.

## Grids

`solve_grid` reads one capacity per cell:

```python
rng = np.random.default_rng(0)
a, b = rng.random((64, 64)), rng.random((48, 80))
plan = deblais.solve_grid(a, b, mass=0.5 * min(a.sum(), b.sum()))
used = np.bincount(plan.source, plan.mass, minlength=a.size).reshape(a.shape)
```

`used` is the image of the mass that left each cell of `a`, and
`plan.potential_source.reshape(a.shape)` is the image of \(f\).

## In C++

```cpp
deblais::Options options;
options.transported_mass = 3.0;
deblais::Plan plan = deblais::solve<2>(source, target, options);

double amount = *plan.transported_mass;
double h = *plan.potential_mass;
```

`Plan::transported_mass` and `Plan::potential_mass` are optional values:
a balanced plan leaves them unset, and `potentials = false` leaves \(h\)
unset. The [C++ reference](cpp.md) lists the options that apply.

## What is checked

A partial solve ends with the same kind of certificate as a balanced one.
The capacities, the shipped amount and the dual inequalities of every pair
are checked, with exact sums, before the plan is returned as
`status == "optimal"`. A plan whose optimality could not be confirmed is
`"stalled"`.

In the development version, a geometric plan can also be checked after
the solve. Keep the potentials, including `plan.potential_mass`, and
repeat the capacities, amount and exponent.

```python
x, y = np.array([0., 1., 2., 10.]), np.array([0.1, 1.3, 2.6])
a, b = np.ones(len(x)), np.ones(len(y))
amount = 0.5 * min(a.sum(), b.sum())
plan = deblais.solve(x, y, a, b, mass=amount, p=1)
check = deblais.certify(plan, x, y, a, b, mass=amount, p=1)
print(check.marginal_error, check.gap, check.optimal())
```

For this example `x` and `y` are point clouds and `a` and `b` are their
capacity vectors. See [certificates in Python](python.md#certificates).
The corresponding call is
`deblais::certify<D>(source, target, plan, options)` in C++ with the
options of the solve. Both check the capacities and the transported mass,
lower the potentials where a pair violates its dual constraint, and bound
the distance to the optimum by the gap to the dual value of these
potentials: see the [C++ reference](cpp.md#partial-and-unbalanced-plans).

The tests of the repository compare small partial problems with two
independent solvers: the linear programming solver of SciPy and
`ot.partial.partial_wasserstein` of [POT](https://pythonot.github.io).

## Limits

- The amount is prescribed. When the mass created or destroyed pays a
  penalty instead, use [unbalanced transport](unbalanced-transport.md),
  `deblais.unbalanced.solve`, with `TV`, `KL`, `L2`, a divergence given
  by its [law](unbalanced-transport.md#a-divergence-given-by-its-law)
  or a `Divergence` given by its function. Partial solves do not take `start`. For an entropic loss with a
  Kullback-Leibler penalty, see [remblais](remblais.md).
- With sparse costs, the stored routes may not carry the requested amount,
  even when both totals suffice. The solve then raises a `ValueError`.

## Examples

- [Registration with clutter](registration.md):
  aligning a shape with a scan that holds only a part of it, among outliers.
- [Rebalancing bike stations](bike-rebalancing.md): the bikes a crew
  moves in one night, and what one more bike would cost.
- [Free boundaries](free-boundaries.md): which part of each shape moves
  as the amount grows.

When a price is known rather than the amount, the examples of
[unbalanced transport](unbalanced-transport.md#examples) apply.

## References

- L. A. Caffarelli, R. J. McCann. *Free boundaries in optimal transport and
  Monge-Ampère obstacle problems.* Annals of Mathematics 171(2),
  pp. 673-730, 2010.
  [doi:10.4007/annals.2010.171.673](https://doi.org/10.4007/annals.2010.171.673).
- A. Figalli. *The optimal partial transport problem.* Archive for Rational
  Mechanics and Analysis 195(2), pp. 533-560, 2010.
  [doi:10.1007/s00205-008-0212-7](https://doi.org/10.1007/s00205-008-0212-7).
- L. Chapel, M. Z. Alaya, G. Gasso. *Partial optimal transport with
  applications on positive-unlabeled learning.* NeurIPS 2020.
  [arXiv:2002.08276](https://arxiv.org/abs/2002.08276). The formulation
  with dummy points that POT solves.
