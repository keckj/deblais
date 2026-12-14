# Dense costs with PyTorch on GPU

For 1,024 sources and 768 targets in 10,000 dimensions, the cost matrix
holds only 1,024 × 768 prices. Compute them with a single GPU matrix
multiplication, using \(\|x-y\|^2=\|x\|^2+\|y\|^2-2x^Ty\), rather than
building a 1,024 × 768 × 10,000 array of coordinate differences. The
example needs a CUDA build of PyTorch
([installation](getting-started.md#installation)).

```python
--8<-- "examples/dense_costs_torch.py"
```

PyTorch builds the matrix on the GPU. deblais copies the 6 MiB float64
matrix to the CPU, solves with uniform probability masses, and returns the
plan as tensors on the input device. The final check recomputes distances
only on the routes that carry mass, from their endpoint coordinates.

## Reusing costs with new masses

When several problems share these prices, keep a CPU copy and change the
marginals. Here every target receives the same mass and the sources carry
different amounts.

```python
C_cpu = C.cpu()
a = torch.arange(1, C_cpu.shape[0] + 1, dtype=torch.float64)
weighted = deblais.solve_matrix(C_cpu, a=a / a.sum())
```

A dense NumPy array works the same way. All pairs are allowed and all
entries must be finite. Balanced and partial transport allow negative
and zero prices. Unbalanced transport requires nonnegative prices. float64 costs
take eight bytes per pair, or 800 MB at 10,000 points per side. For a
differentiable dense PyTorch cost matrix, the gradient of `plan.cost` with
respect to the matrix is the optimal plan wherever the optimum is unique.

## Partial transport

Pass `mass` to choose how much mass moves. The masses then become
capacities: row sums must not exceed `a`, column sums must not exceed `b`,
and the total shipped mass is `mass`. The capacities are not normalized.
[Partial transport](partial-transport.md) describes the problem, its
potentials and its gradients for every kind of cost.

```python
import numpy as np

C = np.array([[0., 5.], [2., 1.]])
plan = deblais.solve_matrix(C, a=[3., 1.], b=[2., 4.], mass=3.)
plan.dense()  # [[2., 0.], [0., 1.]]
plan.cost     # 1.0
```

The amount must be finite and satisfy `0 <= mass <= min(sum(a), sum(b))`.
Omitted capacities are uniform probabilities of total one. `mass=0` returns
an empty plan, even when a marginal is all zero. Without `mass`, the
problem is balanced.

- `mass_tolerance` does not relax the capacities.
- When `mass` is within floating-point summation roundoff of the smaller
  marginal total, the solver uses that exact total, so `mass=b.sum()` fills
  the targets when they have the smaller total, even if the sum rounds
  slightly up or down. The precision
  of a NumPy or PyTorch scalar `mass` is taken into account; the individual
  capacities are unchanged. `plan.transported_mass` reports the float64
  value of the amount used.
- `options=deblais.Options(flows="integer")` requires integer capacities
  and an integer amount within the native flow range; the default,
  `"auto"`, uses real flows for other inputs.

This also works with sparse costs, with `solve` (a cost of your own
included) and with `solve_grid`. A restricted support may fail to carry the
requested amount even when both marginal totals suffice. The solver adds
two internal reservoirs without copying the cost matrix; the returned
indices and shipments refer only to the original points.

The returned potentials satisfy `f <= 0`, `g <= 0` and
`f[i] + g[j] + h <= C[i,j]`, where `h = plan.potential_mass`, and their
objective is `a @ f + b @ g + mass*h`. With PyTorch, they give the
gradients with respect to the capacities and to a tensor `mass`; the
gradients with respect to the cost entries are still the shipped masses.
At a corner of the value function the potentials are subgradients. Mass
gradients need the potentials, which are returned by default
(`potentials=True`).

Geometric partial solves handle capacities and certificates the same way,
and also support the 1D Monge path, multiscale starts and domain
decomposition: see [Partial transport](partial-transport.md).

## Unbalanced transport

To put a price on the mass created or destroyed, rather than fix an amount,
call `deblais.unbalanced.solve_matrix` with a penalty after the masses:

```python
plan = deblais.unbalanced.solve_matrix(C, [3., 1.], [2., 4.], deblais.KL(1.))
plan.dense()             # [[2.4495, 0.], [0., 1.2131]]
plan.transported_mass    # 3.6626
```

A dense matrix takes every [unbalanced penalty](unbalanced-transport.md#source-and-target).
Choose `TV`, `KL`, `L2`, a law (`KLMixture` or `ExpSumDivergence`) or a
function (`Divergence`). A second penalty applies to the columns and
`Fixed()` fixes one side. Forest solves can start from an earlier plan
with the same row and column indices.

```python
mixture = deblais.KLMixture(1.0, shares=(0.9, 0.1), rates=(1, 10))
next_plan = deblais.unbalanced.solve_matrix(C, [3., 1.], [2., 4.], mixture, start=plan)
```

[Sparse matrices](sparse-costs.md) take `TV` only, optionally with one
fixed side. The independent `certify` functions take geometric costs.

## Numeric range of unit costs

For a balanced \(n\)-by-\(m\) problem, matrix and callable costs must satisfy
\(\max_{ij} \lvert C_{ij} \rvert \leq M / (4(n+m))\), where \(M\) is
`DBL_MAX`, the largest finite double. The simplex
uses larger temporary prices during initialization. It checks every
supplied price, including those at zero-mass sites. To solve a problem
above this limit, divide all prices by the same positive factor: the
optimal plans are the same, and multiplying the objective and the
potentials by that factor restores their original units.

For partial transport the bound is `DBL_MAX / (4 * (n + m + 2))`
because of the two reservoirs. With the same total variation on both
sides, this bound applies to the prices and twice the penalty weight.
When rescaling prices in unbalanced transport, divide the finite penalty
weights by the same factor to keep the same problem.

[Download the CUDA example](../examples/dense_costs_torch.py) - [Restricting allowed routes with SciPy](sparse-costs.md)
