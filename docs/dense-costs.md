# Dense costs with PyTorch on GPU

For 1,024 sources and 768 targets in 10,000 dimensions, the cost matrix
contains only 1,024 × 768 prices. Compute them with a single GPU matrix
multiplication using \(\|x-y\|^2=\|x\|^2+\|y\|^2-2x^Ty\).
This avoids building a 1,024 × 768 × 10,000 array of coordinate differences.
Run the example with CUDA-enabled PyTorch and
[deblais 1.2.1 or later](getting-started.md#installation).

```python
--8<-- "examples/dense_costs_torch.py"
```

PyTorch builds the matrix on the GPU. Deblais transfers the 6 MiB float64
matrix to the CPU, solves with uniform probability masses, and returns plan
tensors on the input device. The final check recomputes distances only on
routes carrying mass, directly from their endpoint coordinates.

## Reusing costs with new masses

If several problems share these prices, keep a CPU copy and change the
marginals. Here every target receives the same mass and sources carry
different amounts.

```python
C_cpu = C.cpu()
a = torch.arange(1, C_cpu.shape[0] + 1, dtype=torch.float64)
weighted = deblais.solve_matrix(C_cpu, a=a / a.sum())
```

A dense NumPy array works the same way. All pairs are allowed and all
entries must be finite. Signed prices and zero prices are valid. Storage
for float64 costs is eight bytes per pair, or 800 MB at 10,000 points per
side. For a differentiable dense PyTorch cost matrix, the gradient of
`plan.cost` with respect to the matrix is the optimal plan wherever the
optimum is unique.

## Partial transport

Pass `mass` to choose how much mass to transport. The supplied masses become
capacities: row sums must not exceed `a`, column sums must not exceed `b`,
and the total shipped mass is `mass`. The capacities are not normalized.
The page [Partial transport](partial-transport.md) describes the problem,
its potentials and its gradients for every kind of cost.

```python
C = np.array([[0., 5.], [2., 1.]])
plan = deblais.solve_matrix(C, a=[3., 1.], b=[2., 4.], mass=3.)
plan.dense()  # [[2., 0.], [0., 1.]]
plan.cost     # 1.0
```

The amount must be finite and satisfy `0 <= mass <= min(sum(a), sum(b))`.
Omitted capacities are uniform probabilities of total one. `mass=0` returns
an empty plan, including when a marginal is all zero. Without `mass`, the
solver uses the balanced formulation. The option `mass_tolerance` does not
relax partial capacities. When `mass` is within floating-point summation
roundoff of the smaller marginal total, the solver uses that exact total.
This makes `mass=b.sum()` fill the targets even when the sum rounds slightly
up or down. The precision of a NumPy or PyTorch scalar `mass` is taken into
account; individual capacities remain unchanged. `plan.transported_mass`
reports the float64 representation of the amount used.
For partial transport, `options=deblais.Options(flows="integer")` requires
integer capacities and an integer transported amount within the native flow
range; the default, `"auto"`, selects real flows for other inputs.

This also works with sparse costs, with `solve` (a cost of your own
included) and with `solve_grid`. A restricted support
may not carry the requested amount even if both marginal totals suffice.
The solver adds two internal reservoirs without copying the cost matrix;
returned indices and shipments refer only to the original points.

The returned partial potentials satisfy `f <= 0`, `g <= 0` and
`f[i] + g[j] + h <= C[i,j]`, where `h = plan.potential_mass`. Their objective
is `a @ f + b @ g + mass*h`. The transported amount is in `plan.transported_mass`.
With PyTorch, these potentials supply the gradients of the capacities and
of a tensor `mass`; cost-entry gradients are still the shipped masses.
At a corner of the value function they are subgradients. Requesting mass
gradients requires the potentials, which the option `potentials` returns by
default.

Geometric partial solves share the same capacity and certificate handling.
They also support the 1D Monge path, multiscale starts and domain decomposition.
See [Partial transport](partial-transport.md).

## Unbalanced transport

To give a price to the mass created or destroyed, in place of an amount,
call `deblais.unbalanced.solve_matrix` with a penalty after the masses:

```python
plan = deblais.unbalanced.solve_matrix(C, [3., 1.], [2., 4.], deblais.KL(1.))
plan.dense()             # [[2.4495, 0.], [0., 1.2131]]
plan.transported_mass    # 3.6626
```

A dense matrix takes every penalty of
[unbalanced transport](unbalanced-transport.md): `deblais.TV`, `deblais.KL`,
`deblais.L2` and a `deblais.Divergence` of your own, one for both sides or
one a side, and `deblais.Fixed()` for a side that keeps its masses. A sparse
matrix takes the total variation, `deblais.TV`.

## Numeric range of unit costs

For an \(n\)-by-\(m\) problem, matrix and callable costs must satisfy
\(\max_{ij}|C_{ij}| \leq \texttt{DBL_MAX}/(4(n+m))\). The simplex uses
larger temporary prices during initialization. It checks every supplied
price, including prices at zero-mass sites. To solve a problem above this
limit, divide all prices by the same positive factor. The optimal plans
are the same, and multiplying the resulting objective and potentials by
that factor restores their original units.

For a partial problem with an `n`-by-`q` matrix, the bound is
`DBL_MAX / (4 * (n + q + 2))` because of the two reservoirs.

[Download the CUDA example](../examples/dense_costs_torch.py) · [Restricting allowed routes with SciPy](sparse-costs.md)
