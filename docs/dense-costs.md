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

## Numeric range of unit costs

For an \(n\)-by-\(m\) problem, matrix and callable costs must satisfy
\(\max_{ij}|C_{ij}| \leq \texttt{DBL_MAX}/(4(n+m))\). The simplex uses
larger temporary prices during initialization. It checks every supplied
price, including prices at zero-mass sites. To solve a problem above this
limit, divide all prices by the same positive factor. The optimal plans
are the same, and multiplying the resulting objective and potentials by
that factor restores their original units.

[Download the CUDA example](../examples/dense_costs_torch.py) · [Restricting allowed routes with SciPy](sparse-costs.md)
