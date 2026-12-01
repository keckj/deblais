# Python API reference

Generated from the docstrings of the package. For explanations and examples,
start with [Getting started](getting-started.md) and [Concepts](concepts.md).

## Solving

The [cost and dimension table](getting-started.md#choosing-a-cost) lists
the precompiled Euclidean powers, the JIT defaults and custom formulas,
and the matrix interface.

Coordinates, masses, matrix prices, grid axes and projection labels take real scalar
values. NumPy records with a single scalar field use that field, including nested
one-field records. For multi-field records, pass the desired field explicitly,
such as `samples["height"]`. Complex, datetime and timedelta arrays require an
explicit conversion to the real quantity you intend to use. Numerical options
such as the cost exponent, mass tolerance and thread count also take real scalars.

::: deblais.solve

::: deblais.symbols

::: deblais.solve_jit

The JIT kernel receives the original coordinates as float64. Both the custom
and default JIT costs use double-precision pricing over the full support.
W₂ centering, float32 filtering and bounding-box pruning belong to the
geometric `solve` path. The JIT path uses the network simplex arc pool and
parallel row pricing. [Generate and cache a cost with SymPy or Symox](symbolic-costs.md)

::: deblais.solve_matrix

[Dense GPU example](dense-costs.md) · [Three allowed routes in SciPy CSR](sparse-costs.md)

::: deblais.solve_grid

::: deblais.wasserstein2

## The result

::: deblais.Plan

## Automatic mode, tuning and runtime

::: deblais.recipe

::: deblais.tune

::: deblais.clear_jit_cache

::: deblais.openmp_info

## Constants

- `deblais.__version__`: version of the package.
- `deblais.max_dim`: largest dimension of the points the compiled module
  accepts through `solve` (8 in the wheels; `DEBLAIS_PYTHON_MAX_DIM` when building from
  source).
