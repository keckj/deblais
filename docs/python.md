# Python API reference

Generated from the docstrings of the package. For explanations and examples,
start with [Getting started](getting-started.md) and [Concepts](concepts.md).

## Solving

::: deblais.solve

::: deblais.solve_jit

::: deblais.solve_matrix

::: deblais.solve_grid

::: deblais.wasserstein2

## The result

::: deblais.Plan

## Automatic mode, tuning and runtime

::: deblais.recipe

::: deblais.tune

::: deblais.openmp_info

## Constants

- `deblais.__version__`: version of the package.
- `deblais.max_dim`: largest dimension of the points the compiled module
  accepts through `solve` (8 in the wheels; `DEBLAIS_PYTHON_MAX_DIM` when building from
  source).
