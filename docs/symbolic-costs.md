# JIT costs with SymPy and Symox

Use `solve_jit` when you have a formula for the cost of moving one unit from
one point to another. SymPy or Symox turns the formula into C++ with
`cxxcode`. Deblais compiles it for the dimension of your arrays and runs
the network simplex on the CPU. You can change the formula in Python.

Both examples use the [source installation](getting-started.md#installation)
on Linux and a C++17 compiler (`$CXX`, default `c++`). Install the symbolic
package used by your example. Deblais itself requires neither package.

## SymPy · different prices for horizontal and vertical motion

Consider the two diagonals of a unit square. Each source supplies half the
total mass. A horizontal move costs four per unit and a vertical move costs
one. The optimal assignment therefore moves both sources vertically, for a
total cost of one. The symbol names `x[0]` and `y[1]`, for example, tell the
code printer how to refer to coordinates in the compiled expression.

```python
--8<-- "examples/jit_sympy.py"
```

[Download the SymPy example](../examples/jit_sympy.py)

## Symox · a weighted quartic in any dimension

For coordinate difference \(\delta_d=x_d-y_d\), charge
\((d+1)(\delta_d^2+\delta_d^4/4)\), with axes numbered from zero. Symox
generates the formula for a single axis. The loop sums it over the
compile-time dimension `D`, inferred here from the 12 columns of the arrays.
The example checks the result against the same formula evaluated independently
with NumPy and passed to the dense matrix solver.

```python
--8<-- "examples/jit_symox.py"
```

[Download the Symox example](../examples/jit_symox.py)

## Evaluation and cache

The kernel sees the original coordinates as float64. It must return a finite,
deterministic unit cost for each pair and support concurrent calls. Use
trusted expressions because the generated code runs inside your Python process.
The solver visits all pairs once to find a cost bound, then computes rows in
blocks during pricing. This path uses neither W₂ centering nor the geometric
float32 filter. Omitting `cost` selects squared Euclidean distance and also
works above `deblais.max_dim`.

Changing the point values, numbers of points or masses reuses the compiled
kernel. Changing the dimension or generated source compiles a separate
kernel. With the same toolchain, later Python processes reuse the library
under `$XDG_CACHE_HOME/deblais/jit` (default `~/.cache/deblais/jit`).

```python
removed = deblais.clear_jit_cache()  # number of compiled libraries removed
```

The purge clears this process's cache and the shared files. Running solves
can finish. With PyTorch, custom costs support mass gradients when potentials
are enabled. Coordinate gradients require the built-in squared cost.
[Python API](python.md) · [Native C++ callable costs](cpp.md#callable-costs)
