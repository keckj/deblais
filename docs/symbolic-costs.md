# JIT costs with SymPy and Symox

Use `solve_jit` when you have a formula for the cost of moving one unit from
one point to another. `u, v = deblais.symbols(d)` returns two NumPy
object arrays of shape `(d,)` holding [SymPy](https://www.sympy.org/) symbols. Use indexing, vector
arithmetic and reductions to build one scalar cost and pass it directly as
`cost=`. The solver infers the backend from the expression. To use [Symox](https://github.com/keckj/symox),
create the vectors with `deblais.symbols(d, backend="symox")`.

Both examples use [deblais 1.2.1 or later](getting-started.md#installation)
on Linux and a C++17 compiler (`$CXX`, default `c++`). Install your chosen
backend with `python -m pip install sympy` or `python -m pip install symox`.
Calling `symbols` with a missing backend raises `ImportError`. The built-in
squared JIT cost and C++ lambda strings work independently of these packages.

## SymPy · different prices for horizontal and vertical motion

Consider the two diagonals of a unit square. Each source supplies half the
total mass. A horizontal move costs four per unit and a vertical move costs
one. The optimal assignment therefore moves both sources vertically, for a
total cost of one. Squaring the coordinate differences gives a vector of two prices. The dot
product with `[4, 1]` turns it into the scalar price for a route.

```python
--8<-- "examples/jit_sympy.py"
```

[Download the SymPy example](../examples/jit_sympy.py)

## Symox · a weighted quartic in any dimension

For coordinate difference \(\delta_d=x_d-y_d\), charge
\((d+1)(\delta_d^2+\delta_d^4/4)\), with axes numbered from zero. The Symox arrays represent the 12 axes. The dot product with
`weights` sums their contributions to the price.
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
kernel. The in-memory and disk caches track the resolved compiler executable,
its modification time and arguments, and the include search paths in `CPATH`
and `CPLUS_INCLUDE_PATH`. Additional compiler arguments and preprocessor
directives in the supplied source can refer to files in the current working
directory, so these kernels also distinguish working directories. With the
same compilation settings, later Python processes reuse the library under
`$XDG_CACHE_HOME/deblais/jit` (default `~/.cache/deblais/jit`).

Clear the cache after changing an external header’s contents or other inputs
at the same location, such as a compiler wrapper’s configuration or a linked
library. The cache checks the compiler identity and search paths on each solve;
it does not read or hash external headers on a cache hit.

```python
removed = deblais.clear_jit_cache()  # number of compiled libraries removed
```

The purge clears this process's cache and the shared files. A running solve
keeps its kernel loaded until it finishes. Clearing the cache or evicting an
unused kernel releases that kernel's loader reference. With PyTorch, custom
costs support mass gradients when potentials are enabled. Coordinate gradients
require the built-in squared cost.
[Python API](python.md) · [Native C++ callable costs](cpp.md#callable-costs)
