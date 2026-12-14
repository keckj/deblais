# Python vs C++

The Python module is built on the C++ library: the same solvers run under both, they give the
same plans and the same potentials, and `deblais.certify` calls the same checks as
`deblais::certify`. Python adds a layer on top of them, which C++ does not have. It reads
formulas written with [Symox](https://pypi.org/project/symox/), proves facts about them,
writes their C++ source, compiles it at run time and loads it. It also differentiates the
results with PyTorch.

In C++, you take the role of that layer. You write and compile the kernels yourself, and
you give the facts that Python would have proven as flags you are responsible for.

## What the Python layer does

| Feature | Python | C++ |
| --- | --- | --- |
| Cost given by a formula of two points | `cost=` takes a Symox expression of `deblais.symbols(dim)`. It is printed to C++, compiled at run time and cached on disk. | `solveSymbolic` takes a kernel that you write and compile, or `solveCost` takes any callable. |
| Pricing by boxes of targets | Proven from the expression tree: `deblais.analyze_cost` reports the proof, or where it stops. | Claimed by the caller with `SymbolicCost::monotone`. A false claim can give a wrong plan. |
| Start from a scaled Euclidean cost | Proven by the same analysis when the cost is \(\lvert S(x - y) \rvert_2^p\). | Stated by the caller with `SymbolicCost::power` and `scale`. A wrong statement slows the solve, and its plan stays exact. |
| Squared distance above the largest dimension | Done by a compiled formula without any change to the call, above `deblais.max_dim`. | `solve<D>` with the dimension known at compile time, or a larger `DEBLAIS_MAX_DIM` for the overloads that take it at run time. |
| Divergence of your own | `deblais.Divergence` takes a Symox expression of `deblais.penalty_symbols()`. Its derivatives in \(r\) (first and second) and in \(a\) are symbolic, simplified and compiled. | `PenaltyFunction::evaluate` writes the value and both derivatives in \(r\). You derive them by hand. |
| Gradients | PyTorch tensors in, a differentiable `plan.cost` out: positions, masses, weights and capacities. Symbolic costs are differentiated on the arcs of the plan. | The plan and its potentials, from which you assemble the gradients yourself. |

Some features are the same on both sides:

- **Laws of divergences.** `deblais.KLMixture` and `deblais.ExpSumDivergence` are the Python
  side of `ExpSumDivergence::kl_mixture` and `ExpSumDivergence`. In both languages you give
  the law yourself. Python does not read it from an expression: a `deblais.Divergence` is
  always solved through its tangent quadratic problems.
- **Certificates.** The checks run in C++ in both cases. The three penalties of the package
  (total variation, Kullback-Leibler, quadratic) are read as what they are. A divergence
  given by a function is checked conditionally, whether its function came from Symox,
  from a lambda string or from C++.

## What it needs

The Python layer has its own dependencies. The C++ library has none apart from a C++17
compiler, plus OpenMP for threads.

| Feature | Needs |
| --- | --- |
| Symox expressions (`deblais.symbols`, `deblais.penalty_symbols`, `deblais.analyze_cost`) | `python -m pip install symox` |
| Compiled costs and divergences (Symox expressions, C++ lambda strings) | Linux and a C++17 compiler (`CXX`, default `c++`) |
| Gradients | PyTorch |

Compiled kernels are cached under `$XDG_CACHE_HOME/deblais/jit` (by default
`~/.cache/deblais/jit`), and `deblais.clear_jit_cache` empties that directory. The source of
a kernel runs as native code in the calling process. Only compile lambda strings that you
trust.

## The same cost in both languages

In Python, the formula is written once and the module proves that it grows with the gaps:

```python
import deblais

u, v = deblais.symbols(2)
cost = abs(u[0] - v[0]) + abs(u[1] - v[1])
print(deblais.analyze_cost(cost, 2))  # proves that it grows with each |x_k - y_k|
plan = deblais.solve(x, y, cost=cost)
```

In C++, the kernel is yours, and so is the claim:

```cpp
void manhattan(const double* x, const double* y, int count, double* out) noexcept {
  for (int k = 0; k < count; ++k) out[k] = std::abs(x[0] - y[2 * k]) + std::abs(x[1] - y[2 * k + 1]);
}
auto plan = deblais::solveSymbolic(source, target, {manhattan, 2, /*monotone=*/true});
```

## The same divergence in both languages

The squared Hellinger distance \(D(r \mid a) = (\sqrt r - \sqrt a)^2\). In Python, the
expression is enough:

```python
import symox

r, a = deblais.penalty_symbols()
hellinger = deblais.Divergence((symox.sqrt(r) - symox.sqrt(a))**2, 0.1)
plan = deblais.unbalanced.solve(x, y, a_mass, b_mass, hellinger)
```

In C++, the function writes its value and its two derivatives in \(r\),
\(1 - \sqrt{a/r}\) and \(\sqrt a / (2 r^{3/2})\):

```cpp
void hellinger(double r, double a, double* out, const void*) {
  const double s = std::sqrt(r), t = std::sqrt(a);
  out[0] = (s - t) * (s - t);
  out[1] = 1 - t / s;            // infinite at r = 0: every point ships something
  out[2] = t / (2 * r * s);
}

deblais::Options options;
options.penalty = deblais::Penalty::custom;
options.penalty_function = {&hellinger, nullptr};
options.unbalanced = 0.1;
deblais::Plan plan = deblais::solve<2>(source, target, options);
```

See [Python](python.md#a-cost-of-your-own) and [C++](cpp.md#callable-costs) for the
reference, [compiled costs](symbolic-costs.md) for what the analysis proves, and
[a penalty of your own](unbalanced-transport.md#a-penalty-of-your-own) for divergences.
