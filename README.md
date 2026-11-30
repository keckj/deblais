<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img alt="deblais" src="docs/logo.svg" width="760">
  </picture>
</h1>

deblais solves **exact optimal transport** for point clouds, symbolic cost
functions, and dense or sparse cost matrices. It returns a sparse transport
plan, the total cost of the mass shipped, and the source and target dual
potentials. For probability measures with squared Euclidean cost, that total
is the squared Wasserstein-2 distance.

Use the header-only C++17 library directly or call it from Python with NumPy,
SciPy sparse matrices or PyTorch tensors.

The geometric solver is a network simplex that computes distances on demand, started by
a multiscale scheme and by parallel sweeps of a domain decomposition. It
solves a million points against a million in the plane in 13 to 31 seconds
on 8 threads depending on the masses, in linear memory, and returns a certificate of
optimality.

deblais is the twin of [remblais](https://github.com/keckj/remblais), which
computes geometric losses (Sinkhorn divergences, kernel norms, Hausdorff
divergences):
[which one do I need?](#deblais-and-remblais)

- Documentation: <https://keckj.github.io/deblais/>
- Getting started: <https://keckj.github.io/deblais/getting-started/>
- Example, ten million grains from the streets of Paris to the streets of
  London, in your browser: <https://keckj.github.io/deblais/demo/paris-london/>
- Benchmark on DOTmark, the 2 250 image pairs of the reference benchmark,
  against GridOT, MatryoshkaIIO, HALO, HOT and BSP-OT:
  <https://keckj.github.io/deblais/dotmark/>
- More examples (morphing, color transfer, stippling, a generative network
  trained with the exact distance): <https://keckj.github.io/deblais/examples/>

```python
import deblais

plan = deblais.solve(x, y)            # x: (n, d), y: (m, d), NumPy or PyTorch
plan.status, plan.cost                # solver status and squared W2 cost
plan.source, plan.target, plan.mass   # sparse optimal plan
plan.f, plan.g                        # dual potentials
```

```cpp
#include <deblais/deblais.hpp>

const deblais::Plan plan = deblais::solve(2, x, y);   // std::vector<double>, point after point
```

## Why deblais

- **Exact transport.** The solver optimizes the unregularized transport
  problem and returns a sparse plan. Balanced integer masses admit integer
  flows, and uniform masses on equal-sized clouds give an assignment.
  Check `plan.status` before using its cost as the optimum. A `stalled`
  result means the solver could not establish optimality at working
  precision. In C++, `deblais::certify` independently checks a geometric
  plan and its dual potentials.
- **Fast.** Wall time grows almost linearly with the number of points in
  dimensions 1 to 4: a million points against a million take 13 to 31 s in
  the plane on 8 threads. At 100 000 points, deblais is 450 times faster than
  the network simplex it started from on one thread, 1 000 times on 16 cores.
  These are uniform clouds: clusters, or clouds of different shapes, can take
  20 to 50 times longer ([Performance](https://keckj.github.io/deblais/performance/)).
- **Large problems.** The geometric solver uses linear memory. An explicit
  float64 cost matrix for a million points per side takes 8 TB.
- **Automatic.** `method="auto"` picks the algorithm from the dimension, the
  sizes and the masses. `deblais.tune` times a few solves of your clouds and
  returns the fastest options; run it once for an exponent other than 2
  ([Automatic mode](https://keckj.github.io/deblais/automatic-mode/)).
- **Images and volumes.** `deblais.solve_grid` takes two grids of masses as
  they are, empty cells included. It solves all 2 250 problems of the
  [DOTmark](https://keckj.github.io/deblais/dotmark/) benchmark on a laptop,
  17 s on 1 thread and 5.9 s on 16 threads for the median pair at
  512 × 512.
- **C++, NumPy and PyTorch.** Header-only C++17 with no dependency (CMake
  target `deblais::deblais`, or just `-I include`). Tensors go in on any
  device and come back on it. PyTorch can differentiate geometric costs
  in the points and dense matrix costs in the supplied prices.
- **Permissive license.** MIT or Apache-2.0, no GPL code.

## Installation

Python, on x86-64 Linux (Python 3.10 or later):

```sh
pip install deblais
```

C++, with CMake:

```cmake
include(FetchContent)
FetchContent_Declare(deblais GIT_REPOSITORY https://github.com/keckj/deblais.git GIT_TAG v1.2.1)
FetchContent_MakeAvailable(deblais)
target_link_libraries(my_program PRIVATE deblais::deblais)
```

or without it: copy `include/` and compile with
`g++ -std=c++17 -O3 -march=native -fopenmp -I include`. The details, and the
build from source, are in [Getting started](https://keckj.github.io/deblais/getting-started/).

## Usage

### Supported costs and dimensions in Python

**The precompiled Python package handles Euclidean distance raised to any
finite power `p > 0` in dimensions 1 through 8.** For higher dimensions or
a custom cost, call `solve_jit`. Both point clouds must have the same number
of coordinates per point.

| Cost you want | Point dimension | Python call |
|---|---|---|
| Squared Euclidean distance (default) | 1–8 | `deblais.solve(x, y)` |
| Euclidean distance, or another power of it | 1–8 | `deblais.solve(x, y, p=1)` for Euclidean distance. Set `p` to the desired power. |
| Squared Euclidean distance, e.g. in 32D | Any positive dimension | `deblais.solve_jit(x, y)` |
| A custom formula, e.g. Manhattan distance in 2D or 32D | Any positive dimension | `deblais.solve_jit(x, y, cost=expr)` with a [SymPy](https://www.sympy.org/) or [Symox](https://github.com/keckj/symox) scalar expression or a C++17 lambda string. |
| Precomputed prices, dense or sparse | No coordinates needed | `deblais.solve_matrix(C)` with a finite price per allowed route. |

For example, to use **Manhattan distance** with the optional SymPy backend:

```python
u, v = deblais.symbols(x.shape[1])
plan = deblais.solve_jit(x, y, cost=abs(u - v).sum())
```

Check `deblais.max_dim` for the precompiled limit of your installation.
The first PyPI release with the JIT and matrix interfaces is deblais 1.2.1.
The JIT requires Linux and a C++17 compiler and caches each kernel on first use.
[Installation and examples](https://keckj.github.io/deblais/getting-started/#choosing-a-cost)

### Python

```python
import numpy as np
import deblais

rng = np.random.default_rng(0)
x, y = rng.random((100_000, 3)), rng.random((80_000, 3))
a, b = rng.random(100_000), rng.random(80_000)

plan = deblais.solve(x, y, a / a.sum(), b / b.sum())

print(plan.cost, plan.status, plan.method)   # exact cost, 'optimal', 'decomposition'
T = plan.map()                               # barycentric map, shape (100000, 3)
P = plan.sparse()                            # scipy.sparse matrix, at most n + m - 1 entries
```

Two images, empty pixels included:

```python
plan = deblais.solve_grid(image_a, image_b)  # same total mass, any shapes
```

### Custom costs with SymPy

This example uses deblais 1.2.1 or later, [SymPy](https://www.sympy.org/)
and a C++17 compiler on Linux. Install the Python packages with
`python -m pip install "deblais>=1.2.1" sympy`.

Charge four times as much for a horizontal move as for a vertical one.
The coordinate vectors are NumPy arrays of SymPy symbols. A weighted dot
product gives the unit cost. Pass it directly to the solver.

```python
import deblais
import numpy as np

x = np.array([[0., 0.], [1., 1.]])
y = np.array([[0., 1.], [1., 0.]])

u, v = deblais.symbols(2)
cost = np.array([4, 1]) @ (u - v)**2
plan = deblais.solve_jit(x, y, cost=cost)
print(plan.cost)  # 1.0
```

Use `deblais.symbols(2, backend="symox")` for [Symox](https://github.com/keckj/symox). Install only the symbolic
backend you choose.

With half the mass at each source, both points move vertically and the total
cost is one. Later calls reuse the compiled kernel for the same dimension
and formula. [SymPy and Symox examples, compilation and cache](https://keckj.github.io/deblais/symbolic-costs/)

### Sparse transport on allowed routes

List the routes by source and target. Here source 0 can ship to target 0
for free. Source 1 can ship only to target 1.

```python
from scipy.sparse import csr_matrix

C = csr_matrix(([0., 5., 2.], ([0, 0, 1], [0, 1, 1])), shape=(2, 2))
plan = deblais.solve_matrix(C, a=[3, 1], b=[2, 2])
print(plan.dense())  # [[2., 1.], [0., 1.]] units shipped
print(plan.cost)     # 2*0 + 1*5 + 1*2 = 7
```

Building CSR from a dense array would discard the zero and remove the free
route. [Sparse example and construction from a mask](https://keckj.github.io/deblais/sparse-costs/)

### Dense transport in 10,000 dimensions with PyTorch on GPU

The example
uses 1,024 sources and 768 targets. A single GPU matrix multiplication
computes the dot products for all squared Euclidean distances.

```python
import torch
import deblais

d = 10_000
x = torch.rand(1024, d, device="cuda", dtype=torch.float64)
y = torch.rand(768, d, device="cuda", dtype=torch.float64)
C = (x @ y.T).mul_(-2)
C.add_(x.square().sum(1)[:, None]).add_(y.square().sum(1)).clamp_min_(0)
plan = deblais.solve_matrix(C)  # uniform marginals, plan tensors on CUDA
```

PyTorch builds `C` on the GPU. Deblais copies the 1,024 × 768 matrix (6 MiB)
to the CPU for the network simplex. For repeated solves with new masses,
`C_cpu = C.cpu()` lets you transfer the costs once and reuse the CPU tensor. [Runnable CUDA example](https://keckj.github.io/deblais/dense-costs/)

### PyTorch loss

```python
import torch

x = torch.rand(20_000, 2, device="cuda", requires_grad=True)
y = torch.rand(20_000, 2, device="cuda")

loss = deblais.wasserstein2(x, y)
loss.backward()
```

### C++

```cpp
#include <deblais/deblais.hpp>
#include <cstdio>
#include <vector>

// n source points and m target points in dimension 3, stored point after
// point (x0 y0 z0 x1 y1 z1 ...), with one mass per point
std::vector<double> x(3 * n), a(n), y(3 * m), b(m);

deblais::Cloud source(x.data(), n, a.data());   // views, nothing is copied
deblais::Cloud target(y.data(), m, b.data());

deblais::Options options;                       // method, threads, ...: all automatic by default
const deblais::Plan plan = deblais::solve<3>(source, target, options);

// The plan is a list of arcs: arc k moves plan.mass[k] from the source point
// plan.source[k] to the target point plan.target[k]
std::printf("cost %g, %zu arcs\n", plan.cost, plan.size());
for (std::size_t k = 0; k < plan.size(); ++k)
  std::printf("%g from source %d to target %d\n", plan.mass[k], plan.source[k], plan.target[k]);

const deblais::Certificate proof = deblais::certify<3>(source, target, plan);
assert(proof.optimal());
```

For geometric plans, the full verifier checks the marginals, the supplied dual
potentials and the gap to a feasible dual on the scale of the transported cost.
The default relative tolerance is `1e-9`. [Certificate diagnostics](https://keckj.github.io/deblais/concepts/#certificates)

## Performance

The figures and timings in this release snapshot come from the earlier
benchmark campaigns. Their hardware and solver versions are listed in the
[performance guide](https://keckj.github.io/deblais/performance/) and the
[DOTmark protocol](https://keckj.github.io/deblais/dotmark/#protocol).

Against [network_simplex](https://github.com/nbonneel/network_simplex), the
implementation deblais started from (the one behind POT's `ot.emd`), on its
own test case (dimension 2, random masses, two AMD EPYC 9655).

network_simplex grows like $n^{2.5}$ and stores the cost matrix (80 GB at
100 000 points); deblais grows like $n$ in linear memory, and on a single
thread it is 450 times faster at 100 000 points.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/perf/comparison-dark.png">
  <img alt="Time of network_simplex and deblais against the number of points, log-log scale" src="docs/perf/comparison-light.png">
</picture>

| Points per cloud | network_simplex, 1 thread | network_simplex, 16 threads | deblais, 1 thread | deblais, 16 threads |
| ---: | ---: | ---: | ---: | ---: |
| 10 000 | 4.4 s | 3.4 s | 0.21 s | 0.092 s |
| 100 000 | 1 385 s | 658 s | 3.1 s | 0.72 s |
| 1 000 000 | | | 47 s | 8.4 s |

Larger problems, in every dimension: wall time of a complete solve in the
automatic mode, optimality certificate included, for a million points
against a million drawn uniformly in the unit cube, 192 pinned threads.
The 1.0.0 measurements used EPYC 9655 nodes. The new integer simplex path
was benchmarked on EPYC 9654, with three seeds per dimension (median shown).

| Masses | Dimension 1 | Dimension 2 | Dimension 3 | Dimension 4 |
| --- | ---: | ---: | ---: | ---: |
| uniform (assignment) | 0.15 s | 12.5 s | 8.6 s | 15 s |
| random integers (1.0.0) | 0.26 s | 21.5 s | 29 s | 92 s |
| random integers (perturbed simplex, EPYC 9654) | — | 7.32 s | 15.02 s | 66.98 s |
| random reals | 0.28 s | 5.9 s | 12 s | 47 s |

On the same EPYC 9654 node the median times with integer arithmetic throughout
were 24.81 s, 34.05 s and 106.52 s in dimensions 2, 3 and 4.
Automatic mode recovers exact integer flows after breaking ties in the simplex.
The 1D closed form computes integer flows directly.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/perf/size-grid-dark.png">
  <img alt="Time against the number of points, one panel per dimension, log-log scale" src="docs/perf/size-grid-light.png">
</picture>

### Why is the time almost linear in dimensions 1 to 4?

Fitting wall time to $n^\alpha$, with $n$ points per cloud, gives exponents
from 1.03 to 1.40 over the sizes tested (up to thirty million points per
cloud, a hundred million on the line and with random real masses in
dimensions 2 and 3).

On the line, deblais sorts both clouds and matches their masses in order.
In higher dimensions, the simplex refines a plan from coarser scales, so
that it starts close to the optimum, and pivots on a small pool of
candidate arcs instead of all $n^2$ arcs. The optimality checks over all
arcs remain, and they are quadratic: each source still visits every group
of 4 096 consecutive targets. But one bounding-box test usually rules out
a whole group, so a check costs about $n^2 / 4\,096$ cheap tests, and only
a few checks are needed. This quadratic term stays small next to the rest
up to the sizes tested; it may dominate on much larger problems.

In high dimensions, the measured runtime approaches $n^2$. On uniform
clouds in 10,000 dimensions, doubling the number of points per cloud roughly
quadrupled the runtime of the geometric simplex.
[High-dimensional scaling measurements](https://keckj.github.io/deblais/performance/#dimension)

The protocol, the fitted exponents, the three families of masses, the
scaling with the number of threads and the command lines that reproduce
these numbers are on the [Performance](https://keckj.github.io/deblais/performance/) page.

### DOTmark

On [DOTmark](https://arxiv.org/abs/1610.03368), the reference benchmark of
optimal transport between images, deblais solves all 2 250 problems, from
32 × 32 to 512 × 512 pixels, on a laptop (Intel Core Ultra 9 185H). At
512 × 512 the median pair takes 17 s on 1 thread and 5.9 s on 16 threads,
3 to 24 times less than GridOT, the fastest other exact solver at that size,
on the pairs where both ran;
the dense network simplex runs out of memory on most pairs at 256 × 256. The details,
per class, and the comparison with GridOT, MatryoshkaIIO, the R shielding,
BSP-OT and the GPU solvers HALO and HOT are on the
[DOTmark](https://keckj.github.io/deblais/dotmark/) page.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/perf/dotmark-deblais-dark.png">
  <img alt="Time of deblais on the 2 250 DOTmark problems against resolution, 1 and 16 threads" src="docs/perf/dotmark-deblais-light.png">
</picture>

## deblais and remblais

deblais and [remblais](https://github.com/keckj/remblais) are twin projects:
two solvers for the two ways of computing discrete-discrete optimal transport.

| | **deblais** | **[remblais](https://github.com/keckj/remblais)** |
| --- | --- | --- |
| Problem | exact optimal transport | entropic transport: Sinkhorn divergences, kernel norms (MMD), Hausdorff |
| Algorithm | network simplex, domain decomposition | Sinkhorn iterations |
| Result | optimal sparse plan, exact cost, certificate | a smooth loss, with a blur that trades accuracy for speed |
| Runs on | single CPU | NVIDIA, AMD and Intel GPUs, several GPUs or nodes, CPUs |
| Interface | C++17 headers, NumPy, PyTorch | PyTorch, drop-in replacement of GeomLoss |

Use deblais for an exact plan, assignment or reference value. Use remblais
for a smooth entropic loss or for unbalanced transport. The page [deblais and remblais](https://keckj.github.io/deblais/remblais/) compares them in
detail and shows how to use them together.

## About the name

In 1781, Gaspard Monge asked how to move a pile of earth, the *déblais*, into
a hole of the same volume, the *remblais*, at the lowest cost: the founding
problem of optimal transport. deblais is where the mass comes from, and
[remblais](https://github.com/keckj/remblais) is where it ends up.

## License

At your option, [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). deblais
contains no third-party code; the algorithms it implements are credited in
[`THIRD_PARTY.md`](THIRD_PARTY.md).

## Related projects

- remblais, the twin project: Sinkhorn divergences, kernel norms and
  Hausdorff divergences, a drop-in replacement of GeomLoss:
  <https://github.com/keckj/remblais>
- network_simplex by Nicolas Bonneel, the implementation deblais started
  from as a baseline: <https://github.com/nbonneel/network_simplex>
- LEMON, the graph library behind it: <https://lemon.cs.elte.hu>
- kernox, fused GPU and CPU reductions, the engine of remblais:
  <https://github.com/keckj/kernox>
