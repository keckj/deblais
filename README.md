<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img alt="deblais" src="docs/logo.svg" width="760">
  </picture>
</h1>

<p align="center">
  <a href="https://github.com/keckj/deblais/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/keckj/deblais/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://keckj.github.io/deblais/"><img alt="docs" src="https://github.com/keckj/deblais/actions/workflows/docs.yml/badge.svg"></a>
  <a href="https://pypi.org/project/deblais/"><img alt="PyPI" src="https://img.shields.io/pypi/v/deblais"></a>
  <img alt="C++17, header-only" src="https://img.shields.io/badge/C%2B%2B17-header--only-blue">
  <img alt="license: MIT or Apache-2.0" src="https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-blue">
  <a href="https://github.com/keckj/deblais/blob/main/tools/format.sh"><img alt="code style: clang-format, black" src="https://img.shields.io/badge/code%20style-clang--format%20%7C%20black-000000"></a>
</p>

deblais solves **exact optimal transport** for point clouds, images and
volumes, symbolic cost functions, and dense or sparse cost matrices. The
transport can be **balanced**, **partial** (a prescribed amount of mass moves)
or **unbalanced** (the mass created or destroyed pays a penalty: total
variation, Kullback-Leibler, L2 or a divergence of your own). It returns a
sparse transport plan, the total cost, and the source and target dual
potentials. For probability measures with squared Euclidean cost, that total
is the squared Wasserstein-2 distance.

Use the header-only C++17 library directly or call it from Python with NumPy,
SciPy sparse matrices or PyTorch tensors.

Balanced, partial and total-variation problems are solved by a **network
simplex** that computes costs on demand, started by a multiscale scheme and by
parallel sweeps of a domain decomposition. Kullback-Leibler and L2 penalties
are solved by the **forest simplex** of
[Agazzotti, Chambolle and Royer](https://arxiv.org/abs/2610.13847), and a
divergence of your own by a sequence of tangent quadratic problems on the same
forests. On point clouds and formulas no method stores the costs: **memory
stays linear in the number of points**. On 8 cores, balanced transport of a
million points per cloud in the plane takes 33 s for an assignment, 34 s with
random integer masses and 40 s with random real masses (deblais 2.1, median of
three seeds).

deblais is the twin of [remblais](https://github.com/keckj/remblais), which
computes geometric losses (Sinkhorn divergences, kernel norms, Hausdorff
divergences):
[which one do I need?](#deblais-and-remblais)

- Documentation: <https://keckj.github.io/deblais/>
- Getting started: <https://keckj.github.io/deblais/getting-started/>
- Example, ten million grains from the streets of Paris to the streets of
  London, in your browser: <https://keckj.github.io/deblais/demo/paris-london/>
- Example, unbalanced: particles that appear and vanish between two frames,
  linked at a price you move, against the truth of the simulation:
  <https://keckj.github.io/deblais/demo/particle-tracking/>
- Benchmark on DOTmark, the 2,250 image pairs of the reference benchmark,
  against GridOT, MatryoshkaIIO, HALO, HOT and BSP-OT:
  <https://keckj.github.io/deblais/dotmark/>
- More examples (morphing, color transfer, stippling, a generative network
  trained with the exact distance, registration with clutter, bike
  stations and free boundaries with partial transport, cut and fill, a
  concert exit and ride dispatch with unbalanced transport):
  <https://keckj.github.io/deblais/examples/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/tables/support-dark.png">
  <img alt="Table: for point clouds, grids, formulas, C++ lambdas, dense and sparse matrices, which of balanced, partial and unbalanced transport is supported, by which method, and whether the code is built in or compiled at first use" src="docs/tables/support-light.png" width="780">
</picture>

`deblais.max_dim` is 8 in the wheels. C++ JIT: compiled at first use and
cached, on Linux with a C++17 compiler.
[Choosing a cost](https://keckj.github.io/deblais/getting-started/#choosing-a-cost)

```python
import deblais

plan = deblais.solve(x, y)            # x: (n, d), y: (m, d), NumPy or PyTorch
plan.status, plan.cost                # solver status and squared W2 cost
plan.source, plan.target, plan.mass   # sparse optimal plan
plan.f, plan.g                        # dual potentials

plan = deblais.solve(x, y, a, b, mass=0.5)                    # partial: a prescribed mass moves
plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.1))  # unbalanced: the marginals pay to differ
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
  precision. `deblais.certify` (`deblais::certify` in C++) independently
  checks a plan and its dual potentials, balanced, partial or unbalanced.
- **Fast.** At 100,000 points per cloud on one core, deblais 1.2.3 took
  3.25 s. On the same clouds the simplex of network_simplex took 1,298 s
  (400× as long) and the lazy exact solver of POT 2,500 s.
  [Performance guide](https://keckj.github.io/deblais/performance/)
- **Large problems.** The geometric solver uses linear memory. An explicit
  float64 cost matrix for a million points per side would take 8 TB; deblais
  solves that problem in 1.7 GB.
- **Partial transport.** `mass=...` moves a prescribed amount of mass and
  leaves the rest in place: unequal totals, outliers, a cut larger than the
  fill. The plan is exact as well, and its dual gives the price of the last
  unit of mass
  ([Partial transport](https://keckj.github.io/deblais/partial-transport/)).
- **Unbalanced transport.** `deblais.unbalanced.solve` takes a price instead
  of an amount: mass that stays pays a penalty, and the plan chooses how
  much to move. Three penalties, `deblais.TV` (total variation),
  `deblais.KL` (Kullback-Leibler) and `deblais.L2` (quadratic), and a
  divergence of your own, `deblais.Divergence`, or given by its law, such as
  a mixture of Kullback-Leibler divergences, `deblais.KLMixture`, all exact
  and certified,
  between point clouds, between grids and on a cost matrix, with one penalty
  for both sides or one for each, and `deblais.Fixed()` for a side that keeps
  its masses
  ([Unbalanced transport](https://keckj.github.io/deblais/unbalanced-transport/)).
- **Automatic.** The solver picks the algorithm from the dimension, the
  sizes and the masses. What tunes it without changing the problem is one
  object, `deblais.Options`. `deblais.tune` times a few solves of your clouds
  and returns the fastest in `.options`; run it once for an exponent other than 2
  ([Automatic mode](https://keckj.github.io/deblais/automatic-mode/)).
- **Images and volumes.** `deblais.solve_grid` takes grids of masses, including empty cells. The campaign completed all 4,500 solves. Both core counts returned validated optimal plans on 2,250 of 2,250 pairs. At 512 × 512 the median across 450 matched pairs is 15.4 s on one core and 3.3 s on sixteen. [DOTmark timings](https://keckj.github.io/deblais/dotmark/)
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
FetchContent_Declare(deblais GIT_REPOSITORY https://github.com/keckj/deblais.git GIT_TAG v2.2.0)
FetchContent_MakeAvailable(deblais)
target_link_libraries(my_program PRIVATE deblais::deblais)
```

or without it: copy `include/` and compile with
`g++ -std=c++17 -O3 -march=native -fopenmp -I include`. The details, and the
build from source, are in [Getting started](https://keckj.github.io/deblais/getting-started/).

## Usage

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

### Partial and unbalanced transport

The three problems share the clouds and the masses, and differ by one
argument. Balanced transport moves everything and needs equal totals.
Partial transport moves a prescribed mass. Unbalanced transport is given a
penalty, an object that holds its weight, and chooses the amount itself.

```python
import numpy as np
import deblais

x = np.array([0., 1., 2., 10.])   # the fourth source is far from every target
y = np.array([0.1, 1.3, 2.6])
a, b = np.ones(4), np.ones(3)

plan = deblais.solve(x, y, a, b, mass=3.0)                    # partial: three units move, the outlier stays
plan = deblais.unbalanced.solve(x, y, a, b, deblais.TV(0.1))  # a unit moves when it costs less than 0.2
plan.transported_mass                                         # 2.0
plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.1))  # every point ships a part of its mass
plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.1), deblais.Fixed())  # the targets keep their masses
```

`solve_grid` and `solve_matrix` exist in both modules with the same
arguments. Threads, method and flows go in `options=deblais.Options(...)`,
which `deblais.tune(...).options` returns filled in. Code written for version 1 raises
an error that gives the new spelling:
[coming from version 1](https://keckj.github.io/deblais/python/#coming-from-version-1).

The source penalty and the target penalty pick the solver, and every solver
is exact. "Law" stands for `KLMixture` or `ExpSumDivergence`, two
divergences given by the mass a point holds at each price:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/tables/penalty-pairs-dark.png">
  <img alt="Table: which solver takes each pair of penalties: the network simplex for TV with TV or Fixed, the forest simplex for KL or L2 alone or with Fixed, the forest simplex on the laws for a law, or KL with L2, and the tangent quadratics for every other pair" src="docs/tables/penalty-pairs-light.png" width="780">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/tables/unbalanced-dark.png">
  <img alt="Table: what each solver of unbalanced transport supports: all four take point clouds, grids, dense matrices, formulas and real flows, and give PyTorch gradients; only the network simplex takes sparse matrices, integer flows and every method, gives a partial matching for unit masses and searches settings; every solver but the network simplex starts from a plan" src="docs/tables/unbalanced-light.png" width="780">
</picture>

[Unbalanced transport](https://keckj.github.io/deblais/unbalanced-transport/)
explains each penalty and each solver.

### Custom costs from a formula

This example uses [Symox](https://github.com/keckj/symox), a symbolic library
with the API of SymPy, and a C++17 compiler on Linux. Install the Python
packages with `python -m pip install deblais symox`.

Charge four times as much for a horizontal move as for a vertical one.
The coordinate vectors are NumPy arrays of Symox symbols. A weighted dot
product gives the unit cost. Pass it directly to the solver.

```python
import deblais
import numpy as np

x = np.array([[0., 0.], [1., 1.]])
y = np.array([[0., 1.], [1., 0.]])

u, v = deblais.symbols(2)
cost = np.array([4, 1]) @ (u - v)**2
plan = deblais.solve(x, y, cost=cost)
print(plan.cost)  # 1.0
```

With half the mass at each source, both points move vertically and the total
cost is one. Later calls reuse the compiled kernel for the same dimension
and formula. [More examples, compilation and cache](https://keckj.github.io/deblais/symbolic-costs/)

Formulas, the proofs drawn from them, run-time compilation and PyTorch
gradients belong to the Python layer. In C++ you write the kernel and declare
its properties yourself: [Python vs C++](https://keckj.github.io/deblais/python-vs-cpp/)

deblais reads the formula and takes the fastest exact method it can prove
correct; `deblais.analyze_cost(cost, dim)` says which. No method stores the
costs: **memory stays linear in the number of points**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/tables/formulas-dark.png">
  <img alt="Table: a formula of the form |S(x - y)|^p is solved as two clouds, a formula that grows with each gap by boxes of targets, any other formula and a C++ lambda by every pair at each pricing pass" src="docs/tables/formulas-light.png" width="780">
</picture>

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

int main() {
  // Each consecutive triple is a point in 3D.
  const std::vector<double> x{0, 0, 0, 2, 0, 0}, a{0.5, 0.5};
  const std::vector<double> y{0, 0, 0, 1, 0, 0, 2, 0, 0}, b{0.25, 0.5, 0.25};
  const deblais::Cloud source{x.data(), a.size(), a.data()};
  const deblais::Cloud target{y.data(), b.size(), b.data()};

  const auto plan = deblais::solve<3>(source, target);
  const auto proof = deblais::certify<3>(source, target, plan);
  if (plan.status != deblais::Status::optimal || !proof.optimal()) return 1;

  std::printf("cost %g, %zu arcs\n", plan.cost, plan.size());  // cost 0.5, 4 arcs
  for (std::size_t k = 0; k < plan.size(); ++k)
    std::printf("%g from source %d to target %d\n", plan.mass[k], plan.source[k], plan.target[k]);
}
```

For geometric plans, the full verifier checks the marginals, the supplied dual
potentials and the gap to a feasible dual on the scale of the transported cost.
The default relative tolerance is `1e-9`. [Certificate diagnostics](https://keckj.github.io/deblais/concepts/#certificates)

## Performance

The figure compares deblais 1.2.3 with [network_simplex](https://github.com/nbonneel/network_simplex) and with the lazy exact solver of [POT](https://pythonot.github.io) 0.9.7 on the same planar clouds with random masses, on dual-socket AMD EPYC 9655 nodes. The three solvers return the same optimal cost. Each point is the median time of three seeds. network_simplex is timed on its simplex alone, without the set-up of its dense costs. At 100,000 points per cloud it peaked at 170 GB of memory, POT at 2.65 GB and deblais at 150 MB on one thread. [Per-call timings](docs/data/comparison-1.2.3.csv) · [Protocol](https://keckj.github.io/deblais/performance/#against-network_simplex-and-pot)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/perf/comparison-dark.png">
  <img alt="Time of network_simplex, POT and deblais against the number of points, log-log scale" src="docs/perf/comparison-light.png">
</picture>

At one million points per cloud network_simplex would need 17 TB of memory. deblais 1.2.3 ran its test case, with the same points on both sides, up to 100 million points per cloud. At 100 million, deblais took 27.62 h on one thread and 4.24 h on 16 threads. [deblais 1.2.3 timings](docs/data/point-clouds-1.2.3.csv)

The four panels below show the deblais 1.2.3 campaign. Each run uses two independent clouds drawn uniformly in the unit cube, with 192 pinned cores. Purple denotes balanced integer masses. Each point shows the median across the scheduled seeds. At 100 million points there is one seed per case. A call that had not returned after 30 hours was stopped. [Per-run timings, solver statuses, peak memory and cluster jobs](docs/data/point-clouds-1.2.3.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/perf/size-grid-dark.png">
  <img alt="Time against the number of points, one panel per dimension, log-log scale" src="docs/perf/size-grid-light.png">
</picture>

### How does runtime scale in dimensions 1 to 4?

Fitting wall time against point count from 100,000 points per cloud gives exponents from 1.06 to 1.58 across the 12 dimension and mass combinations. Each fit ends at its largest completed size, either 30 million or 100 million points.

On the line, deblais sorts both clouds and matches their masses in order.
In higher dimensions, the simplex refines a plan from coarser scales, so
that it starts close to the optimum, and pivots on a small pool of
candidate arcs instead of all $n^2$ arcs. The optimality checks over all
arcs remain, and they are quadratic: each source still visits every group
of 4,096 consecutive targets. But one bounding-box test usually rules out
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

deblais 1.2.3 targets the 2,250 DOTmark image pairs at five resolutions from 32 × 32 to 512 × 512 pixels, with one and sixteen physical cores of a dual-socket AMD EPYC 9655 node. The campaign completed all 4,500 solves. Both core counts returned validated optimal plans on 2,250 of 2,250 pairs. At 512 × 512 the median across 450 matched pairs is 15.4 s on one core and 3.3 s on sixteen. The comparison covers the exact solvers GridOT, network_simplex and MatryoshkaIIO and the approximate solvers BSP-OT and R shielding on the same nodes, and HALO and HOT on an NVIDIA GeForce RTX 5090. [Measurements and coverage](https://keckj.github.io/deblais/dotmark/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/perf/dotmark-deblais-dark.png">
  <img alt="DOTmark wall times of deblais on one and sixteen cores" src="docs/perf/dotmark-deblais-light.png">
</picture>

## deblais and remblais

deblais and [remblais](https://github.com/keckj/remblais) are twin projects:
two solvers for the two ways of computing discrete-discrete optimal transport.

| | **deblais** | **[remblais](https://github.com/keckj/remblais)** |
| --- | --- | --- |
| Problem | exact optimal transport | entropic transport: Sinkhorn divergences, kernel norms (MMD), Hausdorff |
| Algorithm | network simplex, domain decomposition | Sinkhorn iterations |
| Result | optimal sparse plan, exact cost, certificate | a smooth loss, with a blur that trades accuracy for speed |
| Runs on | the cores of one machine | NVIDIA, AMD and Intel GPUs, several GPUs or nodes, CPUs |
| Interface | C++17 headers, NumPy, PyTorch | PyTorch, drop-in replacement of GeomLoss |

Use deblais for an exact plan, assignment or reference value, balanced,
partial or unbalanced. Use remblais for a smooth entropic loss, balanced or
unbalanced, on a GPU. The page [deblais and remblais](https://keckj.github.io/deblais/remblais/) compares them in
detail and shows how to use them together.

## About the name

In 1781, Gaspard Monge asked how to move a pile of earth, the *déblais*, into
a hole of the same volume, the *remblais*, at the lowest cost: the founding
problem of optimal transport. deblais is where the mass comes from, and
[remblais](https://github.com/keckj/remblais) is where it ends up.

## Citation

If you use deblais in your research, please cite the paper,
[arXiv:2612.10976](https://arxiv.org/abs/2612.10976):

```bibtex
@misc{keck2026deblais,
  title         = {deblais: A Network Simplex for Exact Optimal Transport in Linear Memory},
  author        = {Keck, Jean-Baptiste},
  year          = {2026},
  eprint        = {2612.10976},
  archivePrefix = {arXiv},
  primaryClass  = {math.OC},
  doi           = {10.48550/arXiv.2612.10976},
  url           = {https://arxiv.org/abs/2612.10976}
}
```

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
- POT, Python Optimal Transport: the reference Python library of the field,
  with exact, entropic, partial and unbalanced solvers. deblais is measured
  against its exact solver and tested against its exact and partial plans:
  <https://pythonot.github.io>
- kernox, fused GPU and CPU reductions, the engine of remblais:
  <https://github.com/keckj/kernox>
- symox, fast symbolic mathematics in Rust with the API of SymPy: the symbolic
  costs and penalties of deblais are written with it, and deblais reads its
  expressions to prove what the solver may assume of a cost
  (`deblais.analyze_cost`):
  <https://github.com/keckj/symox>
