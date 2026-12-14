# Getting started

deblais is two things in one repository:

- a **header-only C++17 library**, with no dependency beyond the standard
  library (OpenMP is used when the compiler has it);
- a **Python package** built on it, for NumPy arrays and PyTorch tensors.

Both compute exact optimal transport: balanced, partial (a prescribed amount
of mass moves) and unbalanced (the mass created or destroyed pays a penalty).
The input is point coordinates, a formula for the unit cost, or a matrix of
route prices.

## Python

### Installation

```sh
pip install deblais
```

The wheels cover x86-64 Linux and Python 3.10 to 3.13. On other platforms pip
builds the package from its source distribution, which needs a C++17 compiler
and CMake. To build a copy tuned for your machine from a source checkout:

```sh
git clone https://github.com/keckj/deblais.git
pip install ./deblais -C cmake.define.DEBLAIS_NATIVE=ON
```

NumPy is the only required Python dependency. Install PyTorch for tensors,
SciPy for sparse matrices and Symox for symbolic expressions.

### A first solve

```python
import numpy as np
import deblais

rng = np.random.default_rng(0)
x = rng.random((100_000, 2))          # source points, one per row
y = rng.random((100_000, 2)) + 0.5    # target points

plan = deblais.solve(x, y)
print(plan)
# Plan(cost=0.502491740674, arcs=100000, shape=(100000, 100000), method='decomposition', status='optimal')

plan.cost                 # squared Wasserstein-2 distance
plan.source, plan.target  # arc k ships plan.mass[k] from x[source[k]] to y[target[k]]
plan.f, plan.g            # Kantorovich potentials (dual solution)
```

Without masses, each cloud is the uniform probability measure on its points.
Pass `a` and `b` for weighted clouds; the two clouds may have different sizes:

```python
a = rng.random(100_000)
b = rng.random(60_000)
plan = deblais.solve(x, y[:60_000], a / a.sum(), b / b.sum())
```

When the totals differ, say how much mass to move. The masses then act as
capacities:

```python
plan = deblais.solve(x, y[:60_000], a, b, mass=min(a.sum(), b.sum()))
```

This fills the smaller side and leaves the surplus of the other in place.
Any smaller nonnegative `mass` is also allowed: the solver then moves the
cheapest mass. [Partial transport](partial-transport.md) gives the rules on
`mass`, the potentials and the gradients.

To make the mass created or destroyed pay a penalty instead of fixing an
amount, call `deblais.unbalanced.solve` with a penalty after the masses:

```python
plan = deblais.unbalanced.solve(x, y[:60_000], a, b, deblais.KL(0.1))
```

Choose `deblais.TV`, `deblais.KL` or `deblais.L2`, give a divergence by
its law (`deblais.KLMixture` or `deblais.ExpSumDivergence`) or supply its
function (`deblais.Divergence`). A second penalty sets the price for the
targets. `deblais.Fixed()` keeps one side at its given masses.

For example, change the weight of a mixture and use the arcs of the
first plan to start the next solve.

```python
def mixture(weight):
    return deblais.KLMixture(weight, shares=(0.9, 0.1), rates=(1, 10))

first = deblais.unbalanced.solve(x, y[:60_000], a, b, mixture(0.1))
plan = deblais.unbalanced.solve(x, y[:60_000], a, b, mixture(0.101), start=first)
```

See [Unbalanced transport](unbalanced-transport.md) for the penalty pairs
that accept `start` and the [Python reference](python.md#certificates)
for the independent checks in the development version.

The plan is sparse, with at most \(n + m - 1\) arcs for \(n\) sources and
\(m\) targets. Here is a small balanced assignment to try the different
views without allocating a dense matrix for the large clouds above.

```python
small = deblais.solve(x[:10], y[:10])
small.map()          # mean destination of each source
small.sparse()       # scipy.sparse.coo_array of shape (10, 10)
small.dense()        # dense matrix, small problems only
small.assignment()   # one target index per source for a one-to-one matching
```

### Choosing a cost

Points are arrays of shape `(n, d)` and `(m, d)`, in dimension `d`. The
precompiled geometric solver supports the cost
\(c(x,y)=(\sum_k (x_k-y_k)^2)^{p/2}\) for every finite \(p>0\).

Every input supports balanced and partial transport. "Laws" stands for
`KLMixture` and `ExpSumDivergence`. The code column refers to the cost
alone: a function given for the penalty has its own requirements.

![What each input supports, and how it is solved](tables/support-light.png#only-light)
![What each input supports, and how it is solved](tables/support-dark.png#only-dark)

Use the corresponding `deblais.unbalanced` function for the unbalanced columns.
The [solver table](unbalanced-transport.md#source-and-target) gives the
method for each pair of penalties. For a compiled cost, leave `p` at 2
and put any other exponent in the formula.

For example, `solve(x, y, p=1)` charges the Euclidean distance in 2D. For
the Manhattan distance (the sum of absolute coordinate differences), or the
Euclidean distance in 32D, pass a formula as `cost`:

```python
u, v = deblais.symbols(x.shape[1])  # needs the optional Symox package
manhattan = deblais.solve(x, y, cost=abs(u - v).sum())
euclidean = deblais.solve(x, y, cost=((u - v)**2).sum()**0.5)
```

Both formulas work in either dimension. A cost of your own, and the squared
distance above `deblais.max_dim`, are compiled on first use: this requires
Linux and a C++17 compiler, and the kernel is cached for each dimension and
cost. To change the precompiled dimensions when building the Python module,
set the CMake option `DEBLAIS_PYTHON_MAX_DIM`.

A complete example for each input:

- [Generate a cost from a formula](symbolic-costs.md), compile it for the dimension of your arrays and reuse or clear the compiled kernel.
- [Build dense costs with PyTorch on GPU](dense-costs.md) for points in 10,000 dimensions.
- [Specify allowed routes with SciPy CSR](sparse-costs.md), including a route that costs zero.

### Images and volumes

When the masses sit on the cells of a grid (an image, a volume, a histogram),
pass the arrays as they are to `solve_grid`, empty cells included:

```python
rng = np.random.default_rng(0)
a = np.zeros((256, 256)); a[40:120, 30:200] = rng.random((80, 170))
b = np.zeros((256, 256)); b[100:230, 60:180] = rng.random((130, 120))
a /= a.sum(); b /= b.sum()

plan = deblais.solve_grid(a, b)
print(plan)
# Plan(cost=7618.866275, arcs=29199, shape=(65536, 65536), method='decomposition', status='optimal')
```

The cell \((k_0, \dots, k_{d-1})\) is the point
\(\text{origin} + k \cdot \text{spacing}\), at unit spacing by default, so the
cost above is in squared pixels. `spacing` and `origin` take a number or one
value per axis, and `target_spacing`, `target_origin` set those of `b` when
they differ; the two grids may also have different shapes. The plan is that
of `solve` between the cells, indexed by their row-major flat index:

```python
plan = deblais.solve_grid(a, b, spacing=1 / 256)  # the image as the unit square
i, j = np.unravel_index(plan.source, a.shape)      # cells of the arcs in a
f = plan.f.reshape(a.shape)                        # potential of the sources, as an image
```

Balanced and partial transport leave empty cells out of the solve.
An unbalanced penalty such as `L2` can use them. For the balanced
example above, their potentials are still computed. For squared distance, a
separable \(c\)-transform does it in time linear in the number of cells (see
[Concepts](concepts.md#the-potentials)). `solve` recognizes grids by itself,
whatever the order of the points: passing the cell coordinates to `solve`
gives the same problem.

### PyTorch

Tensors go in, tensors come out, on the device and with the floating-point
type of `x`. The solve itself runs on the CPU in double precision.

```python
import torch
import deblais

x = torch.rand(20_000, 3, device="cuda", requires_grad=True)
y = torch.rand(20_000, 3, device="cuda")

loss = deblais.wasserstein2(x, y)   # scalar tensor on cuda
loss.backward()                     # x.grad: see below
```

Where the optimal plan \(P\) is unique, the envelope theorem gives the
coordinate gradient by holding its shipments fixed,

\[
\nabla_{x_i} W_2^2 = 2 \sum_j P_{ij} (x_i - y_j) = 2 a_i \, \bigl(x_i - T(x_i)\bigr).
\]

Here \(T\) is the barycentric projection (`plan.map()`). The dual potentials
\(f,g\) give the mass gradients, for equal totals and mass variations that
keep them equal. When the solver normalizes unequal totals, PyTorch also
differentiates the target rescaling: see
[mass gradients](concepts.md#the-potentials).

The backend of `plan.map(labels)` follows the inputs of the solve. A NumPy
plan accepts real tensor labels from any device, but detaches them, reads
their values on the CPU and returns a NumPy array. To differentiate the
projection, use a PyTorch plan: for example, with a SciPy sparse cost matrix
and CUDA labels, pass the marginals to `solve_matrix` as CUDA tensors, and
the projection keeps the label gradient on CUDA.

### Threads and the OpenMP runtime of PyTorch

deblais is parallelized with OpenMP. `options=deblais.Options(threads=...)`
sets the number of threads of one solve; the default is that of OpenMP
(`OMP_NUM_THREADS`, or all the cores).

A process should hold a single OpenMP runtime. PyTorch ships its own copy of
the GNU runtime (`torch/lib/libgomp.so.1`), and deblais uses it: when PyTorch
is installed, `import deblais` loads that library first (without importing
PyTorch), whatever the order of the imports. Without PyTorch, the runtime of
the system is used. Check with:

```python
deblais.openmp_info()
# {'enabled': True, 'threads': 16, 'runtime': '.../site-packages/torch/lib/libgomp.so.1'}
```

This holds for the Linux builds of PyTorch, which use the GNU runtime.
deblais is compiled with GCC and has only been measured with `libgomp`; in
our tests, a run under LLVM's `libomp` was more than ten times slower.

## C++

### Installation

The library is the `include/` folder: copy it, or let CMake fetch it.

```cmake
include(FetchContent)
FetchContent_Declare(deblais GIT_REPOSITORY https://github.com/keckj/deblais.git GIT_TAG v2.3.0)
FetchContent_MakeAvailable(deblais)

target_link_libraries(my_program PRIVATE deblais::deblais)
```

`deblais::deblais` brings the include path, C++17, threads and OpenMP when it
is found. An installed copy (`cmake --install`) is found by
`find_package(deblais)`. Without CMake:

```sh
g++ -std=c++17 -O3 -march=native -fopenmp -I deblais/include my_program.cpp
```

Without `-fopenmp` the library still compiles and runs on one thread
(the pricing helpers use `std::thread`, so link with `-pthread`).

### A first solve

```cpp
#include <deblais/deblais.hpp>
#include <cstdio>
#include <vector>

int main() {
  // 3 points of the plane on each side, stored point after point
  const std::vector<double> x = {0, 0,  1, 0,  0, 1};
  const std::vector<double> y = {1, 1,  2, 1,  1, 2};

  const deblais::Plan plan = deblais::solve(2, x, y);

  std::printf("cost %g\n", plan.cost);
  for (std::size_t k = 0; k < plan.size(); ++k)
    std::printf("%d -> %d: %g\n", plan.source[k], plan.target[k], plan.mass[k]);
}
```

With masses, and without a copy of your data (`Cloud` is a view):

```cpp
deblais::Cloud source(points_x, n, masses_a);   // const double*, size, const double* or nullptr
deblais::Cloud target(points_y, m, masses_b);

deblais::Options options;
options.threads = 8;

const deblais::Plan plan = deblais::solve<3>(source, target, options);   // dimension known at compile time
```

To check a result independently of the solver:

```cpp
const deblais::Certificate c = deblais::certify<3>(source, target, plan);
// c.optimal() checks the marginals and the cost bounds at relative tolerance 1e-9.
```

For a partial or unbalanced plan, the development version adds a
[certificate overload](cpp.md#partial-and-unbalanced-plans) that takes
the options of the solve and returns a `deblais::PenaltyCertificate`.

For an image or a volume, `deblais::Grid` describes the masses on the cells,
row-major (last axis fastest), empty cells included:

```cpp
std::vector<double> a(256 * 256), b(256 * 256);
a[0] = b[257] = 1.0;  // two images of total mass one

deblais::Grid<2> A, B;
A.masses = a.data(); A.shape = {256, 256};
B.masses = b.data(); B.shape = {256, 256};
B.spacing = {0.5, 0.5};                          // optional: spacing and origin per axis

const deblais::Plan plan = deblais::solveGrid<2>(A, B);  // arcs index the cells, row-major
```

`A.points()` returns the coordinates of the cells, for `certify` or other
uses. Under the squared distance, `certify` uses bounds on groups of target
cells, or of target points split at their medians for two clouds, to skip
pairs that cannot increase the measured violation.

The [examples](https://github.com/keckj/deblais/tree/main/examples) folder has complete programs, and the
[C++ API reference](cpp.md) lists everything.

## Next steps

- [Concepts](concepts.md): what is computed, and how.
- [Automatic mode](automatic-mode.md): which method runs when.
- [deblais and remblais](remblais.md): exact or entropic transport.
