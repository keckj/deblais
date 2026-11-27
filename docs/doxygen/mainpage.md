# deblais, C++ API reference {#mainpage}

Exact optimal transport between weighted point clouds for the squared
Euclidean cost. Header only, C++17, OpenMP.

```cpp
#include <deblais/deblais.hpp>

std::vector<double> x = ..., y = ...;          // n points of dimension 2 each
deblais::Plan plan = deblais::solve(2, x, y);
plan.cost;                                     // squared Wasserstein-2 distance
plan.source[k], plan.target[k], plan.mass[k];  // sparse optimal plan
```

| Entry point | Role |
| --- | --- |
| deblais::solve() | Solves a problem and returns a deblais::Plan |
| deblais::Options | Method, threads and tuning; the default is the automatic mode |
| deblais::recipe() | What the automatic mode chooses for a given size |
| deblais::certify() | Independent optimality check of a plan |

This reference is generated from the comments of the headers. The guides
(getting started, concepts, automatic mode, performance, Python API) are in
the [documentation](https://keckj.github.io/deblais/).
