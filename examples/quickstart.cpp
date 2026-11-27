// SPDX-License-Identifier: MIT OR Apache-2.0
// Optimal transport between two random clouds of the unit square.
//
//   c++ -std=c++17 -O3 -fopenmp -I include examples/quickstart.cpp -o quickstart
//   ./quickstart 100000
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <deblais/deblais.hpp>

int main(int argc, char** argv) {
  const std::size_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 100000;

  // n points of dimension 2 per cloud, stored point after point
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> uniform(0, 1);
  std::vector<double> x(2 * n), y(2 * n);
  for (double& v : x) v = uniform(rng);
  for (double& v : y) v = uniform(rng);

  // Uniform masses, automatic mode
  const deblais::Plan plan = deblais::solve(2, x, y);

  std::printf("%zu x %zu points on %d threads: %.3f s\n", n, n, plan.stats.threads, plan.stats.seconds);
  std::printf("squared Wasserstein-2 distance: %.12g\n", plan.cost);
  std::printf("plan: %zu arcs, first one %d -> %d with mass %g\n", plan.size(), plan.source[0], plan.target[0],
              plan.mass[0]);
  return 0;
}
