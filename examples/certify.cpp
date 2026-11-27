// SPDX-License-Identifier: MIT OR Apache-2.0
// Weighted clouds in dimension 3, and an independent check of the result:
// marginals, duality gap and dual feasibility over all the pairs.
#include <cstdio>
#include <random>
#include <vector>

#include <deblais/deblais.hpp>

int main() {
  const std::size_t n1 = 5000, n2 = 4000;
  std::mt19937_64 rng(7);
  std::normal_distribution<double> normal(0, 1);
  std::uniform_real_distribution<double> uniform(0.1, 1);

  std::vector<double> x(3 * n1), y(3 * n2), a(n1), b(n2);
  for (double& v : x) v = normal(rng);
  for (double& v : y) v = 0.5 * normal(rng) + 1;
  double total_a = 0, total_b = 0;
  for (double& v : a) total_a += v = uniform(rng);
  for (double& v : b) total_b += v = uniform(rng);
  for (double& v : a) v /= total_a;
  for (double& v : b) v /= total_b;

  const deblais::Cloud source(x.data(), n1, a.data()), target(y.data(), n2, b.data());
  const deblais::Plan plan = deblais::solve<3>(source, target);
  const deblais::Certificate c = deblais::certify<3>(source, target, plan);

  std::printf("cost %.12g in %.3f s (%zu pivots)\n", plan.cost, plan.stats.seconds, plan.stats.pivots);
  std::printf("duality gap %.1e, marginal error %.1e, dual violation %.1e: %s\n", c.gap, c.marginal_error,
              c.dual_violation, c.optimal() ? "optimal" : "NOT optimal");
  return c.optimal() ? 0 : 1;
}
