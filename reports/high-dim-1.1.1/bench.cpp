// SPDX-License-Identifier: MIT OR Apache-2.0
// Compile once per dimension with -DBENCH_DIM=<D>.
// Input generation follows examples/bench.cpp at v1.1.1.
#include <deblais/deblais.hpp>
#include <omp.h>
#include <sys/resource.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  constexpr int d = BENCH_DIM;
  if (argc != 5 && argc != 6) return 2;
  const int n = std::stoi(argv[1]), seed = std::stoi(argv[3]), threads = std::stoi(argv[4]);
  const std::string family = argv[2];
  if (n < 1 || threads < 1 || (family != "random" && family != "uniform")) return 2;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uniform(0, 1);
  std::vector<double> x(std::size_t(n) * d), y(std::size_t(n) * d), a, b;
  for (auto& value : x) value = uniform(rng);
  for (auto& value : y) value = uniform(rng);
  if (family == "random") {
    for (auto* masses : {&a, &b}) {
      masses->resize(n);
      double total = 0;
      for (auto& value : *masses) total += value = 0.1 + uniform(rng);
      for (auto& value : *masses) value /= total;
    }
  }

  const deblais::Cloud source(x.data(), n, a.empty() ? nullptr : a.data());
  const deblais::Cloud target(y.data(), n, b.empty() ? nullptr : b.data());
  deblais::Options options;
  options.threads = threads;
  if (argc == 6) {
    if (std::string(argv[5]) != "simplex") return 2;
    options.method = deblais::Method::simplex;
  }
  const auto plan = deblais::solve<d>(source, target, options);
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  omp_set_num_threads(threads);
  // Exclude the independent check over all n*n pairs from solve time and RSS.
  const auto check = deblais::certify<d>(source, target, plan, true);
  const bool valid = plan.status == deblais::Status::optimal && check.optimal() &&
                     std::isfinite(check.dual_violation) &&
                     std::abs(plan.cost - check.primal) < 1e-9 * (1 + check.primal);
  std::printf("%d,%d,%s,%d,%d,%s,%.9f,%.9f,%zu,%zu,%zu,%ld,%.16g,%.6g,%.6g,%.6g,%s\n", d, n, family.c_str(), seed,
              plan.stats.threads, plan.method == deblais::Method::simplex ? "simplex" : "decomposition",
              plan.stats.seconds, plan.stats.seconds_start, plan.stats.pivots, plan.stats.passes,
              plan.stats.auction_bids, usage.ru_maxrss, plan.cost, check.gap, check.marginal_error,
              check.dual_violation, valid ? "OK" : "FAIL");
  return valid ? 0 : 1;
}
