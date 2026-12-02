// Diagnostics of supplied geometric plans, compared across releases.
#include <deblais/certificate.hpp>
#include <deblais/version.hpp>

#include <algorithm>
#include <cstdio>
#include <vector>

int main() {
#if DEBLAIS_VERSION_MINOR >= 2
  std::puts("version,geometry,plan,primal,dual,marginal_error,gap,dual_violation,accept_default,accept_zero,exact_excess,feasible_gap,marginal_cost_bound");
#else
  std::puts("version,geometry,plan,primal,dual,marginal_error,gap,dual_violation,accept_default,accept_zero,exact_excess");
#endif
  bool passed = true;
  for (bool distant_targets : {false, true}) {
    const double h = distant_targets ? 0x1p28 : 0x1p-10;
    std::vector<double> x{0, 0, 1, 0};
    if (!distant_targets) x.insert(x.end(), {65536, 0});
    std::vector<double> y = x;
    const std::size_t n = x.size() / 2;
    for (std::size_t j = 0; j < n; ++j) y[2 * j + 1] = h;
    const std::vector<double> mass(n, 1);
    const deblais::Cloud source{x.data(), n, mass.data()}, target{y.data(), n, mass.data()};
    for (bool swapped : {false, true}) {
      deblais::Plan plan;
      plan.mass = mass;
      plan.potential_source.assign(n, h * h);
      plan.potential_target.assign(n, 0);
      for (std::size_t i = 0; i < n; ++i) {
        plan.source.push_back(i);
        plan.target.push_back(i);
      }
      if (swapped) {
        std::swap(plan.target[0], plan.target[1]);
        if (!distant_targets) {
          plan.potential_source[0] += 1;
          plan.potential_source[1] += 1;
        }
      }
      const auto cert = deblais::certify<2>(source, target, plan, true);
      // The vertical contribution is constant. The swap adds two horizontal unit costs.
      long long exact_excess = 0;
      for (std::size_t k = 0; k < plan.size(); ++k) {
        const auto dx = static_cast<long long>(x[2 * plan.source[k]]) -
                        static_cast<long long>(y[2 * plan.target[k]]);
        exact_excess += dx * dx;  // Every arc carries one unit.
      }
      const double expected_violation = swapped && !distant_targets ? 1 / (0x1p32 + h * h) : 0;
      std::printf("%s,%s,%s,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%d,%lld",
                  DEBLAIS_VERSION_STRING, distant_targets ? "rounded_cost" : "scaled_violation",
                  swapped ? "swap" : "identity", cert.primal, cert.dual, cert.marginal_error, cert.gap,
                  cert.dual_violation, cert.optimal(), cert.optimal(0), exact_excess);
#if DEBLAIS_VERSION_MINOR >= 2
      std::printf(",%.17g,%.17g\n", cert.feasible_gap, cert.marginal_cost_bound);
      const double relative_excess = exact_excess / (n * h * h + exact_excess);
      const double expected_gap = distant_targets ? relative_excess : 0;
      const bool accept_default = !swapped || distant_targets;
      const bool accept_zero = !swapped;
      if (cert.feasible_gap != relative_excess || cert.marginal_cost_bound != 0) passed = false;
#else
      std::putchar('\n');
      const double expected_gap = 0;
      const bool accept_default = true;
      const bool accept_zero = expected_violation == 0;
#endif
      if (exact_excess != (swapped ? 2 : 0) || cert.primal != n * h * h + exact_excess || cert.dual != cert.primal ||
          cert.gap != expected_gap || cert.marginal_error != 0 || cert.dual_violation != expected_violation ||
          cert.optimal() != accept_default || cert.optimal(0) != accept_zero) passed = false;
    }
  }
  return passed ? 0 : 1;
}
