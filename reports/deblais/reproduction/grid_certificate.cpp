// Compare the grid verifier against every dual inequality on two supplied plans.
#include <deblais/certificate.hpp>
#include <deblais/version.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
  constexpr int nx = 32, ny = 16, n = nx * ny;
  constexpr double largest_cost = (nx - 1) * (nx - 1) + (ny - 1) * (ny - 1);
  deblais::Plan identity;
  for (int index = 0; index < n; ++index) {
    identity.source.push_back(index);
    identity.target.push_back(index);
  }
  identity.mass.assign(n, 1.0 / n);
  identity.potential_source.assign(n, 0.0);
  identity.potential_target.assign(n, 0.0);

  deblais::Plan swapped = identity;
  std::swap(swapped.target[ny], swapped.target[2 * ny]);
  swapped.potential_source[ny] = 2.0;

  bool passed = true;
  std::puts("version,offset,plan,primal,dual,marginal,exhaustive_relative,grid_relative,accepted");
  for (const double offset : {0.0, 0x1p40, -0x1p40, 0x1p52}) {
    std::vector<double> coordinates;
    for (int x = 0; x < nx; ++x) {
      for (int y = 0; y < ny; ++y) {
        coordinates.push_back(offset + x);
        coordinates.push_back(y);
      }
    }
    const deblais::Cloud cloud{coordinates.data(), n};
    for (const auto* plan : {&identity, &swapped}) {
      const auto check = deblais::certify<2>(cloud, cloud, *plan, true);
      double worst = 0.0;
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          const double dx = coordinates[2 * i] - coordinates[2 * j];
          const double dy = coordinates[2 * i + 1] - coordinates[2 * j + 1];
          const double violation = plan->potential_source[i] + plan->potential_target[j] - (dx * dx + dy * dy);
          worst = std::max(worst, violation);
        }
      }
      const bool valid = plan == &identity;
      const double expected_cost = valid ? 0.0 : 2.0 / n;
      std::printf("%s,%.0f,%s,%.8f,%.8f,%.8g,%.10g,%.10g,%d\n", DEBLAIS_VERSION_STRING, offset,
                  valid ? "identity" : "swapped", check.primal, check.dual, check.marginal_error,
                  worst / largest_cost, check.dual_violation, check.optimal());
      if (worst != (valid ? 0.0 : 2.0) || check.primal != expected_cost || check.dual != expected_cost ||
          check.marginal_error != 0.0 || !(std::abs(check.dual_violation - worst / largest_cost) <= 1e-15) ||
          check.optimal() != valid) passed = false;
    }
  }
  return passed ? 0 : 1;
}
