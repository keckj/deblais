// Run the same weighted and uniform assignment controls against different revisions.
#include <deblais/solve.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

int main() {
  constexpr int n = 64;
  std::vector<double> xy(2 * n);
  for (int i = 0; i < n; ++i) xy[2 * i] = i;
  const double bbox[] = {0.0, n - 1.0, 0.0, 0.0};

  std::puts("cell,auction_tries,aborts,input_mass,sweep_mass,max_row_error,max_col_error,public_mass,public_cost,public_identity,public_optimal");
  bool passed = true;
  for (bool uniform : {false, true}) {
    std::vector<double> mass(n), potentials(n, 0.0);
    std::vector<deblais::detail::PlanArc> local_plan;
    for (int i = 0; i < n; ++i) {
      mass[i] = uniform ? 2.0 : 1.0 + i % 2;
      local_plan.push_back({i, i, mass[i]});
    }
    const double input_mass = std::accumulate(mass.begin(), mass.end(), 0.0);
    deblais::detail::MultiscaleOptions multiscale;
    multiscale.auction = true;
    deblais::detail::MultiscaleStats stats;
    deblais::detail::ddSweep<2, double, deblais::detail::Squared>(
        xy.data(), n, xy.data(), n, local_plan, 2, 0, bbox, {}, multiscale, stats, &potentials);

    std::vector<double> row(n), col(n);
    for (const auto& arc : local_plan) {
      row.at(arc.i) += arc.f;
      col.at(arc.j) += arc.f;
    }
    double row_error = 0.0, col_error = 0.0;
    for (int i = 0; i < n; ++i) {
      row_error = std::max(row_error, std::abs(row[i] - mass[i]));
      col_error = std::max(col_error, std::abs(col[i] - mass[i]));
    }
    const double sweep_mass = std::accumulate(row.begin(), row.end(), 0.0);

    deblais::Options options;
    options.method = deblais::Method::decomposition;
    options.min_size = 16;
    options.flows = deblais::Flows::real;
    options.threads = 1;
    options.auction = true;
    const deblais::Cloud cloud{xy.data(), n, mass.data()};
    const auto plan = deblais::solve<2>(cloud, cloud, options);
    const double public_mass = std::accumulate(plan.mass.begin(), plan.mass.end(), 0.0);
    std::vector<double> diagonal(n);
    bool identity = true;
    for (std::size_t k = 0; k < plan.size(); ++k) {
      if (plan.source[k] != plan.target[k]) identity = false;
      diagonal.at(plan.source[k]) += plan.mass[k];
    }
    identity = identity && diagonal == mass;
    const bool optimal = plan.status == deblais::Status::optimal;
    std::printf("%s,%d,%d,%.0f,%.0f,%g,%g,%.0f,%g,%d,%d\n", uniform ? "uniform" : "alternating",
                stats.auc_tries, stats.auc_aborts, input_mass, sweep_mass, row_error, col_error,
                public_mass, plan.cost, identity, optimal);
    if (stats.auc_tries != int(uniform) || stats.auc_aborts != 0 || row != mass || col != mass ||
        !identity || !optimal || public_mass != input_mass || plan.cost != 0.0) passed = false;
  }
  return passed ? 0 : 1;
}
