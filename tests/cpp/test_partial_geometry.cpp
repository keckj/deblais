// SPDX-License-Identifier: MIT OR Apache-2.0
#include <deblais/solve.hpp>
#include <deblais/certificate.hpp>

#include <cstdlib>
#include <iostream>
#include <random>

namespace {
void check(bool pass, const char* message) {
  if (!pass) { std::cerr << message << '\n'; std::exit(1); }
}
}

int main() {
  const double x[] = {0, 10}, y[] = {9, 100}, a[] = {2, 1}, b[] = {1, 0};
  deblais::Options o;
  o.threads = 1;
  o.transported_mass = 1;
  o.pool = 16;
  o.helpers = 0;
  const deblais::Cloud source{x, 2, a}, target{y, 2, b};
  for (auto orientation : {deblais::Orientation::as_given, deblais::Orientation::swapped}) {
    o.orientation = orientation;
    const auto plan = deblais::solve<1>(source, target, o);
    check(plan.status == deblais::Status::optimal && plan.cost == 1, "wrong physical partial optimum");
    check(plan.size() == 1 && plan.source[0] == 1 && plan.target[0] == 0 && plan.mass[0] == 1,
          "partial source selection or transposition");
    check(plan.method == deblais::Method::line && plan.p == 2 && plan.transported_mass == 1,
          "partial metadata");
    check(plan.stats.swapped == (orientation == deblais::Orientation::swapped), "orientation metadata");
    check(2*plan.potential_source[0] + plan.potential_source[1] + plan.potential_target[0] +
              *plan.potential_mass == 1, "partial geometric dual");
    bool rejected = false;
    try { deblais::certify<1>(source, target, plan); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "balanced certificate accepted a partial plan");
  }
  check(deblais::recipe(1, 2, 2, o).method == deblais::Method::line, "partial line recipe");
  check(deblais::recipe(3, 100000, 100000, o).method == deblais::Method::decomposition, "partial large recipe");
  for (auto method : {deblais::Method::line, deblais::Method::multiscale, deblais::Method::decomposition}) {
    o.method = method;
    const auto plan = deblais::solve<1>(source, target, o);
    check(plan.cost == 1 && plan.method == method, "partial method did not run");
  }
  o.method = deblais::Method::automatic;
  o.transported_mass = 0;
  const double zero[] = {0, 0};
  const auto empty = deblais::solve<1>({x, 2, zero}, {y, 2, zero}, o);
  check(empty.cost == 0 && empty.size() == 0 && empty.transported_mass == 0, "empty capacities");
  // Large reservoirs must not erase a small requested amount.
  const double big = 0x1p600, small = 0x1p-600, origin = 0, unit = 1;
  o.transported_mass = small;
  const auto tiny = deblais::solve<1>({&origin, 1, &big}, {&unit, 1, &big}, o);
  check(tiny.status == deblais::Status::optimal && tiny.cost == small && tiny.mass[0] == small,
        "tiny physical partial flow");
  {
    std::vector<double> px(8), py(11), capacity_x(8, big), capacity_y(11, big);
    for (int i = 0; i < 8; ++i) px[i] = 10*i;
    for (int j = 0; j < 11; ++j) py[j] = 10*j + 1;
    o.min_size = 1;
    o.cell = 1;
    o.auction = false;
    for (auto method : {deblais::Method::line, deblais::Method::multiscale, deblais::Method::decomposition}) {
      o.method = method;
      const auto plan = deblais::solve<1>({px.data(), 8, capacity_x.data()}, {py.data(), 11, capacity_y.data()}, o);
      check(plan.status == deblais::Status::optimal && plan.cost == small && plan.mass[0] == small,
            "partial initialization erased a tiny residual mass");
    }
  }

  // The line path actually avoids a dense row scan. Verify every returned
  // row minimum against enumeration, with both artificial-arc components.
  // It prices the real arcs only: the matrix layer adds the reservoirs.
  {
    constexpr int n = 512, m = 384;
    std::vector<double> u(n + 1, -.3), v0(m + 1), v1(m + 1);
    std::vector<signed char> ku(n + 1);
    for (int i = 0; i <= n; ++i) ku[i] = i & 1;
    for (int j = 0; j <= m; ++j) {
      v0[j] = .2*std::sin(.17*j);
      v1[j] = .3*std::cos(.11*j);
    }
    std::size_t calls = 0;
    const auto price = [](int i, int j) { const double d = .01*i - .02*j; return d*d; };
    const auto pricer = deblais::detail::makePartialLinePricer(n, m, [&](int i, int j) {
      ++calls;
      return price(i, j);
    });
    deblais::detail::PricingInput in{u.data(), ku.data(), v0.data(), v1.data(), 0, 1, 8};
    std::vector<deblais::detail::Candidate> out;
    pricer(in, out);
    check(calls < (std::size_t)n*m/4, "partial line fell back to dense pricing");
    std::vector<double> got(n + 1, 0.);
    for (const auto& arc : out) {
      check(arc.i < n && arc.j < m, "reservoir route in line pricing");
      got[arc.i] = std::min(got[arc.i], arc.rc);
    }
    for (int i = 0; i < n; ++i) {
      const auto& v = ku[i] ? v1 : v0;
      double expected = 0;
      for (int j = 0; j < m; ++j) expected = std::min(expected, price(i, j) + u[i] - v[j]);
      check(std::abs(got[i] - expected) < 1e-14, "incorrect Monge row minimum");
    }
  }

  // Test local decomposition itself, before any global simplex could repair
  // it. Both unused source and unused target capacity must be selectable.
  for (int scenario = 0; scenario < 2; ++scenario) {
    using namespace deblais::detail;
    PartialLevel level{1, 2, 10000, &partialDistance<1>, {0, 10},
                       scenario ? std::vector<double>{15, .5} : std::vector<double>{9, 20},
                       {1, 1, 1}, {-1, -1, -1}};
    std::vector<PlanArc> arcs{{0, 0, 1}, {1, 2, 1}, {2, 1, 1}};
    deblais::Stats stats;
    partialSweep(level, arcs, 64, 0, o, stats, nullptr);
    double value = 0, shipped = 0;
    for (const auto& arc : arcs)
      if (arc.i < 2 && arc.j < 2) { value += arc.f*level.cost(arc.i, arc.j); shipped += arc.f; }
    check(shipped == 1 && value == (scenario ? .25 : 1), "partial cell froze its used atoms");
    check(stats.local_problems == 1, "partial cell was not solved");
  }

  // Check each multi-cell sweep before the final global solver. Shared target
  // quotas, unused capacities and both grid offsets must remain feasible,
  // and a sweep must never increase the physical objective.
  for (unsigned seed = 0; seed < 8; ++seed) {
    using namespace deblais::detail;
    constexpr int n = 41, m = 31, dim = 3;
    std::mt19937 rng(seed + 47);
    PartialLevel level{dim, 2, 1200, &partialDistance<dim>,
                       std::vector<double>(n*dim), std::vector<double>(m*dim),
                       std::vector<double>(n+1), std::vector<double>(m+1)};
    for (auto& v : level.x) v = (int)(rng()%201)/10. - 10;
    for (auto& v : level.y) v = (int)(rng()%201)/10. - 10;
    std::vector<PlanArc> arcs;
    double amount = 0;
    for (int k = 0; k < 100; ++k) {
      const int i = rng()%(n-2), j = rng()%(m-2);
      const double mass = (rng()%7+1)/8.;
      arcs.push_back({i, j, mass});
      level.a[i] += mass; level.b[j] -= mass; amount += mass;
    }
    for (int i = 0; i < n; ++i) level.a[i] += (rng()%9)/4.;
    for (int j = 0; j < m; ++j) level.b[j] -= (rng()%9)/4.;
    for (int i = 0; i < n; ++i) level.b[m] -= level.a[i];
    for (int j = 0; j < m; ++j) level.a[n] -= level.b[j];
    level.a[n] -= amount; level.b[m] += amount;
    completePartialReservoirs(level, arcs);
    const auto objective = [&]() {
      long double value = 0;
      for (const auto& arc : arcs) value += (long double)arc.f*level.cost(arc.i, arc.j);
      return value;
    };
    deblais::Stats stats;
    const ThreadScope team(2);
    for (int sweep = 0; sweep < 4; ++sweep) {
      const auto before = objective();
      partialSweep(level, arcs, 1 + seed%3, sweep%2, o, stats, nullptr);
      check(objective() <= before + 1e-10L*std::max(1.L, before), "partial sweep increased its cost");
      std::vector<long double> rows(n+1), cols(m+1);
      long double real = 0;
      for (const auto& arc : arcs) {
        check(arc.i != n || arc.j != m, "partial sweep used forbidden reservoir route");
        check(std::isfinite(arc.f) && arc.f >= 0, "invalid partial cell flow");
        rows[arc.i] += arc.f; cols[arc.j] += arc.f;
        if (arc.i != n && arc.j != m) real += arc.f;
      }
      check(std::abs(real-amount) < 1e-10, "partial sweep changed transported mass");
      for (int i = 0; i <= n; ++i)
        check(std::abs(rows[i]-level.a[i]) < 1e-10, "partial sweep exceeded source capacity");
      for (int j = 0; j <= m; ++j)
        check(std::abs(cols[j]+level.b[j]) < 1e-10, "partial cells consumed the same target capacity");
    }
    check(stats.local_problems > 4, "multi-cell partial test did not solve multiple cells");
  }

  // A nearly optimal supplied start needs only the two crossed assignments
  // repaired. Replacing it with a greedy basis discards the other 62 matches
  // and the reservoir shipments, causing many more pivots and pricing passes.
  {
    constexpr int n = 128;
    std::vector<double> capacities(n, 1.);
    deblais::MatrixOptions settings;
    settings.threads = 1;
    settings.transported_mass = 64;
    deblais::detail::PartialStrategy strategy;
    strategy.initialize = [=](const auto&, const auto&, double, auto& start, auto&) {
      for (int i = 0; i < 64; ++i) {
        start.source.push_back(i);
        start.target.push_back(i < 2 ? 1-i : i);
      }
      for (int i = 64; i < n; ++i) {
        start.source.push_back(i); start.target.push_back(n);
        start.source.push_back(n); start.target.push_back(i);
      }
    };
    const auto fill = [](int i, int j, int length, double* out) {
      for (int k = 0; k < length; ++k) out[k] = (i-j-k)*(i-j-k);
    };
    const auto plan = deblais::detail::solveCostRows(n, n, fill, capacities.data(), capacities.data(), settings, &strategy);
    check(plan.status == deblais::Status::optimal && plan.cost == 0, "partial warm-start optimum");
    check(plan.stats.pivots <= 4 && plan.stats.passes <= 3, "partial warm start was discarded");
  }
}
