// SPDX-License-Identifier: MIT OR Apache-2.0
#include <deblais/solve.hpp>
#include <deblais/certificate.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

namespace {
void check(bool pass, const char* message) {
  if (!pass) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}
}  // namespace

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
    check(plan.method == deblais::Method::multiscale && plan.p == 2 && plan.transported_mass == 1, "partial metadata");
    check(plan.stats.swapped == (orientation == deblais::Orientation::swapped), "orientation metadata");
    check(
        2 * plan.potential_source[0] + plan.potential_source[1] + plan.potential_target[0] + *plan.potential_mass == 1,
        "partial geometric dual");
    bool rejected = false;
    try {
      deblais::certify<1>(source, target, plan);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    check(rejected, "balanced certificate accepted a partial plan");
  }
  // No closed form for a partial plan: the multiscale start on the line, at every size.
  check(deblais::recipe(1, 2, 2, o).method == deblais::Method::multiscale, "partial line recipe");
  check(deblais::recipe(1, 1000000, 1000000, o).method == deblais::Method::multiscale, "partial large line recipe");
  check(deblais::recipe(2, 3000, 3000, o).method == deblais::Method::multiscale, "partial small recipe");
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
    for (int i = 0; i < 8; ++i) px[i] = 10 * i;
    for (int j = 0; j < 11; ++j) py[j] = 10 * j + 1;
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
      v0[j] = .2 * std::sin(.17 * j);
      v1[j] = .3 * std::cos(.11 * j);
    }
    std::size_t calls = 0;
    const auto price = [](int i, int j) {
      const double d = .01 * i - .02 * j;
      return d * d;
    };
    const auto pricer = deblais::detail::makePartialLinePricer(n, m, [&](int i, int j) {
      ++calls;
      return price(i, j);
    });
    deblais::detail::PricingInput in{u.data(), ku.data(), v0.data(), v1.data(), 0, 1, 8};
    std::vector<deblais::detail::Candidate> out;
    pricer(in, out);
    check(calls < (std::size_t)n * m / 4, "partial line fell back to dense pricing");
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
    PartialLevel level{1,         2,
                       10000,     &partialDistance<1>,
                       {0, 10},   scenario ? std::vector<double>{15, .5} : std::vector<double>{9, 20},
                       {1, 1, 1}, {-1, -1, -1}};
    std::vector<PlanArc> arcs{{0, 0, 1}, {1, 2, 1}, {2, 1, 1}};
    deblais::Stats stats;
    partialSweep(level, arcs, 64, 0, o, stats, nullptr);
    double value = 0, shipped = 0;
    for (const auto& arc : arcs)
      if (arc.i < 2 && arc.j < 2) {
        value += arc.f * level.cost(arc.i, arc.j);
        shipped += arc.f;
      }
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
    PartialLevel level{dim,
                       2,
                       1200,
                       &partialDistance<dim>,
                       std::vector<double>(n * dim),
                       std::vector<double>(m * dim),
                       std::vector<double>(n + 1),
                       std::vector<double>(m + 1)};
    for (auto& v : level.x) v = (int)(rng() % 201) / 10. - 10;
    for (auto& v : level.y) v = (int)(rng() % 201) / 10. - 10;
    std::vector<PlanArc> arcs;
    double amount = 0;
    for (int k = 0; k < 100; ++k) {
      const int i = (int)(rng() % (unsigned)(n - 2)), j = (int)(rng() % (unsigned)(m - 2));
      const double mass = (double)(rng() % 7 + 1) / 8.;
      arcs.push_back({i, j, mass});
      level.a[i] += mass;
      level.b[j] -= mass;
      amount += mass;
    }
    for (int i = 0; i < n; ++i) level.a[i] += (double)(rng() % 9) / 4.;
    for (int j = 0; j < m; ++j) level.b[j] -= (double)(rng() % 9) / 4.;
    for (int i = 0; i < n; ++i) level.b[m] -= level.a[i];
    for (int j = 0; j < m; ++j) level.a[n] -= level.b[j];
    level.a[n] -= amount;
    level.b[m] += amount;
    completePartialReservoirs(level, arcs);
    const auto objective = [&]() {
      long double value = 0;
      for (const auto& arc : arcs) value += (long double)arc.f * level.cost(arc.i, arc.j);
      return value;
    };
    deblais::Stats stats;
    const ThreadScope team(2);
    for (int sweep = 0; sweep < 4; ++sweep) {
      const auto before = objective();
      partialSweep(level, arcs, 1 + seed % 3, sweep % 2, o, stats, nullptr);
      check(objective() <= before + 1e-10L * std::max(1.L, before), "partial sweep increased its cost");
      std::vector<long double> rows(n + 1), cols(m + 1);
      long double real = 0;
      for (const auto& arc : arcs) {
        check(arc.i != n || arc.j != m, "partial sweep used forbidden reservoir route");
        check(std::isfinite(arc.f) && arc.f >= 0, "invalid partial cell flow");
        rows[arc.i] += arc.f;
        cols[arc.j] += arc.f;
        if (arc.i != n && arc.j != m) real += arc.f;
      }
      check(std::abs(real - amount) < 1e-10, "partial sweep changed transported mass");
      for (int i = 0; i <= n; ++i)
        check(std::abs(rows[i] - level.a[i]) < 1e-10, "partial sweep exceeded source capacity");
      for (int j = 0; j <= m; ++j)
        check(std::abs(cols[j] + level.b[j]) < 1e-10, "partial cells consumed the same target capacity");
    }
    check(stats.local_problems > 4, "multi-cell partial test did not solve multiple cells");
  }

  // Atoms without capacity leave the problem. On a cut-and-fill grid every
  // cell is empty on one side: the solve costs what its occupied cells cost
  // alone, and the empty cells still receive the largest feasible potentials.
  // Aligned points and the distance itself: arcs tie exactly while the
  // potentials are rounded. The first pass of the simplex has a zero pricing
  // tolerance, and two tied arcs must not replace each other forever (the
  // test has a time limit).
  for (const auto& [rows, cols, phase] : {std::array<int, 3>{16, 20, 0}, {20, 24, 0}, {20, 24, 2}, {24, 30, 2}}) {
    std::vector<double> points, cut, fill;
    double cut_total = 0, fill_total = 0;
    for (int i = 0; i < rows; ++i)
      for (int j = 0; j < cols; ++j) {
        const double height =
            std::sin(.37 * i + 1 + phase) * std::cos(.29 * j) + .3 * std::sin(.11 * i * j + phase) - .1;
        points.insert(points.end(), {(double)i, (double)j});
        cut.push_back(std::max(height, 0.));
        fill.push_back(std::max(-height, 0.));
        cut_total += cut.back();
        fill_total += fill.back();
      }
    deblais::Options tied;
    tied.threads = 1;
    tied.p = 1;
    tied.method = deblais::Method::simplex;
    tied.transported_mass = std::min(cut_total, fill_total);
    const auto plan =
        deblais::solve<2>({points.data(), cut.size(), cut.data()}, {points.data(), fill.size(), fill.data()}, tied);
    check(plan.status == deblais::Status::optimal && plan.method == deblais::Method::simplex, "tied partial arcs");
    double dual = *plan.potential_mass * *plan.transported_mass;
    for (std::size_t i = 0; i < cut.size(); ++i)
      dual += cut[i] * plan.potential_source[i] + fill[i] * plan.potential_target[i];
    check(std::abs(dual - plan.cost) <= 1e-9 * plan.cost, "tied partial dual objective");
    // The automatic method, which starts from coarser clouds, ends on the same cost.
    tied.method = deblais::Method::automatic;
    const auto chosen =
        deblais::solve<2>({points.data(), cut.size(), cut.data()}, {points.data(), fill.size(), fill.data()}, tied);
    check(chosen.status == deblais::Status::optimal && chosen.method == deblais::Method::multiscale &&
              std::abs(chosen.cost - plan.cost) <= 1e-9 * plan.cost,
          "tied partial arcs, automatic method");
  }

  {
    constexpr int side = 40;
    std::vector<double> points, cut, fill, cut_points, fill_points, cut_kept, fill_kept;
    double cut_total = 0, fill_total = 0;
    for (int i = 0; i < side; ++i)
      for (int j = 0; j < side; ++j) {
        const double height = std::round(8 * (std::sin(.37 * i + 1) * std::cos(.29 * j) + .3 * std::sin(.11 * i * j)));
        points.insert(points.end(), {(double)i, (double)j});
        cut.push_back(std::max(height, 0.));
        fill.push_back(std::max(-height, 0.));
        if (height > 0) {
          cut_points.insert(cut_points.end(), {(double)i, (double)j});
          cut_kept.push_back(height);
        }
        if (height < 0) {
          fill_points.insert(fill_points.end(), {(double)i, (double)j});
          fill_kept.push_back(-height);
        }
        cut_total += cut.back();
        fill_total += fill.back();
      }
    const std::size_t cells = side * side;
    deblais::Options grid;
    grid.threads = 2;
    grid.transported_mass = std::floor(.8 * std::min(cut_total, fill_total));
    const double amount = *grid.transported_mass;
    for (auto method : {deblais::Method::automatic, deblais::Method::multiscale}) {
      grid.method = method;
      const auto plan =
          deblais::solve<2>({points.data(), cells, cut.data()}, {points.data(), cells, fill.data()}, grid);
      const auto kept = deblais::solve<2>({cut_points.data(), cut_kept.size(), cut_kept.data()},
                                          {fill_points.data(), fill_kept.size(), fill_kept.data()}, grid);
      check(
          plan.status == deblais::Status::optimal && kept.status == deblais::Status::optimal && plan.cost == kept.cost,
          "empty atoms changed the partial optimum");
      check(plan.method == kept.method, "empty atoms changed the partial recipe");
      check(plan.stats.pivots <= 2 * kept.stats.pivots + 64, "empty atoms stayed in the partial solve");
      for (std::size_t k = 0; k < plan.size(); ++k)
        check(cut[plan.source[k]] > 0 && fill[plan.target[k]] > 0, "an empty atom ships mass");
      check(plan.potential_source.size() == cells && plan.potential_target.size() == cells, "partial potential sizes");
      const double h = *plan.potential_mass;
      long double dual = (long double)amount * h;
      std::vector<double> source_slack(cells, 1e300), target_slack(cells, 1e300);
      for (std::size_t i = 0; i < cells; ++i) {
        dual += (long double)cut[i] * plan.potential_source[i] + (long double)fill[i] * plan.potential_target[i];
        check(plan.potential_source[i] <= 0 && plan.potential_target[i] <= 0, "positive partial potential");
        for (std::size_t j = 0; j < cells; ++j) {
          // Integer coordinates: the squared distances are exact.
          const double dx = points[2 * i] - points[2 * j], dy = points[2 * i + 1] - points[2 * j + 1];
          const double slack =
              (double)(((long double)(dx * dx + dy * dy) - plan.potential_source[i]) - plan.potential_target[j] - h);
          check(slack >= 0, "infeasible partial potentials with empty atoms");
          source_slack[i] = std::min(source_slack[i], slack);
          target_slack[j] = std::min(target_slack[j], slack);
        }
      }
      check(std::abs((double)(dual - plan.cost)) <= 1e-9 * plan.cost, "partial dual objective with empty atoms");
      for (std::size_t i = 0; i < cells; ++i) {
        check(cut[i] > 0 || plan.potential_source[i] == 0 || source_slack[i] <= 1e-9,
              "loose potential of an empty source");
        check(fill[i] > 0 || plan.potential_target[i] == 0 || target_slack[i] <= 1e-9,
              "loose potential of an empty target");
      }
    }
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
        start.target.push_back(i < 2 ? 1 - i : i);
      }
      for (int i = 64; i < n; ++i) {
        start.source.push_back(i);
        start.target.push_back(n);
        start.source.push_back(n);
        start.target.push_back(i);
      }
    };
    const auto fill = [](int i, int j, int length, double* out) {
      for (int k = 0; k < length; ++k) out[k] = (i - j - k) * (i - j - k);
    };
    const auto plan =
        deblais::detail::solveCostRows(n, n, fill, capacities.data(), capacities.data(), settings, &strategy);
    check(plan.status == deblais::Status::optimal && plan.cost == 0, "partial warm-start optimum");
    check(plan.stats.pivots <= 4 && plan.stats.passes <= 3, "partial warm start was discarded");
  }
  // The potential of the mass (0.12) is far above the mean cost of a unit (1.8e-4): the source and
  // target potentials cancel it in the dual, and their roundoff has its scale. The dual test must
  // measure its gap against that scale, not against the objective alone. Found by fuzzing.
  {
    const double first[] = {0.8020827694724953,  0.03678447127139621, 0.3449782540953173,
                            0.42045011731385296, 0.5070370728539875,  0.8153671298631255,
                            0.39227555951570564, 0.47179037246946726, 0.05472807877661127};
    const double second[] = {
        1.5833907956709963, 1.0964130270230301, 1.3443001327024349, 1.5560338622808239, 0.7626081023031992,
        0.8931675520855935, 1.4968552030890936, 1.332022341336606,  1.0828471696266204, 1.118150438377818,
        1.2608086918460706, 0.8138585712112298, 0.797006625326778,  1.429498883148069,  1.0496328845425402,
        0.6545372475026683, 1.3378529406710276, 1.4474298664579184, 1.1639146414216066, 0.6930261717159498,
        1.2796541829127546, 1.0115189760486012, 0.9657694524480573, 1.602555319968924,  0.9234915912864317,
        1.323283572589953,  1.016260261785447,  1.4108316112925192, 0.7845130411117699, 0.8007088082693014,
        1.0818311782886598, 1.3587319283949757, 1.5644626084398734, 1.1711519380576698, 0.6159138431539322,
        0.9463469054710634, 0.8749671340883582, 0.6633662939389136, 1.0247037492509457, 0.8907187325688817,
        1.579085928048215,  1.242835408922382,  1.2145516834049341, 1.3154909214243862};
    const double have[] = {4, 6, 6, 1, 7, 1, 5, 3, 1};
    const double want[] = {9, 5, 1, 6, 6, 5, 9, 5, 6, 4, 3, 7, 3, 9, 3, 4, 9, 7, 4, 5, 9, 6,
                           9, 9, 7, 5, 3, 9, 8, 9, 8, 7, 3, 9, 7, 9, 2, 5, 9, 3, 3, 9, 3, 4};
    std::vector<double> from, to;  // both clouds on the line of slope 2
    for (double v : first) from.insert(from.end(), {v, 2 * v});
    for (double v : second) to.insert(to.end(), {v, 2 * v});
    deblais::Options q;
    q.p = 1.5;
    q.threads = 4;
    q.transported_mass = 5;
    q.reverse_bids = true;
    for (auto method : {deblais::Method::automatic, deblais::Method::simplex, deblais::Method::multiscale}) {
      q.method = method;
      const auto plan = deblais::solve<2>({from.data(), 9, have}, {to.data(), 44, want}, q);
      check(plan.status == deblais::Status::optimal, "optimal partial plan of tiny mean cost refused");
      check(std::abs(plan.cost - 0.000877076502674377) <= 1e-15, "partial plan of tiny mean cost");
    }
  }
  return 0;
}
