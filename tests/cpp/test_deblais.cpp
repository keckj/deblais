// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Tests of the C++ library, without a test framework: every solve is checked
// by its dual certificate (marginals, duality gap, dual feasibility over all
// the pairs), which proves optimality without a reference solver.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <deblais/deblais.hpp>

using deblais::Certificate;
using deblais::Cloud;
using deblais::Method;
using deblais::Options;
using deblais::Plan;

namespace {

int failures = 0, checks = 0;

#define CHECK(cond)                                                   \
  do {                                                                \
    ++checks;                                                         \
    if (!(cond)) {                                                    \
      ++failures;                                                     \
      std::printf("  FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    }                                                                 \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                                      \
  do {                                                                                             \
    ++checks;                                                                                      \
    const double a_ = (a), b_ = (b);                                                               \
    if (!(std::abs(a_ - b_) <= (tol) * (1 + std::abs(b_)))) {                                      \
      ++failures;                                                                                  \
      std::printf("  FAILED %s:%d: %s = %.17g, expected %.17g\n", __FILE__, __LINE__, #a, a_, b_); \
    }                                                                                              \
  } while (0)

template <typename E, typename F>
bool throws(F f) {
  try {
    f();
  } catch (const E&) {
    return true;
  } catch (...) {
  }
  return false;
}

struct Problem {
  int dim = 2;
  std::vector<double> x, y, a, b;
  Cloud source() const { return Cloud(x.data(), x.size() / dim, a.empty() ? nullptr : a.data()); }
  Cloud target() const { return Cloud(y.data(), y.size() / dim, b.empty() ? nullptr : b.data()); }
};

enum Masses { uniform, real, integer };

Problem random(int dim, std::size_t n1, std::size_t n2, Masses masses, unsigned seed) {
  Problem p;
  p.dim = dim;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> U(0, 1);
  p.x.resize(n1 * dim);
  p.y.resize(n2 * dim);
  for (double& v : p.x) v = U(rng);
  for (double& v : p.y) v = 0.3 + 0.8 * U(rng);
  if (masses == uniform) return p;
  p.a.resize(n1);
  p.b.resize(n2);
  double sa = 0, sb = 0;
  for (double& v : p.a) sa += v = masses == integer ? 1 + std::floor(4 * U(rng)) : 0.05 + U(rng);
  for (double& v : p.b) sb += v = masses == integer ? 1 + std::floor(4 * U(rng)) : 0.05 + U(rng);
  if (masses == integer) {
    (sa > sb ? p.b[0] : p.a[0]) += std::abs(sa - sb);
  } else {
    for (double& v : p.a) v /= sa;
    for (double& v : p.b) v /= sb;
  }
  return p;
}

Certificate certify(const Problem& p, const Plan& plan) {
  switch (p.dim) {
    case 1:
      return deblais::certify<1>(p.source(), p.target(), plan);
    case 2:
      return deblais::certify<2>(p.source(), p.target(), plan);
    case 3:
      return deblais::certify<3>(p.source(), p.target(), plan);
    default:
      return deblais::certify<4>(p.source(), p.target(), plan);
  }
}

Plan solveChecked(const Problem& p, const Options& o = Options()) {
  const Plan plan = deblais::solve(p.dim, p.source(), p.target(), o);
  const Certificate c = certify(p, plan);
  CHECK(c.optimal(1e-9));
  if (!c.optimal(1e-9))
    std::printf("    dimension %d: gap %.2e, marginals %.2e, dual violation %.2e\n", p.dim, c.gap, c.marginal_error,
                c.dual_violation);
  CHECK_NEAR(plan.cost, c.primal, 1e-12);
  CHECK(plan.size() <= p.x.size() / p.dim + p.y.size() / p.dim - 1);
  CHECK(plan.method != Method::automatic);
  for (std::size_t k = 1; k < plan.size(); ++k)
    CHECK(plan.source[k - 1] < plan.source[k] ||
          (plan.source[k - 1] == plan.source[k] && plan.target[k - 1] < plan.target[k]));
  return plan;
}

// ---- tests

void certificates() {
  for (int dim = 1; dim <= 4; ++dim)
    for (Masses m : {uniform, real, integer})
      for (auto [n1, n2] :
           {std::pair<int, int>{1, 1}, {1, 17}, {23, 1}, {64, 64}, {300, 211}, {2500, 2500}, {4000, 3100}}) {
        if (dim == 4 && n1 > 3000) continue;
        const Plan plan = solveChecked(random(dim, n1, n2, m, 100 * dim + n1));
        // a single point on each side is a uniform problem, whatever its mass;
        // uniform masses on clouds of different sizes take real flows
        CHECK(plan.stats.integer_flows == (m == integer || (m == uniform && n1 == n2) || (n1 == 1 && n2 == 1)));
      }
  // integer flows can still be asked for them, same optimum
  const Problem p = random(2, 3000, 2000, uniform, 5);
  Options o;
  o.flows = deblais::Flows::integer;
  const Plan integer_plan = solveChecked(p, o);
  CHECK(integer_plan.stats.integer_flows);
  CHECK_NEAR(integer_plan.cost, solveChecked(p).cost, 1e-11);
}

void integerRecovery() {
  // Exercise recovery in caller units, with filtered points and a large
  // marginal close to the integer simplex limit.
  Problem p = random(4, 120, 90, integer, 5);
  p.a[1] += p.a[0];
  p.a[0] = 0;
  p.a[1] += 500000000;
  p.b[1] += 500000000;
  const Plan plan = solveChecked(p);
  Options exact;
  exact.flows = deblais::Flows::integer;
  CHECK_NEAR(plan.cost, solveChecked(p, exact).cost, 1e-13);
  std::vector<double> rows(p.a.size()), cols(p.b.size());
  for (std::size_t k = 0; k < plan.size(); ++k) {
    CHECK(plan.mass[k] > 0 && plan.mass[k] == std::floor(plan.mass[k]));
    rows[plan.source[k]] += plan.mass[k];
    cols[plan.target[k]] += plan.mass[k];
  }
  CHECK(rows == p.a && cols == p.b);

  // A perturbed arc can vanish for the original marginals. A forest with
  // the wrong component totals must be rejected so the caller can retry.
  deblais::detail::Side s, t;
  s.mass = t.mass = {2, 1};
  deblais::detail::Raw raw;
  raw.i = {0, 0, 1};
  raw.j = {0, 1, 1};
  raw.flow = {1.9, 0.2, 1.1};
  CHECK(deblais::detail::integerFlowsOnForest(s, t, raw));
  CHECK(raw.flow == std::vector<double>({2, 1}));
  CHECK(raw.i == raw.j && raw.i == std::vector<int>({0, 1}));
  t.mass = {1, 2};
  CHECK(!deblais::detail::integerFlowsOnForest(s, t, raw));
}

void methodsAgree() {
  for (int dim : {2, 3})
    for (Masses m : {uniform, real, integer}) {
      const Problem p = random(dim, 3500, m == uniform ? 3500 : 2900, m, 7);
      double ref = 0;
      for (Method method : {Method::simplex, Method::multiscale, Method::decomposition}) {
        Options o;
        o.method = method;
        const Plan plan = solveChecked(p, o);
        CHECK(plan.method == method);
        if (method == Method::simplex) ref = plan.cost;
        CHECK_NEAR(plan.cost, ref, 1e-11);
      }
    }
  // real flows on integer masses: same optimum
  const Problem p = random(2, 3000, 2600, integer, 11);
  Options o;
  o.flows = deblais::Flows::real;
  const Plan real_plan = solveChecked(p, o);
  CHECK(!real_plan.stats.integer_flows);
  CHECK_NEAR(real_plan.cost, solveChecked(p).cost, 1e-11);
  // assignment without the auction
  const Problem q = random(2, 6000, 6000, uniform, 3);
  Options no_auction;
  no_auction.auction = false;
  const Plan with = solveChecked(q), without = solveChecked(q, no_auction);
  CHECK(with.stats.auction_bids > 0 && without.stats.auction_bids == 0);
  CHECK_NEAR(with.cost, without.cost, 1e-11);
}

void cancelledPricing() {
  // An empty candidate list from an interrupted pass cannot certify the basis.
  using Cost = deblais::detail::RadialCost<1>;
  using Solver = deblais::detail::PoolSimplex<Cost>;
  const double x[] = {0, 1}, a[] = {1, 1}, b[] = {-1, -1};
  const Cost cost(x, 2, x, 2);
  Solver solver(cost, 2, 2);
  solver.supply(a, b);
  solver.initialArcs({0, 1}, {1, 0});
  std::atomic<bool> stop{false};
  Solver::Options options;
  options.stop = &stop;
  const auto interrupted = [&](const auto& input, auto&) {
    CHECK(input.stop == &stop);
    stop.store(true);
  };
  CHECK(solver.run(interrupted, options) == Solver::CANCELLED);
}

void wideRows() {
  // From wide_dimension on, a row of costs is summed one axis at a time: each value is still cost(i, j).
  constexpr int D = deblais::detail::wide_dimension + 4, n = 300;
  std::mt19937_64 rng(5);
  std::uniform_real_distribution<double> u(-1, 1);
  std::vector<double> x(n * D), y(n * D);
  for (double& v : x) v = u(rng);
  for (double& v : y) v = u(rng);
  for (int d = 0; d < D; ++d) y[7 * D + d] = x[3 * D + d];  // a pair at distance zero
  const auto check = [&](const auto& cost) {
    std::vector<double> row(n);
    for (int i = 0; i < n; i += 3) {
      cost.rowCostsRange(i, 5, n, row.data());
      for (int j = 5; j < n; ++j) CHECK(row[j - 5] == cost.cost(i, j));
    }
  };
  using namespace deblais::detail;
  check(RadialCost<D, Squared>(x.data(), n, y.data(), n));
  check(RadialCost<D, Distance>(x.data(), n, y.data(), n));
  check(RadialCost<D, Power>(x.data(), n, y.data(), n, Power{1.5}));
}

void finestAuction() {
  // An abort history closes the gate at every level. Only the finest trial may override it.
  constexpr int n = 4096;
  std::vector<double> xy(2 * n), a(n, 1), b(n, -1);
  for (int i = 0; i < n; ++i) {
    xy[2 * i] = i % 64;
    xy[2 * i + 1] = i / 64;
  }
  deblais::detail::MultiscaleOptions options;
  options.sweeps = 1;
  options.min_size = 64;
  options.auc_min = 128;  // coarser 256- and 1024-point levels also meet the size condition
  auto check = [&](bool auctions, bool try_finest, bool expected) {
    options.auction = auctions;
    deblais::detail::MultiscaleStats stats;
    stats.auc_tries = stats.auc_aborts = 50;
    std::vector<int> sources, targets;
    std::vector<double> potentials;
    deblais::detail::multiscaleStart<2, int>(xy.data(), a.data(), n, xy.data(), b.data(), n, options, {}, stats,
                                             sources, targets, &potentials, try_finest);
    CHECK(stats.auc_tries == 50 + int(expected));
    CHECK(stats.auc_aborts == 50);
    CHECK(potentials.size() == (expected ? n : 0));
  };
  check(true, false, false);
  check(true, true, true);
  check(false, true, false);
  a[0] = 2;
  b[0] = -2;
  check(true, true, false);
}

void auctionRace() {
  // The positive supports have the same size although the input clouds do not.
  Problem p = random(2, 2201, 2202, uniform, 17);
  p.a.assign(2201, 1.0 / 2200);
  p.b.assign(2202, 1.0 / 2200);
  p.a[66] = p.b[78] = p.b[450] = 0;

  Options o;
  o.threads = 3;
  o.orientation = deblais::Orientation::swapped;
  const Plan with = solveChecked(p, o);
  CHECK(!with.stats.auction_won.has_value() && with.stats.auction_bids > 0);
  o.auction = false;
  o.race_auction = true;
  const Plan without = solveChecked(p, o);
  CHECK(!without.stats.auction_won.has_value() && without.stats.auction_bids == 0);
  o.auction = true;
#ifdef _OPENMP
  const int before_threads = omp_get_max_threads(), before_levels = omp_get_max_active_levels();
#endif
  const Plan raced = solveChecked(p, o);
  CHECK(raced.status == deblais::Status::optimal && raced.stats.swapped);
  CHECK_NEAR(raced.cost, with.cost, 1e-12);
  CHECK_NEAR(raced.cost, without.cost, 1e-12);
#ifdef _OPENMP
  CHECK(omp_get_max_threads() == before_threads && omp_get_max_active_levels() == before_levels);
  if (!omp_get_dynamic() && before_levels > 0 && omp_get_thread_limit() >= 2) {
    CHECK(raced.stats.auction_won.has_value());
    CHECK(raced.stats.threads == std::min(o.threads, omp_get_thread_limit()));
  }
#else
  CHECK(!raced.stats.auction_won.has_value());
#endif
  if (raced.stats.auction_won.has_value()) CHECK(*raced.stats.auction_won == (raced.stats.auction_bids > 0));

  o.threads = 1;
  const Plan serial = solveChecked(p, o);
  CHECK(!serial.stats.auction_won.has_value() && serial.stats.threads == 1);
  CHECK_NEAR(serial.cost, with.cost, 1e-12);

  o.threads = 3;
  CHECK(!solveChecked(random(2, 1100, 1100, real, 21), o).stats.auction_won.has_value());
  CHECK(!solveChecked(random(2, 1100, 1101, uniform, 22), o).stats.auction_won.has_value());
  o.method = Method::multiscale;
  CHECK(!solveChecked(p, o).stats.auction_won.has_value());

  // Preserve the public exception even when both competitors see the invalid coordinate.
  o.method = Method::automatic;
  p.x[0] = std::numeric_limits<double>::infinity();
  CHECK(throws<std::invalid_argument>([&] { deblais::solve<2>(p.source(), p.target(), o); }));
}

#ifdef _OPENMP
void restrictedTeamSweep() {
  // The counting sort switches to per-thread chunks at 200,000 arcs.
  // A serialized nested region must process every chunk of the plan.
  constexpr int n = 200000;
  std::vector<double> x(n);
  std::vector<deblais::detail::PlanArc> plan(n);
  for (int i = 0; i < n; ++i) {
    x[i] = i;
    plan[i] = {i, 0, 1};
  }
  const double y = 0, bbox[] = {0, n - 1};
  deblais::detail::MultiscaleStats stats;
#pragma omp parallel num_threads(2)
  {
#pragma omp single
    {
      omp_set_num_threads(4);
      omp_set_max_active_levels(omp_get_active_level());
      deblais::detail::ddSweep<1, int, deblais::detail::Squared>(x.data(), n, &y, 1, plan, 2, 0, bbox, {}, {}, stats,
                                                                 nullptr);
    }
  }
  CHECK(plan.size() == n);
  bool all_arcs = true;
  for (std::size_t i = 0; i < plan.size(); ++i)
    all_arcs &= plan[i].i == static_cast<int>(i) && plan[i].j == 0 && plan[i].f == 1;
  CHECK(all_arcs);
}
#endif

void automaticMode() {
  CHECK(deblais::recipe(1, 10, 10).method == Method::line);
  CHECK(deblais::recipe(1, 10000000, 10000000).method == Method::line);
  CHECK(deblais::recipe(2, 499, 300).method == Method::simplex);
  CHECK(deblais::recipe(2, 300, 500).method == Method::decomposition);
  CHECK(deblais::recipe(3, 1999, 500).method == Method::simplex);
  CHECK(deblais::recipe(3, 500, 2000).method == Method::decomposition);
  CHECK(deblais::recipe(2, 1000, 1000).min_size == 100);
  CHECK(deblais::recipe(2, 6000, 1000).min_size == 1000);
  CHECK(deblais::recipe(3, 1000000, 1000000).min_size == 3000);
  CHECK(deblais::recipe(3, 1000000, 1000000).sweeps == 2);
  Options o;
  o.method = Method::multiscale;
  CHECK(deblais::recipe(2, 10, 10, o).method == Method::multiscale);
  o.method = Method::decomposition;
  o.sweeps = 0;
  CHECK(deblais::recipe(2, 5000, 5000, o).method == Method::multiscale);
  CHECK(solveChecked(random(1, 500, 400, real, 1)).method == Method::line);
  CHECK(solveChecked(random(2, 400, 300, real, 1)).method == Method::simplex);
  CHECK(solveChecked(random(3, 500, 400, real, 1)).method == Method::simplex);
  CHECK(solveChecked(random(2, 2500, 2400, real, 1)).method == Method::decomposition);
  // the simplex also solves problems of dimension 1
  const Problem p = random(1, 800, 700, real, 5);
  o = Options();
  o.method = Method::simplex;
  CHECK_NEAR(solveChecked(p, o).cost, solveChecked(p).cost, 1e-11);

  // Points that fill dimension 8 leave the multiscale start little to coarsen: the simplex alone,
  // for the same cost. Points near a plane of dimension 8 keep the decomposition.
  std::mt19937_64 rng(3);
  std::uniform_real_distribution<double> u(0, 1);
  const int n = 2500;
  std::vector<double> x(n * 8), y(n * 8), flat(n * 8), level(n * 8), a(n), b(n);
  for (auto& v : x) v = u(rng);
  for (auto& v : y) v = u(rng);
  for (auto* c : {&flat, &level})
    for (int i = 0; i < n; ++i)
      for (int d = 0; d < 8; ++d) (*c)[i * 8 + d] = d < 2 ? u(rng) : 1e-3 * u(rng);
  for (auto* m : {&a, &b}) {
    double s = 0;
    for (auto& v : *m) s += v = 0.5 + u(rng);
    for (auto& v : *m) v /= s;
  }
  const Cloud spread(x.data(), n, a.data()), other(y.data(), n, b.data());
  const Cloud plane(flat.data(), n, a.data()), parallel(level.data(), n, b.data());
  CHECK(deblais::detail::intrinsicDimension<8>(spread) > 6);
  CHECK(deblais::detail::intrinsicDimension<8>(plane) < 3);
  const Plan alone = deblais::solve<8>(spread, other);
  CHECK(alone.method == Method::simplex);
  o = Options();
  o.method = Method::decomposition;
  CHECK_NEAR(alone.cost, deblais::solve<8>(spread, other, o).cost, 1e-12);
  CHECK(deblais::solve<8>(plane, parallel).method == Method::decomposition);
}

void tuning() {
  for (const Masses m : {real, uniform}) {
    const Problem p = random(2, 2500, m == uniform ? 2500 : 2200, m, 31);
    deblais::TuneOptions bounds;
    bounds.max_seconds = 20;
    const deblais::Tuning tu = deblais::tune(2, p.source(), p.target(), Options(), bounds);
    CHECK(tu.trials.size() >= 4);
    CHECK(tu.options.method != Method::automatic && tu.options.threads >= 1 && tu.options.min_size > 0);
    CHECK(tu.seconds > 0 && tu.seconds <= tu.seconds_automatic * 1.5);
    CHECK(certify(p, tu.plan).optimal(1e-9));
    const Plan ref = solveChecked(p), again = solveChecked(p, tu.options);
    CHECK_NEAR(tu.plan.cost, ref.cost, 1e-11 * ref.cost);
    CHECK_NEAR(again.cost, ref.cost, 1e-11 * ref.cost);
  }
  // an explicit method is kept, the line is not searched
  Options o;
  o.method = Method::multiscale;
  const Problem p = random(2, 1500, 1500, real, 32);
  CHECK(deblais::tune(2, p.source(), p.target(), o).options.method == Method::multiscale);
  const Problem q = random(1, 3000, 2000, real, 33);
  const deblais::Tuning line = deblais::tune(1, q.source(), q.target());
  CHECK(line.options.method == Method::line && line.trials.size() == 1);
  // min_size changes the levels, not the optimum
  o = Options();
  o.min_size = 300;
  CHECK_NEAR(solveChecked(p, o).cost, solveChecked(p).cost, 1e-11);
}

void knownSolutions() {
  // the same cloud twice: zero cost, identity plan
  Problem p = random(3, 700, 700, uniform, 2);
  p.y = p.x;
  Plan plan = solveChecked(p);
  CHECK_NEAR(plan.cost, 0, 1e-15);
  for (std::size_t k = 0; k < plan.size(); ++k) CHECK(plan.source[k] == plan.target[k]);

  // a translation is its own optimal map: cost |t|^2
  p = random(2, 3000, 3000, uniform, 4);
  for (std::size_t i = 0; i < 3000; ++i) p.y[2 * i] = p.x[2 * i] + 0.5, p.y[2 * i + 1] = p.x[2 * i + 1] - 0.25;
  plan = solveChecked(p);
  CHECK_NEAR(plan.cost, 0.5 * 0.5 + 0.25 * 0.25, 1e-12);
  for (std::size_t k = 0; k < plan.size(); ++k) CHECK(plan.source[k] == plan.target[k]);

  // a far translation: the centered problem only costs rounding errors,
  // and the final pricing is judged against the cost of the caller's plan
  for (int dim : {2, 3}) {
    p = random(dim, 4000, 4000, uniform, 6 + dim);
    const double far[3] = {1000, -123.456, 0.1};
    for (std::size_t j = 0; j < p.y.size(); ++j) p.y[j] = p.x[j] + far[j % dim];
    plan = solveChecked(p);
    double expected = 0;
    for (int d = 0; d < dim; ++d) expected += far[d] * far[d];
    CHECK(plan.status == deblais::Status::optimal);
    CHECK_NEAR(plan.cost, expected, 1e-9 * expected);
    for (std::size_t k = 0; k < plan.size(); ++k) CHECK(plan.source[k] == plan.target[k]);
  }

  // translating a cloud adds |delta|^2 + 2 <delta, mean x - mean y> to the
  // cost; far apart clouds, with every method that recenters them
  for (int dim : {2, 3})
    for (Masses m : {uniform, real}) {
      const Problem q = random(dim, 2600, 2300, m, 40 + dim);
      Problem far = q;
      const double delta[3] = {50, -7, 3};
      for (std::size_t j = 0; j < far.y.size(); ++j) far.y[j] -= delta[j % dim];
      double mx[3] = {}, my[3] = {}, ma = 0, mb = 0;
      for (std::size_t i = 0; i < q.x.size() / dim; ++i) {
        const double w = q.a.empty() ? 1 : q.a[i];
        ma += w;
        for (int d = 0; d < dim; ++d) mx[d] += w * q.x[i * dim + d];
      }
      for (std::size_t j = 0; j < q.y.size() / dim; ++j) {
        const double w = q.b.empty() ? 1 : q.b[j];
        mb += w;
        for (int d = 0; d < dim; ++d) my[d] += w * q.y[j * dim + d];
      }
      double shift = 0;
      for (int d = 0; d < dim; ++d) shift += delta[d] * delta[d] + 2 * delta[d] * (mx[d] / ma - my[d] / mb);
      const double ref = solveChecked(q).cost;
      for (Method method : {Method::simplex, Method::multiscale, Method::decomposition}) {
        Options o;
        o.method = method;
        CHECK_NEAR(solveChecked(far, o).cost, ref + shift, 1e-9 * (ref + shift));
      }
    }

  // points of a line in the plane: same cost as the closed form on the line
  const Problem line = random(1, 2600, 2100, real, 9);
  Problem flat = line;
  flat.dim = 2;
  flat.x.assign(2 * 2600, 0.0);
  flat.y.assign(2 * 2100, 0.0);
  for (std::size_t i = 0; i < 2600; ++i) flat.x[2 * i] = line.x[i];
  for (std::size_t j = 0; j < 2100; ++j) flat.y[2 * j] = line.y[j];
  CHECK_NEAR(solveChecked(flat).cost, solveChecked(line).cost, 1e-11);

  // two points to one: everything goes to the single target
  const std::vector<double> x = {0, 0, 2, 0}, y = {1, 1};
  plan = deblais::solve(2, x, y);
  CHECK(plan.size() == 2);
  CHECK_NEAR(plan.cost, 2, 1e-15);
  CHECK_NEAR(plan.mass[0] + plan.mass[1], 1, 1e-15);
}

void degenerateInputs() {
  // points of zero mass get no arc but a feasible potential
  Problem p = random(2, 600, 500, real, 3);
  double moved = 0;
  for (std::size_t i = 0; i < 600; i += 7) moved += p.a[i], p.a[i] = 0;
  p.a[1] += moved;
  for (std::size_t j = 3; j < 500; j += 11) p.b[4] += p.b[j], p.b[j] = 0;
  Plan plan = solveChecked(p);
  for (std::size_t k = 0; k < plan.size(); ++k) CHECK(p.a[plan.source[k]] > 0 && p.b[plan.target[k]] > 0);

  // duplicated points, and all the points at the same place
  p = random(2, 900, 900, real, 6);
  for (std::size_t i = 0; i < 900; ++i) p.x[2 * i] = p.x[2 * (i % 30)], p.x[2 * i + 1] = p.x[2 * (i % 30) + 1];
  solveChecked(p);
  p.x.assign(p.x.size(), 0.25);
  solveChecked(p);
  p.y.assign(p.y.size(), 0.75);
  CHECK_NEAR(solveChecked(p).cost, 0.5, 1e-12);

  // masses in other units, and totals that differ by rounding
  p = random(3, 400, 300, real, 8);
  const double cost = solveChecked(p).cost;
  for (double& v : p.a) v *= 1000;
  for (double& v : p.b) v *= 1000 * (1 + 1e-9);
  CHECK_NEAR(deblais::solve(3, p.source(), p.target()).cost, 1000 * cost, 1e-10);

  // large coordinates far from the origin
  p = random(2, 2500, 2500, real, 12);
  for (double& v : p.x) v = 1e6 + 1e3 * v;
  for (double& v : p.y) v = 1e6 + 1e3 * v;
  solveChecked(p);
}

void otherCosts() {
  for (double pw : {0.5, 1.0, 1.5, 3.0})
    for (int dim : {1, 2, 3})
      for (Masses m : {uniform, real, integer})
        for (auto [n1, n2] : {std::pair<int, int>{300, 211}, {3000, m == uniform ? 3000 : 2400}}) {
          Problem p = random(dim, n1, n2, m, 31 * dim + n1);
          if (n1 == 300)
            for (double& v : p.y) v += 4;  // far apart: a common translation only
          double ref = 0;
          for (Method method :
               {Method::automatic, Method::line, Method::simplex, Method::multiscale, Method::decomposition}) {
            if (method == Method::line && (dim != 1 || pw < 1)) continue;
            Options o;
            o.p = pw;
            o.method = method;
            o.min_size = 100;
            const Plan plan = solveChecked(p, o);
            CHECK(plan.p == pw);
            if (method == Method::automatic) ref = plan.cost;
            CHECK_NEAR(plan.cost, ref, 1e-11);
          }
        }
  // p = 2 is the default
  const Problem q = random(2, 500, 400, real, 3);
  Options o;
  o.p = 2;
  CHECK(deblais::solve(2, q.source(), q.target(), o).cost == deblais::solve(2, q.source(), q.target()).cost);
  // on the line, p < 1 is solved by the simplex
  o.p = 0.5;
  CHECK(deblais::recipe(1, 100, 100, o).method == Method::simplex);
  CHECK(deblais::recipe(1, 100, 100).method == Method::line);
}

void invalidInputs() {
  const std::vector<double> x = {0, 0, 1, 1}, y = {0, 1, 1, 0}, one = {1, 1};
  using Bad = std::invalid_argument;
  CHECK(throws<Bad>([&] { deblais::solve(2, Cloud(x.data(), 0), Cloud(y.data(), 2)); }));
  CHECK(throws<Bad>([&] { deblais::solve(2, Cloud(nullptr, 2), Cloud(y.data(), 2)); }));
  CHECK(throws<Bad>([&] { deblais::solve(0, Cloud(x.data(), 2), Cloud(y.data(), 2)); }));
  CHECK(throws<Bad>([&] { deblais::solve(DEBLAIS_MAX_DIM + 1, Cloud(x.data(), 1), Cloud(y.data(), 1)); }));
  CHECK(throws<Bad>([&] { deblais::solve(3, x, y); }));
  CHECK(throws<Bad>([&] { deblais::solve(2, x, {1, 2}, y, {1, 1}); }));
  CHECK(throws<Bad>([&] { deblais::solve(2, x, {1, -1}, y, one); }));
  CHECK(throws<Bad>([&] { deblais::solve(2, x, {0, 0}, y, one); }));
  CHECK(throws<Bad>([&] { deblais::solve(2, x, {1, std::nan("")}, y, one); }));
  CHECK(throws<Bad>([&] { deblais::solve(2, {0, 0, 1, INFINITY}, y); }));
  Options o;
  for (double tol : {-1.0, (double)INFINITY, (double)NAN}) {
    o.mass_tolerance = tol;
    CHECK(throws<Bad>([&] { deblais::solve(2, x, one, y, {2, 2}, o); }));
  }
  o = Options();
  CHECK(throws<Bad>([&] { deblais::solve(1, x, {1e308, 1e308, 0, 0}, y, {1e308, 1e308, 0, 0}, o); }));
  o.method = Method::line;
  CHECK(throws<Bad>([&] { deblais::solve(2, x, y, o); }));
  o.p = 0.5;
  CHECK(throws<Bad>([&] { deblais::solve(1, {0.0, 1.0}, {0.5, 2.0}, o); }));
  for (double pw : {0.0, -1.0, (double)NAN, (double)INFINITY}) {
    o = Options();
    o.p = pw;
    CHECK(throws<Bad>([&] { deblais::solve(2, x, y, o); }));
  }
  o = Options();
  o.flows = deblais::Flows::integer;
  CHECK(throws<Bad>([&] { deblais::solve(2, x, {0.5, 1.5}, y, {1.25, 0.75}, o); }));
  const double h = std::numeric_limits<double>::denorm_min();
  o.mass_tolerance = 0.2;
  CHECK(throws<Bad>([&] { deblais::solve(1, {0, 1, 2}, {3 * h, 3 * h, 3 * h}, {0, 1}, {4 * h, 4 * h}, o); }));
  o.flows = deblais::Flows::real;
  CHECK(throws<Bad>([&] { deblais::solve(1, {0, 1, 2}, {3 * h, 3 * h, 3 * h}, {0, 1}, {4 * h, 4 * h}, o); }));
}

void interfaces() {
  const std::vector<std::array<double, 3>> x = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, y = {{0, 0, 1}, {1, 0, 1}, {0, 1, 1}};
  Plan plan = deblais::solve(x, y);
  CHECK_NEAR(plan.cost, 1, 1e-15);
  plan = deblais::solve(x, {1, 2, 3}, y, {3, 2, 1});
  CHECK(plan.stats.integer_flows);
  CHECK_NEAR(plan.mass[0] + plan.mass[1] + plan.mass[2] + (plan.size() > 3 ? plan.mass[3] : 0), 6, 1e-15);

  // without potentials on the line
  Options o;
  o.potentials = false;
  const Problem p = random(1, 100, 80, real, 1);
  plan = deblais::solve(1, p.source(), p.target(), o);
  CHECK(plan.potential_source.empty() && plan.potential_target.empty());
  CHECK_NEAR(plan.cost, solveChecked(p).cost, 1e-13);

  // the number of threads does not change the optimum
  const Problem q = random(2, 5000, 4000, real, 21);
  o = Options();
  o.threads = 1;
  const Plan serial = solveChecked(q, o);
  CHECK(serial.stats.threads == 1);
  CHECK_NEAR(serial.cost, solveChecked(q).cost, 1e-11);
  CHECK(std::string(deblais::version) == DEBLAIS_VERSION_STRING);
}

void orientation() {
  using deblais::Orientation;
  Options as_given, swapped;
  as_given.orientation = Orientation::as_given;
  swapped.orientation = Orientation::swapped;
  for (int dim = 1; dim <= 3; ++dim)
    for (Masses m : {uniform, real, integer})
      for (auto [n1, n2] : {std::pair<int, int>{1, 9}, {64, 64}, {300, 211}, {2500, 2500}}) {
        const Problem p = random(dim, n1, n2, m, 31 * dim + n1);
        const Plan a = solveChecked(p, as_given), b = solveChecked(p, swapped);
        CHECK(!a.stats.swapped && b.stats.swapped);
        CHECK_NEAR(b.cost, a.cost, 1e-11);
      }
  // totals that differ within the tolerance: the plan carries the mass of the sources
  Problem p = random(2, 700, 500, real, 5);
  for (double& v : p.b) v *= 1 + 1e-8;
  const Plan q = solveChecked(p, swapped);
  double total = 0;
  for (double v : q.mass) total += v;
  CHECK_NEAR(total, 1, 1e-14);
  // Swapping must not overflow an intermediate cost or lose the caller's units.
  Options extreme = swapped;
  extreme.mass_tolerance = 1;
  for (double amount : {1e-250, 1e250}) {
    const auto scaled = deblais::solve(1, {0.0}, {amount}, {1.0}, {1 / amount}, extreme);
    CHECK(scaled.stats.swapped && scaled.cost == amount && scaled.mass == std::vector<double>{amount});
  }
  // automatic: swapped when the sources are concentrated, large assignment problems only
  const auto concentrated = [](std::size_t n, bool sources) {
    Problem c = random(2, n, n, uniform, 9);
    std::mt19937_64 rng(4);
    std::normal_distribution<double> N(0.5, 0.03);
    for (double& v : sources ? c.x : c.y) v = N(rng);
    return c;
  };
  const std::size_t big = deblais::AutoThresholds::orientation;
  const Plan s = solveChecked(concentrated(big, true)), t = solveChecked(concentrated(big, false));
  CHECK(s.stats.swapped && !t.stats.swapped);
  CHECK_NEAR(s.cost, solveChecked(concentrated(big, true), as_given).cost, 1e-11);
  CHECK(!solveChecked(concentrated(big - 1, true)).stats.swapped);
  Options no_auction;
  no_auction.auction = false;
  CHECK(!solveChecked(concentrated(big, true), no_auction).stats.swapped);
  // reverse bids: a Gaussian against uniform (price wars of the forward
  // bids), same optimum
  {
    Problem g = random(2, 30000, 30000, uniform, 5);
    std::mt19937_64 rng(6);
    std::normal_distribution<double> N(0.5, 0.15);
    for (double& v : g.x) v = N(rng);
    Options rb = as_given;
    rb.reverse_bids = true;
    const Plan f = solveChecked(g, as_given), r = solveChecked(g, rb);
    CHECK(r.stats.auction_bids > 0);
    CHECK_NEAR(f.cost, r.cost, 1e-11);
  }
}

// Equal objectives and exact marginals, but the dual constraint on the
// diagonal at (1, 0) is violated by 2. The grid check must see it at any origin.
void translatedGridCertificate() {
  constexpr int nx = 32, ny = 16, n = nx * ny;
  deblais::Grid<2> grid;
  grid.shape = {nx, ny};
  Plan identity;
  for (int i = 0; i < n; ++i) {
    identity.source.push_back(i);
    identity.target.push_back(i);
  }
  identity.mass.assign(n, 1.0 / n);
  identity.potential_source.assign(n, 0.0);
  identity.potential_target.assign(n, 0.0);
  Plan swapped = identity;
  std::swap(swapped.target[ny], swapped.target[2 * ny]);
  swapped.potential_source[ny] = 2;
  for (double shift : {0.0, 0x1p40, -0x1p40, 0x1p52}) {
    grid.origin = {shift, 0};
    const auto xy = grid.points();
    const Cloud cloud(xy.data(), n);
    CHECK(deblais::certify<2>(cloud, cloud, identity).optimal());
    const Certificate c = deblais::certify<2>(cloud, cloud, swapped);
    CHECK(c.primal == 2.0 / n && c.dual == c.primal && c.marginal_error == 0);
    CHECK_NEAR(c.dual_violation, 2.0 / ((nx - 1) * (nx - 1) + (ny - 1) * (ny - 1)), 1e-15);
    CHECK(!c.optimal());
  }
}

void certificateCostScale() {
  // All masses are one. The identity minimizes horizontal transport and
  // every feasible plan pays the same vertical translation cost.
  for (double h : {0x1p-10, 0x1p28, 0x1p50}) {
    std::vector<double> x{0, 0, 1, 0};
    if (h < 1) x.insert(x.end(), {65536, 0});
    auto y = x;
    const std::size_t n = x.size() / 2;
    Plan p;
    p.mass.assign(n, 1);
    p.potential_source.assign(n, h * h);
    p.potential_target.assign(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
      y[2 * i + 1] = h;
      p.source.push_back((int)i);
      p.target.push_back((int)i);
    }
    const Cloud a(x.data(), n, p.mass.data()), b(y.data(), n, p.mass.data());
    CHECK(deblais::certify<2>(a, b, p).optimal(0));
    std::swap(p.target[0], p.target[1]);
    if (h < 1) {
      p.potential_source[0] += 1;
      p.potential_source[1] += 1;
    }
    const auto c = deblais::certify<2>(a, b, p);
    CHECK(c.marginal_error == 0);
    CHECK(!c.optimal(0));
    CHECK(c.optimal() == (h > 1));
    CHECK_NEAR(c.feasible_gap * c.primal, 2, 1e-14);
    CHECK(c.gap * c.primal == (h < 1 ? 0 : 2));
    const auto partial = deblais::certify<2>(a, b, p, false);
    CHECK(std::isnan(partial.feasible_gap));
    // Without the pairs nothing is certified, even the zero gap of h < 1.
    CHECK(partial.gap * partial.primal == (h < 1 ? 0 : 2) && !partial.optimal(0) && !partial.optimal());
  }
}

void geometricCostScales() {
  Options o;
  o.threads = 1;
  for (double outlier : {0x1p26, 0x1p70}) {
    const double x[] = {0, 0, 1, 0, outlier, 0};
    const double y[] = {1, 0, 0, 0, outlier, 0};
    Cloud a(x, 3), b(y, 3);
    const auto plan = deblais::solve<2>(a, b, o);
    CHECK(plan.status == deblais::Status::optimal);
    CHECK(plan.cost == 0);
    CHECK(deblais::certify<2>(a, b, plan).optimal());
  }
  const double x[] = {3, 3, 0, 3, 3, 2, 3, 3, 0x1p27, 0x1p27};
  const double y[] = {3, 4, 3, 1, 3, 4, 4, 3, 0x1p27, 0x1p27};
  const Cloud a(x, 5), b(y, 5);
  const auto plan = deblais::solve<2>(a, b, o);
  CHECK(plan.status == deblais::Status::optimal);
  CHECK(deblais::certify<2>(a, b, plan).optimal());
}

void largePoweredCosts() {
  Options o;
  o.p = 0x1p68;
  o.threads = 1;
  const double one[] = {1}, near[] = {0x1p-68}, skew[] = {1, 0x1p-34}, zero[] = {0, 0};
  for (bool potentials : {false, true}) {
    o.potentials = potentials;
    const auto line = deblais::solve<1>({one, 1}, {near, 1}, o);
    const auto plane = deblais::solve<2>({skew, 1}, {zero, 1}, o);
    CHECK_NEAR(line.cost, std::exp(-1.), 2e-15);
    CHECK_NEAR(plane.cost, std::exp(.5), 2e-15);
    if (potentials) {
      const auto c = deblais::certify<2>({skew, 1}, {zero, 1}, plane);
      CHECK(c.primal == plane.cost && c.optimal() && plane.status == deblais::Status::optimal);
      CHECK(deblais::certify<1>({one, 1}, {near, 1}, line).optimal());
    }
  }

  // Internal prices can all round to one. Either crossed edge actually
  // costs exp(1/2), so only the matching at equal heights is optimal.
  const double x[] = {0, 0, 0, 0x1p-34};
  for (bool flipped : {true, false}) {
    const double y[] = {1, flipped ? 0x1p-34 : 0, 1, flipped ? 0 : 0x1p-34};
    const auto plan = deblais::solve<2>({x, 2}, {y, 2}, o);
    double expected = 0;
    for (std::size_t k = 0; k < plan.size(); ++k) {
      const bool same = x[2 * plan.source[k] + 1] == y[2 * plan.target[k] + 1];
      expected += plan.mass[k] * (same ? 1 : std::exp(.5));
    }
    CHECK_NEAR(plan.cost, expected, 2e-15);
    CHECK(plan.status != deblais::Status::optimal || expected == 1);
  }
}

void underflowedShipments() {
  Options o;
  o.p = 20000;
  o.threads = 1;
  const double mass[] = {1, 1};
  for (bool reverse : {false, true}) {
    const double x[] = {reverse ? 2. : 0., reverse ? 0. : 2.};
    const double y[] = {reverse ? 3. : 0.5, reverse ? 0.5 : 3.};
    const Cloud a{x, 2, mass}, b{y, 2, mass};
    for (bool potentials : {false, true}) {
      o.potentials = potentials;
      const auto plan = deblais::solve<1>(a, b, o);
      CHECK(plan.cost == 1);  // 1 + 2^-20000
      if (potentials) CHECK(plan.status != deblais::Status::optimal || deblais::certify<1>(a, b, plan).optimal());
    }
  }
  const double x[] = {0, 2}, tiny[] = {0.5, 2.5};
  CHECK(throws<std::underflow_error>([&] { deblais::solve<1>({x, 2, mass}, {tiny, 2, mass}, o); }));
  const auto zero = deblais::solve<1>({x, 2, mass}, {x, 2, mass}, o);
  CHECK(zero.cost == 0);

  const double origin[] = {0, 0}, two[] = {2}, plane_targets[] = {0.5, 0, 1, 0};
  CHECK(deblais::solve<2>({origin, 1, two}, {plane_targets, 2, mass}, o).cost == 1);
  // The usual-power evaluation can also underflow on a very short displacement.
  o.p = 200;
  const double short_target[] = {0x1p-100, 3};
  CHECK(deblais::solve<1>({x, 2, mass}, {short_target, 2, mass}, o).cost == 1);

  // Slightly more than half of the least subnormal rounds up.
  o.p = 1075;
  const double midpoint[] = {0x1p-20, 2.5};
  CHECK(deblais::solve<1>({x, 2, mass}, {midpoint, 2, mass}, o).cost == std::numeric_limits<double>::denorm_min());

  // The total lies exactly at a binary64 midpoint until a much smaller
  // shipment breaks the tie. Both orders must keep that contribution.
  const double h = std::numeric_limits<double>::denorm_min();
  const double origin_pair[] = {0, 0};
  for (int power : {1, 2, 3, 4}) {
    o.p = power;
    const int distance_exponent = -1074 / power;
    const double d = std::ldexp(1., distance_exponent);
    const double price_in_units = std::ldexp(1., 1074 + power * distance_exponent);
    if (power > 1) {
      const double left[] = {std::ldexp(d, -100)}, right[] = {d};
      const double weight[] = {1.5 / price_in_units};
      // The small coordinate moves this price just below 1.5 units.
      CHECK(deblais::solve<1>({left, 1, weight}, {right, 1, weight}, o).cost == h);
    }
    for (bool reverse : {true, false}) {
      const double other = power == 1 ? d : 0.5 * d;
      const double routes[] = {reverse ? other : d, reverse ? d : other};
      for (double base : {0.5, 1.5, 2.5})
        for (double tail : {0., 0x1p-100}) {
          const double main = base / price_in_units;
          const double weights[] = {reverse ? tail : main, reverse ? main : tail};
          const Cloud source{origin_pair, 2, weights}, target{routes, 2, weights};
          for (Method method : {Method::line, Method::simplex})
            for (const auto orientation : {deblais::Orientation::as_given, deblais::Orientation::swapped}) {
              o.method = method;
              o.orientation = orientation;
              const double expected = tail ? std::ceil(base) : std::nearbyint(base);
              if (expected == 0)
                CHECK(throws<std::underflow_error>([&] { deblais::solve<1>(source, target, o); }));
              else
                CHECK(deblais::solve<1>(source, target, o).cost == expected * h);
            }
        }
    }
  }
}

void translatedSmallAtoms() {
  Options o;
  o.threads = 1;
  const double r = 0x1p55;
  const double x[] = {4, 1, 0, 1, r, r}, y[] = {2, 0, r + 8, r, 1, 3};
  const double tx[] = {0, 0, 1, 0, r, 0}, ty[] = {8, 0, 9, 0, r + 8, 0};
  for (bool potentials : {true, false}) {
    o.potentials = potentials;
    const auto a = deblais::solve<2>({x, 3}, {y, 3}, o);
    const auto b = deblais::solve<2>({tx, 3}, {ty, 3}, o);
    CHECK(a.status == deblais::Status::optimal);
    CHECK_NEAR(a.cost, 74.0 / 3, 1e-14);
    CHECK(b.status == deblais::Status::optimal && b.cost == 64);
    CHECK(b.potential_target.empty() == !potentials);
  }
  const double small = 0x1p-54;
  const double m[] = {small, 1}, u[] = {0x1p26, 0, 0, 0}, v[] = {0, 0, 0, 1};
  o.potentials = true;
  const auto p = deblais::solve<2>({u, 2, m}, {v, 2, m}, o);
  CHECK(p.status == deblais::Status::optimal && p.cost == 1.25);
  double rows[] = {0, 0};
  for (std::size_t k = 0; k < p.size(); ++k) rows[p.source[k]] += p.mass[k];
  CHECK(rows[0] == small && rows[1] == 1);
}

void certificateGridRange() {
  // All coordinates, single costs and the normalized objective are finite,
  // even though cost - g exceeds binary64 range in the grid transform.
  constexpr int n = 17 * 17;
  std::vector<double> x, y;
  Plan p;
  for (int i = 0; i < n; ++i) {
    x.insert(x.end(), {double(i % 17), double(i / 17)});
    y.insert(y.end(), {1e154 + (i % 17) * 1e141, double(i / 17)});
    p.source.push_back(i);
    p.target.push_back(i);
  }
  p.mass.assign(n, 1.0 / n);
  p.potential_source.assign(n, 1e308);
  p.potential_target.assign(n, -1e308);
  const Cloud a(x.data(), n), b(y.data(), n);
  const auto c = deblais::certify<2>(a, b, p);
  CHECK(std::isfinite(c.primal));
  CHECK(c.dual_violation < 0);
  CHECK(c.feasible_gap > 0.9);
  CHECK(!c.optimal());
}

// Grids: separable c-transform against brute force, solveGrid, and the
// grid paths of the completion of the potentials and of certify().
void grids() {
  std::mt19937_64 rng(11);
  std::uniform_real_distribution<double> U(0, 1);
  // A lattice with irregular spacings, its points in any order
  const auto lattice = [&](const std::array<int, 3>& shape, int dim) {
    std::vector<double> ax[3], p;
    for (int d = 0; d < dim; ++d)
      for (double x = U(rng), k = 0; k < shape[d]; ++k, x += 0.2 + U(rng)) ax[d].push_back(x);
    int n = 1;
    for (int d = 0; d < dim; ++d) n *= shape[d];
    std::vector<int> order(n);
    for (int k = 0; k < n; ++k) order[k] = k;
    std::shuffle(order.begin(), order.end(), rng);
    for (int k : order)
      for (int d = 0; d < dim; ++d, k /= shape[d - 1]) p.push_back(ax[d][k % shape[d]]);
    return p;
  };
  {
    // Exercise the parallel cell search. One duplicate in the other
    // half of the input still leaves both complete coordinate axes.
    constexpr std::size_t n = 100000;
    for (bool duplicate : {false, true}) {
      const auto coord = [&](std::size_t i, int d) {
        const auto k = duplicate && i == n - 1 ? 0 : (81 * i) % n;
        return (double)(d == 0 ? k % 500 : k / 500);
      };
      const auto found = deblais::detail::findLattice<2>(n, coord, 1.);
      CHECK(found.has_value() == !duplicate);
      if (found) {
        bool inverse = true;
        for (std::size_t i = 0; i < n; ++i) {
          const auto c = (81 * i) % n;
          inverse &= found->cell[i] == (std::int64_t)c && found->point[c] == (std::int64_t)i;
        }
        CHECK(inverse);
      }
    }
  }
  {
    // Only inspect extents here. The wrong order requires 4096² temporary
    // cells for two 4096-cell grids. No such allocation is made by this test.
    deblais::detail::Lattice<3> a, b;
    for (int d = 0; d < 3; ++d) {
      a.axis[d].resize(d == 0 ? 4096 : 1);
      b.axis[d].resize(d == 2 ? 4096 : 1);
    }
    for (bool swapped : {false, true}) {
      const auto& input = swapped ? a : b;
      const auto& output = swapped ? b : a;
      std::size_t cells = 4096;
      for (int d : deblais::detail::transformAxisOrder(input, output)) {
        cells = cells / input.axis[d].size() * output.axis[d].size();
        CHECK(cells <= 4096);
      }
      CHECK(cells == 4096);
    }
    const std::array<int, 3> unchanged = {0, 1, 2};
    CHECK(deblais::detail::transformAxisOrder(a, a) == unchanged);
  }
  {
    const auto pa = lattice({13, 6, 1}, 2), pb = lattice({7, 11, 1}, 2);
    const auto A = deblais::detail::findLattice<2>(Cloud(pa.data(), pa.size() / 2));
    const auto B = deblais::detail::findLattice<2>(Cloud(pb.data(), pb.size() / 2));
    CHECK(A && B);
    if (A && B) {
      const std::size_t na = pa.size() / 2, nb = pb.size() / 2;
      std::vector<double> g(nb), h(nb), out;
      std::vector<std::int64_t> arg;
      for (std::size_t j = 0; j < nb; ++j) g[j] = j % 4 == 0 ? std::numeric_limits<double>::infinity() : 3 * U(rng);
      for (std::size_t c = 0; c < nb; ++c) h[c] = g[B->point[c]];
      deblais::detail::separableTransform<2>(*B, h, *A, out, arg);
      for (std::size_t c = 0; c < na; ++c) {
        const std::size_t i = A->point[c];
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < nb; ++j)
          best = std::min(best, (pa[2 * i] - pb[2 * j]) * (pa[2 * i] - pb[2 * j]) +
                                    (pa[2 * i + 1] - pb[2 * j + 1]) * (pa[2 * i + 1] - pb[2 * j + 1]) + g[j]);
        CHECK_NEAR(out[c], best, 1e-12);
        CHECK(arg[c] >= 0 && (std::size_t)arg[c] < nb);
        if (arg[c] >= 0 && (std::size_t)arg[c] < nb) {
          const auto j = B->point[arg[c]];
          const double dx = pa[2 * i] - pb[2 * j], dy = pa[2 * i + 1] - pb[2 * j + 1];
          CHECK_NEAR(dx * dx + dy * dy + g[j], best, 1e-12);
        }
      }
    }
    std::vector<double> dup = pa;
    dup.insert(dup.end(), pa.begin(), pa.begin() + 2);  // a point twice: no lattice
    CHECK(!deblais::detail::findLattice<2>(Cloud(dup.data(), dup.size() / 2)));
  }
  {
    const double weights[] = {0, 0, 0, 1}, one = 1;
    deblais::Grid<1> source{weights, {4}, {0x1.0000000000001p52}, {-13510798882111492.}}, target{&one, {1}};
    CHECK(source.points().back() == -1);
    const auto cancelled = deblais::solveGrid(source, target);
    CHECK(cancelled.cost == 1 && cancelled.source == std::vector<std::int32_t>{3});

    source = {weights + 1, {3}, {0x1p1023}, {-0x1p1023}};
    target.origin = {0x1p1023};
    CHECK(source.points().back() == target.origin[0]);
    const auto extreme = deblais::solveGrid(source, target);
    CHECK(extreme.cost == 0 && extreme.source == std::vector<std::int32_t>{2});
  }
  {
    const double one = 1;
    const auto largest = std::numeric_limits<std::size_t>::max();
    deblais::Grid<2> bad{&one, {largest / 2 + 2, 2}}, valid{&one, {1, 1}};
    CHECK(throws<std::invalid_argument>([&] { bad.size(); }));
    CHECK(throws<std::invalid_argument>([&] { bad.points(); }));
    CHECK(throws<std::invalid_argument>([&] { deblais::solveGrid(valid, bad); }));
    bad.shape = {largest, 0};
    CHECK(bad.size() == 0 && bad.points().empty());
    bad.shape = {std::size_t{1} << 29, 1};
    CHECK(bad.size() == (std::size_t{1} << 29));
    CHECK(throws<std::invalid_argument>([&] { bad.points(); }));
    CHECK(throws<std::invalid_argument>([&] { deblais::solveGrid(bad, valid); }));
    CHECK(throws<std::invalid_argument>([&] { deblais::detail::gridCoordinateCount(2, largest); }));
  }
  // solveGrid: same plan as solve on the points of the cells, empty cells completed
  std::vector<double> a(40 * 30), b(30 * 45);
  for (std::size_t k = 0; k < a.size(); ++k) a[k] = (k / 30) % 40 < 25 && k % 30 > 5 ? U(rng) : 0;
  for (std::size_t k = 0; k < b.size(); ++k) b[k] = k % 45 > 20 ? U(rng) : 0;
  double ta = 0, tb = 0;
  for (double v : a) ta += v;
  for (double v : b) tb += v;
  for (double& v : b) v *= ta / tb;
  deblais::Grid<2> A, B;
  A.masses = a.data();
  A.shape = {40, 30};
  B.masses = b.data();
  B.shape = {30, 45};
  B.spacing = {1.3, 0.8};
  B.origin = {-5, 2};
  const Plan p = deblais::solveGrid<2>(A, B);
  const std::vector<double> x = A.points(), y = B.points();
  CHECK_NEAR(x[2 * 31], 1, 0);  // row-major: cell (1, 1)
  CHECK_NEAR(x[2 * 31 + 1], 1, 0);
  CHECK_NEAR(y[2 * 46], -5 + 1.3, 1e-15);
  const Cloud cx(x.data(), a.size(), a.data()), cy(y.data(), b.size(), b.data());
  const Plan q = deblais::solve<2>(cx, cy);
  CHECK_NEAR(p.cost, q.cost, 1e-12 * q.cost);
  const Certificate c = deblais::certify<2>(cx, cy, p);  // grid path
  CHECK(c.optimal(1e-9));
  // the same check over all the pairs, by brute force
  double worst = -1e300;
  for (std::size_t i = 0; i < a.size(); ++i)
    for (std::size_t j = 0; j < b.size(); ++j) {
      const double e0 = x[2 * i] - y[2 * j], e1 = x[2 * i + 1] - y[2 * j + 1];
      worst = std::max(worst, p.potential_source[i] + p.potential_target[j] - (e0 * e0 + e1 * e1));
    }
  CHECK(worst <= 1e-9 * 3000);
  deblais::Grid<2> bad = A;
  bad.spacing[1] = 0;
  bool thrown = false;
  try {
    deblais::solveGrid<2>(bad, B);
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  CHECK(thrown);
}

void customCosts() {
  // All four costs are negative. The optimum uses the off-diagonal arcs.
  const std::array<double, 4> c = {-1, -6, -4, -2};
  const auto indexed = deblais::solveCost(2, 2, [&](int i, int j) { return c[2 * i + j]; });
  CHECK(indexed.status == deblais::Status::optimal);
  CHECK(indexed.cost == -5);
  CHECK(indexed.target == std::vector<std::int32_t>({1, 0}));
  // The point dimension is independent of the runtime dispatch ceiling.
  constexpr int d = DEBLAIS_MAX_DIM + 2;
  std::array<double, 2 * d> x{}, y{};
  x[d - 1] = y[2 * d - 1] = 4;
  const auto points =
      deblais::solveCost<d>(Cloud(x.data(), 2), Cloud(y.data(), 2),
                            [](const double* a, const double* b) { return std::abs(a[d - 1] - b[d - 1]); });
  CHECK(points.cost == 0 && points.target == indexed.target);
  CHECK(throws<std::invalid_argument>(
      [&] { deblais::solveCost(1, 1, [](int, int) -> double { throw std::domain_error("undefined cost"); }); }));
}

void matrixCosts() {
  const double dense[] = {7, -2, 0, 3, 5, 0};
  const double a[] = {2, 1}, b[] = {0, 1, 2};
  const Plan p = deblais::solveMatrix(deblais::DenseMatrix{dense, 2, 3}, a, b);
  CHECK(p.status == deblais::Status::optimal);
  CHECK(p.cost == -2);
  CHECK(std::isnan(p.p));
  CHECK(p.stats.integer_flows);
  CHECK(p.mass == std::vector<double>({1, 1, 1}));
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j) CHECK(p.potential_source[i] + p.potential_target[j] <= dense[3 * i + j]);

  const std::int64_t offsets[] = {0, 2, 3}, columns[] = {1, 2, 2};
  const double data[] = {-2, 0, 0};
  const deblais::CsrMatrix sparse{data, offsets, columns, 3, 2, 3};
  const Plan q = deblais::solveMatrix(sparse, a, b);
  CHECK(q.cost == p.cost && q.source == p.source && q.target == p.target && q.mass == p.mass);
  const double impossible[] = {1, 1, 1};
  CHECK(throws<std::invalid_argument>([&] { deblais::solveMatrix(sparse, a, impossible); }));
  const std::int64_t invalid[] = {0, 4, 3};
  CHECK(throws<std::invalid_argument>([&] {
    deblais::solveMatrix(deblais::CsrMatrix{data, invalid, columns, 3, 2, 3}, a, b);
  }));
  CHECK(throws<std::invalid_argument>([&] { deblais::certify<1>(Cloud(a, 2), Cloud(b, 3), q); }));
}

void mixedScaleMatrixCosts() {
  const std::int64_t offsets[] = {0, 3, 6, 9}, columns[] = {0, 1, 2, 0, 1, 2, 0, 1, 2};
  const double masses[] = {1, 1, 1};
  for (double scale : {1e-80, 1., 1e80}) {
    // The large, unused arc used to hide a full unit of error in the
    // objective of the first case, and in a returned dual of the second.
    for (bool signed_cost : {false, true}) {
      const double prices[] = {signed_cost ? -scale : 0,
                               signed_cost ? -scale : 0,
                               0,
                               signed_cost ? -scale : 0,
                               0,
                               0,
                               signed_cost ? 0 : scale,
                               0,
                               scale * 1e17};
      for (const auto& plan :
           {deblais::solveMatrix(deblais::DenseMatrix{prices, 3, 3}, masses, masses),
            deblais::solveMatrix(deblais::CsrMatrix{prices, offsets, columns, 9, 3, 3}, masses, masses),
            deblais::solveCost(
                3, 3, [&](int i, int j) { return prices[3 * i + j]; }, masses, masses)}) {
        CHECK(plan.status == deblais::Status::optimal);
        CHECK(plan.cost == (signed_cost ? -scale : 0));
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j)
            CHECK((long double)plan.potential_source[i] + plan.potential_target[j] <= prices[3 * i + j]);
      }
    }
  }
  // The total objective rounds to -1e17 for either plan. Only complementary
  // slackness on the cheap component distinguishes the correct assignment.
  const std::int64_t block_begin[] = {0, 3, 6, 9, 10}, block_cols[] = {0, 1, 2, 0, 1, 2, 0, 1, 2, 3};
  const double block_costs[] = {0, 0, 0, 0, 0, 0, 1, 0, 1e17, -1e17};
  const auto block = deblais::solveMatrix(deblais::CsrMatrix{block_costs, block_begin, block_cols, 10, 4, 4});
  CHECK(block.status == deblais::Status::optimal);
  for (std::size_t k = 0; k < block.size(); ++k)
    if (block.source[k] == 2) CHECK(block.target[k] == 1);

  const double prices[] = {1e200, 1e100, 1, -1e100, -1e200};
  const double ones[] = {1, 1, 1, 1, 1};
  const std::int64_t diagonal[] = {0, 1, 2, 3, 4}, begin[] = {0, 1, 2, 3, 4, 5};
  const auto plan = deblais::solveMatrix(deblais::CsrMatrix{prices, begin, diagonal, 5, 5, 5}, ones, ones);
  CHECK(plan.status == deblais::Status::optimal && plan.cost == 1);
}

void matrixMarginalCuts() {
  // All four free routes have positive endpoints. Their two components
  // have opposite mass imbalances of 2^-54, so a paid shipment is forced.
  const double tiny = std::ldexp(1., -54), price = 1 / tiny;
  const double sources[] = {tiny, 1, 1}, targets[] = {1, tiny, 1};
  const double costs[] = {0, price, price, 0, price, price, price, 0, 0};
  std::array<int, 3> rows{0, 1, 2};
  do {
    std::array<int, 3> cols{0, 1, 2};
    do {
      double a[3], b[3], dense[9];
      std::vector<std::int64_t> offsets{0}, columns;
      for (int i = 0; i < 3; ++i) {
        a[i] = sources[rows[i]];
        b[i] = targets[cols[i]];
        for (int j = 0; j < 3; ++j) {
          dense[3 * i + j] = costs[3 * rows[i] + cols[j]];
          if (dense[3 * i + j] == 0) columns.push_back(j);
        }
        offsets.push_back(columns.size());
      }
      const auto plan = deblais::solveMatrix(deblais::DenseMatrix{dense, 3, 3}, a, b);
      CHECK(plan.status == deblais::Status::optimal && plan.cost == 1);
      double paid = 0;
      for (std::size_t k = 0; k < plan.size(); ++k)
        if (dense[3 * plan.source[k] + plan.target[k]] != 0) paid += plan.mass[k];
      CHECK(paid == tiny);
      const double free_prices[4]{};
      CHECK(throws<std::invalid_argument>([&] {
        deblais::solveMatrix(deblais::CsrMatrix{free_prices, offsets.data(), columns.data(), 4, 3, 3}, a, b);
      }));
    } while (std::next_permutation(cols.begin(), cols.end()));
  } while (std::next_permutation(rows.begin(), rows.end()));

  // Both totals round to two. The exact target normalization still
  // requires an off-diagonal shipment of 2^-53 / (1 + 2^-53).
  const double a[] = {1, 1}, b[] = {1, std::nextafter(1., 2.)};
  const auto plan = deblais::solveCost(
      2, 2, [](int i, int j) { return i == j ? 0. : std::ldexp(1., 60); }, a, b);
  CHECK(plan.status == deblais::Status::optimal && plan.cost == std::nextafter(128., 0.));

  const std::int64_t offsets[] = {0, 1, 2}, columns[] = {0, 1};
  const double diagonal[] = {0, 0};
  CHECK(throws<std::invalid_argument>([&] {
    deblais::solveMatrix(deblais::CsrMatrix{diagonal, offsets, columns, 2, 2, 2}, a, b);
  }));

  // Both normalized target masses round well, but the positive flow
  // forced across the diagonal is smaller than the least binary64 value.
  const double u = std::numeric_limits<double>::denorm_min(), source[] = {u, 1}, target[] = {u, b[1]};
  const double prices[] = {0, 1, 1, 0};
  CHECK(throws<std::range_error>([&] { deblais::solveMatrix(deblais::DenseMatrix{prices, 2, 2}, source, target); }));

  // On this tree the flow from source 0 into target 1 is extra/B,
  // where B is the exact sum of the four target weights. Its position
  // relative to a midpoint can be lost when B is first rounded.
  const std::int64_t tree_offsets[] = {0, 2, 4, 6}, tree_cols[] = {0, 1, 1, 2, 2, 3};
  const double tree_costs[] = {0, 1, 0, 1, 0, 1};
  const auto first_cross = [&](std::array<double, 3> weights, double extra) {
    const double demands[] = {weights[0], weights[1], weights[2], extra};
    const Plan tree =
        deblais::solveMatrix(deblais::CsrMatrix{tree_costs, tree_offsets, tree_cols, 6, 3, 4}, weights.data(), demands);
    CHECK(tree.status == deblais::Status::optimal);
    CHECK(tree.size() == 6 && tree.source[1] == 0 && tree.target[1] == 1);
    return tree.mass.at(1);
  };
  // B = 2 - 2^-106 + u. The first cross is just above u/2.
  CHECK(first_cross({1., std::nextafter(1., 0.), std::nextafter(0x1p-53, 0.)}, u) == u);
  // This first cross is just below the midpoint preceding 2^-54.
  CHECK(first_cross({1., 1. - 0x1p-52, std::nextafter(0x1p-52, 1.)}, 0x1p-53) == std::nextafter(0x1p-54, 0.));
}

void signedNormalizedObjectives() {
  // A positive extra tail breaks an exact tie towards +infinity for
  // either sign. Denominator 2 expresses even a half-subnormal midpoint.
  using Sum = deblais::detail::Expansion<long double>;
  using deblais::detail::roundedQuotient;
  for (double value : {1., -1.}) {
    const double above = std::nextafter(value, std::numeric_limits<double>::infinity());
    Sum midpoint(value);
    midpoint.add(above);
    CHECK(roundedQuotient(midpoint, Sum(2)) == value);
    CHECK(roundedQuotient(midpoint, Sum(2), true) == above);
  }
  const double u = std::numeric_limits<double>::denorm_min();
  CHECK(roundedQuotient(Sum(u), Sum(2)) == 0);
  CHECK(roundedQuotient(Sum(u), Sum(2), true) == u);
  const double negative_zero = roundedQuotient(Sum(-u), Sum(2), true);
  CHECK(negative_zero == 0 && std::signbit(negative_zero));
  CHECK(roundedQuotient(Sum(-3 * u), Sum(2)) == -2 * u);
  CHECK(roundedQuotient(Sum(-3 * u), Sum(2), true) == -u);
  CHECK(roundedQuotient(Sum(0), Sum(1), true) == 0);

  // A product keeps its exact rounding tail, the one of an fma, also
  // where the factors are split instead: near one and at exponents on
  // both sides of the range of the split.
  std::mt19937_64 bits(7);
  for (int trial = 0; trial < 200000; ++trial) {
    const auto draw = [&](int scale) {
      const long double m = std::ldexp((long double)(bits() | (std::uint64_t)1 << 63), -63);
      const int e = scale ? scale * (7900 + (int)(bits() % 200)) : (int)(bits() % 121) - 60;
      return std::ldexp(bits() & 1 ? m : -m, e);
    };
    const int range = trial % 4;  // near one, large, small, mixed
    const long double x = draw(range == 0 ? 0 : range == 2 ? -1 : 1), y = draw(range == 0 ? 0 : range == 1 ? 1 : -1);
    const long double high = x * y;
    Sum tail;
    tail.product(x, y);
    tail.add(-high);
    CHECK(tail.value() == std::fma(x, y, -high));
  }

  // All shipments from row 0 cost +1 and those from row 1 cost -1.
  // The exact row sums cancel even when their individual arcs round.
  const double a[] = {1, 1}, b[] = {1, std::nextafter(1., 2.)};
  const double prices[] = {1, 1, -1, -1};
  const std::int64_t offsets[] = {0, 2, 4}, columns[] = {0, 1, 0, 1};
  for (const Plan& p : {deblais::solveMatrix(deblais::DenseMatrix{prices, 2, 2}, a, b),
                        deblais::solveMatrix(deblais::CsrMatrix{prices, offsets, columns, 4, 2, 2}, a, b),
                        deblais::solveCost(
                            2, 2, [&](int i, int j) { return prices[2 * i + j]; }, a, b)}) {
    CHECK(p.status == deblais::Status::optimal);
    CHECK(p.cost == 0 && p.stats.max_violation == 0);
  }
  // A unit surcharge on the necessary cross shipment leaves just its
  // normalized mass in the objective.
  const double surcharge[] = {1, 2, -1, -1};
  const Plan small = deblais::solveMatrix(deblais::DenseMatrix{surcharge, 2, 2}, a, b);
  CHECK(small.status == deblais::Status::optimal);
  CHECK(small.cost == std::nextafter(0x1p-53, 0.));

  // The last atom puts the exact objective just beyond the midpoint
  // between adjacent doubles, for either sign of the unit price.
  const double tiny[] = {1, 0x1p-53, 0x1p-100};
  const std::int64_t diagonal[] = {0, 1, 2}, begin[] = {0, 1, 2, 3};
  for (double sign : {-1., 1.}) {
    const double diagonal_prices[] = {sign, sign, sign};
    const Plan midpoint =
        deblais::solveMatrix(deblais::CsrMatrix{diagonal_prices, begin, diagonal, 3, 3, 3}, tiny, tiny);
    CHECK(midpoint.status == deblais::Status::optimal);
    CHECK(midpoint.cost == sign * std::nextafter(1., 2.));
  }

  const double additive[] = {6, -2, 5, -1, 1, -7, 0, -6, 5, -3, 4, -2};
  const Plan uniform = deblais::solveMatrix(deblais::DenseMatrix{additive, 3, 4});
  CHECK(uniform.status == deblais::Status::optimal && uniform.cost == 0);
}

void weightedLocalAuction() {
  constexpr int n = 64;
  std::vector<double> xy(2 * n);
  for (int i = 0; i < n; ++i) xy[2 * i] = i;
  const double bbox[] = {0, n - 1, 0, 0};
  for (bool uniform : {false, true}) {
    std::vector<double> potentials(n), mass(n);
    std::vector<deblais::detail::PlanArc> arcs;
    for (int i = 0; i < n; ++i) {
      mass[i] = uniform ? 2 : 1 + i % 2;
      arcs.push_back({i, i, mass[i]});
    }
    deblais::detail::MultiscaleOptions options;
    options.auction = true;
    deblais::detail::MultiscaleStats stats;
    deblais::detail::ddSweep<2, double, deblais::detail::Squared>(xy.data(), n, xy.data(), n, arcs, 2, 0, bbox, {},
                                                                  options, stats, &potentials);
    CHECK(stats.auc_tries == (uniform ? 1 : 0));
    std::vector<double> row(n), col(n);
    for (const auto& arc : arcs) {
      CHECK(arc.i == arc.j);
      row[arc.i] += arc.f;
      col[arc.j] += arc.f;
    }
    CHECK(row == mass);
    CHECK(col == mass);
  }
}

}  // namespace

int main() {
  const std::pair<const char*, std::function<void()>> tests[] = {
      {"custom costs", customCosts},
      {"matrix costs", matrixCosts},
      {"mixed-scale matrix costs", mixedScaleMatrixCosts},
      {"certificates", certificates},
      {"methods agree", methodsAgree},
      {"automatic mode", automaticMode},
      {"matrix marginal cuts", matrixMarginalCuts},
      {"signed normalized objectives", signedNormalizedObjectives},
      {"weighted local auction", weightedLocalAuction},
      {"auction race", auctionRace},
      {"cancelled pricing", cancelledPricing},
      {"wide rows", wideRows},
      {"finest auction", finestAuction},
#ifdef _OPENMP
      {"restricted team", restrictedTeamSweep},
#endif
      {"integer recovery", integerRecovery},
      {"known solutions", knownSolutions},
      {"degenerate inputs", degenerateInputs},
      {"other costs", otherCosts},
      {"orientation", orientation},
      {"grids", grids},
      {"translated grid certificate", translatedGridCertificate},
      {"certificate cost scales", certificateCostScale},
      {"grid certificate range", certificateGridRange},
      {"geometric cost scales", geometricCostScales},
      {"large powered costs", largePoweredCosts},
      {"underflowed shipments", underflowedShipments},
      {"translated and small atoms", translatedSmallAtoms},
      {"invalid inputs", invalidInputs},
      {"interfaces", interfaces},
      {"tuning", tuning}};
  for (const auto& [name, test] : tests) {
    const int before = failures;
    test();
    std::printf("%-18s %s\n", name, failures == before ? "ok" : "FAILED");
  }
  std::printf("%d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
