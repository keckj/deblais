// SPDX-License-Identifier: MIT OR Apache-2.0
// The total variation with a penalty per side: every plan is checked by its
// dual, potentials within the penalties whose weighted sum is the cost.
#include <deblais/custom_cost.hpp>
#include <deblais/deblais.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
const double inf = std::numeric_limits<double>::infinity();

void check(bool pass, const std::string& message) {
  if (!pass) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

template <class Call>
bool rejects(Call&& call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

// The penalized cost of the plan, its marginals against the masses, and the
// dual: f_i + g_j <= C_ij, |f| <= sources, |g| <= targets, a.f + b.g = cost.
// Returns the cost.
template <class Cost>
double certified(const deblais::Plan& p, int n, int m, const Cost& cost, const std::vector<double>& a,
                 const std::vector<double>& b, double sources, double targets, const std::string& name) {
  check(p.status == deblais::Status::optimal, name + ": not certified");
  check((int)p.potential_source.size() == n && (int)p.potential_target.size() == m, name + ": potentials");
  std::vector<double> out(n, 0.), in(m, 0.);
  double scale = sources + 1e-300, linear = 0, total = 0;
  for (std::size_t k = 0; k < p.size(); ++k) {
    check(p.source[k] >= 0 && p.source[k] < n && p.target[k] >= 0 && p.target[k] < m, name + ": arc out of range");
    check(p.mass[k] > 0, name + ": arc without mass");
    check(!k || p.source[k - 1] < p.source[k] || (p.source[k - 1] == p.source[k] && p.target[k - 1] < p.target[k]),
          name + ": arcs out of order");
    out[p.source[k]] += p.mass[k];
    in[p.target[k]] += p.mass[k];
    linear += p.mass[k] * cost(p.source[k], p.target[k]);
    total += p.mass[k];
  }
  double mass = 0;
  for (double v : a) mass += v;
  for (double v : b) mass += v;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < m; ++j) scale = std::max(scale, cost(i, j));
  const double slack = 1e-11 * mass;
  // The side that pays more holds at most its masses, and exactly them when its penalty is infinite.
  double left[2] = {0, 0}, dual = 0;
  for (int i = 0; i < n; ++i) {
    left[0] += std::abs(out[i] - a[i]);
    if (sources >= targets) check(out[i] <= a[i] + slack, name + ": the dearer sources ship more than their masses");
    if (sources == inf) check(std::abs(out[i] - a[i]) <= slack, name + ": the fixed sources");
    check(std::abs(p.potential_source[i]) <= sources, name + ": source potential beyond its penalty");
    dual += a[i] * p.potential_source[i];
  }
  for (int j = 0; j < m; ++j) {
    left[1] += std::abs(in[j] - b[j]);
    if (targets >= sources) check(in[j] <= b[j] + slack, name + ": the dearer targets receive more than their masses");
    if (targets == inf) check(std::abs(in[j] - b[j]) <= slack, name + ": the fixed targets");
    check(std::abs(p.potential_target[j]) <= targets, name + ": target potential beyond its penalty");
    dual += b[j] * p.potential_target[j];
  }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < m; ++j)
      check(p.potential_source[i] + p.potential_target[j] <= cost(i, j) + 1e-13 * scale, name + ": dual inequality");
  const double primal = linear + (sources == inf ? 0 : sources * left[0]) + (targets == inf ? 0 : targets * left[1]);
  const double size = 1e-9 * (std::abs(primal) + scale * mass * 1e-3);
  check(std::abs(p.cost - primal) <= size, name + ": cost " + std::to_string(p.cost) + " != " + std::to_string(primal));
  check(std::abs(dual - primal) <= size, name + ": dual " + std::to_string(dual) + " != " + std::to_string(primal));
  check(p.transported_mass && std::abs(*p.transported_mass - total) <= slack, name + ": transported mass");
  return p.cost;
}

template <int D>
double distance(const double* x, const double* y, double p) {
  double square = 0;
  for (int d = 0; d < D; ++d) square += (x[d] - y[d]) * (x[d] - y[d]);
  return p == 2 ? square : std::pow(std::sqrt(square), p);
}

template <int D>
void clouds(std::mt19937_64& gen, int n, int m, double p, double sources, double targets, bool holes, int method) {
  std::uniform_real_distribution<double> unit(0, 1);
  std::vector<double> x((std::size_t)n * D), y((std::size_t)m * D), a(n), b(m);
  for (auto& v : x) v = unit(gen);
  for (auto& v : y) v = .3 + unit(gen);
  for (auto& v : a) v = holes && unit(gen) < .3 ? 0 : .2 + unit(gen);
  for (auto& v : b) v = holes && unit(gen) < .3 ? 0 : .2 + 1.5 * unit(gen);
  deblais::Options o;
  o.p = p;
  o.threads = 2;
  o.unbalanced = sources;
  o.unbalanced_target = targets;
  if (method == 1) o.method = deblais::Method::simplex;
  if (method == 2) o.method = deblais::Method::multiscale;
  if (method == 3) o.method = deblais::Method::line;
  const std::string name = "cloud D=" + std::to_string(D) + " n=" + std::to_string(n) + " p=" + std::to_string(p) +
                           " penalties " + std::to_string(sources) + ", " + std::to_string(targets) +
                           (holes ? " holes" : "") + " method " + std::to_string(method);
  const auto cost = [&](int i, int j) { return distance<D>(&x[(std::size_t)i * D], &y[(std::size_t)j * D], p); };
  const auto plan = deblais::solve<D>({x.data(), (std::size_t)n, a.data()}, {y.data(), (std::size_t)m, b.data()}, o);
  const double value = certified(plan, n, m, cost, a, b, sources, targets, name);
  // The transposed problem, with the penalties exchanged.
  std::swap(o.unbalanced, o.unbalanced_target);
  const auto back = deblais::solve<D>({y.data(), (std::size_t)m, b.data()}, {x.data(), (std::size_t)n, a.data()}, o);
  const auto transposed = [&](int j, int i) { return cost(i, j); };
  const double other = certified(back, m, n, transposed, b, a, targets, sources, name + " transposed");
  check(std::abs(value - other) <= 1e-9 * (1 + std::abs(value)), name + ": the transposed cost");
  // The same costs as a matrix and as a function.
  std::vector<double> C((std::size_t)n * m);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < m; ++j) C[(std::size_t)i * m + j] = cost(i, j);
  deblais::MatrixOptions mo;
  mo.threads = 2;
  mo.unbalanced = sources;
  mo.unbalanced_target = targets;
  const auto dense = deblais::solveMatrix(deblais::DenseMatrix{C.data(), n, m}, a.data(), b.data(), mo);
  check(std::abs(certified(dense, n, m, cost, a, b, sources, targets, name + " matrix") - value) <=
            1e-9 * (1 + std::abs(value)),
        name + ": the matrix cost");
  const auto function = deblais::solveCost(n, m, cost, a.data(), b.data(), mo);
  check(std::abs(certified(function, n, m, cost, a, b, sources, targets, name + " function") - value) <=
            1e-9 * (1 + std::abs(value)),
        name + ": the function cost");
}
}  // namespace

int main() {
  // Two sources at 0 and 10 with a unit each, a target at 1 that asks for 3.
  // With one penalty of 2, the first source ships its unit and the target
  // lacks two: 1 + 2 * (1 + 2) = 7.
  {
    const double x[] = {0, 10}, y[] = {1}, a[] = {1, 1}, b[] = {3};
    const auto cost = [&](int i, int j) { return (x[i] - y[j]) * (x[i] - y[j]); };
    deblais::Options o;
    o.threads = 1;
    o.unbalanced = 2;
    const auto single = deblais::solve<1>({x, 2, a}, {y, 1, b}, o);
    check(single.cost == 7 && single.transported_mass == 1, "one penalty");
    // The same penalty twice is the same problem.
    o.unbalanced_target = 2;
    const auto twice = deblais::solve<1>({x, 2, a}, {y, 1, b}, o);
    check(twice.cost == 7 && twice.size() == 1, "the same penalty twice");
    // Dearer targets, at 4: a missing unit costs 4, or 1 + 2 once created
    // on the first source, which then ships 3: 3 + 2 * (2 + 1) = 9.
    o.unbalanced_target = 4;
    const auto created = deblais::solve<1>({x, 2, a}, {y, 1, b}, o);
    certified(created, 2, 1, cost, {1, 1}, {3}, 2, 4, "created mass");
    check(created.cost == 9 && created.size() == 1 && created.mass[0] == 3 && created.transported_mass == 3,
          "created mass: the plan");
    // Fixed targets: the same plan, whatever their penalty would be.
    o.unbalanced_target = inf;
    const auto fixed = deblais::solve<1>({x, 2, a}, {y, 1, b}, o);
    certified(fixed, 2, 1, cost, {1, 1}, {3}, 2, inf, "fixed targets");
    check(fixed.cost == 9 && fixed.mass[0] == 3, "fixed targets: the plan");
    // Fixed sources: the far one ships its unit to the target, 81, which
    // then holds two of the three: 1 + 81 + 2 * 1 = 84.
    o.unbalanced = inf;
    o.unbalanced_target = 2;
    const auto shipped = deblais::solve<1>({x, 2, a}, {y, 1, b}, o);
    certified(shipped, 2, 1, cost, {1, 1}, {3}, inf, 2, "fixed sources");
    check(shipped.cost == 84 && shipped.size() == 2, "fixed sources: the plan");
    // Dearer sources at 50, targets at 2: the far unit stays, 50, rather than 81.
    o.unbalanced = 50;
    const auto stayed = deblais::solve<1>({x, 2, a}, {y, 1, b}, o);
    certified(stayed, 2, 1, cost, {1, 1}, {3}, 50, 2, "dearer sources");
    check(stayed.cost == 1 + 50 + 2 * 2 && stayed.size() == 1, "dearer sources: the plan");
    // Two infinite penalties are a balanced problem, which this is not.
    o.unbalanced = inf;
    o.unbalanced_target = inf;
    check(rejects([&] { deblais::solve<1>({x, 2, a}, {y, 1, b}, o); }), "two infinite penalties");
    o.unbalanced = -1;
    o.unbalanced_target = 2;
    check(rejects([&] { deblais::solve<1>({x, 2, a}, {y, 1, b}, o); }), "a negative penalty");
    o.unbalanced.reset();
    check(rejects([&] { deblais::solve<1>({x, 2, a}, {y, 1, b}, o); }), "the penalty of the targets alone");
  }

  // A source without mass is still a place where mass is created.
  {
    const double x[] = {0, 10}, y[] = {1}, a[] = {0, 1}, b[] = {3};
    const auto cost = [&](int i, int j) { return (x[i] - y[j]) * (x[i] - y[j]); };
    deblais::Options o;
    o.threads = 1;
    o.unbalanced = 2;
    o.unbalanced_target = 4;
    const auto plan = deblais::solve<1>({x, 2, a}, {y, 1, b}, o);
    certified(plan, 2, 1, cost, {0, 1}, {3}, 2, 4, "empty source");
    check(plan.cost == 3 * (1 + 2) + 2 && plan.size() == 1 && plan.source[0] == 0 && plan.mass[0] == 3,
          "empty source: the plan");
  }

  // Sparse routes: a fixed target needs one, and takes the cheapest.
  {
    const double values[] = {7., 3.}, a[] = {1, 1}, b[] = {1, 4};
    const std::int64_t offsets[] = {0, 1, 2}, indices[] = {1, 1};
    deblais::MatrixOptions o;
    o.threads = 1;
    o.unbalanced = 1;
    o.unbalanced_target = inf;
    check(rejects([&] {
            deblais::solveMatrix(deblais::CsrMatrix{values, offsets, indices, 2, 2, 2}, a, b, o);
          }),
          "a fixed target without a route");
    const double reached[] = {0, 4};
    const auto plan = deblais::solveMatrix(deblais::CsrMatrix{values, offsets, indices, 2, 2, 2}, a, reached, o);
    // The second source ships 4 at 3 and holds 3 more than its unit; the first keeps its own.
    check(plan.status == deblais::Status::optimal && plan.size() == 1 && plan.source[0] == 1 && plan.mass[0] == 4 &&
              plan.cost == 12 + 3 + 1,
          "sparse fixed targets");
    // Integer flows stay integers.
    o.flows = deblais::Flows::integer;
    const auto whole = deblais::solveMatrix(deblais::CsrMatrix{values, offsets, indices, 2, 2, 2}, a, reached, o);
    check(whole.stats.integer_flows && whole.cost == 16 && whole.mass[0] == 4, "sparse fixed targets, integer flows");
  }

  std::mt19937_64 gen(20261209);
  const double pairs[][2] = {{.05, .2}, {.2, .05}, {.02, inf}, {inf, .02}, {.3, 2}, {0, .1}, {.1, 0}, {1e-3, 1e3}};
  for (const auto& pair : pairs)
    for (const bool holes : {false, true}) {
      for (const double p : {2., 1.}) {
        clouds<1>(gen, 40, 55, p, pair[0], pair[1], holes, 0);
        clouds<1>(gen, 60, 45, p, pair[0], pair[1], holes, 3);
        clouds<2>(gen, 70, 90, p, pair[0], pair[1], holes, 0);
        clouds<3>(gen, 80, 60, p, pair[0], pair[1], holes, 1);
      }
      clouds<2>(gen, 600, 500, 2., pair[0], pair[1], holes, 2);
      clouds<2>(gen, 150, 170, 1.5, pair[0], pair[1], holes, 0);
    }
  return 0;
}
