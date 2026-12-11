// SPDX-License-Identifier: MIT OR Apache-2.0
// Unbalanced transport on a matrix of costs under the penalties other than the total variation:
// every plan is checked against the optimality conditions, without the solver, and against the
// solve of the clouds that the costs come from when there are some.
#include <deblais/deblais.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using deblais::Penalty;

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

struct Problem {
  int n1 = 0, n2 = 0;
  std::vector<double> costs, a, b;
  double cost(std::size_t i, std::size_t j) const { return costs[i * (std::size_t)n2 + j]; }
  deblais::DenseMatrix matrix() const { return {costs.data(), n1, n2}; }
};

const double INF = std::numeric_limits<double>::infinity();

deblais::MatrixOptions options(Penalty penalty, double lambda, double targets = -1, int threads = 0) {
  deblais::MatrixOptions o;
  o.unbalanced = lambda;
  if (targets >= 0) o.unbalanced_target = targets;
  o.penalty = penalty;
  o.threads = threads;
  return o;
}
deblais::Plan solve(const Problem& P, const deblais::MatrixOptions& o) {
  return deblais::solveMatrix(P.matrix(), P.a.data(), P.b.data(), o);
}

// Penalty of a marginal r of the plan against the mass m given, its dual, and the marginal that a
// potential asks for (test_smooth_penalty.cpp).
double penaltyOf(Penalty kind, double lambda, double r, double m) {
  if (lambda == INF || lambda == 0) return 0;
  if (kind == Penalty::quadratic) return lambda / 2 * (r - m) * (r - m);
  return lambda * ((r > 0 ? r * std::log(r / m) : 0.0) - r + m);
}
double dualOf(Penalty kind, double lambda, double f, double m) {
  if (lambda == INF) return m > 0 ? m * f : 0.0;  // a point without mass may hold the limit -inf
  if (lambda == 0) return 0;
  if (kind == Penalty::quadratic) return f <= lambda * m ? m * f - f * f / (2 * lambda) : lambda * m * m / 2;
  return m > 0 ? -lambda * m * std::expm1(-f / lambda) : 0.0;
}
double asked(Penalty kind, double lambda, double f, double m) {
  if (lambda == INF) return m;
  if (kind == Penalty::quadratic) return std::max(m - f / lambda, 0.0);
  return m > 0 ? m * std::exp(-f / lambda) : 0.0;
}

// The optimality conditions of a plan, on every pair: feasible potentials, tight on the arcs,
// marginals that the potentials ask for, and no gap between the cost and the dual value.
void verify(const Problem& P, Penalty kind, double lambda, const deblais::Plan& plan, const std::string& name,
            double targets = -1) {
  const std::size_t n1 = (std::size_t)P.n1, n2 = (std::size_t)P.n2;
  const double weight[2] = {lambda, targets >= 0 ? targets : lambda};
  check(plan.status == deblais::Status::optimal, name + ": not optimal");
  check(plan.transported_mass.has_value() && !plan.potential_mass, name + ": metadata");
  check(std::isnan(plan.p), name + ": an exponent for costs that have none");
  check(plan.potential_source.size() == n1 && plan.potential_target.size() == n2, name + ": potentials");
  double scale = 0, most = 0;
  for (double v : P.costs) scale = std::max(scale, v);
  for (double v : P.a) most = std::max(most, v);
  for (double v : P.b) most = std::max(most, v);
  const double tight = 1e-9 * std::max(scale, 1e-300), close = 1e-8 * most;
  const auto& f = plan.potential_source;
  const auto& g = plan.potential_target;
  // A side without mass under the Kullback-Leibler penalty leaves the plan empty, and no finite
  // potential destroys the masses of the other side: the limit is returned, +inf there and -inf
  // across, and the sum of the two has no value.
  const bool empty = kind == Penalty::kullback_leibler && plan.size() == 0;
  for (std::size_t i = 0; i < n1; ++i)
    for (std::size_t j = 0; j < n2; ++j) {
      const bool limit = (f[i] == INF && g[j] == -INF) || (f[i] == -INF && g[j] == INF);
      check(limit ? empty : f[i] + g[j] <= P.cost(i, j) + tight, name + ": potentials above the cost");
    }
  std::vector<double> out(n1, 0.0), in(n2, 0.0);
  long double linear = 0, shipped = 0;
  for (std::size_t k = 0; k < plan.size(); ++k) {
    const std::size_t i = (std::size_t)plan.source[k], j = (std::size_t)plan.target[k];
    check(i < n1 && j < n2 && plan.mass[k] > 0, name + ": arcs");
    check(k == 0 || plan.source[k - 1] < plan.source[k] ||
              (plan.source[k - 1] == plan.source[k] && plan.target[k - 1] < plan.target[k]),
          name + ": arcs out of order");
    check(std::abs(f[i] + g[j] - P.cost(i, j)) <= tight, name + ": arc not tight");
    out[i] += plan.mass[k];
    in[j] += plan.mass[k];
    linear += (long double)plan.mass[k] * P.cost(i, j);
    shipped += plan.mass[k];
  }
  long double primal = linear, dual = 0;
  const bool lone = kind == Penalty::kullback_leibler;
  for (std::size_t i = 0; i < n1; ++i) {
    check(weight[0] == 0 ? f[i] >= -tight || (lone && P.a[i] == 0 && out[i] == 0)
                         : std::abs(out[i] - asked(kind, weight[0], f[i], P.a[i])) <= close,
          name + ": source marginal");
    primal += penaltyOf(kind, weight[0], out[i], P.a[i]);
    dual += dualOf(kind, weight[0], f[i], P.a[i]);
  }
  for (std::size_t j = 0; j < n2; ++j) {
    check(weight[1] == 0 ? g[j] >= -tight || (lone && P.b[j] == 0 && in[j] == 0)
                         : std::abs(in[j] - asked(kind, weight[1], g[j], P.b[j])) <= close,
          name + ": target marginal");
    primal += penaltyOf(kind, weight[1], in[j], P.b[j]);
    dual += dualOf(kind, weight[1], g[j], P.b[j]);
  }
  long double heavy = 0;
  if (weight[0] < INF)
    for (double v : P.a) heavy += weight[0] * v;
  if (weight[1] < INF)
    for (double v : P.b) heavy += weight[1] * v;
  const double size = std::max<double>(std::abs((double)primal), 1e-300);
  const double rounding = 1e-12 * size + 64 * std::numeric_limits<double>::epsilon() * (double)heavy;
  check(std::abs(plan.cost - (double)primal) <= rounding, name + ": cost");
  check(std::abs(plan.cost - (double)dual) <= 1e-9 * size, name + ": cost against the dual value");
  check(std::abs(*plan.transported_mass - (double)shipped) <= 1e-12 * std::max<double>((double)shipped, 1e-300),
        name + ": transported mass");
  check(std::abs((double)(primal - dual)) <= 1e-9 * size + rounding, name + ": duality gap");
}

// Costs that come from no geometry: shape 0 draws each of them alone, shape 1 gives each node a
// price and adds a little of its own to each pair, shape 2 takes small integers, many of them equal.
Problem table(std::mt19937_64& gen, int n1, int n2, int shape, bool holes = false) {
  std::uniform_real_distribution<double> U(0, 1);
  Problem P;
  P.n1 = n1;
  P.n2 = n2;
  P.costs.resize((std::size_t)n1 * n2);
  P.a.resize(n1);
  P.b.resize(n2);
  std::vector<double> u(n1), v(n2);
  for (double& w : u) w = U(gen);
  for (double& w : v) w = U(gen);
  for (int i = 0; i < n1; ++i)
    for (int j = 0; j < n2; ++j)
      P.costs[(std::size_t)i * n2 + j] = shape == 0   ? U(gen)
                                         : shape == 1 ? u[i] + v[j] + 0.1 * U(gen)
                                                      : std::floor(4 * U(gen));
  for (double& w : P.a) w = (0.2 + U(gen)) / n1;
  for (double& w : P.b) w = 1.3 * (0.2 + U(gen)) / n2;
  if (holes) {
    for (int i = 0; i < n1; i += 3) P.a[i] = 0;
    for (int j = 1; j < n2; j += 4) P.b[j] = 0;
  }
  return P;
}

// The squared distances of two clouds of the plane, and the clouds.
struct Clouds {
  std::vector<double> x, y;
  Problem P;
};
Clouds clouds(std::mt19937_64& gen, int n1, int n2) {
  std::uniform_real_distribution<double> U(0, 1);
  Clouds C;
  C.x.resize(2 * (std::size_t)n1);
  C.y.resize(2 * (std::size_t)n2);
  for (double& v : C.x) v = U(gen);
  for (double& v : C.y) v = 0.2 + U(gen);
  C.P = table(gen, n1, n2, 0);
  for (int i = 0; i < n1; ++i)
    for (int j = 0; j < n2; ++j) {
      const double dx = C.x[2 * i] - C.y[2 * j], dy = C.x[2 * i + 1] - C.y[2 * j + 1];
      C.P.costs[(std::size_t)i * n2 + j] = dx * dx + dy * dy;
    }
  return C;
}

// Divergences given by their function: the two built in, and one that is not.
void entropy(double r, double a, double* out, const void*) {
  out[0] = (r > 0 ? r * std::log(r / a) : 0.0) - r + a;
  out[1] = std::log(r / a);
  out[2] = 1 / r;
}
void square(double r, double a, double* out, const void*) {
  out[0] = (r - a) * (r - a) / 2;
  out[1] = r - a;
  out[2] = 1;
}
void burg(double r, double a, double* out, const void*) {
  out[0] = r - a - a * std::log(r / a);
  out[1] = 1 - a / r;
  out[2] = a / (r * r);
}

const Penalty kinds[] = {Penalty::kullback_leibler, Penalty::quadratic};
const char* names[] = {"KL", "L2"};
}  // namespace

int main() {
  // A problem solved by hand: each source ships to the target in front of it, and the two
  // potentials of a pair share its cost.
  {
    Problem P;
    P.n1 = P.n2 = 2;
    P.costs = {1, 36, 9, 4};
    P.a = P.b = {0.5, 0.5};
    const double expected[2][2] = {{0.5 * std::exp(-0.1), 0.5 * std::exp(-0.4)}, {0.4, 0.1}};
    for (int k = 0; k < 2; ++k) {
      const deblais::Plan plan = solve(P, options(kinds[k], 5));
      const std::string name = std::string("by hand ") + names[k];
      verify(P, kinds[k], 5, plan, name);
      check(
          plan.size() == 2 && plan.source[0] == 0 && plan.target[0] == 0 && plan.source[1] == 1 && plan.target[1] == 1,
          name + ": arcs");
      for (int i = 0; i < 2; ++i) check(std::abs(plan.mass[i] - expected[k][i]) <= 1e-12, name + ": masses");
    }
  }

  // Tables of every shape, light and heavy penalties, one penalty a side, a side that is fixed
  // or free of charge, nodes without mass.
  {
    std::mt19937_64 gen(20261211);
    const int sizes[][2] = {{1, 1}, {1, 7}, {7, 1}, {2, 2}, {30, 40}, {200, 150}, {150, 400}, {600, 600}};
    const double weights[][2] = {{0.01, -1}, {0.3, -1},  {10, -1}, {1e4, -1}, {0.3, 2.0},
                                 {INF, 0.5}, {0.5, INF}, {0, 0.5}, {0.5, 0}};
    for (const auto& size : sizes)
      for (int shape = 0; shape < 3; ++shape)
        for (int holes = 0; holes < 2; ++holes) {
          const Problem P = table(gen, size[0], size[1], shape, holes != 0);
          for (const auto& weight : weights)
            for (int k = 0; k < 2; ++k) {
              const std::string name = std::string(names[k]) + " " + std::to_string(size[0]) + "x" +
                                       std::to_string(size[1]) + " shape " + std::to_string(shape) +
                                       (holes ? " holes" : "") + " weights " + std::to_string(weight[0]) + " " +
                                       std::to_string(weight[1]);
              // Under the Kullback-Leibler penalty a side without mass takes no part: masses that
              // are fixed on the other side have nowhere to go, and the problem is refused.
              double sums[2] = {0, 0};
              for (double v : P.a) sums[0] += v;
              for (double v : P.b) sums[1] += v;
              const bool stranded =
                  kinds[k] == Penalty::kullback_leibler && ((weight[0] == INF && sums[0] > 0 && sums[1] == 0) ||
                                                            (weight[1] == INF && sums[1] > 0 && sums[0] == 0));
              const auto chosen = options(kinds[k], weight[0], weight[1]);
              if (stranded)
                check(rejects([&] { solve(P, chosen); }), name + ": fixed masses that no side can ship are accepted");
              else
                verify(P, kinds[k], weight[0], solve(P, chosen), name, weight[1]);
            }
        }
  }

  // The costs of two clouds give the cost of the solve of the clouds, at any number of threads.
  {
    std::mt19937_64 gen(7);
    const Clouds C = clouds(gen, 500, 700);
    for (int k = 0; k < 2; ++k)
      for (double lambda : {0.02, 1.0}) {
        deblais::Options o;
        o.unbalanced = lambda;
        o.penalty = kinds[k];
        const deblais::Plan direct = deblais::solve(2, {C.x.data(), (std::size_t)C.P.n1, C.P.a.data()},
                                                    {C.y.data(), (std::size_t)C.P.n2, C.P.b.data()}, o);
        const std::string name = std::string("clouds ") + names[k] + " " + std::to_string(lambda);
        for (int threads : {1, 2, 0}) {
          const deblais::Plan plan = solve(C.P, options(kinds[k], lambda, -1, threads));
          verify(C.P, kinds[k], lambda, plan, name);
          check(std::abs(plan.cost - direct.cost) <= 1e-9 * std::abs(direct.cost), name + ": cost of the clouds");
        }
      }
  }

  // A divergence given by its function, with its law or without: the two built in are held to
  // the conditions of theirs, another one to the solve of the clouds.
  {
    std::mt19937_64 gen(11);
    const Problem P = table(gen, 120, 90, 0);
    void (*const functions[])(double, double, double*, const void*) = {entropy, square};
    for (int k = 0; k < 2; ++k)
      for (double lambda : {0.05, 2.0})
        for (int law = 0; law < 2; ++law) {
          deblais::MatrixOptions o = options(Penalty::custom, lambda, 0.7 * lambda);
          o.penalty_function.evaluate = functions[k];
          if (law) {
            // a exp(-q) for the entropy, a - q for the square.
            o.penalty_law.rates = {k ? 0.0 : -1.0};
            o.penalty_law.degrees = {k};
            o.penalty_law_target = o.penalty_law;
            for (double a : P.a) {
              o.penalty_law.coefficients.push_back(a);
              if (k) o.penalty_law.coefficients.push_back(-1.0);
            }
            for (double b : P.b) {
              o.penalty_law_target.coefficients.push_back(b);
              if (k) o.penalty_law_target.coefficients.push_back(-1.0);
            }
          }
          verify(P, kinds[k], lambda, solve(P, o),
                 std::string("function ") + names[k] + (law ? " with its law " : " ") + std::to_string(lambda),
                 0.7 * lambda);
        }
    const Clouds C = clouds(gen, 300, 200);
    for (double lambda : {0.05, 2.0}) {
      deblais::Options o;
      o.unbalanced = lambda;
      o.penalty = Penalty::custom;
      o.penalty_function.evaluate = burg;
      const deblais::Plan direct = deblais::solve(2, {C.x.data(), (std::size_t)C.P.n1, C.P.a.data()},
                                                  {C.y.data(), (std::size_t)C.P.n2, C.P.b.data()}, o);
      deblais::MatrixOptions m = options(Penalty::custom, lambda);
      m.penalty_function.evaluate = burg;
      const deblais::Plan plan = solve(C.P, m);
      check(direct.status == deblais::Status::optimal && plan.status == deblais::Status::optimal, "Burg: not optimal");
      check(std::abs(plan.cost - direct.cost) <= 1e-8 * std::abs(direct.cost), "Burg: cost of the clouds");
    }
  }

  // What is refused: a cost below zero, and the matrices that do not hold every pair.
  {
    std::mt19937_64 gen(3);
    Problem P = table(gen, 4, 5, 0);
    const deblais::MatrixOptions o = options(Penalty::kullback_leibler, 1);
    const std::vector<std::int64_t> offsets = {0, 5, 10, 15, 20};
    std::vector<std::int64_t> columns;
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 5; ++j) columns.push_back(j);
    const deblais::CsrMatrix csr{P.costs.data(), offsets.data(), columns.data(), 20, 4, 5};
    check(rejects([&] { deblais::solveMatrix(csr, P.a.data(), P.b.data(), o); }), "a sparse matrix is taken");
    check(rejects([&] {
            deblais::solveCost(
                4, 5, [&](int i, int j) { return P.cost((std::size_t)i, (std::size_t)j); }, P.a.data(), P.b.data(), o);
          }),
          "costs by function are taken");
    P.costs[7] = -0.5;
    check(rejects([&] { solve(P, o); }), "a cost below zero is taken");
  }
  std::cout << "matrix penalties: ok\n";
  return 0;
}
