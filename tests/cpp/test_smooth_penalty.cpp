// SPDX-License-Identifier: MIT OR Apache-2.0
// Unbalanced transport with the Kullback-Leibler and quadratic penalties: every plan is checked
// against the optimality conditions, without the solver.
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
  int dim = 2;
  double p = 2;
  std::vector<double> x, y, a, b;
  std::size_t n1() const { return a.size(); }
  std::size_t n2() const { return b.size(); }
  double cost(std::size_t i, std::size_t j) const {
    double d2 = 0;
    for (int k = 0; k < dim; ++k) d2 += (x[i * dim + k] - y[j * dim + k]) * (x[i * dim + k] - y[j * dim + k]);
    return p == 2 ? d2 : std::pow(d2, p / 2);
  }
};

const double INF = std::numeric_limits<double>::infinity();

// The penalty of the sources, and the one of the targets when it is another (negative: the same).
deblais::Plan solve(const Problem& P, Penalty penalty, double lambda, int threads = 0, double targets = -1) {
  deblais::Options o;
  o.p = P.p;
  o.unbalanced = lambda;
  if (targets >= 0) o.unbalanced_target = targets;
  o.penalty = penalty;
  o.threads = threads;
  return deblais::solve(P.dim, {P.x.data(), P.n1(), P.a.data()}, {P.y.data(), P.n2(), P.b.data()}, o);
}

// Penalty of a marginal r of the plan against the mass m given, and its dual: the largest of
// m f - penalty(r) - r f over r >= 0. An infinite penalty fixes the marginal, which is checked
// apart; a penalty of zero leaves it free of charge.
double penaltyOf(Penalty kind, double lambda, double r, double m) {
  if (lambda == INF || lambda == 0) return 0;
  if (kind == Penalty::quadratic) return lambda / 2 * (r - m) * (r - m);
  return lambda * ((r > 0 ? r * std::log(r / m) : 0.0) - r + m);
}
double dualOf(Penalty kind, double lambda, double f, double m) {
  if (lambda == INF) return m * f;
  if (lambda == 0) return 0;
  if (kind == Penalty::quadratic) return f <= lambda * m ? m * f - f * f / (2 * lambda) : lambda * m * m / 2;
  return m > 0 ? -lambda * m * std::expm1(-f / lambda) : 0.0;
}
double asked(Penalty kind, double lambda, double f, double m) {
  if (lambda == INF) return m;
  if (kind == Penalty::quadratic) return std::max(m - f / lambda, 0.0);
  return m > 0 ? m * std::exp(-f / lambda) : 0.0;
}

// The optimality conditions of a plan: feasible potentials, tight on the arcs, marginals that
// the potentials ask for, and no gap between the cost and the dual value.
void verify(const Problem& P, Penalty kind, double lambda, const deblais::Plan& plan, const std::string& name,
            std::size_t rows = 400, double targets = -1) {
  const std::size_t n1 = P.n1(), n2 = P.n2();
  const double weight[2] = {lambda, targets >= 0 ? targets : lambda};
  check(plan.status == deblais::Status::optimal, name + ": not optimal");
  check(plan.transported_mass.has_value() && !plan.potential_mass, name + ": metadata");
  check(plan.potential_source.size() == n1 && plan.potential_target.size() == n2, name + ": potentials");
  double scale = 0, most = 0;
  for (std::size_t i = 0; i < n1; i += std::max<std::size_t>(1, n1 / 50))
    for (std::size_t j = 0; j < n2; j += std::max<std::size_t>(1, n2 / 50)) scale = std::max(scale, P.cost(i, j));
  for (double v : P.a) most = std::max(most, v);
  for (double v : P.b) most = std::max(most, v);
  const double tight = 1e-9 * std::max(scale, 1e-300), close = 1e-8 * most;
  const auto& f = plan.potential_source;
  const auto& g = plan.potential_target;
  // Feasible against every target, for all the sources or for a few hundred of them.
  const std::size_t every = std::max<std::size_t>(1, n1 / rows);
  for (std::size_t i = 0; i < n1; i += every)
    for (std::size_t j = 0; j < n2; ++j)
      check(f[i] + g[j] <= P.cost(i, j) + tight, name + ": potentials above the cost");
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
  // A marginal that is free of charge has a potential that is not negative, and takes what comes;
  // a point without mass holds none under the Kullback-Leibler penalty, at any potential.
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
  // Under a heavy penalty the marginals differ from the masses in their last digits, and the
  // penalty read from them is known to that rounding only; the cost of the plan is held to the
  // dual value, which does not cancel.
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

Problem cloud(std::mt19937_64& gen, int dim, double p, std::size_t n1, std::size_t n2, int shape) {
  std::uniform_real_distribution<double> U(0, 1);
  std::normal_distribution<double> N(0, 1);
  Problem P;
  P.dim = dim;
  P.p = p;
  P.x.resize(n1 * dim);
  P.y.resize(n2 * dim);
  P.a.resize(n1);
  P.b.resize(n2);
  for (double& v : P.x) v = shape == 1 ? 0.5 + 0.05 * N(gen) : U(gen);  // 1: a narrow cloud on a wide one
  for (double& v : P.y) v = shape == 2 ? 0.3 + U(gen) : U(gen);         // 2: a cloud moved off the other
  for (double& v : P.a) v = (0.2 + U(gen)) / (double)n1;
  for (double& v : P.b) v = 1.3 * (0.2 + U(gen)) / (double)n2;
  return P;
}

const Penalty kinds[] = {Penalty::kullback_leibler, Penalty::quadratic};
const char* names[] = {"KL", "L2"};
}  // namespace

int main() {
  std::mt19937_64 gen(2024);

  // One source and one target: the plan is known.
  for (double lambda : {0.05, 1.0, 40.0}) {
    Problem P;
    P.dim = 1;
    P.x = {0.0};
    P.y = {0.5};
    P.a = {0.7};
    P.b = {0.4};
    const double C = 0.25;
    const auto kl = solve(P, Penalty::kullback_leibler, lambda);
    const double r = std::sqrt(0.7 * 0.4) * std::exp(-C / (2 * lambda));
    check(kl.size() == 1 && std::abs(kl.mass[0] - r) <= 1e-14, "one pair, KL: mass");
    check(std::abs(kl.cost - lambda * (0.7 + 0.4 - 2 * r)) <= 1e-13 * lambda, "one pair, KL: cost");
    verify(P, Penalty::kullback_leibler, lambda, kl, "one pair, KL");
    const auto l2 = solve(P, Penalty::quadratic, lambda);
    const double s = std::max(0.55 - C / (2 * lambda), 0.0);
    check((s > 0 ? l2.size() == 1 && std::abs(l2.mass[0] - s) <= 1e-14 : l2.size() == 0), "one pair, L2: mass");
    check(std::abs(l2.cost - (C * s + lambda / 2 * ((s - 0.7) * (s - 0.7) + (s - 0.4) * (s - 0.4)))) <= 1e-13 * lambda,
          "one pair, L2: cost");
    verify(P, Penalty::quadratic, lambda, l2, "one pair, L2");
  }

  // One pair with the target fixed: its mass comes whole, and the source pays for the difference.
  for (double lambda : {0.05, 1.0, 40.0}) {
    Problem P;
    P.dim = 1;
    P.x = {0.0};
    P.y = {0.5};
    P.a = {0.7};
    P.b = {0.4};
    const auto kl = solve(P, Penalty::kullback_leibler, lambda, 0, INF);
    check(kl.size() == 1 && std::abs(kl.mass[0] - 0.4) <= 1e-14, "one pair, KL, fixed target: mass");
    check(std::abs(kl.cost - (0.25 * 0.4 + lambda * (0.4 * std::log(0.4 / 0.7) - 0.4 + 0.7))) <= 1e-13 * (1 + lambda),
          "one pair, KL, fixed target: cost");
    verify(P, Penalty::kullback_leibler, lambda, kl, "one pair, KL, fixed target", 400, INF);
    const auto l2 = solve(P, Penalty::quadratic, INF, 0, lambda);  // the source fixed: 0.7 arrives
    check(l2.size() == 1 && std::abs(l2.mass[0] - 0.7) <= 1e-14, "one pair, L2, fixed source: mass");
    check(std::abs(l2.cost - (0.25 * 0.7 + lambda / 2 * 0.09)) <= 1e-13 * (1 + lambda),
          "one pair, L2, fixed source: cost");
    verify(P, Penalty::quadratic, INF, l2, "one pair, L2, fixed source", 400, lambda);
  }

  // A penalty for each side: two prices, a fixed side, a side free of charge.
  {
    const std::size_t shapes[][2] = {{1, 7}, {6, 1}, {40, 55}, {900, 700}, {5000, 5600}};
    const double pairs[][2] = {{0.3, 4.0},  {2.0, 0.02}, {0.5, INF}, {INF, 0.5}, {0.02, INF},
                               {INF, 30.0}, {0.0, 0.7},  {0.7, 0.0}, {0.0, INF}, {INF, 0.0}};
    for (int dim : {1, 2, 3})
      for (double p : {2.0, 1.0})
        for (const auto& size : shapes) {
          if (size[0] > 1000 && (dim == 3 || p == 1.0)) continue;
          for (const auto& pair : pairs)
            for (int k = 0; k < 2; ++k) {
              Problem P = cloud(gen, dim, p, size[0], size[1], (int)(size[0] + size[1]) % 3);
              if (size[0] == 40) P.a[3] = P.a[17] = P.b[5] = 0;  // points without mass, on a fixed side too
              const std::string name = std::string(names[k]) + " sides d" + std::to_string(dim) + " p" +
                                       std::to_string(p) + " " + std::to_string(size[0]) + "x" +
                                       std::to_string(size[1]) + " " + std::to_string(pair[0]) + " " +
                                       std::to_string(pair[1]);
              const auto plan = solve(P, kinds[k], pair[0], 0, pair[1]);
              verify(P, kinds[k], pair[0], plan, name, 400, pair[1]);
              if (size[0] != 900) continue;
              // The same plan with the clouds and their penalties exchanged.
              Problem Q = P;
              Q.x.swap(Q.y);
              Q.a.swap(Q.b);
              const auto back = solve(Q, kinds[k], pair[1], 0, pair[0]);
              check(std::abs(back.cost - plan.cost) <= 1e-10 * plan.cost, name + ": exchanged sides");
            }
        }
    // The same penalty given twice is the penalty of both sides.
    const Problem P = cloud(gen, 2, 2, 300, 260, 0);
    for (int k = 0; k < 2; ++k)
      check(solve(P, kinds[k], 0.4, 0, 0.4).cost == solve(P, kinds[k], 0.4).cost, "a pair of equal penalties");
  }

  // Clouds of every size, dimension and cost, checked against the optimality conditions.
  const std::size_t sizes[][2] = {{1, 1}, {1, 9}, {9, 1}, {2, 3}, {37, 61}, {400, 300}, {2600, 2900}};
  for (int dim : {1, 2, 3, 4})
    for (double p : {2.0, 1.0, 1.5})
      for (const auto& size : sizes) {
        if (size[0] > 1000 && (dim == 4 || p == 1.5)) continue;
        for (double lambda : {0.01, 1.0, 100.0})
          for (int k = 0; k < 2; ++k) {
            const Problem P = cloud(gen, dim, p, size[0], size[1], (int)(size[0] + size[1]) % 3);
            const std::string name = std::string(names[k]) + " d" + std::to_string(dim) + " p" + std::to_string(p) +
                                     " " + std::to_string(size[0]) + "x" + std::to_string(size[1]) + " " +
                                     std::to_string(lambda);
            verify(P, kinds[k], lambda, solve(P, kinds[k], lambda), name);
          }
      }

  // Larger clouds: the starts from a predicted plan (the grid, the shift, the small problems).
  for (int shape : {0, 1, 2})
    for (double p : {2.0, 1.0})
      for (double lambda : {0.02, 5.0})
        for (int k = 0; k < 2; ++k) {
          const Problem P = cloud(gen, 2, p, 24000, 26000, shape);
          const std::string name = std::string(names[k]) + " large, shape " + std::to_string(shape) + " p" +
                                   std::to_string(p) + " " + std::to_string(lambda);
          const auto plan = solve(P, kinds[k], lambda);
          verify(P, kinds[k], lambda, plan, name, 60);
          if (shape == 1 && p == 2) {
            // The same plan with the clouds exchanged, and on one thread.
            Problem Q = P;
            Q.x.swap(Q.y);
            Q.a.swap(Q.b);
            const auto back = solve(Q, kinds[k], lambda), one = solve(P, kinds[k], lambda, 1);
            check(std::abs(back.cost - plan.cost) <= 1e-10 * plan.cost, name + ": exchanged clouds");
            check(std::abs(one.cost - plan.cost) <= 1e-10 * plan.cost, name + ": one thread");
            check(one.stats.threads == 1, name + ": thread count");
          }
        }

  // A heavy penalty on equal totals is balanced transport; no penalty ships nothing.
  {
    Problem P = cloud(gen, 2, 2, 500, 700, 0);
    double ta = 0, tb = 0;
    for (double v : P.a) ta += v;
    for (double v : P.b) tb += v;
    for (double& v : P.b) v *= ta / tb;
    const auto balanced = deblais::solve<2>({P.x.data(), P.n1(), P.a.data()}, {P.y.data(), P.n2(), P.b.data()});
    for (int k = 0; k < 2; ++k) {
      const auto heavy = solve(P, kinds[k], 1e7);
      verify(P, kinds[k], 1e7, heavy, std::string(names[k]) + " heavy penalty");
      check(heavy.cost <= balanced.cost * (1 + 1e-9) && heavy.cost >= balanced.cost * (1 - 1e-3),
            std::string(names[k]) + ": heavy penalty against balanced transport");
      const auto free = solve(P, kinds[k], 0.0);
      check(
          free.status == deblais::Status::optimal && free.size() == 0 && free.cost == 0 && free.transported_mass == 0.0,
          std::string(names[k]) + ": zero penalty");
    }
  }

  // Points without mass: left out by the Kullback-Leibler penalty, at work under the quadratic one.
  for (int k = 0; k < 2; ++k) {
    Problem P = cloud(gen, 2, 2, 300, 200, 0);
    for (std::size_t i = 0; i < P.n1(); i += 3) P.a[i] = 0;
    for (std::size_t j = 1; j < P.n2(); j += 4) P.b[j] = 0;
    const auto plan = solve(P, kinds[k], 0.3);
    verify(P, kinds[k], 0.3, plan, std::string(names[k]) + " with points without mass");
    bool ships = false;
    for (std::size_t a = 0; a < plan.size(); ++a) ships = ships || P.a[plan.source[a]] == 0 || P.b[plan.target[a]] == 0;
    check(ships == (kinds[k] == Penalty::quadratic), std::string(names[k]) + ": shipments of points without mass");
  }
  {
    // A side without mass: nothing ships, the other side pays for all it has.
    Problem P = cloud(gen, 2, 2, 5, 4, 0);
    double tb = 0;
    for (double& v : P.a) v = 0;
    for (double v : P.b) tb += v;
    const auto kl = solve(P, Penalty::kullback_leibler, 2.0);
    check(kl.status == deblais::Status::optimal && kl.size() == 0 && std::abs(kl.cost - 2.0 * tb) <= 1e-15,
          "KL: a side without mass");
    double squares = 0;
    for (double v : P.b) squares += v * v;
    const auto l2 = solve(P, Penalty::quadratic, 1e-3);
    verify(P, Penalty::quadratic, 1e-3, l2, "L2: a side without mass");
    check(l2.cost <= 1e-3 / 2 * squares, "L2: a side without mass ships when it pays");
  }

  {
    // A fixed side without mass receives nothing; a fixed side with mass needs mass to take from.
    Problem P = cloud(gen, 2, 2, 5, 4, 0);
    double squares = 0, total = 0;
    for (double v : P.a) {
      squares += v * v;
      total += v;
    }
    Problem Q = P;
    for (double& v : Q.b) v = 0;
    const auto l2 = solve(Q, Penalty::quadratic, 3.0, 0, INF);
    verify(Q, Penalty::quadratic, 3.0, l2, "L2: a fixed side without mass", 400, INF);
    check(l2.size() == 0 && std::abs(l2.cost - 1.5 * squares) <= 1e-15, "L2: cost of a fixed side without mass");
    const auto kl = solve(Q, Penalty::kullback_leibler, 3.0, 0, INF);
    check(kl.size() == 0 && std::abs(kl.cost - 3.0 * total) <= 1e-15, "KL: cost of a fixed side without mass");
    Q = P;
    for (double& v : Q.a) v = 0;
    check(rejects([&] { solve(Q, Penalty::kullback_leibler, 3.0, 0, INF); }), "KL: fixed masses with nothing to take");
  }

  // Degenerate clouds: one place, one line, twins.
  for (int k = 0; k < 2; ++k)
    for (int shape : {0, 1, 2}) {
      Problem P = cloud(gen, 2, 2, 150, 130, 0);
      for (std::size_t i = 0; i < P.n1(); ++i) {
        if (shape == 0) P.x[2 * i] = P.x[2 * i + 1] = 0.25;
        if (shape == 1) P.x[2 * i + 1] = 0.5;
        if (shape == 2 && i % 2) {
          P.x[2 * i] = P.x[2 * i - 2];
          P.x[2 * i + 1] = P.x[2 * i - 1];
        }
      }
      for (std::size_t j = 0; j < P.n2(); ++j) {
        if (shape == 0) P.y[2 * j] = P.y[2 * j + 1] = 0.25;
        if (shape == 1) P.y[2 * j + 1] = 0.5;
        if (shape == 2 && j < P.n1()) {
          P.y[2 * j] = P.x[2 * j];
          P.y[2 * j + 1] = P.x[2 * j + 1];
        }
      }
      for (double lambda : {0.05, 3.0})
        verify(P, kinds[k], lambda, solve(P, kinds[k], lambda),
               std::string(names[k]) + " degenerate " + std::to_string(shape) + " " + std::to_string(lambda));
    }

  // What the smooth penalties do not take.
  {
    const Problem P = cloud(gen, 2, 2, 6, 5, 0);
    const deblais::Cloud source{P.x.data(), P.n1(), P.a.data()}, target{P.y.data(), P.n2(), P.b.data()};
    for (Penalty kind : kinds) {
      deblais::Options o;
      o.penalty = kind;
      o.unbalanced = 1;
      o.transported_mass = 0.1;
      check(rejects([&] { deblais::solve<2>(source, target, o); }), "amount with a smooth penalty accepted");
      o.transported_mass.reset();
      o.unbalanced = -1;
      check(rejects([&] { deblais::solve<2>(source, target, o); }), "negative smooth penalty accepted");
      o.unbalanced = std::numeric_limits<double>::infinity();
      check(rejects([&] { deblais::solve<2>(source, target, o); }), "infinite smooth penalty accepted");
      check(rejects([&] { solve(P, kind, INF, 0, INF); }), "two fixed sides accepted");
      o.unbalanced = 1;
      o.unbalanced_target = std::numeric_limits<double>::quiet_NaN();
      check(rejects([&] { deblais::solve<2>(source, target, o); }), "NaN target penalty accepted");
      o.unbalanced_target = -2;
      check(rejects([&] { deblais::solve<2>(source, target, o); }), "negative target penalty accepted");
      o.unbalanced.reset();
      o.unbalanced_target = 2;
      check(rejects([&] { deblais::solve<2>(source, target, o); }), "target penalty alone accepted");
      o.unbalanced = 1;
      o.penalty = Penalty::total_variation;
      // The total variation takes a penalty for each side as well (test_sided_penalty.cpp).
      check(deblais::solve<2>(source, target, o).status == deblais::Status::optimal,
            "two total variation penalties refused");
      o.penalty = kind;
      o.unbalanced_target.reset();
      o.flows = deblais::Flows::integer;
      check(rejects([&] { deblais::solve<2>(source, target, o); }), "integer flows with a smooth penalty accepted");
      o.flows = deblais::Flows::automatic;
      o.method = deblais::Method::multiscale;
      check(rejects([&] { deblais::solve<2>(source, target, o); }), "a method with a smooth penalty accepted");
      o.method = deblais::Method::automatic;
      std::vector<double> bad = P.a;
      bad[2] = -1;
      check(rejects([&] { deblais::solve<2>({P.x.data(), P.n1(), bad.data()}, target, o); }), "negative mass accepted");
      bad[2] = std::numeric_limits<double>::quiet_NaN();
      check(rejects([&] { deblais::solve<2>({P.x.data(), P.n1(), bad.data()}, target, o); }), "NaN mass accepted");
      check(rejects([&] { deblais::solve<2>({P.x.data(), 0, nullptr}, target, o); }), "empty cloud accepted");
      // Without masses each side is the uniform probability, as elsewhere; the penalty is ignored without unbalanced.
      const auto uniform = deblais::solve<2>({P.x.data(), P.n1()}, {P.y.data(), P.n2()}, o);
      check(uniform.status == deblais::Status::optimal && *uniform.transported_mass > 0, "uniform masses");
      o.unbalanced.reset();
      const auto balanced = deblais::solve<2>({P.x.data(), P.n1()}, {P.y.data(), P.n2()}, o);
      check(!balanced.transported_mass, "penalty without unbalanced");
      // Tuning has nothing to try: the options come back as given.
      o.unbalanced = 0.5;
      const auto tuned = deblais::tune<2>(source, target, o);
      check(tuned.options.penalty == kind && tuned.trials.size() == 1 && tuned.plan.status == deblais::Status::optimal,
            "tuning with a smooth penalty");
    }
  }
  // A penalty so light for the costs that the exponentials of the potentials over it leave the
  // range of a double: the forest of the Kullback-Leibler penalty gives way to the same
  // divergence given by its function. The masses under 1e-12 of the largest count for nothing.
  for (int dim : {1, 2, 3})
    for (double p : {2.0, 1.0})
      for (int shape : {0, 1, 2})
        for (double lambda : {1e-3, 1e-4}) {
          Problem P = cloud(gen, dim, p, 150, 170, shape);
          for (double& v : P.x) v *= 3;
          for (double& v : P.y) v *= 3;
          const std::string name = "light KL d" + std::to_string(dim) + " p" + std::to_string(p) + " shape " +
                                   std::to_string(shape) + " " + std::to_string(lambda);
          verify(P, Penalty::kullback_leibler, lambda, solve(P, Penalty::kullback_leibler, lambda), name);
        }
  // The same light penalty under the distance itself, on a line and in the plane, twelve draws
  // each: on one in six or so, the forest of its law ends on sums that are not numbers, and the
  // potentials that it leaves are no start for the quadratic problems, which start over.
  for (int dim : {1, 2})
    for (int draw = 0; draw < 12; ++draw)
      for (double lambda : {1e-3, 1e-4}) {
        std::mt19937_64 own(draw);
        Problem P = cloud(own, dim, 1.0, 150, 170, 0);
        for (double& v : P.x) v *= 3;
        for (double& v : P.y) v *= 3;
        const std::string name = "light KL under the distance d" + std::to_string(dim) + " draw " +
                                 std::to_string(draw) + " " + std::to_string(lambda);
        verify(P, Penalty::kullback_leibler, lambda, solve(P, Penalty::kullback_leibler, lambda), name);
      }

  return 0;
}
