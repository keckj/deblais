// SPDX-License-Identifier: MIT OR Apache-2.0
// Unbalanced transport with a penalty given by its function: every plan is checked against the
// optimality conditions, without the solver, and against the penalties that the library has.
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
using deblais::PenaltyFunction;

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

const double INF = std::numeric_limits<double>::infinity();

// The divergences: value, slope and curvature at (r, a).
void quadratic(double r, double a, double* out, const void*) {
  out[0] = (r - a) * (r - a) / 2;
  out[1] = r - a;
  out[2] = 1;
}
void kullback(double r, double a, double* out, const void*) {
  out[0] = r * std::log(r / a) - r + a;
  out[1] = std::log(r / a);
  out[2] = 1 / r;
}
// Squared Hellinger distance, 2 (sqrt r - sqrt a)^2: an infinite slope at zero, a slope below 2.
void hellinger(double r, double a, double* out, const void*) {
  const double q = std::sqrt(r) - std::sqrt(a);
  out[0] = 2 * q * q;
  out[1] = 2 * (1 - std::sqrt(a / r));
  out[2] = std::sqrt(a / r) / r;
}
// Reverse Kullback-Leibler divergence, a log(a / r) + r - a: a slope below 1, an infinite value at zero.
void reversed(double r, double a, double* out, const void*) {
  out[0] = a * std::log(a / r) + r - a;
  out[1] = 1 - a / r;
  out[2] = a / (r * r);
}
// Not a divergence: a slope that is positive under the mass of the point, on a function that
// is concave.
void concave(double r, double a, double* out, const void*) {
  out[0] = -(r - a) * (r - a);
  out[1] = -2 * (r - a);
  out[2] = -2;
}
// Power divergence a phi(r / a), phi(s) = (s^q - q (s - 1) - 1) / (q (q - 1)), with the power q
// in the context: a finite slope at zero for q > 1 (the points can give up all their mass).
void power(double r, double a, double* out, const void* context) {
  const double q = *static_cast<const double*>(context), s = r / a;
  out[0] = a * (std::pow(s, q) - q * (s - 1) - 1) / (q * (q - 1));
  out[1] = (std::pow(s, q - 1) - 1) / (q - 1);
  out[2] = std::pow(s, q - 2) / a;
}
// The quadratic penalty with a curvature that is wrong by a factor: the plan must not change.
void careless(double r, double a, double* out, const void*) {
  out[0] = (r - a) * (r - a) / 2;
  out[1] = r - a;
  out[2] = 3;
}
// A slope that is never positive: no marginal is the best one.
void falling(double r, double, double* out, const void*) {
  out[0] = -r;
  out[1] = -1;
  out[2] = 0;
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

deblais::Options options(const Problem& P, PenaltyFunction sources, double lambda, double targets = -1,
                         PenaltyFunction other = {}) {
  deblais::Options o;
  o.p = P.p;
  o.unbalanced = lambda;
  if (targets >= 0) o.unbalanced_target = targets;
  o.penalty = Penalty::custom;
  o.penalty_function = sources;
  o.penalty_function_target = other;
  return o;
}
deblais::Plan solve(const Problem& P, const deblais::Options& o) {
  return deblais::solve(P.dim, {P.x.data(), P.n1(), P.a.data()}, {P.y.data(), P.n2(), P.b.data()}, o);
}

// The optimality conditions of a plan, which are enough for a convex problem: feasible
// potentials, tight on the arcs, and on each point the marginal that the potential asks for,
// where the slope of the penalty is opposite to the potential. The cost is the one of the arcs
// plus the penalties of the marginals.
void verify(const Problem& P, const deblais::Options& o, const deblais::Plan& plan, const std::string& name) {
  const std::size_t n1 = P.n1(), n2 = P.n2();
  const double weight[2] = {*o.unbalanced, o.unbalanced_target.value_or(*o.unbalanced)};
  const PenaltyFunction function[2] = {
      o.penalty_function, o.penalty_function_target.evaluate ? o.penalty_function_target : o.penalty_function};
  check(plan.status == deblais::Status::optimal, name + ": not optimal");
  check(plan.transported_mass.has_value() && !plan.potential_mass, name + ": metadata");
  check(plan.potential_source.size() == n1 && plan.potential_target.size() == n2, name + ": potentials");
  double scale = 0;
  for (std::size_t i = 0; i < n1; i += std::max<std::size_t>(1, n1 / 50))
    for (std::size_t j = 0; j < n2; j += std::max<std::size_t>(1, n2 / 50)) scale = std::max(scale, P.cost(i, j));
  double most = 0;
  for (double v : P.a) most = std::max(most, v);
  for (double v : P.b) most = std::max(most, v);
  const double tight = 1e-9 * std::max(scale, 1e-300);
  const auto& f = plan.potential_source;
  const auto& g = plan.potential_target;
  const std::size_t every = std::max<std::size_t>(1, n1 / 400);
  for (std::size_t i = 0; i < n1; i += every)
    for (std::size_t j = 0; j < n2; ++j)
      check(f[i] + g[j] <= P.cost(i, j) + tight, name + ": potentials above the cost");
  std::vector<double> held[2] = {std::vector<double>(n1, 0.0), std::vector<double>(n2, 0.0)};
  long double primal = 0, shipped = 0;
  for (std::size_t k = 0; k < plan.size(); ++k) {
    const std::size_t i = (std::size_t)plan.source[k], j = (std::size_t)plan.target[k];
    check(i < n1 && j < n2 && plan.mass[k] > 0, name + ": arcs");
    check(k == 0 || plan.source[k - 1] < plan.source[k] ||
              (plan.source[k - 1] == plan.source[k] && plan.target[k - 1] < plan.target[k]),
          name + ": arcs out of order");
    check(std::abs(f[i] + g[j] - P.cost(i, j)) <= tight, name + ": arc not tight");
    held[0][i] += plan.mass[k];
    held[1][j] += plan.mass[k];
    primal += (long double)plan.mass[k] * P.cost(i, j);
    shipped += plan.mass[k];
  }
  for (int s = 0; s < 2; ++s) {
    const std::vector<double>& mass = s ? P.b : P.a;
    const std::vector<double>& potential = s ? g : f;
    for (std::size_t u = 0; u < mass.size(); ++u) {
      const double r = held[s][u], m = mass[u], lambda = weight[s];
      const std::string where = name + (s ? ": target " : ": source ") + std::to_string(u);
      if (lambda == INF) {  // a fixed marginal
        check(std::abs(r - m) <= 1e-9 * std::max(m, 1e-300), where + ": fixed marginal");
        continue;
      }
      if (m == 0) {  // a point without mass takes no part, unless D(r | 0) is finite
        double at0[3];
        function[s].evaluate(1, 0, at0, function[s].context);
        if (!std::isfinite(at0[0])) {
          check(r == 0, where + ": mass from a point that has none");
          continue;
        }
      }
      if (lambda == 0) {  // a marginal free of charge takes what comes at a potential that is not negative
        check(potential[u] >= -tight, where + ": free marginal");
        continue;
      }
      // The marginal that the potential asks for is the one where the slope of the penalty is
      // -potential / lambda. The slope grows with the marginal: it is at most that just below
      // the marginal of the plan and at least that just above, which needs no inverse function.
      double at[3];
      const double y = -potential[u] / lambda, loose = (tight + 1e-12 * std::abs(potential[u])) / lambda;
      const double close = 1e-8 * most + 1e-7 * r;
      function[s].evaluate(r + close, m, at, function[s].context);
      check(at[1] >= y - loose, where + ": the potential asks for more than the marginal");
      if (r > close) {
        function[s].evaluate(r - close, m, at, function[s].context);
        check(at[1] <= y + loose, where + ": the potential asks for less than the marginal");
      }
      // The value at zero is the limit of the values nearby.
      function[s].evaluate(r > 0 ? r : 1e-200 * m, m, at, function[s].context);
      primal += (long double)lambda * at[0];
    }
  }
  const double size = std::max<double>(std::abs((double)primal), 1e-300);
  check(std::abs(plan.cost - (double)primal) <= 1e-9 * size, name + ": cost");
  check(std::abs(*plan.transported_mass - (double)shipped) <= 1e-12 * std::max<double>((double)shipped, 1e-300),
        name + ": transported mass");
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

// Two optimal plans of one problem: the same cost and the same amount shipped. A penalty given
// by its function counts for nothing the masses under a millionth of a millionth of the largest
// one: where every flow is that small, the plans differ by as much per point.
void same(const deblais::Plan& got, const deblais::Plan& expected, const std::string& name, double least = 0) {
  check(got.status == deblais::Status::optimal && expected.status == deblais::Status::optimal, name + ": status");
  check(std::abs(got.cost - expected.cost) <= 1e-10 * std::max(std::abs(expected.cost), 1e-300), name + ": cost");
  check(std::abs(*got.transported_mass - *expected.transported_mass) <= 1e-9 * *expected.transported_mass + least,
        name + ": transported mass " + std::to_string(*got.transported_mass / *expected.transported_mass - 1) + " of " +
            std::to_string(std::log10(*expected.transported_mass)));
}
}  // namespace

int main() {
  std::mt19937_64 gen(2025);
  const double cube = 3, root = 1.5;
  const PenaltyFunction L2{&quadratic, nullptr}, KL{&kullback, nullptr}, H{&hellinger, nullptr}, R{&reversed, nullptr},
      P3{&power, &cube}, P15{&power, &root}, wrong{&careless, nullptr};
  struct Named {
    const char* name;
    PenaltyFunction function;
  };
  const Named all[] = {{"L2", L2},        {"KL", KL},      {"Hellinger", H},
                       {"reverse KL", R}, {"power 3", P3}, {"power 3/2", P15}};

  // One source and one target: the plans of the Kullback-Leibler and quadratic penalties are known.
  for (double lambda : {0.05, 1.0, 40.0}) {
    Problem P;
    P.dim = 1;
    P.x = {0.0};
    P.y = {0.5};
    P.a = {0.7};
    P.b = {0.4};
    const double C = 0.25;
    const auto kl = solve(P, options(P, KL, lambda));
    const double r = std::sqrt(0.7 * 0.4) * std::exp(-C / (2 * lambda));
    check(kl.size() == 1 && std::abs(kl.mass[0] - r) <= 1e-12, "one pair, KL: mass");
    check(std::abs(kl.cost - lambda * (0.7 + 0.4 - 2 * r)) <= 1e-11 * lambda, "one pair, KL: cost");
    const auto l2 = solve(P, options(P, L2, lambda));
    const double s = std::max(0.55 - C / (2 * lambda), 0.0);
    check((s > 0 ? l2.size() == 1 && std::abs(l2.mass[0] - s) <= 1e-13 : l2.size() == 0), "one pair, L2: mass");
    for (const Named& d : all)
      verify(P, options(P, d.function, lambda), solve(P, options(P, d.function, lambda)),
             std::string("one pair, ") + d.name);
  }

  // The penalties that the library has, given by their functions: the same plans.
  for (int dim : {1, 2, 3})
    for (double p : {2.0, 1.0})
      for (int shape : {0, 1, 2})
        for (double lambda : {1e-3, 0.05, 1.0, 300.0}) {
          const Problem P = cloud(gen, dim, p, 150, 170, shape);
          const std::string name = "d" + std::to_string(dim) + " p" + std::to_string((int)p) + " shape " +
                                   std::to_string(shape) + " lambda " + std::to_string(lambda);
          for (int k = 0; k < 2; ++k) {
            deblais::Options o = options(P, k ? L2 : KL, lambda);
            const auto got = solve(P, o);
            verify(P, o, got, name + (k ? " L2" : " KL"));
            deblais::Options known = o;
            known.penalty = k ? Penalty::quadratic : Penalty::kullback_leibler;
            // Under the quadratic penalty a point without mass creates some; the masses here are positive.
            const double largest =
                std::max(*std::max_element(P.a.begin(), P.a.end()), *std::max_element(P.b.begin(), P.b.end()));
            same(got, solve(P, known), name + (k ? " L2 against the library" : " KL against the library"),
                 1e-12 * largest * (double)(P.n1() + P.n2()));
            // The first quadratic problem is the problem itself: its forest ships the masses asked for.
            if (k)
              check(got.stats.local_problems == 1, name + ": the quadratic penalty takes one quadratic problem, not " +
                                                       std::to_string(got.stats.local_problems));
          }
          deblais::Options o = options(P, wrong, lambda);
          deblais::Options known = o;
          known.penalty = Penalty::quadratic;
          same(solve(P, o), solve(P, known), name + " L2 with a wrong curvature");
        }

  // Other divergences, on clouds of several shapes, sizes and costs.
  for (const Named& d : all)
    for (int dim : {1, 2, 3})
      for (double p : {2.0, 1.0, 1.5})
        for (int shape : {0, 1, 2})
          for (double lambda : {1e-3, 0.05, 1.0, 300.0}) {
            const std::size_t n1 = shape == 1 ? 90 : 200, n2 = shape == 1 ? 260 : 170;
            const Problem P = cloud(gen, dim, p, n1, n2, shape);
            const deblais::Options o = options(P, d.function, lambda);
            verify(P, o, solve(P, o),
                   std::string(d.name) + " d" + std::to_string(dim) + " p" + std::to_string(p) + " shape " +
                       std::to_string(shape) + " lambda " + std::to_string(lambda));
          }

  // A penalty for each side, each with its weight; a fixed side, a free one, and points without mass.
  for (int dim : {1, 2}) {
    Problem P = cloud(gen, dim, 2, 300, 260, 2);
    for (std::size_t i = 0; i < P.n1(); i += 7) P.a[i] = 0;
    for (std::size_t j = 3; j < P.n2(); j += 11) P.b[j] = 0;
    const std::string name = "sides, d" + std::to_string(dim);
    for (const Named& d : all) {
      deblais::Options o = options(P, d.function, 0.3, 0.02, H);
      verify(P, o, solve(P, o), name + ": " + d.name + " against Hellinger");
      o = options(P, d.function, 0.3, INF);
      verify(P, o, solve(P, o), name + ": " + d.name + " with the targets fixed");
      o = options(P, d.function, INF, 0.3);
      verify(P, o, solve(P, o), name + ": " + d.name + " with the sources fixed");
      o = options(P, d.function, 0.3, 0.0);
      verify(P, o, solve(P, o), name + ": " + d.name + " with the targets free");
      o = options(P, d.function, 0.0, 0.3);
      verify(P, o, solve(P, o), name + ": " + d.name + " with the sources free");
      o = options(P, d.function, 0.0, 0.0);
      const auto none = solve(P, o);
      check(none.size() == 0 && none.cost == 0, name + ": both sides free");
    }
  }

  // A larger problem, where the loops run on several threads: the same plan on one thread.
  for (const Named& d : all) {
    const Problem P = cloud(gen, 2, 2, 12000, 11000, 2);
    deblais::Options o = options(P, d.function, 0.05);
    const auto many = solve(P, o);
    verify(P, o, many, std::string("large, ") + d.name);
    o.threads = 1;
    same(solve(P, o), many, std::string("large, one thread, ") + d.name);
  }

  // A side without mass: nothing is shipped, and the other side pays for all of its masses;
  // unless the divergence is finite at a point without mass, as Hellinger, 2 r there: a little
  // mass shipped there is then worth it, as its slope at the sources is infinite at zero.
  {
    Problem P = cloud(gen, 2, 2, 30, 20, 0);
    std::fill(P.b.begin(), P.b.end(), 0.0);
    long double total = 0;
    for (double v : P.a) total += v;
    const auto kl = solve(P, options(P, KL, 0.5));
    check(kl.size() == 0 && std::abs(kl.cost - 0.5 * (double)total) <= 1e-12, "no target mass, KL");
    const auto ho = options(P, H, 0.5);
    const auto hel = solve(P, ho);
    check(hel.size() > 0 && hel.cost < 2 * 0.5 * (double)total, "no target mass, Hellinger");
    verify(P, ho, hel, "no target mass, Hellinger");
    const auto pw = solve(P, options(P, P3, 0.5));
    check(pw.size() == 0 && std::abs(pw.cost - 0.5 * (double)total / 3) <= 1e-12, "no target mass, power 3");
    check(rejects([&] { solve(P, options(P, KL, INF, 0.5)); }), "fixed masses with nothing to ship them to");
  }

  // Invalid inputs.
  {
    const Problem P = cloud(gen, 2, 2, 20, 20, 0);
    deblais::Options o = options(P, PenaltyFunction{}, 0.5);
    check(rejects([&] { solve(P, o); }), "a custom penalty without its function accepted");
    o = options(P, PenaltyFunction{&falling, nullptr}, 0.5);
    check(rejects([&] { solve(P, o); }), "a penalty whose slope is never positive accepted");
    o = options(P, PenaltyFunction{&concave, nullptr}, 0.5);
    check(rejects([&] { solve(P, o); }), "a concave penalty accepted");
    o = options(P, KL, 0.5);
    o.flows = deblais::Flows::integer;
    check(rejects([&] { solve(P, o); }), "integer flows with a custom penalty accepted");
    o.flows = deblais::Flows::automatic;
    o.method = deblais::Method::multiscale;
    check(rejects([&] { solve(P, o); }), "a method with a custom penalty accepted");
    o.method = deblais::Method::automatic;
    o.unbalanced = -1.0;
    check(rejects([&] { solve(P, o); }), "a negative weight accepted");
    o = options(P, KL, INF, INF);
    check(rejects([&] { solve(P, o); }), "both sides fixed accepted");
    // Tuning has nothing to try: the options come back as given.
    o = options(P, H, 0.5);
    const auto tuned = deblais::tune<2>({P.x.data(), P.n1(), P.a.data()}, {P.y.data(), P.n2(), P.b.data()}, o);
    check(tuned.options.penalty == Penalty::custom && tuned.trials.size() == 1 &&
              tuned.plan.status == deblais::Status::optimal,
          "tuning with a custom penalty");
  }
  return 0;
}
