// SPDX-License-Identifier: MIT OR Apache-2.0
// Divergences given by their law (ExpSumDivergence): the function that a law gives against the
// closed forms it must give, the laws that are refused, and plans against those of the same
// divergences given by their functions alone.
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
using deblais::ExpSumDivergence;
using deblais::Penalty;
using deblais::PenaltyFunction;
const double INF = std::numeric_limits<double>::infinity();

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

// The closed forms: value, derivative in r, derivative in a.
void kullback(double r, double a, double* out, const void*) {
  out[0] = r > 0 ? r * std::log(r / a) - r + a : a;
  out[1] = std::log(r / a);
  out[2] = 1 / r;
}
void quadratic(double r, double a, double* out, const void*) {
  out[0] = (r - a) * (r - a) / 2;
  out[1] = r - a;
  out[2] = 1;
}
// KL(r + d | a + d), d in the context.
void shifted(double r, double a, double* out, const void* context) {
  const double d = *static_cast<const double*>(context);
  out[0] = (r + d) * std::log((r + d) / (a + d)) - r + a;
  out[1] = std::log((r + d) / (a + d));
  out[2] = 1 / (r + d);
}
// The mixture of KL(. | a/2) and KL(. | a/2)/2: the price z = e^{-q} solves r = a (z + z^2) / 2.
void mixture(double r, double a, double* out, const void*) {
  const double z = 4 * (r / a) / (1 + std::sqrt(1 + 8 * r / a));
  out[0] = r > 0 ? r * std::log(z) - a / 2 * (z + z * z / 2) + 3 * a / 4 : 3 * a / 4;
  out[1] = std::log(z);
  out[2] = 2 / (a * z * (1 + 2 * z));
}

struct Problem {
  int dim = 2;
  std::vector<double> x, y, a, b;
  std::size_t n1() const { return a.size(); }
  std::size_t n2() const { return b.size(); }
};

Problem cloud(std::mt19937_64& gen, std::size_t n1, std::size_t n2) {
  std::uniform_real_distribution<double> U(0, 1);
  Problem P;
  P.x.resize(n1 * 2);
  P.y.resize(n2 * 2);
  P.a.resize(n1);
  P.b.resize(n2);
  for (double& v : P.x) v = U(gen);
  for (double& v : P.y) v = 0.2 + U(gen);
  for (double& v : P.a) v = (0.2 + U(gen)) / (double)n1;
  for (double& v : P.b) v = 1.3 * (0.2 + U(gen)) / (double)n2;
  return P;
}

deblais::Plan solve(const Problem& P, PenaltyFunction sources, PenaltyFunction targets, double lambda, double other) {
  deblais::Options o;
  o.unbalanced = lambda;
  o.unbalanced_target = other;
  o.penalty = Penalty::custom;
  o.penalty_function = sources;
  o.penalty_function_target = targets;
  return deblais::solve(2, {P.x.data(), P.n1(), P.a.data()}, {P.y.data(), P.n2(), P.b.data()}, o);
}

// Two optimal plans of one problem: the same cost and the same amount shipped.
void same(const deblais::Plan& got, const deblais::Plan& expected, const std::string& name) {
  check(got.status == deblais::Status::optimal && expected.status == deblais::Status::optimal, name + ": status");
  check(std::abs(got.cost - expected.cost) <= 1e-9 * std::abs(expected.cost),
        name + ": cost " + std::to_string(got.cost / expected.cost - 1));
  check(std::abs(*got.transported_mass - *expected.transported_mass) <= 1e-8 * *expected.transported_mass,
        name + ": transported mass " + std::to_string(*got.transported_mass / *expected.transported_mass - 1));
}
}  // namespace

int main() {
  std::mt19937_64 gen(7);
  double shift = 0.3;
  const ExpSumDivergence KL = ExpSumDivergence::kl_mixture({1}, {1}), L2{{0.0}, {1}, {1, 0}, {0, -1}},
                         shiftedKL = ExpSumDivergence::kl_mixture({2}, {1}, shift),
                         mixed = ExpSumDivergence::kl_mixture({0.5, 0.5}, {1, 2});

  // The function of the law is the closed form, its derivative in a too, and zero is its limit.
  {
    std::uniform_real_distribution<double> R(0, 3), A(0.1, 2);
    struct Case {
      const ExpSumDivergence* law;
      void (*form)(double, double, double*, const void*);
      std::string name;
    };
    for (const Case& c : {Case{&KL, &kullback, "KL"}, Case{&L2, &quadratic, "L2"},
                          Case{&shiftedKL, &shifted, "shifted KL"}, Case{&mixed, &mixture, "mixture"}}) {
      for (int i = 0; i < 2000; ++i) {
        const double a = A(gen), r = i % 5 == 0 ? a : i % 7 == 0 ? 0 : R(gen), h = 1e-6 * a;
        double got[4], want[3], up[3], down[3];
        c.law->evaluate(r, a, got);
        c.form(r, a, want, &shift);
        c.form(r, a + h, up, &shift);
        c.form(r, a - h, down, &shift);
        const double scale = std::max(1.0, std::abs(want[0]));
        check(std::abs(got[0] - want[0]) <= 1e-12 * scale, c.name + ": value at r = " + std::to_string(r));
        if (r > 0) {
          check(std::abs(got[1] - want[1]) <= 1e-12 * std::max(1.0, std::abs(want[1])), c.name + ": slope");
          check(std::abs(got[2] - want[2]) <= 1e-9 * want[2], c.name + ": curvature");
          check(std::abs(got[3] - (up[0] - down[0]) / (2 * h)) <= 1e-6, c.name + ": derivative in a");
        }
      }
    }
    double out[4];
    KL.evaluate(0, 1, out);
    check(out[0] == 1 && out[1] == -INF && out[3] == 1, "KL at zero");
    shiftedKL.evaluate(0, 1, out);
    check(std::abs(out[1] + std::log(1 + 1 / shift)) <= 1e-14, "the shifted KL leaves a point at log(1 + a / d)");
    L2.evaluate(0, 1, out);
    check(out[0] == 0.5 && out[1] == -1 && out[3] == 1, "L2 at zero");
    // A law that holds no more than 2a, a (2 - e^q): an infinite value above.
    const ExpSumDivergence capped{{1.0, 0.0}, {0, 0}, {-1, 2}, {}};
    capped.evaluate(3, 1, out);
    check(out[0] == INF, "a marginal out of the reach of its law costs an infinite value");
  }

  // Near the wall of a shifted law Newton bounced between the two ends of its bracket, 400
  // rounds, and the price it gave up on was wrong: one point of a mixture of the fuzzer, then
  // shifted KL divergences against their closed form, from the wall to the mass.
  {
    const ExpSumDivergence fuzzed =
        ExpSumDivergence::kl_mixture({0.20701647963737035, 1 - 0.20701647963737035}, {1, 4.3461763225575574}, 0.1);
    double out[4];
    fuzzed.evaluate(0.002318103897991535, 0.67752110134079779, out);
    check(std::abs(out[0] - 0.14462294392864994) <= 1e-12, "the mixture near its wall: value");
    check(std::abs(out[1] + 0.7357251927761743) <= 1e-12, "the mixture near its wall: price");
    // A bracket from 0 to 1e90 that Newton closes by a third a round, and a wall at 600 where the
    // slope underflows: bisection in the order of the doubles, and no plateau between two ends.
    const ExpSumDivergence cubic{{0.0}, {3}, {1, -1e-90, 0, -1}, {}},
        far{{-1.0, 0.0}, {0, 0}, {1, -std::exp(-600.0)}, {}};
    cubic.evaluate(0.5, 1, out);
    check(std::abs(out[1] + std::cbrt(0.5)) <= 1e-15, "a cubic law: price");
    far.evaluate(0, 1, out);
    check(std::abs(out[1] + 600) <= 1e-12, "a wall where the slope underflows");
    // A slope that overflows (no Newton step), a bracket that ends on +0 (signed zero in the order
    // of the doubles), and a wall reached after 364 doublings (the rounds count from the bracket).
    const ExpSumDivergence steep{{-1.0, -1e20}, {0, 0}, {1, 0.001}, {}},
        tiny{{0.0}, {3}, {1e-200, -1e-300, 0, -1e-200}, {}}, late{{-1.0, -1e-110, 0.0}, {0, 0, 0}, {1, 1, -0.5}, {}};
    steep.evaluate(2, 1, out);
    check(std::abs(out[1] - 6.9077552789821371e-20) <= 1e-30, "a slope that overflows");
    tiny.evaluate(2e-200, 1, out);
    check(std::abs(out[1] - 1) <= 1e-12, "a bracket that ends on a signed zero");
    late.evaluate(0, 1, out);
    check(std::abs(out[1] / (std::log(2.0) * 1e110) + 1) <= 1e-14, "a wall after hundreds of doublings");
    std::uniform_real_distribution<double> U(0, 1);
    for (double d : {1e-6, 1e-3, 0.1, 1.0}) {
      const ExpSumDivergence law = ExpSumDivergence::kl_mixture({2}, {1}, d);
      for (int i = 0; i < 50000; ++i) {
        const double a = std::pow(10.0, -5 + 8 * U(gen)), r = a * std::pow(10.0, -12 * U(gen));
        double got[4], want[3];
        law.evaluate(r, a, got);
        shifted(r, a, want, &d);
        check(std::abs(got[1] - want[1]) <= 1e-9 * std::max(1.0, std::abs(want[1])),
              "shifted KL near its wall: price at r = " + std::to_string(r) + ", a = " + std::to_string(a));
      }
    }
  }

  // What is not a law is refused.
  check(rejects([] { ExpSumDivergence{{-1.0}, {0}, {2}, {}}.check(); }), "S(0) = 2 accepted");
  check(rejects([] { ExpSumDivergence{{-1.0, 0.0}, {0, 0}, {1, 0}, {0, 1}}.check(); }), "F(0) = 1 accepted");
  check(rejects([] { ExpSumDivergence{{1.0}, {0}, {1}, {}}.check(); }), "a growing marginal accepted");
  check(rejects([] { ExpSumDivergence{{-1.0, -1.0}, {0, 0}, {0.5, 0.5}, {}}.check(); }), "a rate twice accepted");
  check(rejects([] {
          ExpSumDivergence{{-1.0}, {11}, std::vector<double>(12, 0.0), {}}.check();
        }),
        "degree 11 accepted");
  check(rejects([] { ExpSumDivergence{{-1.0}, {0}, {1, 0}, {}}.check(); }), "a coefficient too many accepted");
  check(rejects([] { ExpSumDivergence{{-1.0}, {0}, {INFINITY}, {}}.check(); }), "an infinite coefficient accepted");
  check(rejects([] { ExpSumDivergence::kl_mixture({1, 1}, {1}); }), "a share without its rate accepted");
  check(rejects([] { ExpSumDivergence::kl_mixture({-1}, {1}); }), "a negative share accepted");
  check(rejects([] { ExpSumDivergence::kl_mixture({1}, {0}); }), "a rate zero accepted");
  check(rejects([] { ExpSumDivergence::kl_mixture({1}, {1}, -1); }), "a negative shift accepted");
  check(rejects([] {
          ExpSumDivergence::kl_mixture(std::vector<double>(8, 1), {1, 2, 3, 4, 5, 6, 7, 8}, 1);
        }),
        "8 rates and a shift accepted");
  check(ExpSumDivergence::kl_mixture({1, 3}, {2, 2}).rates.size() == 1, "two equal rates are one");

  // Plans: the law against the function alone.
  const Problem P = cloud(gen, 60, 70);
  const PenaltyFunction kl{&kullback, nullptr}, l2{&quadratic, nullptr}, sh{&shifted, &shift}, mix{&mixture, nullptr};
  for (double lambda : {0.05, 0.5}) {
    const std::string at = " at " + std::to_string(lambda);
    const auto law = solve(P, KL.function(), KL.function(), lambda, lambda);
    check(law.stats.penalty_law, "KL" + at + ": the simplex follows the law");
    same(law, solve(P, kl, kl, lambda, lambda), "KL" + at);
    same(solve(P, L2.function(), L2.function(), lambda, lambda), solve(P, l2, l2, lambda, lambda), "L2" + at);
    same(solve(P, shiftedKL.function(), shiftedKL.function(), lambda, lambda), solve(P, sh, sh, lambda, lambda),
         "shifted KL" + at);
    same(solve(P, mixed.function(), mixed.function(), lambda, lambda), solve(P, mix, mix, lambda, lambda),
         "mixture" + at);
    same(solve(P, mixed.function(), kl, lambda, 2 * lambda), solve(P, mix, kl, lambda, 2 * lambda),
         "mixture and KL" + at);
    same(solve(P, mixed.function(), kl, lambda, INF), solve(P, mix, kl, lambda, INF), "mixture, fixed targets" + at);
  }
  return 0;
}
