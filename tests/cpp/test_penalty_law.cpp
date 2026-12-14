// SPDX-License-Identifier: MIT OR Apache-2.0
// Unbalanced transport with a penalty given by its function and by its law of terms: the plan
// that follows the law is the one of the function alone, and a law that is not the one of the
// function changes nothing but the time.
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
using deblais::PenaltyLaw;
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

void quadratic(double r, double a, double* out, const void*) {
  out[0] = (r - a) * (r - a) / 2;
  out[1] = r - a;
  out[2] = 1;
}
void kullback(double r, double a, double* out, const void*) {
  out[0] = r > 0 ? r * std::log(r / a) - r + a : a;
  out[1] = std::log(r / a);
  out[2] = 1 / r;
}
// The power divergence whose marginal at the price q is a (1 - q / k)^k, k in the context;
// k = 1 is the divergence of Pearson, (r - a)^2 / (2 a).
void power(double r, double a, double* out, const void* context) {
  const double k = *static_cast<const int*>(context), t = r / a;
  out[0] = a * k * k / (k + 1) * std::pow(t, (k + 1) / k) - k * r + a * k / (k + 1);
  out[1] = k * (std::pow(t, 1 / k) - 1);
  out[2] = std::pow(t, 1 / k - 1) / a;
}
// Half a Kullback-Leibler divergence and half a quadratic one have no law of terms; the sum of
// their two marginals, a exp(-q) + a - q, is the law of another divergence, used as a wrong one.

struct Divergence {
  std::string name;
  PenaltyFunction function;
  int k;  // -1: Kullback-Leibler, 0: quadratic, k >= 1: power
  PenaltyLaw law(const std::vector<double>& masses) const {
    PenaltyLaw law;
    if (k < 0) {
      law.rates = {-1.0};
      law.degrees = {0};
      law.coefficients = masses;
      return law;
    }
    law.rates = {0.0};
    law.degrees = {k == 0 ? 1 : k};
    for (double a : masses) {
      if (k == 0) {
        law.coefficients.push_back(a);
        law.coefficients.push_back(-1);
        continue;
      }
      double binomial = 1;
      for (int j = 0; j <= k; ++j) {
        law.coefficients.push_back(a * binomial * std::pow(-1.0 / k, j));
        binomial = binomial * (k - j) / (j + 1);
      }
    }
    return law;
  }
};

struct Problem {
  int dim = 2;
  double p = 2;
  std::vector<double> x, y, a, b;
  std::size_t n1() const { return a.size(); }
  std::size_t n2() const { return b.size(); }
};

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

deblais::Options options(const Problem& P, const Divergence& sources, const Divergence& targets, double lambda,
                         double other, bool laws) {
  deblais::Options o;
  o.p = P.p;
  o.unbalanced = lambda;
  o.unbalanced_target = other;
  o.penalty = Penalty::custom;
  o.penalty_function = sources.function;
  o.penalty_function_target = targets.function;
  if (laws) {
    o.penalty_law = sources.law(P.a);
    o.penalty_law_target = targets.law(P.b);
  }
  return o;
}
deblais::Plan solve(const Problem& P, const deblais::Options& o) {
  return deblais::solve(P.dim, {P.x.data(), P.n1(), P.a.data()}, {P.y.data(), P.n2(), P.b.data()}, o);
}

// Two optimal plans of one problem: the same cost, the same amount shipped, the same potentials.
void same(const deblais::Plan& got, const deblais::Plan& expected, const std::string& name) {
  check(got.status == deblais::Status::optimal && expected.status == deblais::Status::optimal, name + ": status");
  check(std::abs(got.cost - expected.cost) <= 1e-10 * std::max(std::abs(expected.cost), 1e-300),
        name + ": cost " + std::to_string(got.cost / expected.cost - 1));
  // A mass shipped of a millionth of the masses (about one here) or less is read to their digits.
  check(
      std::abs(*got.transported_mass - *expected.transported_mass) <= 1e-9 * std::max(*expected.transported_mass, 1e-6),
      name + ": transported mass " + std::to_string(*got.transported_mass / *expected.transported_mass - 1));
}
}  // namespace

int main() {
  std::mt19937_64 gen(2026);
  static const int ks[] = {1, 2, 3, 4, 5};
  std::vector<Divergence> all = {{"KL", {&kullback, nullptr}, -1}, {"L2", {&quadratic, nullptr}, 0}};
  for (int k : ks) all.push_back({"power " + std::to_string(k), {&power, &ks[k - 1]}, k});
  const Divergence &KL = all[0], &L2 = all[1], &pearson = all[2], &cubic = all[4];

  // One source and one target under the Kullback-Leibler penalty: the plan is known.
  for (double lambda : {0.05, 1.0, 40.0}) {
    Problem P;
    P.dim = 1;
    P.x = {0.0};
    P.y = {0.5};
    P.a = {0.7};
    P.b = {0.4};
    const auto plan = solve(P, options(P, KL, KL, lambda, lambda, true));
    const double r = std::sqrt(0.7 * 0.4) * std::exp(-0.25 / (2 * lambda));
    check(plan.size() == 1 && std::abs(plan.mass[0] - r) <= 1e-12, "one pair, KL by its law: mass");
    check(std::abs(plan.cost - lambda * (0.7 + 0.4 - 2 * r)) <= 1e-11 * lambda, "one pair, KL by its law: cost");
  }

  // Every pair of divergences, on small clouds and on clouds that take the multiscale start:
  // the plan of the laws is the one of the functions.
  int solved = 0, followed = 0;
  for (std::size_t n : {150u, 2600u})
    for (int dim : {1, 2, 3})
      for (double p : {2.0, 1.0})
        for (double lambda : {2e-3, 0.05, 1.0, 300.0}) {
          if (n > 1000 && (p != 2 || lambda > 1)) continue;
          for (std::size_t s = 0; s < all.size(); ++s)
            for (std::size_t t = 0; t < all.size(); ++t) {
              if (n > 1000 && (s + t) % 3 != 0) continue;  // a third of the pairs on the large clouds
              const Problem P = cloud(gen, dim, p, n, n + n / 7, (int)((s + t) % 3));
              const std::string name = all[s].name + " / " + all[t].name + " d" + std::to_string(dim) + " p" +
                                       std::to_string((int)p) + " n " + std::to_string(n) + " lambda " +
                                       std::to_string(lambda);
              const auto with = solve(P, options(P, all[s], all[t], lambda, 1.7 * lambda, true));
              same(with, solve(P, options(P, all[s], all[t], lambda, 1.7 * lambda, false)), name);
              ++solved;
              followed += with.stats.penalty_law;
              if (!with.stats.penalty_law) std::cout << "law given up: " << name << '\n';
              // A plan read from the laws took one problem, and nothing after it.
              check(!with.stats.penalty_law || with.stats.local_problems == 1, name + ": problems after the law");
            }
        }
  std::cout << "laws followed: " << followed << " of " << solved << '\n';
  check(20 * followed >= 19 * solved, "the laws are seldom followed");

  // One side fixed: its law is its mass, and the other side follows its own.
  for (const Divergence* d : {&KL, &L2, &cubic}) {
    const Problem P = cloud(gen, 2, 2, 400, 470, 0);
    for (bool sources : {true, false}) {
      auto o = options(P, *d, *d, sources ? 0.3 : INF, sources ? INF : 0.3, true);
      const auto with = solve(P, o);
      o.penalty_law = o.penalty_law_target = {};
      same(with, solve(P, o), d->name + ", one side fixed");
      check(with.stats.penalty_law, d->name + ", one side fixed: law not followed");
    }
  }

  // Laws that are not the ones of the functions: the plan of the functions all the same.
  {
    const Problem P = cloud(gen, 2, 2, 500, 560, 0);
    for (double lambda : {0.02, 0.5}) {
      const auto expected = solve(P, options(P, cubic, KL, lambda, lambda, false));
      auto o = options(P, cubic, KL, lambda, lambda, true);
      o.penalty_law = L2.law(P.a);  // the law of another divergence
      auto plan = solve(P, o);
      same(plan, expected, "law of another divergence");
      check(!plan.stats.penalty_law, "law of another divergence said followed");
      o = options(P, cubic, KL, lambda, lambda, true);
      for (double& c : o.penalty_law_target.coefficients) c *= 3;  // the masses tripled
      plan = solve(P, o);
      same(plan, expected, "law of other masses");
      check(!plan.stats.penalty_law, "law of other masses said followed");
      o = options(P, cubic, KL, lambda, lambda, true);
      o.penalty_law_target.rates = {+1.0};  // a mass that grows with the price
      same(solve(P, o), expected, "law that grows");
      o = options(P, cubic, KL, lambda, lambda, true);
      o.penalty_law_target = {};  // one side only: no law at all
      plan = solve(P, o);
      same(plan, expected, "law of one side only");
      check(!plan.stats.penalty_law, "law of one side only said followed");
      // A sum of two terms on each side, of another divergence again.
      o = options(P, cubic, KL, lambda, lambda, true);
      o.penalty_law.rates = o.penalty_law_target.rates = {-1.0, 0.0};
      o.penalty_law.degrees = o.penalty_law_target.degrees = {0, 1};
      o.penalty_law.coefficients.clear();
      o.penalty_law_target.coefficients.clear();
      for (double a : P.a) o.penalty_law.coefficients.insert(o.penalty_law.coefficients.end(), {a, a, -1.0});
      for (double b : P.b)
        o.penalty_law_target.coefficients.insert(o.penalty_law_target.coefficients.end(), {b, b, -1.0});
      same(solve(P, o), expected, "law of two terms");
    }
  }

  // Points without mass, and masses of very different sizes.
  {
    Problem P = cloud(gen, 2, 2, 300, 340, 0);
    for (std::size_t i = 0; i < P.n1(); i += 7) P.a[i] = 0;
    for (std::size_t j = 0; j < P.n2(); j += 5) P.b[j] *= 1e-6;
    for (const Divergence* d : {&KL, &pearson, &cubic}) {
      const auto with = solve(P, options(P, *d, *d, 0.1, 0.2, true));
      same(with, solve(P, options(P, *d, *d, 0.1, 0.2, false)), d->name + ", points without mass");
    }
  }

  // What is not a law is refused.
  {
    const Problem P = cloud(gen, 2, 2, 60, 70, 0);
    auto o = options(P, KL, KL, 0.5, 0.5, true);
    o.penalty_law.coefficients.pop_back();
    check(rejects([&] { solve(P, o); }), "a law short of a coefficient accepted");
    o = options(P, KL, KL, 0.5, 0.5, true);
    o.penalty_law.degrees = {0, 0};
    check(rejects([&] { solve(P, o); }), "a law with a degree too many accepted");
    o = options(P, KL, KL, 0.5, 0.5, true);
    o.penalty_law.degrees = {11};
    o.penalty_law.coefficients.assign(12 * P.n1(), 0.0);
    check(rejects([&] { solve(P, o); }), "a law of degree 11 accepted");
    o = options(P, KL, KL, 0.5, 0.5, true);
    o.penalty_law.rates = {INF};
    check(rejects([&] { solve(P, o); }), "a law with an infinite rate accepted");
    o = options(P, KL, KL, 0.5, 0.5, true);
    o.penalty_law.rates.assign(9, -1.0);
    o.penalty_law.degrees.assign(9, 0);
    o.penalty_law.coefficients.assign(9 * P.n1(), 1.0);
    check(rejects([&] { solve(P, o); }), "a law of nine terms accepted");
  }
  return 0;
}
