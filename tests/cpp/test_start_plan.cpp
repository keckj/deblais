// SPDX-License-Identifier: MIT OR Apache-2.0
// A plan to start from (Options::start_source, Options::start_target): the plan that a solve
// gives from the support of another one is the one it gives alone, under every penalty that
// reads it, for clouds and for a matrix; arcs to points without mass are left out, and what
// is not a plan of the problem is refused, as a start given to the total variation is.
#include <deblais/deblais.hpp>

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
using deblais::ExpSumDivergence;
using deblais::Penalty;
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

void kullback(double r, double a, double* out, const void*) {
  out[0] = r > 0 ? r * std::log(r / a) - r + a : a;
  out[1] = std::log(r / a);
  out[2] = 1 / r;
}

struct Problem {
  std::vector<double> x, y, a, b;
  deblais::Cloud source() const { return {x.data(), a.size(), a.data()}; }
  deblais::Cloud target() const { return {y.data(), b.size(), b.data()}; }
};

Problem cloud(std::mt19937_64& gen, std::size_t n1, std::size_t n2, double apart) {
  std::uniform_real_distribution<double> U(0, 1);
  Problem P;
  P.x.resize(n1 * 2);
  P.y.resize(n2 * 2);
  P.a.resize(n1);
  P.b.resize(n2);
  for (double& v : P.x) v = U(gen);
  for (double& v : P.y) v = apart + U(gen);
  for (double& v : P.a) v = (0.2 + U(gen)) / (double)n1;
  for (double& v : P.b) v = 1.3 * (0.2 + U(gen)) / (double)n2;
  return P;
}

// Two optimal plans of one problem: the same cost and the same amount shipped.
void same(const deblais::Plan& got, const deblais::Plan& expected, const std::string& name) {
  check(got.status == deblais::Status::optimal && expected.status == deblais::Status::optimal, name + ": status");
  check(std::abs(got.cost - expected.cost) <= 1e-9 * std::abs(expected.cost),
        name + ": cost " + std::to_string(got.cost / expected.cost - 1));
  check(std::abs(*got.transported_mass - *expected.transported_mass) <= 1e-8 * *expected.transported_mass,
        name + ": transported mass " + std::to_string(*got.transported_mass / *expected.transported_mass - 1));
}

void startFrom(deblais::Options& o, const deblais::Plan& plan) {
  o.start_source = plan.source;
  o.start_target = plan.target;
}
}  // namespace

int main() {
  std::mt19937_64 gen(11);
  const ExpSumDivergence mixed = ExpSumDivergence::kl_mixture({0.9, 0.1}, {1, 10});
  const deblais::PenaltyFunction kl{&kullback, nullptr};
  struct Case {
    std::string name;
    Penalty penalty;
    deblais::PenaltyFunction function;
    double target;  // the weight of the targets over that of the sources
  };
  const std::vector<Case> cases = {
      {"KL", Penalty::kullback_leibler, {}, 1},
      {"L2", Penalty::quadratic, {}, 1},
      {"KL mixture", Penalty::custom, mixed.function(), 1},
      {"KL function", Penalty::custom, kl, 1},
      {"KL, fixed targets", Penalty::kullback_leibler, {}, INF},
      {"KL mixture, fixed targets", Penalty::custom, mixed.function(), INF},
  };
  const auto options = [](const Case& c, double lambda) {
    deblais::Options o;
    o.unbalanced = lambda;
    o.unbalanced_target = c.target * lambda;
    o.penalty = c.penalty;
    o.penalty_function = c.function;
    return o;
  };

  // From the plan of another weight, and from that of masses that moved a little.
  for (const double apart : {0.05, 0.4}) {
    const Problem P = cloud(gen, 700, 600, apart);
    Problem moved = P;
    std::uniform_real_distribution<double> wobble(0.97, 1.03);
    for (double& v : moved.a) v *= wobble(gen);
    for (const Case& c : cases)
      for (const double lambda : {0.02, 0.3}) {
        const std::string name = c.name + " at " + std::to_string(lambda) + ", apart " + std::to_string(apart);
        const deblais::Plan before = deblais::solve<2>(P.source(), P.target(), options(c, lambda));
        deblais::Options o = options(c, 1.05 * lambda);
        const deblais::Plan alone = deblais::solve<2>(P.source(), P.target(), o);
        startFrom(o, before);
        same(deblais::solve<2>(P.source(), P.target(), o), alone, name + ", another weight");
        deblais::Options w = options(c, lambda);
        startFrom(w, before);
        same(deblais::solve<2>(moved.source(), moved.target(), w),
             deblais::solve<2>(moved.source(), moved.target(), options(c, lambda)), name + ", masses moved");
        startFrom(w, alone);
        same(deblais::solve<2>(P.source(), P.target(), w), before, name + ", from a heavier weight");
      }
  }

  // Points without mass: arcs to them are left out. A plan of crumbs, a single arc, none.
  {
    Problem P = cloud(gen, 300, 250, 0.1);
    for (std::size_t i = 0; i < P.a.size(); i += 7) P.a[i] = 0;
    const deblais::Plan alone = deblais::solve<2>(P.source(), P.target(), options(cases[2], 0.1));
    deblais::Options o = options(cases[2], 0.1);
    for (std::int32_t i = 0; i < 300; ++i) {
      o.start_source.push_back(i);
      o.start_target.push_back(i % 250);
    }
    same(deblais::solve<2>(P.source(), P.target(), o), alone, "arcs to points without mass");
    o.start_source = {3};
    o.start_target = {5};
    same(deblais::solve<2>(P.source(), P.target(), o), alone, "one arc");
    const Problem Q = cloud(gen, 300, 250, 0.1);
    const deblais::Plan near = deblais::solve<2>(Q.source(), Q.target(), options(cases[0], 0.1));
    o = options(cases[0], 0.1);
    o.start_source = {0, 0, 1, 1};  // a cycle
    o.start_target = {0, 1, 0, 1};
    same(deblais::solve<2>(Q.source(), Q.target(), o), near, "a cycle");
  }

  // Under the Kullback-Leibler penalty in the plane, from coarse_start_least nodes on, the
  // cells judge the forest of the plan: kept, or given up for their own prediction.
  {
    namespace forest = deblais::detail::forest;
    const int least = forest::coarse_start_least, cells = forest::coarse_start_cells,
              judged_cells = forest::start_judge_cells;
    const double far = forest::start_far;
    forest::coarse_start_least = 2000;
    forest::coarse_start_cells = 64;
    forest::start_judge_cells = 32;
    const Problem P = cloud(gen, 1500, 1400, 0.1);
    const deblais::Plan before = deblais::solve<2>(P.source(), P.target(), options(cases[0], 0.05));
    for (const double step : {1.01, 1.5}) {
      deblais::Options o = options(cases[0], step * 0.05);
      const deblais::Plan alone = deblais::solve<2>(P.source(), P.target(), o);
      startFrom(o, before);
      for (const double judged : {0.0, far, INF}) {
        forest::start_far = judged;
        same(deblais::solve<2>(P.source(), P.target(), o), alone,
             "KL judged at " + std::to_string(judged) + ", weight times " + std::to_string(step));
      }
    }
    forest::coarse_start_least = least;
    forest::coarse_start_cells = cells;
    forest::start_judge_cells = judged_cells;
    forest::start_far = far;
  }

  // A matrix of costs.
  {
    const std::size_t n1 = 120, n2 = 90;
    const Problem P = cloud(gen, n1, n2, 0.2);
    std::vector<double> C(n1 * n2);
    for (std::size_t i = 0; i < n1; ++i)
      for (std::size_t j = 0; j < n2; ++j) {
        const double dx = P.x[2 * i] - P.y[2 * j], dy = P.x[2 * i + 1] - P.y[2 * j + 1];
        C[i * n2 + j] = std::sqrt(dx * dx + dy * dy);
      }
    for (const Case& c : {cases[0], cases[2]}) {
      deblais::MatrixOptions m;
      m.unbalanced = 0.2;
      m.penalty = c.penalty;
      m.penalty_function = c.function;
      const deblais::Plan before = deblais::solveMatrix({C.data(), (int)n1, (int)n2}, P.a.data(), P.b.data(), m);
      m.unbalanced = 0.25;
      const deblais::Plan alone = deblais::solveMatrix({C.data(), (int)n1, (int)n2}, P.a.data(), P.b.data(), m);
      m.start_source = before.source;
      m.start_target = before.target;
      same(deblais::solveMatrix({C.data(), (int)n1, (int)n2}, P.a.data(), P.b.data(), m), alone, c.name + ", matrix");
    }
  }

  // Every point in one place, under a weight of 1e-9: no pair costs anything, and the
  // tolerances of the simplex are those of the penalties. At a scale of 1 the start stopped on a
  // pair violated by 0.8 % of the potentials, 1.5e-5 above the cost alone.
  {
    const int n = 47;
    std::vector<double> x(2 * n, 0.25), before(n, 1.0 / n), after(n), other(n);
    std::normal_distribution<double> N(0, 1);
    for (int i = 0; i < n; ++i) {
      after[i] = (1 + 0.01 * N(gen)) / n;
      other[i] = (1 + 0.01 * N(gen)) / n;
    }
    const ExpSumDivergence law = ExpSumDivergence::kl_mixture({0.779765, 1 - 0.779765}, {1, 7.95197}, 0.1);
    deblais::Options o;
    o.threads = 1;
    o.unbalanced = 9.839e-10;
    o.penalty = Penalty::custom;
    o.penalty_function = law.function();
    const deblais::Cloud X(x.data(), n, before.data()), Y(x.data(), n, before.data());
    const deblais::Cloud X2(x.data(), n, after.data()), Y2(x.data(), n, other.data());
    const deblais::Plan first = deblais::solve<2>(X, Y, o);
    const deblais::Plan alone = deblais::solve<2>(X2, Y2, o);
    startFrom(o, first);
    const deblais::Plan warm = deblais::solve<2>(X2, Y2, o);
    same(warm, alone, "points in one place under a weight of 1e-9");
    check(deblais::certify<2>(X2, Y2, warm, o).optimal(1e-9), "points in one place: the start not certified");
  }

  // What is not a plan of the problem, and a start where none is read.
  {
    const Problem P = cloud(gen, 50, 40, 0.1);
    deblais::Options o = options(cases[0], 0.1);
    o.start_source = {0, 1};
    o.start_target = {0};
    check(rejects([&] { deblais::solve<2>(P.source(), P.target(), o); }), "arcs without their targets accepted");
    o.start_source = {50};
    check(rejects([&] { deblais::solve<2>(P.source(), P.target(), o); }), "a source out of range accepted");
    o.start_source = {0};
    o.start_target = {-1};
    check(rejects([&] { deblais::solve<2>(P.source(), P.target(), o); }), "a negative target accepted");
    o.start_target = {0};
    o.penalty = Penalty::total_variation;
    check(rejects([&] { deblais::solve<2>(P.source(), P.target(), o); }), "a start for the total variation accepted");
    o.unbalanced.reset();
    o.unbalanced_target.reset();
    check(rejects([&] { deblais::solve<2>(P.source(), P.source(), o); }), "a start for balanced transport accepted");
    std::vector<double> C(50 * 50, 1.0);
    deblais::MatrixOptions m;
    m.start_source = {0};
    m.start_target = {0};
    check(rejects([&] {
            deblais::solveMatrix({C.data(), 50, 50}, P.a.data(), P.a.data(), m);
          }),
          "a start for a balanced matrix accepted");
  }
  return 0;
}
