// SPDX-License-Identifier: MIT OR Apache-2.0
// The certificate of unbalanced and partial plans: the plans of the solver are certified under
// every penalty, and plans that are wrong, built by hand or spoiled, are not.
#include <deblais/deblais.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {
using deblais::Cloud;
using deblais::ExpSumDivergence;
using deblais::Options;
using deblais::Penalty;
using deblais::PenaltyCertificate;
using deblais::PenaltyFunction;
using deblais::Plan;

const double INF = std::numeric_limits<double>::infinity();

void check(bool pass, const std::string& message) {
  if (!pass) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

std::string describe(const PenaltyCertificate& c) {
  char text[500];
  std::snprintf(
      text, sizeof text,
      " (primal %.17g dual %.3g gap %.3g: arcs %.3g sources %.3g targets %.3g; marginal %.3g local %.3g violation %.3g "
      "cost %.3g; strict %.3g repair %.3g cost %.3g)",
      c.primal, c.dual, c.gap, c.transport_gap, c.source_gap, c.target_gap, c.marginal_error, c.local_marginal_error,
      c.dual_violation, c.cost_error, c.strict_gap, c.repair_cost, c.strict_cost_error);
  return text;
}

void totalVariation(double r, double a, double* out, const void*) {
  out[0] = std::abs(r - a);
  out[1] = r > a ? 1 : r < a ? -1 : 0;
  out[2] = 0;
}
void squareHalf(double r, double a, double* out, const void*) {
  out[0] = (r - a) * (r - a) / 2;
  out[1] = r - a;
  out[2] = 1;
}
// s^2 / 2 + expm1(2^60 s)^4 above the mass: it overflows 2^-52 above it.
void steepWall(double r, double a, double* out, const void*) {
  const double s = r - a, k = std::ldexp(1., 60), x = std::exp(k * std::max(s, 0.)),
               e = std::expm1(k * std::max(s, 0.));
  out[0] = s * s / 2 + e * e * e * e;
  out[1] = s + (s > 0 ? 4 * e * e * e * k * x : 0);
  out[2] = 1 + (s > 0 ? 12 * e * e * k * k * x * x + 4 * e * e * e * k * k * x : 0);
}
void kullback(double r, double a, double* out, const void*) {
  out[0] = r > 0 ? r * std::log(r / a) - r + a : a;
  out[1] = std::log(r / a);
  out[2] = 1 / r;
}

// Three points on a line in 3D.
std::vector<double> line(std::initializer_list<double> u) {
  std::vector<double> x;
  for (double v : u) x.insert(x.end(), {v, 0, 0});
  return x;
}

Options mixtureFixedTarget(const ExpSumDivergence& law) {
  Options o;
  o.threads = 1;
  o.unbalanced = 3e9;
  o.unbalanced_target = INF;
  o.penalty = Penalty::custom;
  o.penalty_function = law.function();
  return o;
}

// Random problems in 2D, a few points without mass, under every penalty and every pairing of
// the sides: the plans of the solver are certified.
void solverPlans() {
  std::mt19937_64 gen(7);
  std::uniform_real_distribution<double> U(0, 1);
  const auto law = ExpSumDivergence::kl_mixture({.6, .4}, {1, 5});
  const char* names[] = {"TV", "KL", "L2", "KL mixture", "KL by its function", "TV then KL", "L2 then TV"};
  for (int kind = 0; kind < 7; ++kind)
    for (double lambda : {0.02, 0.4, 6.0})
      for (int sides = 0; sides < 4; ++sides) {
        const std::size_t n = 50, m = 40;
        std::vector<double> x(2 * n), y(2 * m), a(n), b(m);
        for (auto& v : x) v = U(gen);
        for (auto& v : y) v = U(gen);
        for (auto& v : a) v = U(gen) / n;
        for (auto& v : b) v = U(gen) / m;
        a[3] = 0;
        b[5] = 0;
        Options o;
        // Sides: the same weight, fixed targets, fixed sources, a weight three times larger.
        o.unbalanced = sides == 2 ? INF : lambda;
        o.unbalanced_target = sides == 1 ? INF : sides == 3 ? 3 * lambda : lambda;
        o.penalty = kind == 0   ? Penalty::total_variation
                    : kind == 1 ? Penalty::kullback_leibler
                    : kind == 2 ? Penalty::quadratic
                                : Penalty::custom;
        if (kind == 3) o.penalty_function = law.function();
        if (kind == 4) o.penalty_function = PenaltyFunction{&kullback, nullptr};
        // The penalties of the package, one on each side: read as such, with no trust.
        if (kind == 5) o.penalty_function = PenaltyFunction::total_variation();
        if (kind == 5) o.penalty_function_target = PenaltyFunction::kullback_leibler();
        if (kind == 6) o.penalty_function = PenaltyFunction::quadratic();
        if (kind == 6) o.penalty_function_target = PenaltyFunction::total_variation();
        const Cloud X(x.data(), n, a.data()), Y(y.data(), m, b.data());
        const std::string name =
            std::string(names[kind]) + " weight " + std::to_string(lambda) + " sides " + std::to_string(sides);
        const Plan plan = deblais::solve<2>(X, Y, o);
        const auto c = deblais::certify<2>(X, Y, plan, o);
        check(c.optimal(), name + ": not certified" + describe(c));
        check(c.conditional == (kind == 4), name + ": conditional");
        check(c.transport_gap >= 0, name + ": negative gap on the arcs" + describe(c));
        // Lowered potentials still give a lower bound, a loose one.
        Plan low = plan;
        for (auto& g : low.potential_target) g -= 0.05;
        const auto d = deblais::certify<2>(X, Y, low, o);
        check(!d.optimal() && d.gap > 1e-4, name + ": lowered potentials certified" + describe(d));
        check(d.dual <= c.primal * (1 + 1e-12), name + ": dual above the primal" + describe(d));
        // A spoiled flow is never certified.
        Plan spoiled = plan;
        spoiled.mass[0] *= 1.5;
        const auto e = deblais::certify<2>(X, Y, spoiled, o);
        check(!e.optimal(), name + ": spoiled flow certified" + describe(e));
        // Without the scan of the pairs, nothing is certified.
        check(!deblais::certify<2>(X, Y, plan, o, false).optimal(), name + ": certified without the pairs");
      }
}

// Two reproductions of false optima (fixed targets, a weight of 3e9): the right plan is
// certified, the wrong ones, built by hand, are not.
void falseOptima() {
  const auto law = ExpSumDivergence::kl_mixture({.75, .25}, {1, 10});
  const Options o = mixtureFixedTarget(law);
  {
    const double t = 400 * std::ldexp(1., -17), d = 49 * std::ldexp(1., -17);
    const auto x = line({0, d, 41000}), y = line({-t, t + d, 41000});
    const std::vector<double> a(3, 1.), b(3, 1.);
    const Cloud X(x.data(), 3, a.data()), Y(y.data(), 3, b.data());
    const Plan right = deblais::solve<3>(X, Y, o);
    const auto c = deblais::certify<3>(X, Y, right, o);
    check(c.optimal() && std::abs(c.primal - 2 * t * t) <= 1e-15 * t * t, "diagonal plan: not certified" + describe(c));
    Plan crossed;
    crossed.p = 2;
    crossed.source = {0, 1, 2};
    crossed.target = {1, 0, 2};
    crossed.mass = {1, 1, 1};
    crossed.cost = 2 * (t + d) * (t + d);
    crossed.potential_source = {0, 0, 0};
    crossed.potential_target = {(t + d) * (t + d), (t + d) * (t + d), 0};
    const auto e = deblais::certify<3>(X, Y, crossed, o);
    // The optimum is 2 t^2: the crossed plan is 26 % above it.
    check(!e.optimal() && e.gap > 0.2, "crossed plan certified" + describe(e));
  }
  {
    const auto x = line({0, 1, 41000});
    const std::vector<double> a = {1, 1, 5e10}, b = {1.01, .99, 5e10};
    const Cloud X(x.data(), 3, a.data()), Y(x.data(), 3, b.data());
    Plan diagonal;
    diagonal.p = 2;
    diagonal.source = {0, 1, 2};
    diagonal.target = {0, 1, 2};
    diagonal.mass = {1.01, 1.0000000005416667, 5e10};
    diagonal.cost = 0;
    diagonal.potential_source = {0, 0, 0};
    diagonal.potential_target = {0, 0, 0};
    const auto e = deblais::certify<3>(X, Y, diagonal, o);
    check(!e.optimal() && e.local_marginal_error > 0.009, "fixed marginal broken and certified" + describe(e));
    const Plan right = deblais::solve<3>(X, Y, o);
    const auto c = deblais::certify<3>(X, Y, right, o);
    // The target of 5e10 is fixed to one rounding (1e-16 on a unit target): putting that mass
    // back across the line, under a source weight of 3e9, may cost 1e-5 of the optimum.
    check(c.gap <= 1e-12 && c.marginal_error <= 1e-12 && !c.optimal() && c.optimal(1e-4),
          "fixed marginals: solver plan not certified" + describe(c));
  }
}

// A source without mass under a total variation may receive mass: the optimum is
// 1 + 3 (1 - exp(-1/3)), with a Kullback-Leibler divergence of weight 3 on the target.
void zeroMassUnderTotalVariation() {
  const std::vector<double> x = {0, 3}, y = {0}, a = {0, 1}, b = {1};
  // The functions of the user, then those of the library: the same plan.
  for (int library = 0; library < 2; ++library) {
    Options o;
    o.threads = 1;
    o.unbalanced = 1;
    o.unbalanced_target = 3;
    o.penalty = Penalty::custom;
    o.penalty_function = library ? PenaltyFunction::total_variation() : PenaltyFunction{&totalVariation, nullptr};
    o.penalty_function_target = library ? PenaltyFunction::kullback_leibler() : PenaltyFunction{&kullback, nullptr};
    const Cloud X(x.data(), 2, a.data()), Y(y.data(), 1, b.data());
    const Plan plan = deblais::solve<1>(X, Y, o);
    const double best = 1 + 3 * (1 - std::exp(-1. / 3));
    check(std::abs(plan.cost - best) <= 1e-9 * best, "zero mass under TV: cost " + std::to_string(plan.cost));
    const auto c = deblais::certify<1>(X, Y, plan, o);
    check(c.optimal(), "zero mass under TV: not certified" + describe(c));
    // The plan that leaves the empty source empty is worse, and seen to be.
    Plan empty;
    empty.p = 2;
    empty.source = {1};
    empty.target = {0};
    empty.mass = {0.06948345};
    empty.cost = 3.7915496463315956;
    empty.potential_source = {-8, 1};
    empty.potential_target = {8};
    const auto e = deblais::certify<1>(X, Y, empty, o);
    check(!e.optimal() && e.gap > 0.4, "zero mass under TV: empty source certified" + describe(e));
    check(c.conditional != (library == 1), "zero mass under TV: conditional");
  }
}

// Partial transport: the plans of the solver are certified, a wrong transported mass is not.
void partial() {
  std::mt19937_64 gen(11);
  std::uniform_real_distribution<double> U(0, 1);
  for (double share : {0.1, 0.5, 0.95}) {
    const std::size_t n = 60, m = 45;
    std::vector<double> x(2 * n), y(2 * m), a(n), b(m);
    for (auto& v : x) v = U(gen);
    for (auto& v : y) v = U(gen);
    for (auto& v : a) v = U(gen);
    for (auto& v : b) v = U(gen);
    double ta = 0, tb = 0;
    for (double v : a) ta += v;
    for (double v : b) tb += v;
    const Cloud X(x.data(), n, a.data()), Y(y.data(), m, b.data());
    Options o;
    o.transported_mass = share * std::min(ta, tb);
    const Plan plan = deblais::solve<2>(X, Y, o);
    const std::string name = "partial " + std::to_string(share);
    const auto c = deblais::certify<2>(X, Y, plan, o);
    check(c.optimal() && !c.conditional, name + ": not certified" + describe(c));
    Options more = o;
    more.transported_mass = *o.transported_mass * 1.01;
    const auto e = deblais::certify<2>(X, Y, plan, more);
    check(!e.optimal() && e.marginal_error > 1e-3, name + ": wrong mass certified" + describe(e));
    Plan over = plan;
    over.mass[0] += a[(std::size_t)plan.source[0]];  // beyond the capacity of its source
    const auto f = deblais::certify<2>(X, Y, over, o);
    check(!f.optimal(), name + ": capacity broken and certified" + describe(f));
  }
}

// Partial transport from sources of lognormal masses, up to a hundred thousand, of which 3 % is
// moved: the unsaturated heavy sources keep a potential of rounding, -2e-19 of the potential of
// the mass, and the check of the solver counted it beyond the objective (3 draws in 30 stalled).
void partialHeavySources() {
  for (int seed = 1; seed <= 30; ++seed) {
    std::mt19937_64 gen((unsigned)seed);
    std::uniform_real_distribution<double> U(0, 1);
    std::normal_distribution<double> N(0, 1);
    const std::size_t n = 60, m = 300;
    std::vector<double> x(3 * n), y(3 * m), a(n), b(m);
    for (auto& v : x) v = U(gen);
    for (auto& v : y) v = U(gen);
    for (auto& v : a) v = std::exp(6 * N(gen));
    for (auto& v : b) v = 0.05 + 0.95 * U(gen);
    double ta = 0, tb = 0;
    for (double v : a) ta += v;
    for (double v : b) tb += v;
    const Cloud X(x.data(), n, a.data()), Y(y.data(), m, b.data());
    Options o;
    o.threads = 2;
    o.transported_mass = 0.03 * std::min(ta, tb);
    const Plan plan = deblais::solve<3>(X, Y, o);
    const std::string name = "partial heavy sources, seed " + std::to_string(seed);
    check(plan.status == deblais::Status::optimal, name + ": stalled");
    const auto c = deblais::certify<3>(X, Y, plan, o);
    check(c.optimal(), name + ": not certified" + describe(c));
  }
}

// Plans that the rounding of their own masses decides. Points that coincide under two
// Kullback-Leibler divergences: the optimum is nothing, and the penalties of the plan, rounded,
// are all its gap. Sources far heavier than their targets under a transported mass: a violation
// of rounding times the masses of the sources would be most of the gap.
void rounding() {
  std::mt19937_64 gen(13);
  std::uniform_real_distribution<double> U(0, 1);
  for (double scale : {1e-3, 1.0, 1e4}) {
    const std::size_t n = 30;
    std::vector<double> x(3 * n), a(n);
    for (auto& v : x) v = U(gen);
    for (auto& v : a) v = scale * (0.1 + U(gen));
    const Cloud X(x.data(), n, a.data());
    Options o;
    o.unbalanced = 0.85;
    o.unbalanced_target = 43;
    o.penalty = Penalty::kullback_leibler;
    const Plan plan = deblais::solve<3>(X, X, o);
    const auto c = deblais::certify<3>(X, X, plan, o);
    // The optimum is nothing and the plan a rounding above it: no relative tolerance holds,
    // and the check says so, unless the plan is exactly nothing; the gap before the rounding is
    // still that of an optimum.
    check(c.optimal() == (c.primal == 0 && c.strict_gap == 0) && c.primal <= 1e-25 * scale &&
              std::abs(c.dual) <= 1e-25 * scale,
          "coinciding points, masses " + std::to_string(scale) + ": rounding certified" + describe(c));
  }
  for (int dim : {2, 16}) {
    const std::size_t n = 400, m = 200;
    std::vector<double> x(dim * n), y(dim * m), a(n), b(m, 1.0 / m);
    for (auto& v : x) v = U(gen);
    for (auto& v : y) v = U(gen);
    for (auto& v : a) v = std::floor(1 + 1e6 * U(gen));
    double ta = 0;
    for (double v : a) ta += v;
    Options o;
    o.p = 1.5;
    o.transported_mass = 0.31;
    const std::string name = "partial, heavy sources, dimension " + std::to_string(dim);
    PenaltyCertificate c;
    if (dim == 2) {
      const Cloud X(x.data(), n, a.data()), Y(y.data(), m, b.data());
      c = deblais::certify<2>(X, Y, deblais::solve<2>(X, Y, o), o);
    } else {
      const Cloud X(x.data(), n, a.data()), Y(y.data(), m, b.data());
      c = deblais::certify<16>(X, Y, deblais::solve<16>(X, Y, o), o);
    }
    check(c.optimal() && ta > 1e8, name + ": not certified" + describe(c));
  }
}

// A mixture of two divergences of Kullback and Leibler, of rates 1 and 2 and shares of one half,
// on a point of mass 1 that a point at the same place receives 1 + t from: each side costs
// t^2 / 3 to the second order, its gap at potentials of zero the same. Its split in proportion
// of the masses would say 3 t^2 / 8 of each: under t = 152 units of rounding, above what the
// rounding of the masses resolves, where the plan is optimal within it.
void mixtureSplit() {
  const auto law = ExpSumDivergence::kl_mixture({.5, .5}, {1, 2});
  Options o;
  o.threads = 1;
  o.unbalanced = 1;
  o.unbalanced_target = 1;
  o.penalty = Penalty::custom;
  o.penalty_function = law.function();
  const auto x = line({0});
  const std::vector<double> a = {1}, b = {1};
  const Cloud X(x.data(), 1, a.data()), Y(x.data(), 1, b.data());
  for (const double t : {152 * std::ldexp(1., -52), 1e-6}) {
    Plan plan;
    plan.p = 2;
    plan.source = {0};
    plan.target = {0};
    plan.mass = {1 + t};
    // The least divergence, h(v) + h(2 v + v^2) / 2 with h(x) = (1 + x) log(1 + x) - x and
    // v = 4 s / (3 + sqrt(9 + 8 s)), to the third order in the shipped excess s.
    const long double s = (long double)plan.mass[0] - 1.L, least = s * s * (2.L / 3 - 20.L * s / 81);
    plan.cost = (double)least;
    plan.potential_source = {0};
    plan.potential_target = {0};
    const auto c = deblais::certify<3>(X, Y, plan, o);
    const std::string name = "mixture split, t = " + std::to_string(t);
    check(std::abs(c.primal - least) <= 1e-5 * least && !c.conditional && c.cost_error <= 1e-9 &&
              std::abs(c.dual) <= 1e-12 * c.primal,
          name + ": primal or dual off" + describe(c));
    // Within the rounding, the diagnostic gap is none; the optimum is nothing, so no relative
    // tolerance proves the plan, and the strict contract refuses it.
    check(t < 1e-12 ? c.gap <= 1e-9 && !c.optimal() : c.gap > 0.99 && !c.optimal(), name + describe(c));
  }
}

// The potentials zero, a dual of every plan under a penalty of the library. Points that coincide
// under the quadratic, whose potentials are slopes of nothing (fuzz seed 56000216: a gap of
// 2.6e-22 against a primal of 7e-35): their own dual is off by 1e-28, the plan is optimal.
// And no allowance of the weight: two points crossed under a weight of 2^50 stay refused.
void zeroDual() {
  Options o;
  o.threads = 1;
  o.penalty = Penalty::quadratic;
  o.unbalanced = 0.02248;
  o.unbalanced_target = 0.003352;
  {
    const auto x = line({0.5, 0.5, 0.5}), y = line({0.5});
    const Cloud X(x.data(), 3), Y(y.data(), 1);
    Plan plan;
    plan.p = 1.5;
    plan.source = {0, 1, 2};
    plan.target = {0, 0, 0};
    plan.mass = {1. / 3, 1. / 3, 1. / 3};
    plan.cost = 0;
    plan.potential_source = {1e-15, 1e-15, 1e-15};
    plan.potential_target = {-1e-15};
    const auto c = deblais::certify<3>(X, Y, plan, o);
    // The zero dual reads the potentials as nothing; the plan, of cost a rounding above zero,
    // is still refused: no relative tolerance holds against an optimum of nothing.
    check(!c.optimal() && c.dual == 0 && c.primal < 1e-30 && c.gap <= 1e-9,
          "rounding potentials at one point" + describe(c));
  }
  {
    o.unbalanced = o.unbalanced_target = std::ldexp(1., 50);
    const auto x = line({0, 1});
    const std::vector<double> one(2, 1.);
    const Cloud A(x.data(), 2, one.data()), B(x.data(), 2, one.data());
    Plan crossed;
    crossed.p = 2;
    crossed.source = {0, 1};
    crossed.target = {1, 0};
    crossed.mass = {1, 1};
    crossed.cost = 2;
    crossed.potential_source = {0, 0};
    crossed.potential_target = {0, 0};
    const auto e = deblais::certify<3>(A, B, crossed, o);
    check(!e.optimal() && e.gap > 0.99 && e.transport_gap > 0.99,
          "crossed under a weight of 2^50 certified" + describe(e));
  }
  {
    // Crossed under a total variation of weight 2^50: 10 against an optimum of 2. The rounding
    // of the penalties, 2^50 times a unit of the last digit, is theirs and not the transport's.
    Options tv;
    tv.threads = 1;
    tv.penalty = Penalty::total_variation;
    tv.unbalanced = tv.unbalanced_target = std::ldexp(1., 50);
    const auto x = line({0, 2}), y = line({1, 3});
    const std::vector<double> one(2, 1.);
    const Cloud A(x.data(), 2, one.data()), B(y.data(), 2, one.data());
    Plan crossed;
    crossed.p = 2;
    crossed.source = {0, 1};
    crossed.target = {1, 0};
    crossed.mass = {1, 1};
    crossed.cost = 10;
    crossed.potential_source = {-1, -1};
    crossed.potential_target = {0, 0};
    const auto e = deblais::certify<3>(A, B, crossed, tv);
    check(!e.optimal() && e.gap > 0.7, "crossed under a total variation of 2^50 certified" + describe(e));
    crossed.cost = std::numeric_limits<double>::quiet_NaN();
    check(!deblais::certify<3>(A, B, crossed, tv).optimal(), "a cost NaN certified");
  }
  // Partial transport: half a unit shipped to the far target when the near one is free. A
  // potential of the mass of -2^50 must not lend its rounding to the dual zero.
  const auto x = line({0}), y = line({0, 1});
  const std::vector<double> a = {1}, b = {0.5, 0.5};
  const Cloud X(x.data(), 1, a.data()), Y(y.data(), 2, b.data());
  Options partial;
  partial.threads = 1;
  partial.transported_mass = 0.5;
  {
    Plan far;
    far.p = 2;
    far.source = {0};
    far.target = {1};
    far.mass = {0.5};
    far.cost = 0.5;
    far.transported_mass = 0.5;
    far.potential_source = {0};
    far.potential_target = {0, 0};
    far.potential_mass = -std::ldexp(1., 50);
    const auto e = deblais::certify<3>(X, Y, far, partial);
    check(!e.optimal() && e.gap > 0.99, "partial plan to the far target certified" + describe(e));
    // Potentials of 2^50 that cancel, f = -h: their rounding must not hide the gap either,
    // whatever the cost the plan states.
    for (double sign : {1., -1.})
      for (double stated : {0.5, 0.}) {
        far.potential_mass = sign * std::ldexp(1., 50);
        far.potential_source = {-sign * std::ldexp(1., 50)};
        far.cost = stated;
        const auto f = deblais::certify<3>(X, Y, far, partial);
        check(!f.optimal(0) && !f.optimal(), "cancelling potentials of 2^50 certified" + describe(f));
      }
  }
  // Four near capacities that sum to 1 - 2^-140, the last 2^-140 at 2^70: one unit costs 1. A
  // sum that loses 2^-140 in a carry, then cancels the carry, would see a full plan of cost 0.
  {
    const auto z = line({0, 0, 0, 0, std::ldexp(1., 70)});
    const std::vector<double> c = {1 - std::ldexp(1., -53), std::ldexp(1., -53) - std::ldexp(1., -70),
                                   std::ldexp(1., -100) - std::ldexp(1., -140),
                                   std::ldexp(1., -70) - std::ldexp(1., -100), std::ldexp(1., -140)};
    const Cloud Z(z.data(), 5, c.data());
    Options all = partial;
    all.transported_mass = 1;
    Plan near;
    near.p = 2;
    near.source = {0, 0, 0, 0};
    near.target = {0, 1, 2, 3};
    near.mass = {c[0], c[1], c[2], c[3]};
    near.cost = 0;
    near.transported_mass = 1;
    near.potential_source = {0};
    near.potential_target = {0, 0, 0, 0, 0};
    near.potential_mass = -1;
    const auto e = deblais::certify<3>(X, Z, near, all);
    check(!e.optimal(0) && !e.optimal() && e.repair_cost >= 1, "carry of 2^-140 lost" + describe(e));
  }
  // A capacity of 1 - 2^-32 at the near target and 2^-32 at 2^16: one unit costs 1, and a plan
  // that ships only 1 - 2^-32 costs nothing, within the tolerance on the mass but not optimal.
  {
    const double d = std::ldexp(1., -32);
    const auto z = line({0, std::ldexp(1., 16)});
    const std::vector<double> c = {1 - d, d};
    const Cloud Z(z.data(), 2, c.data());
    Options all = partial;
    all.transported_mass = 1;
    Plan near;
    near.p = 2;
    near.source = {0};
    near.target = {0};
    near.mass = {1 - d};
    near.cost = 0;
    near.transported_mass = 1;
    near.potential_source = {0};
    near.potential_target = {0, 0};
    near.potential_mass = -1;
    const auto e = deblais::certify<3>(X, Z, near, all);
    check(!e.optimal(), "partial plan short of its mass certified" + describe(e));
    const Plan right = deblais::solve<3>(X, Z, all);
    const auto c2 = deblais::certify<3>(X, Z, right, all);
    // Its potentials are 2^32 for a primal of 1: the pair check lowers them by a rounding of their
    // own size, 2e-8 of the primal, which the strict contract does not forgive.
    check(c2.gap <= 1e-12 && !c2.optimal() && c2.optimal(1e-7) && std::abs(c2.primal - 1) < 1e-9,
          "partial plan through a small capacity" + describe(c2));
  }
  // A source of mass 1e7 ships 0.6 to targets at 1 and 2, of capacities 0.1 and 1: the plan is
  // optimal with h = 4, g = (-3, 0) and f = 0. A potential of -2^-50 at the source, a rounding of
  // potentials of 4, weighs 1e7 times it, 4.2e-9 of the cost: it is no reason to refuse the plan.
  {
    const auto u = line({0}), v = line({1, 2});
    const std::vector<double> heavy = {1e7}, c = {0.1, 1};
    const Cloud U(u.data(), 1, heavy.data()), V(v.data(), 2, c.data());
    Options some = partial;
    some.transported_mass = 0.6;
    Plan best;
    best.p = 2;
    best.source = {0, 0};
    best.target = {0, 1};
    best.mass = {0.1, 0.5};
    best.cost = 2.1;
    best.transported_mass = 0.6;
    best.potential_source = {-std::ldexp(1., -50)};
    best.potential_target = {-3, 0};
    best.potential_mass = 4;
    const auto e = deblais::certify<3>(U, V, best, some);
    check(e.optimal() && e.gap < 1e-12, "partial plan with a residue of rounding refused" + describe(e));
    const Plan solved = deblais::solve<3>(U, V, some);
    const auto s = deblais::certify<3>(U, V, solved, some);
    check(s.optimal() && std::abs(s.primal - 2.1) < 1e-9, "partial plan from a heavy source" + describe(s));
  }
}

// Under a Kullback-Leibler divergence, points that receive a share of their mass far below one,
// down to the smallest doubles: the bound is read from that share, never a NaN.
void kullbackFarBelow() {
  for (double distance : {3.0, 6.0, 10.0, 20.0, 26.0}) {
    const std::vector<double> x = line({0, 0.1}), y = line({distance, distance + 0.1}), a = {1, 2}, b = {3, 1};
    const Cloud X(x.data(), 2, a.data()), Y(y.data(), 2, b.data());
    Options o;
    o.unbalanced = 1;
    o.penalty = Penalty::kullback_leibler;
    const Plan plan = deblais::solve<3>(X, Y, o);
    const auto c = deblais::certify<3>(X, Y, plan, o);
    const std::string name = "KL at distance " + std::to_string(distance);
    check(std::isfinite(c.gap) && std::isfinite(c.dual), name + ": a bound that is not a number" + describe(c));
    check(c.optimal(), name + ": not certified" + describe(c));
  }
}

// A squared Hellinger distance as most would write it, 2 (sqrt r - sqrt a)^2, whose slope at a
// point without mass is 0 / 0: such a point receives mass at a slope of 2, the slope just above
// zero, and its potential is bounded below by minus twice the weight.
void hellingerWithoutMass() {
  const auto hellinger = [](double r, double a, double* out, const void*) {
    const double q = std::sqrt(r) - std::sqrt(a);
    out[0] = 2 * q * q;
    out[1] = 2 * (1 - std::sqrt(a / r));
    out[2] = std::sqrt(a / r) / r;
  };
  for (int n2 : {2, 20, 100}) {
    const int n1 = n2 + n2 / 2;
    std::mt19937_64 gen(17 + n2);
    std::uniform_real_distribution<double> U(0, 1);
    std::vector<double> x(2 * n1), y(2 * n2), a(n1), b(n2, 0.0);
    for (auto& v : x) v = U(gen);
    for (auto& v : y) v = U(gen);
    double total = 0;
    for (auto& v : a) total += v = (0.2 + U(gen)) / n1;
    const Cloud X(x.data(), n1, a.data()), Y(y.data(), n2, b.data());
    Options o;
    o.unbalanced = 0.5;
    o.penalty = Penalty::custom;
    o.penalty_function = PenaltyFunction{+hellinger, nullptr};
    const Plan plan = deblais::solve<2>(X, Y, o);
    const auto c = deblais::certify<2>(X, Y, plan, o);
    const std::string name = "Hellinger without target mass, " + std::to_string(n2) + " targets";
    check(plan.status == deblais::Status::optimal && plan.cost < 0.5 * 2 * total, name + ": the empty plan or worse");
    check(c.optimal(), name + ": not certified" + describe(c));
  }
}

// Heavy sources under a light quadratic penalty send a little to light fixed targets: each one
// ships the difference of its mass and of its potential over the weight, whose rounding the
// fixed targets must not take (the fuzz, seed 24000205).
void heavySourcesFixedTargets() {
  const int n1 = 252, n2 = 690;
  std::mt19937_64 gen(24000205);
  std::uniform_real_distribution<double> U(0, 1);
  std::lognormal_distribution<double> L(0, 7);
  std::vector<double> x(2 * n1), y(2 * n2), a(n1), b(n2, 1.0 / n2);
  for (auto& v : x) v = 0.02 * U(gen);
  for (auto& v : y) v = 0.02 * U(gen);
  for (auto& v : a) v = L(gen);
  const Cloud X(x.data(), n1, a.data()), Y(y.data(), n2, b.data());
  Options o;
  o.p = 0.5;
  o.unbalanced = 0.0025;
  o.unbalanced_target = std::numeric_limits<double>::infinity();
  o.penalty = Penalty::quadratic;
  const Plan plan = deblais::solve<2>(X, Y, o);
  const auto c = deblais::certify<2>(X, Y, plan, o);
  check(plan.status == deblais::Status::optimal, "heavy sources, fixed targets: not solved");
  check(c.optimal(), "heavy sources, fixed targets: not certified" + describe(c));
}

// A solve from a plan repairs the forest of the plan: next to a point of mass a million, the
// rounding allowed to a flow is that of its own subtree, not that of the heaviest point, or a
// light fixed target goes without what a negative flow takes from it (the fuzz, seed 25200396).
void heavyPointFromPlan() {
  const int n1 = 1292, n2 = 2354;
  std::mt19937_64 gen(1);
  std::uniform_real_distribution<double> U(0, 1);
  std::normal_distribution<double> N(0, 1);
  std::vector<double> x(3 * n1), y(3 * n2), a(n1, 1.0), b(n2, 1.0 / n2), centre(3 * 20);
  for (auto& v : centre) v = U(gen);
  for (int i = 0; i < n1; ++i) {
    const int k = (int)(gen() % 20);
    for (int d = 0; d < 3; ++d) x[3 * i + d] = centre[3 * k + d] + 0.01 * N(gen);
  }
  for (auto& v : y) v = U(gen);
  a[gen() % n1] = 1e6;
  Options o;
  o.unbalanced = 0.004;
  o.unbalanced_target = INF;
  const auto law = ExpSumDivergence::kl_mixture({.5, .5}, {1, 10});
  o.penalty = Penalty::custom;
  o.penalty_function = law.function();
  const Plan first = deblais::solve<3>(Cloud(x.data(), n1, a.data()), Cloud(y.data(), n2, b.data()), o);
  for (auto& v : a) v *= 1 + 0.01 * N(gen);
  for (auto& v : b) v *= 1 + 0.01 * N(gen);
  const Cloud X(x.data(), n1, a.data()), Y(y.data(), n2, b.data());
  Options from = o;
  from.start_source = first.source;
  from.start_target = first.target;
  const Plan plan = deblais::solve<3>(X, Y, from);
  const auto c = deblais::certify<3>(X, Y, plan, o);
  check(plan.status == deblais::Status::optimal, "heavy point from a plan: not solved");
  check(c.optimal(), "heavy point from a plan: not certified" + describe(c));
}

// A negative flow is never certified, and arcs out of range are refused.
void malformed() {
  const std::vector<double> x = {0, 1}, y = {0, 1}, a = {1, 1}, b = {1, 1};
  const Cloud X(x.data(), 2, a.data()), Y(y.data(), 2, b.data());
  Options o;
  o.unbalanced = 1;
  o.penalty = Penalty::kullback_leibler;
  Plan plan = deblais::solve<1>(X, Y, o);
  Plan negative = plan;
  negative.source.push_back(0);
  negative.target.push_back(1);
  negative.mass.push_back(-1e-3);
  const auto c = deblais::certify<1>(X, Y, negative, o);
  check(!c.optimal() && std::isinf(c.marginal_error), "negative flow certified" + describe(c));
  Plan outside = plan;
  outside.source.push_back(7);
  outside.target.push_back(0);
  outside.mass.push_back(1);
  bool refused = false;
  try {
    deblais::certify<1>(X, Y, outside, o);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  check(refused, "arc out of range accepted");
}

// Constructions that a rounding allowance, a rounded sum or a rounded argument turned into false
// optima: under the strict contract each is refused, at any tolerance.
void strictContract() {
  const double e = std::ldexp(1., -32), t = std::ldexp(1., -52), d = std::ldexp(1., -100);
  {
    // A capacity exceeded by e + d: rounded, the d vanished, and with it the unit it costs.
    const auto x = line({0, 0, 0, std::ldexp(1., 50)}), y = line({0, 0});
    const std::vector<double> a = {0.5, 0.5 - t, t - d, 1}, b = {2, 2};
    const Cloud X(x.data(), 4, a.data()), Y(y.data(), 2, b.data());
    Options o;
    o.threads = 1;
    o.transported_mass = 1;
    Plan p;
    p.p = 2;
    p.source = {0, 0, 1, 2};
    p.target = {0, 1, 0, 0};
    p.mass = {0.5 + e, d, 0.5 - t, t - d};
    p.transported_mass = 1;
    p.potential_source.assign(4, 0);
    p.potential_target.assign(2, 0);
    p.potential_mass = 0;
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal(0) && !c.optimal(), "capacity excess of 2^-100 lost" + describe(c));
  }
  for (double sign : {1., -1.}) {
    // Fixed sources off by +-2^-100 in total, all at one point: putting it back moves the
    // quadratic target of weight 2^201 by 2^-100, a cost of about one.
    const auto x = line({0, 0, 0}), y = line({0});
    const std::vector<double> a = {0.5, 0.5 - t, t + sign * d}, b = {1};
    const Cloud X(x.data(), 3, a.data()), Y(y.data(), 1, b.data());
    Options o;
    o.threads = 1;
    o.penalty = Penalty::quadratic;
    o.unbalanced = std::numeric_limits<double>::infinity();
    o.unbalanced_target = std::ldexp(1., 201);
    Plan p;
    p.p = 2;
    p.source = {0, 1, 2};
    p.target = {0, 0, 0};
    p.mass = {0.5 + e, 0.5 - t - e, t};
    p.potential_source.assign(3, 0);
    p.potential_target = {0};
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal(0) && !c.optimal() && c.repair_cost > 0.5, "fixed side off by 2^-100 certified" + describe(c));
  }
  {
    // Short of 2^-50 of its mass, under potentials of 2^50: the missing unit costs one, and the
    // amount term of the dual, -1, must not cancel it.
    const double q = std::ldexp(1., -50);
    const auto x = line({0}), y = line({4096, std::ldexp(1., 25)});
    const std::vector<double> a = {2}, b = {1 - q, q};
    const Cloud X(x.data(), 1, a.data()), Y(y.data(), 2, b.data());
    Options o;
    o.threads = 1;
    o.transported_mass = 1;
    Plan p;
    p.p = 2;
    p.source = {0};
    p.target = {0};
    p.mass = {1 - q};
    p.cost = (1 - q) * std::ldexp(1., 24);
    p.transported_mass = 1;
    p.potential_mass = std::ldexp(1., 50);
    p.potential_source = {-1};
    p.potential_target = {std::ldexp(1., 24) - std::ldexp(1., 50), 0};
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal(), "negative part cancelling the repair certified" + describe(c));
  }
  {
    // Nothing shipped under total variations of weight 1: the cost is 1 + 2^-100, not 1.
    const auto x = line({0}), y = line({2});
    const std::vector<double> a = {1}, b = {d};
    const Cloud X(x.data(), 1, a.data()), Y(y.data(), 1, b.data());
    Options o;
    o.threads = 1;
    o.penalty = Penalty::total_variation;
    o.unbalanced = o.unbalanced_target = 1;
    Plan p;
    p.p = 2;
    p.cost = 1;
    p.potential_source = {1};
    p.potential_target = {1};
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal(0) && c.strict_cost_error > 0, "a tail of the cost lost" + describe(c));
  }
  {
    // An amount of 1 from a source of 1 - 2^-32: no plan ships it.
    const auto x = line({0});
    const std::vector<double> a = {1 - e}, b = {1};
    const Cloud X(x.data(), 1, a.data()), Y(x.data(), 1, b.data());
    Options o;
    o.threads = 1;
    o.transported_mass = 1;
    Plan p;
    p.p = 2;
    p.source = {0};
    p.target = {0};
    p.mass = {1 - e};
    p.transported_mass = 1;
    p.potential_source = {0};
    p.potential_target = {0};
    p.potential_mass = 0;
    check(!deblais::certify<3>(X, Y, p, o).optimal(), "an amount out of reach certified");
  }
  {
    // A balanced plan whose stated cost is NaN.
    const auto x = line({0}), y = line({1});
    const Cloud X(x.data(), 1), Y(y.data(), 1);
    Plan p;
    p.p = 2;
    p.source = {0};
    p.target = {0};
    p.mass = {1};
    p.cost = std::numeric_limits<double>::quiet_NaN();
    p.potential_source = {1};
    p.potential_target = {0};
    check(!deblais::certify<3>(X, Y, p).optimal(0), "a balanced plan of cost NaN certified");
  }
  {
    // Two excesses of 2^-100 under a divergence of the user of weight 2^201: each costs one, and
    // the marginal 1 + 2^-100 is no double.
    const auto x = line({0, 0});
    const std::vector<double> a = {1, 1};
    const Cloud X(x.data(), 2, a.data()), Y(x.data(), 2, a.data());
    Options o;
    o.threads = 1;
    o.penalty = Penalty::custom;
    o.penalty_function = o.penalty_function_target = PenaltyFunction{&squareHalf, nullptr};
    o.unbalanced = o.unbalanced_target = std::ldexp(1., 201);
    Plan p;
    p.p = 2;
    p.source = {0, 0, 1};
    p.target = {0, 1, 1};
    p.mass = {1, d, 1};
    p.potential_source.assign(2, 0);
    p.potential_target.assign(2, 0);
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal(0) && !c.optimal(), "a custom penalty lost under a marginal off a double" + describe(c));
  }
  {
    // Five targets of a uniform probability hold 1/5 each, below the double 0.2 shipped to one:
    // partial transport solves exact probabilities (MatrixMarginals).
    const auto x = line({0}),
               y = line({0, std::ldexp(1., 30), std::ldexp(1., 30), std::ldexp(1., 30), std::ldexp(1., 30)});
    const std::vector<double> a = {2};
    const Cloud X(x.data(), 1, a.data()), Y(y.data(), 5);
    Options o;
    o.threads = 1;
    o.transported_mass = 0.2;
    Plan p;
    p.p = 2;
    p.source = {0};
    p.target = {0};
    p.mass = {0.2};
    p.transported_mass = 0.2;
    p.potential_source = {0};
    p.potential_target.assign(5, 0);
    p.potential_mass = -1;
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal(0) && !c.optimal(), "an implicit capacity of 1/5 rounded up" + describe(c));
  }
  {
    // An amount of 1 between two clouds without masses: their thirds hold 1 exactly, as the
    // solver reads them. Its plan in doubles ships 1 - 2^-54, a repair of that much.
    const auto x = line({0, 1, 2}), y = line({0.5, 1.5, 2.5});
    const Cloud X(x.data(), 3), Y(y.data(), 3);
    Options o;
    o.threads = 1;
    o.transported_mass = 1;
    const auto c = deblais::certify<3>(X, Y, deblais::solve<3>(X, Y, o), o);
    check(c.optimal() && c.repair_cost < 1e-14, "an amount of 1 between thirds refused" + describe(c));
  }
  {
    // The amount passed as the sum of the sources, 0.1 + 0.2, rounds above their exact total:
    // the solver reads it as that total (Options::mass_sum_epsilon), and so does the certificate.
    // A tenth of a millionth more is out of reach.
    const auto x = line({0, 1}), y = line({0, 1});
    const std::vector<double> a = {0.1, 0.2}, b = {0.5, 0.5};
    const Cloud X(x.data(), 2, a.data()), Y(y.data(), 2, b.data());
    Options o;
    o.threads = 1;
    o.transported_mass = a[0] + a[1];
    const auto c = deblais::certify<3>(X, Y, deblais::solve<3>(X, Y, o), o);
    check(c.optimal() && c.repair_cost == 0,
          "an amount that is the rounded total of the sources refused" + describe(c));
    o.transported_mass = (a[0] + a[1]) * (1 + 1e-7);
    Plan p = deblais::solve<3>(X, Y, [&] {
      Options q = o;
      q.transported_mass = a[0] + a[1];
      return q;
    }());
    check(!deblais::certify<3>(X, Y, p, o).optimal(), "an amount above the total of the sources certified");
  }
  {
    // Two implicit triples, the third of each shipped as the double below it: a total
    // variation of 2^54 on each side costs 2 in all, whose dual is nothing. The total
    // variation is solved on exact probabilities.
    const auto x = line({0, 0, 0});
    const Cloud X(x.data(), 3), Y(x.data(), 3);
    Options o;
    o.threads = 1;
    o.penalty = Penalty::total_variation;
    o.unbalanced = o.unbalanced_target = std::ldexp(1., 54);
    Plan p;
    p.p = 2;
    p.source = p.target = {0, 1, 2};
    p.mass.assign(3, 1. / 3.);
    p.potential_source.assign(3, 0);
    p.potential_target.assign(3, 0);
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal() && c.primal > 1, "a third read as its double under a heavy weight" + describe(c));
    // The smooth penalties are solved on the doubles 1 / 3: there the same plan costs nothing.
    o.penalty = Penalty::quadratic;
    const auto q = deblais::certify<3>(X, Y, p, o);
    check(q.optimal(0) && q.primal == 0, "a cloud without masses read off its doubles" + describe(q));
  }
  {
    // Fixed implicit sources ship a little more than their thirds, d + 2^-55 each: the
    // targets, of 2^55 times a total variation, must give up what exceeds 1, which costs
    // about 1. Read against the doubles around a third, the excess and the lack cancelled.
    const double g = std::ldexp(1., -55), third = 1. / 3.;
    const auto x = line({0, 0, 0}), y = line({0, 0, 0, 0});
    const std::vector<double> b = {third, third, third, 3 * g};
    const Cloud X(x.data(), 3), Y(y.data(), 4, b.data());
    Options o;
    o.threads = 1;
    o.penalty = Penalty::total_variation;
    o.unbalanced = INF;
    o.unbalanced_target = std::ldexp(1., 55);
    Plan p;
    p.p = 2;
    p.source = {0, 0, 1, 1, 2, 2};
    p.target = {0, 3, 1, 3, 2, 3};
    p.mass = {third, g, third, g, third, g};
    p.potential_source.assign(3, 0);
    p.potential_target.assign(4, 0);
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal() && c.repair_cost >= 0.5, "a fixed uniform side repaired for nothing" + describe(c));
  }
  {
    // Target 0 holds 1 + 2^-60 against a mass of 1: the chord of the divergence ends at the
    // double above 1, where it overflows. A value taken nearer the mass certified a plan 8.7
    // from the optimum; the end is that double or nothing.
    const double z = std::ldexp(1., -60);
    const auto x = line({1, 1}), y = line({0, 0});
    const std::vector<double> a = {1, z};
    const Cloud X(x.data(), 2, a.data()), Y(y.data(), 2, a.data());
    Options o;
    o.threads = 1;
    o.penalty = Penalty::custom;
    o.unbalanced = INF;
    o.unbalanced_target = 1;
    o.penalty_function_target = PenaltyFunction{&steepWall, nullptr};
    Plan p;
    p.p = 2;
    p.source = {0, 1};
    p.target = {0, 0};
    p.mass = {1, z};
    p.cost = 1 + z;
    p.potential_source = {1, 1};
    p.potential_target = {0, 0};
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal(), "a chord ended where the divergence overflows" + describe(c));
  }
  {
    // Target 0 holds 1 + 5 2^-55, nearest the double 1 + 2^-52 where the divergence overflows:
    // a value taken a little nearer the mass certified this plan. No value beside a wall
    // stands for it.
    const double z = std::ldexp(1., -55);
    const auto x = line({1, 1}), y = line({0, 0});
    const std::vector<double> a = {1, 5 * z}, b = {1, z};
    const Cloud X(x.data(), 2, a.data()), Y(y.data(), 2, b.data());
    Options o;
    o.threads = 1;
    o.penalty = Penalty::custom;
    o.unbalanced = INF;
    o.unbalanced_target = 1;
    o.penalty_function_target = PenaltyFunction{&steepWall, nullptr};
    Plan p;
    p.p = 2;
    p.source = {0, 1};
    p.target = {0, 0};
    p.mass = {1, 5 * z};
    p.cost = 1 + 5 * z;
    p.potential_source = {1, 1};
    p.potential_target = {0, 0};
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal(), "a wall read from the side of the mass only" + describe(c));
  }
  {
    // A negative amount.
    const auto x = line({0});
    const std::vector<double> a = {1};
    const Cloud X(x.data(), 1, a.data()), Y(x.data(), 1, a.data());
    Options o;
    o.threads = 1;
    o.transported_mass = -e;
    Plan p;
    p.p = 2;
    p.transported_mass = -e;
    p.potential_source = {0};
    p.potential_target = {0};
    p.potential_mass = 0;
    check(!deblais::certify<3>(X, Y, p, o).optimal(), "a negative amount certified");
  }
  {
    // A first point without mass over its capacity 1/3 by 5 2^-34 / 3: rounded to nearest,
    // that excess lost 2^-97 / 3, exactly the mass the plan failed to move 2^50 away.
    const double L = std::ldexp(1., 50);
    const double b1 = 0x1.5555555555555p-3, b2 = 0x1.5555555555000p-57;
    const auto x = line({0, L, L});
    const std::vector<double> b = {0.75, b1, b2};
    const Cloud X(x.data(), 3), Y(x.data(), 3, b.data());
    Options o;
    o.threads = 1;
    o.transported_mass = 0.5;
    Plan p;
    p.p = 2;
    p.transported_mass = 0.5;
    p.source = {0, 1, 2};
    p.target = {0, 1, 2};
    p.mass = {0x1.55555557p-2, b1, b2};
    p.potential_source = {0, 0, 0};
    p.potential_target = {0, 0, 0};
    p.potential_mass = 0;
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal(), "an excess of an exact probability rounded away" + describe(c));
  }
  {
    // Equal totals: the amount snaps on the side with masses, whichever the solver takes as
    // its source.
    const auto x = line({0, 0}), y = line({1, 1});
    const std::vector<double> h = {0.5, 0.5};
    for (const auto orientation : {deblais::Orientation::automatic, deblais::Orientation::swapped}) {
      Options o;
      o.threads = 1;
      o.orientation = orientation;
      o.transported_mass = 1 + std::ldexp(1., -52);
      const Cloud X(x.data(), 2, h.data()), Y(x.data(), 2);
      const Plan p = deblais::solve<3>(X, Y, o);
      check(deblais::certify<3>(X, Y, p, o).optimal(0), "an amount snapped on either orientation");
      o.transported_mass = 15. / 16;
      o.mass_sum_epsilon = 0.1;
      const Cloud U(x.data(), 2), V(y.data(), 2, h.data());
      const Plan q = deblais::solve<3>(U, V, o);
      const auto c = deblais::certify<3>(U, V, q, o);
      check(c.optimal() && std::abs(q.cost - 1) < 1e-15, "a tie snapped on the target side" + describe(c));
    }
  }
  {
    // Totals 2^-52 apart are not a tie, in any orientation: the amount stands below an implicit
    // total, snaps to a smaller explicit one, and m=1 snaps to double thirds that sum below 1.
    const double ulp = std::ldexp(1., -52);
    const auto x = line({0}), y = line({0, std::ldexp(1., 26)}), z = line({0, 4}), w = line({0, 0, 0});
    const std::vector<double> b = {1 - ulp, 2 * ulp}, c = {7. / 8, 1. / 16}, thirds = {1. / 3, 1. / 3, 1. / 3};
    struct Case {
      Cloud X, Y;
      double m, epsilon, cost;
    };
    const Case cases[] = {{Cloud(x.data(), 1), Cloud(y.data(), 2, b.data()), 1 - ulp, ulp, 0},
                          {Cloud(x.data(), 1), Cloud(z.data(), 2, c.data()), 7. / 8, 0.1, 1},
                          {Cloud(w.data(), 3), Cloud(w.data(), 3, thirds.data()), 1, ulp, 0}};
    for (const auto& k : cases)
      for (const auto orientation :
           {deblais::Orientation::automatic, deblais::Orientation::as_given, deblais::Orientation::swapped}) {
        Options o;
        o.threads = 1;
        o.orientation = orientation;
        o.transported_mass = k.m;
        o.mass_sum_epsilon = k.epsilon;
        const Plan p = deblais::solve<3>(k.X, k.Y, o);
        const auto r = deblais::certify<3>(k.X, k.Y, p, o);
        check(r.optimal() && std::abs(p.cost - k.cost) < 1e-12, "totals apart read as a tie" + describe(r));
      }
  }
  {
    // An empty plan whose relative gap (t + 2d) / (1 + 2d) passes t = 1e-9 by 2^-100: the
    // long double ratio rounded onto the tolerance.
    const double tol = 1e-9, tiny = std::ldexp(1., -100), h = std::ldexp(1., -29);
    const auto x = line({0, 0, 2, 2}), y = line({0, 0});
    const std::vector<double> a = {tol / 2, tiny, 1 - h, h - tol}, b = {tol / 2, tiny};
    const Cloud X(x.data(), 4, a.data()), Y(y.data(), 2, b.data());
    Options o;
    o.threads = 1;
    o.penalty = Penalty::total_variation;
    o.unbalanced = o.unbalanced_target = 1;
    Plan p;
    p.p = 2;
    p.cost = 1;
    p.potential_source = {0, 0, 1, 1};
    p.potential_target = {0, 0};
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal(), "a relative gap rounded onto the tolerance" + describe(c));
  }
  {
    // An excess over 1/5 that beats the tolerance by 9/16 of an ulp, once divided by 1/5.
    const auto x = line({0, 0, 0, 0, 0}), y = line({0, 0, 0});
    const Cloud X(x.data(), 5), Y(y.data(), 3);
    Options o;
    o.threads = 1;
    o.transported_mass = 0.25;
    Plan p;
    p.p = 2;
    p.transported_mass = 0.25;
    p.source = {0, 0, 0, 1};
    p.target = {0, 1, 2, 0};
    p.mass = {0.2, 0x1.b7cdfc03e2422p-33, std::ldexp(1., -86), 0.05};
    p.potential_source = {0, 0, 0, 0, 0};
    p.potential_target = {0, 0, 0};
    p.potential_mass = 0;
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal(), "a relative excess rounded to the tolerance" + describe(c));
  }
  {
    // An amount exceeded by 2^-1073 in 4: a relative error of 2^-1075 is not a zero.
    const auto x = line({0, 0});
    const std::vector<double> a = {4, 4};
    const Cloud X(x.data(), 2, a.data()), Y(x.data(), 2, a.data());
    Options o;
    o.threads = 1;
    o.transported_mass = 4;
    Plan p;
    p.p = 2;
    p.transported_mass = 4;
    p.source = {0, 1};
    p.target = {0, 1};
    p.mass = {4, std::ldexp(1., -1073)};
    p.potential_source = {0, 0};
    p.potential_target = {0, 0};
    p.potential_mass = 0;
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal(0), "a relative error below the doubles" + describe(c));
  }
  {
    // Gaps of exp(-1000) under Kullback-Leibler: positive, below the doubles, not zero.
    const auto x = line({0}), y = line({50});
    const std::vector<double> a = {1};
    const Cloud X(x.data(), 1, a.data()), Y(y.data(), 1, a.data());
    Options o;
    o.threads = 1;
    o.penalty = Penalty::kullback_leibler;
    o.unbalanced = o.unbalanced_target = 1;
    Plan p;
    p.p = 2;
    p.cost = 2;
    p.potential_source = {1000};
    p.potential_target = {1000};
    const auto c = deblais::certify<3>(X, Y, p, o);
    check(!c.optimal(0) && c.strict_gap > 0, "a gap of exp(-1000) rounded to zero" + describe(c));
  }
}
}  // namespace

int main() {
  solverPlans();
  falseOptima();
  zeroMassUnderTotalVariation();
  partial();
  partialHeavySources();
  rounding();
  mixtureSplit();
  zeroDual();
  kullbackFarBelow();
  hellingerWithoutMass();
  heavySourcesFixedTargets();
  heavyPointFromPlan();
  malformed();
  strictContract();
  std::cout << "penalty certificate: all checks passed\n";
  return 0;
}
