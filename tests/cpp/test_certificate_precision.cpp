// SPDX-License-Identifier: MIT OR Apache-2.0
#include <deblais/certificate.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {
void check(bool passed, const char* message) {
  if (!passed) throw std::runtime_error(message);
}

void gaugeInvariance() {
  const double u = 0x1p-65;
  const double x[] = {0, 1}, y[] = {1, 1, 1, 1, 1, 0}, a[] = {1, 1};
  const std::vector<double> b{0.5, u, u, 0.5 - 0x1p-53, 0x1p-53 - 2 * u, 1};
  const deblais::Cloud source{x, 2, a}, target{y, b.size(), b.data()};
  deblais::Plan p;
  p.source = {0, 0, 0, 0, 0, 1};
  p.target = {0, 1, 2, 3, 4, 5};
  p.mass = b;
  for (double h : {0., 0x1p65, -0x1p65}) {
    p.potential_source.assign(2, h);
    p.potential_target.assign(b.size(), -h);
    const auto c = deblais::certify<1>(source, target, p);
    check(c.primal == 2 && c.dual == 0 && c.gap == 1 && c.feasible_gap == 1, "gauge changed the objectives");
    check(c.marginal_error == 0 && c.local_marginal_error == 0 && !c.optimal(), "inexact marginals or verdict");
  }

  // (A/B)b need not have a representable normalization factor. Here 1/3
  // times the target mass is exactly one, independent of the dual gauge.
  const double one[] = {1}, three[] = {3};
  p.source = p.target = {0};
  p.mass = {1};
  p.potential_source = {0x1p100};
  p.potential_target = {-0x1p100};
  check(deblais::certify<1>({x, 1, one}, {x, 1, three}, p).optimal(0), "rounded target rescaling");
}

void implicitProbabilities() {
  const double x[] = {0, 0, 0}, y[] = {1, 1, 1, 1, 1}, ones[] = {1, 1, 1, 1, 1};
  deblais::Plan p;
  p.source = {0, 1, 2};
  p.target = {0, 0, 0};
  p.mass.assign(3, 1. / 3);
  p.potential_source.assign(3, 1);
  p.potential_target = {0};
  for (bool full : {false, true}) {
    // The three binary64 shipments sum to 1 - 2^-54, while the
    // requested masses are exactly 1/3 per source and 1 at the target.
    const auto c = deblais::certify<1>({x, 3}, {y, 1, ones}, p, full);
    check(c.primal == 1 && c.dual == 1 && c.gap == 0x1p-54, "implicit probability objective residual");
    check(c.marginal_error == 0x1p-54 && c.local_marginal_error == 0x1p-54, "implicit probability residual");
    check(!c.optimal(0) && c.optimal() == full, "implicit probability strict verdict");
    if (full) {
      check(c.feasible_gap == c.gap && c.dual_violation == 0 && c.marginal_cost_bound == c.gap,
            "implicit probability full diagnostics");
    } else {
      check(std::isnan(c.feasible_gap) && std::isnan(c.dual_violation) && std::isnan(c.marginal_cost_bound),
            "implicit probability partial diagnostics");
    }
  }

  p.source.clear();
  p.target.clear();
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 5; ++j) {
      p.source.push_back(i);
      p.target.push_back(j);
    }
  p.potential_target.assign(5, 0);
  for (bool implicit_source : {false, true}) {
    for (bool implicit_target : {false, true}) {
      const double total = implicit_source ? 1 : 3;
      p.mass.assign(15, total / 16);
      const auto c =
          deblais::certify<1>({x, 3, implicit_source ? nullptr : ones}, {y, 5, implicit_target ? nullptr : ones}, p);
      // Rows contain 5/16 and columns 3/16 of the requested total.
      check(c.primal == total * 15 / 16 && c.dual == total, "normalized uniform objectives");
      check(c.marginal_error == 1. / 48 && c.local_marginal_error == 1. / 16, "normalized uniform marginals");
      check(c.gap == 1. / 15 && c.feasible_gap == c.gap && c.marginal_cost_bound == c.gap && c.dual_violation == 0,
            "normalized uniform cost and dual repairs");
    }
  }

  // At prices (1,1,4), restoring 1/3 on each forest edge costs 1/2
  // above the reported 3/2. Bounding all prices by the squared diameter
  // would give an extra cost of 9/4.
  const double forest[] = {0, 0, 3};
  p.source = {0, 1, 2};
  p.target = {0, 0, 0};
  p.mass.assign(3, .25);
  p.potential_source = {1, 1, 4};
  p.potential_target = {0};
  const auto repaired = deblais::certify<1>({forest, 3}, {y, 1}, p);
  check(repaired.primal == 1.5 && repaired.dual == 2 && repaired.marginal_cost_bound == 1. / 3,
        "implicit forest repair units");
}

void objectiveTails() {
  // Both objectives straddle binary64 midpoints. The positive tail of the
  // exact sum is smaller than one long-double ulp of its leading term.
  const double u = std::numeric_limits<double>::denorm_min();
  for (double main_mass : {0.5, 2.5}) {
    for (double tail : {0., 0x1p-100}) {
      const double weights[] = {main_mass, tail};
      const double zero[] = {0, 0}, points[] = {0x1p-537, 0x1p-538};
      deblais::Plan plan;
      plan.source = plan.target = {0, 1};
      plan.mass = {main_mass, tail};
      plan.potential_source = {0, 0};
      plan.potential_target = {-u, -u};
      const auto c = deblais::certify<1>({zero, 2, weights}, {points, 2, weights}, plan);
      const double rounded = (std::floor(main_mass) + (tail > 0 ? 1 : 0)) * u;
      check(c.primal == rounded && c.dual == -rounded, "subnormal objective midpoint");
    }
  }
  // The two unit prices agree to binary64 precision. Their difference
  // times 2^512 rounds to -2^-287, even though the last squared coordinate
  // (2^-600)^2 cannot be stored before the signed shipments cancel.
  {
    const double x[] = {0x1p-200, 0x1p-200}, y[] = {0, 0, 0, 0x1p-600};
    deblais::Plan plan;
    plan.source = {0, 0};
    plan.target = {0, 1};
    plan.mass = {-0x1p512, 0x1p512};
    plan.potential_source = {0};
    plan.potential_target = {0, 0};
    const auto c = deblais::certify<2>({x, 1}, {y, 2}, plan);
    check(c.primal == -0x1p-287 && !c.optimal(), "signed cancellation of normalized squared prices");
  }
  // The target average is -u/2; scaling it to the exact source total
  // 1+2^-100 puts it just below the negative midpoint. Keep the signed
  // primal diagnostic on this invalid externally supplied plan as well.
  {
    const double a[] = {1, 0x1p-100}, b[] = {1, 1};
    const double x[] = {0, 0}, y[] = {0x1p-537, 0x1p-538};
    deblais::Plan plan;
    plan.source = plan.target = {0, 1};
    plan.mass = {-0.5, -0x1p-100};
    plan.potential_source = {0, 0};
    plan.potential_target = {-u, 0};
    for (bool full : {false, true}) {
      const auto c = deblais::certify<1>({x, 2, a}, {y, 2, b}, plan, full);
      check(c.primal == -u && c.dual == -u && std::isinf(c.marginal_error) && !c.optimal(),
            "normalized signed subnormal objectives");
    }
  }
  // The fourth power alone is below binary64 range. Its signed shipment
  // is representable, so evaluate the product before rounding the price.
  {
    const double x[] = {0}, y[] = {0x1p-280}, a[] = {0x1p70};
    deblais::Plan plan;
    plan.p = 4;
    plan.source = plan.target = {0};
    plan.potential_source = plan.potential_target = {0};
    for (double sign : {-1., 1.}) {
      plan.mass = {sign * a[0]};
      const auto c = deblais::certify<1>({x, 1, a}, {y, 1, a}, plan);
      check(c.primal == sign * 0x1p-1050, "subnormal powered shipment");
    }
  }
  const double r = 0x1p40, x[] = {0, r}, y[] = {r + 1, 0}, a[] = {1, 1};
  deblais::Plan p;
  p.source = {0, 1};
  p.target = {1, 0};
  p.mass = {1, 1};
  p.potential_source = {r * r, 0};
  p.potential_target = {1, -r * r};
  const auto unit = deblais::certify<1>({x, 2, a}, {y, 2, a}, p);
  check(unit.dual == 1 && unit.primal == 1 && unit.optimal(0), "unit lost from the dual objective");

  // The product (1+2^-52)^2 leaves 2^-104 after subtracting its two
  // leading terms. This tail is smaller than one extended-precision ulp.
  const double weight[] = {1 + 0x1p-52, 1}, zeros[] = {0, 0};
  p.source = p.target = {0, 1};
  p.mass = {weight[0], 1};
  p.potential_source = {weight[0], 0};
  p.potential_target = {0, -(1 + 0x1p-51)};
  const auto product = deblais::certify<1>({zeros, 2, weight}, {zeros, 2, weight}, p, false);
  check(product.dual == 0x1p-104 && product.gap == product.dual, "lost a dual product tail");

  const double origin[] = {0, 0}, targets[] = {r, 1, r, 0}, b[] = {1, 0};
  p.source = p.target = {0};
  p.mass = {1};
  p.potential_source = {2 * r * r};
  p.potential_target = {0, 0};
  // Subtracting the largest row violation leaves a feasible dual R². The
  // only shipped arc costs R²+1, and its target is visited first.
  const auto repaired = deblais::certify<2>({origin, 1}, {targets, 2, b}, p);
  check(repaired.feasible_gap == 0x1p-80, "lost a unit in the row repair");

  // (2^70-1)^2 differs from f+g by exactly one. The distance itself is
  // already rounded on platforms with a 64-bit long-double significand.
  const double far[] = {0x1p70}, near[] = {1};
  p.potential_source = {0x1p140};
  p.potential_target = {-0x1p71};
  const auto square = deblais::certify<1>({far, 1}, {near, 1}, p);
  check(square.gap == 0x1p-140 && square.feasible_gap == square.gap && !square.optimal(0),
        "zero tolerance lost the tail of a squared distance");
}

void poweredCostTails() {
  const double r = 0x1p70, weights[] = {1, 1};
  const double a[] = {1, r}, b[] = {0, r};
  deblais::Plan plan;
  plan.source = plan.target = {0, 1};
  plan.mass = {1, 1};
  for (double p : {1., 1.5}) {
    plan.p = p;
    const double g = std::pow(r, p);
    plan.potential_source = {0, -g};
    plan.potential_target = {1, g};
    const auto c = deblais::certify<1>({a, 2, weights}, {b, 2, weights}, plan);
    check(c.primal == 1 && c.dual == 1 && c.gap == 0, "powered objective");
    check(c.feasible_gap >= 1 && !c.optimal(), "powered row repair lost a unit");
    if (p == 1) check(c.feasible_gap == 1 && c.dual_violation == 1 / r, "axis-aligned norm repair");
  }
  // The cross arc is the hypotenuse of a (3,4,5) triangle scaled by R-1.
  // An extra orthogonal unit makes its length irrational with nearly the same violation.
  for (double z : {0., 1.}) {
    const double x[] = {3, 4, z, 3 * r, 4 * r, 0}, y[] = {0, 0, z, 3 * r, 4 * r, 0};
    plan.p = 1;
    plan.potential_source = {0, -5 * r};
    plan.potential_target = {5, 5 * r};
    const auto c = deblais::certify<3>({x, 2, weights}, {y, 2, weights}, plan);
    check(c.primal == 5 && c.gap == 0 && c.feasible_gap == 1 && !c.optimal(), "Euclidean row repair");
  }
  // The shipped distance sqrt(R²-1) has a tail below long-double
  // precision. A support-only check must account for its uncertainty.
  const double far[] = {r * r}, one[] = {1};
  plan.source = plan.target = {0};
  plan.mass = {1};
  plan.p = 0.5;
  plan.potential_source = {r};
  plan.potential_target = {0};
  const auto partial = deblais::certify<1>({far, 1}, {one, 1}, plan, false);
  check(partial.gap > 0 && !partial.optimal(0) && !partial.optimal(), "uncertain powered primal");

  // An ordinary fractional-power optimum remains identifiable, even at
  // zero tolerance when the powered distance is exactly one.
  const double x[] = {0}, y[] = {1};
  plan.p = 1.1;
  plan.potential_source = {1};
  plan.potential_target = {0};
  check(deblais::certify<1>({x, 1}, {y, 1}, plan).optimal(0), "unit powered cost");
}

void normalizedMarginalRange() {
  deblais::Plan p;
  p.source = p.target = {0, 1};
  p.potential_source = p.potential_target = {0, 0};
  for (int exponent : {-600, 600}) {
    const double m = std::ldexp(1., exponent);
    const double x[] = {0, std::ldexp(1., -exponent / 2)};
    const double a[] = {m, m}, b[] = {m / 2, std::nextafter(1.5 * m, 2 * m)};
    p.mass = {m, m};
    for (bool full : {false, true}) {
      const auto c = deblais::certify<1>({x, 2, a}, {x, 2, b}, p, full);
      check(c.marginal_error == 0.25 && c.local_marginal_error == std::nextafter(1., 2.),
            "normalized column residual outside working exponent range");
      check(!c.optimal(0) && !c.optimal(), "costly marginal error passed certification");
      // The exact repair is (2^52+1)/(2^53+1). Permit rounding upwards.
      check(full ? c.marginal_cost_bound >= 0.5 && c.marginal_cost_bound <= std::nextafter(0.5, 1.)
                 : std::isnan(c.marginal_cost_bound),
            "normalized marginal repair in objective units");
    }
    const double powered_points[] = {0, std::ldexp(1., -2 * exponent / 3)};
    p.p = 1.5;
    const auto powered = deblais::certify<1>({powered_points, 2, a}, {powered_points, 2, b}, p);
    check(powered.marginal_cost_bound >= 0.5 && powered.marginal_cost_bound <= std::nextafter(0.5, 1.) &&
              !powered.optimal(),
          "powered repair under extreme normalization");
    p.p = 2;
    const double inactive[] = {0, b[1]};
    p.mass[1] = 0;
    const auto c = deblais::certify<1>({x, 2, a}, {x, 2, inactive}, p);
    check(c.marginal_error == 1 && std::isinf(c.local_marginal_error) && !c.optimal(),
          "missing shipment and positive flow to an inactive target");
  }
  const double u = std::numeric_limits<double>::denorm_min(), zeros[] = {0, 0};
  const double raw[] = {2 * u, 3 * u};
  p.mass = {0.5, 0.5};
  for (bool full : {false, true}) {
    const auto c = deblais::certify<1>({zeros, 2}, {zeros, 2, raw}, p, full);
    check(c.marginal_error == 0.1 && c.local_marginal_error == 0.25 && !c.optimal(),
          "implicit source with subnormal target weights");
    p.mass = {2 * u, 3 * u};
    const auto t = deblais::certify<1>({zeros, 2, raw}, {zeros, 2}, p, full);
    check(t.marginal_error == 0.1 && t.local_marginal_error == 0.2 && !t.optimal(),
          "implicit target with subnormal source weights");
    p.mass = {0.5, 0.5};
  }
}

void pairCostRange() {
  // A diagonal plan with zero cost. Only pairs from the left column to
  // the right violate the supplied potentials. 258 sites exercise the
  // lattice search; a single pair of sites exercises the ordinary loop.
  const double price = 3 * 0x1p1022;
  for (int height : {1, 129}) {
    const int n = 2 * height;
    std::vector<double> x(2 * n), weights(n, 1. / 256);
    deblais::Plan p;
    for (int i = 0; i < n; ++i) {
      x[2 * i] = i < height ? 0 : 0x1p512;
      x[2 * i + 1] = i % height;
      p.source.push_back(i);
      p.target.push_back(i);
      p.mass.push_back(weights[i]);
      p.potential_source.push_back(i < height ? price : -price);
      p.potential_target.push_back(-p.potential_source.back());
    }
    const deblais::Cloud cloud(x.data(), n, weights.data());
    const auto full = deblais::certify<2>(cloud, cloud, p);
    const auto partial = deblais::certify<2>(cloud, cloud, p, false);
    check(full.dual_violation == 0.5 && full.feasible_gap == height * 0x1p1015 && !full.optimal(),
          "unshipped squared price above binary64 range");
    check(partial.gap == 0 && !partial.optimal(0) && std::isnan(partial.dual_violation),
          "partial check measured off-support prices");
  }
  const double u = std::numeric_limits<double>::denorm_min();
  const double tiny[] = {0, 0x1p-600}, unit[] = {1, 1};
  deblais::Plan p;
  p.source = p.target = {0, 1};
  p.mass = {1, 1};
  p.potential_source = {u, -u};
  p.potential_target = {-u, u};
  const auto small = deblais::certify<1>({tiny, 2, unit}, {tiny, 2, unit}, p);
  check(small.dual_violation == 0x1p127 && small.feasible_gap == 2 * u && !small.optimal(),
        "unshipped squared price below binary64 range");
  const double large[] = {0, price};
  p.p = 1;
  p.potential_source = {price, -price};
  p.potential_target = {-price, price};
  const auto norm = deblais::certify<1>({large, 2, unit}, {large, 2, unit}, p);
  check(norm.dual_violation >= 1 && norm.feasible_gap >= price && !norm.optimal(),
        "overflowing sum of potentials at a powered price");
}

void rootResidualRange() {
  const double zero[] = {0, 0}, weight[] = {1};
  for (int e : {-200, -270, -300, -400}) {
    const double t = std::ldexp(1., e), y[] = {1, t};
    deblais::Plan p;
    p.p = 1;
    p.source = p.target = {0};
    p.mass = {1};
    p.potential_source = {1};
    p.potential_target = {t * t / 2};
    for (bool full : {false, true}) {
      const auto c = deblais::certify<2>({zero, 1, weight}, {y, 1, weight}, p, full);
      check(c.primal == 1 && c.dual == 1 && c.gap > 0 && !c.optimal(0) && c.optimal() == full,
            "a square-root expansion lost its final residual");
    }
  }
  // m*(r+d-sqrt(r²+t²)) is close to 2^17 even though the residual
  // (r+d)²-(r²+t²)=d² falls below binary64. Only the unused pair is invalid.
  const double r = 0x1p-350, t = 0x1p-445, d = 0x1p-541, m = 0x1p750;
  const double x[] = {r, t, 0, 0}, weights[] = {m, m};
  deblais::Plan p;
  p.p = 1;
  p.source = p.target = {0, 1};
  p.mass = {m, m};
  p.potential_source = {r, -d};
  p.potential_target = {-r, d};
  const deblais::Cloud cloud(x, 2, weights);
  const auto full = deblais::certify<2>(cloud, cloud, p);
  check(full.primal == 0 && full.dual == 0 && full.feasible_gap >= 0x1p16 && !full.optimal(),
        "root residual magnified by a requested marginal");
  const auto partial = deblais::certify<2>(cloud, cloud, p, false);
  check(partial.gap == 0 && !partial.optimal(0), "a check without the pairs certifies nothing");
}

void localMarginals() {
  const double t = 0x1p-54, points[] = {0, 0}, masses[] = {t, 1};
  deblais::Plan p;
  p.source = {1, 1};
  p.target = {0, 1};
  p.mass = {t, 1};
  p.potential_source = p.potential_target = {0, 0};
  for (bool full : {false, true}) {
    const auto c = deblais::certify<1>({points, 2, masses}, {points, 2, masses}, p, full);
    check(c.gap == 0 && c.marginal_error <= t && c.local_marginal_error == 1 && !c.optimal(),
          "a source with no flow passed the marginal check");
  }
  std::swap(p.source, p.target);
  const auto c = deblais::certify<1>({points, 2, masses}, {points, 2, masses}, p);
  check(c.local_marginal_error == 1 && !c.optimal(), "a target with no flow passed the marginal check");
  const double zero[] = {0, 1};
  std::swap(p.source, p.target);
  const auto inactive = deblais::certify<1>({points, 2, zero}, {points, 2, zero}, p);
  check(std::isinf(inactive.local_marginal_error) && !inactive.optimal(), "flow into a zero-mass target");
}
void costlyMarginalRepair() {
  const double t = 0x1p-54, far = 0x1p27;
  const double x[] = {0, 0, far}, y[] = {0, far, far}, a[] = {t, 1, 1}, b[] = {1, t, 1};
  deblais::Plan p;
  p.source = {0, 1, 2, 2};
  p.target = {0, 0, 1, 2};
  p.mass = {t, 1, t, 1};
  p.potential_source = p.potential_target = {0, 0, 0};
  const auto invalid = deblais::certify<1>({x, 3, a}, {y, 3, b}, p);
  check(invalid.local_marginal_error == t && invalid.primal == 0, "tiny imbalance hidden by a zero price");
  check(invalid.marginal_cost_bound == 1 && !invalid.optimal(), "cost of restoring a disconnected marginal");
  const double close_x[] = {0, 0, 1}, close_y[] = {0, 1, 1};
  const auto small = deblais::certify<1>({close_x, 3, a}, {close_y, 3, b}, p);
  check(small.primal == 0 && small.marginal_cost_bound == t && !small.optimal(),
        "zero objective requires a zero-cost marginal repair");
  // The same rounding error on a feasible forest can be removed at zero cost.
  p.source = {0, 1, 1, 2};
  p.target = {0, 0, 1, 2};
  p.potential_source = {far * far, far * far, 0};
  p.potential_target = {-far * far, 0, 0};
  const auto valid = deblais::certify<1>({x, 3, a}, {y, 3, b}, p);
  check(valid.primal == 1 && valid.marginal_cost_bound == 0 && valid.optimal(), "exact flow on a feasible forest");
}

void signedRadicalObjectives() {
  const double zero[] = {0, 0}, radius = 0x1p850;
  const double x[] = {radius, radius, 3 * radius, 3 * radius, 1, 0};
  deblais::Plan q;
  q.p = 9;
  q.source = {0, 1, 2};
  q.target = {0, 0, 0};
  q.mass = {19683, -1, 1};
  q.potential_source = {0, 0, 0};
  q.potential_target = {0};
  for (bool full : {false, true}) {
    const auto c = deblais::certify<2>({x, 3}, {zero, 1}, q, full);
    check(c.primal == 1 && !c.optimal(), "signed rationally proportional radicals");
  }

  const double s = 1 + 0x1p-40, close[] = {s, 0x1p-150, s, 0};
  q.p = 0x1p40;
  q.source = {0, 1};
  q.target = {0, 0};
  q.mass = {0x1p256, -0x1p256};
  q.potential_source = {0, 0};
  for (bool full : {false, true}) {
    const auto c = deblais::certify<2>({close, 2}, {zero, 1}, q, full);
    check(c.primal == 0x1.5bf0a8b14210cp-4 && !c.optimal(), "signed high powers away from unit price");
  }

  // A tenth difference of (R^2 + k^2*t^2)^20 is positive and exceeds
  // binary64: its first surviving term is binom(20,5)*10!*R^30*t^10.
  // An exhausted precision budget must not give an unproved point value.
  const double R = 0x1p1000, t = std::numeric_limits<double>::denorm_min();
  std::vector<double> many;
  q = deblais::Plan();
  q.p = 40;
  int choose = 1;
  for (int k = 0; k <= 10; ++k) {
    many.insert(many.end(), {R, k * t});
    q.source.push_back(k);
    q.target.push_back(0);
    q.mass.push_back(k % 2 ? -choose : choose);
    q.potential_source.push_back(0);
    choose = choose * (10 - k) / (k + 1);
  }
  q.potential_target = {0};
  const auto unresolved = deblais::certify<2>({many.data(), 11}, {zero, 1}, q, false);
  check(!unresolved.optimal() &&
            (std::isnan(unresolved.primal) || unresolved.primal == std::numeric_limits<double>::infinity()),
        "unproved signed result at precision limit");
}

void ordinaryPowerObjectives() {
  const double x[] = {1, 0x1p-50, 1, 0}, y[] = {0, 0};
  deblais::Plan q;
  q.source = {0, 1};
  q.target = {0, 0};
  q.mass = {0x1p100, -0x1p100};
  q.potential_source = {0, 0};
  q.potential_target = {0};
  // 2^100*((1+2^-100)^(p/2)-1) rounds to p/2 on these inputs.
  for (double p : {.125, .5, 1., 1.5, 2., 3., 4., 256., 1024., 1025.}) {
    q.p = p;
    for (bool full : {false, true}) {
      const auto c = deblais::certify<2>({x, 2}, {y, 1}, q, full);
      check(c.primal == p / 2 && !c.optimal(), "signed ordinary-power objective");
    }
  }
}

void smallPowerObjectives() {
  const double x[] = {0, 10, 20}, y[] = {.25, 12, 21}, masses[] = {.5, .5, 0x1p-53};
  deblais::Plan plan;
  plan.p = 0x1p-100;
  plan.source = plan.target = {0, 1, 2};
  plan.mass.assign(masses, masses + 3);
  plan.potential_source.assign(3, 1);
  plan.potential_target.assign(3, 0);
  for (bool full : {false, true}) {
    // At p=0 the cost is exactly halfway to the next double. Its
    // derivative is (log(.25)+log(2))/2 < 0.
    const auto c = deblais::certify<1>({x, 3, masses}, {y, 3, masses}, plan, full);
    check(c.primal == 1, "wrong side of a small-power midpoint");
  }

  const double radii[] = {2, .5, 1}, zero[] = {0};
  plan.target = {0, 0, 0};
  plan.potential_target = {0};
  plan.mass = {1, 0, -1};
  auto evaluate = [&]() { return deblais::certify<1>({radii, 3}, {zero, 1}, plan, false); };
  const double logarithm = std::log(2.);
  for (double p : {0x1p-100, 0x1p-500, 0x1p-1000, 0x1p-1074}) {
    plan.p = p;
    const auto c = evaluate();
    check(c.primal == p * logarithm && !c.optimal(), "small-power signed first difference");
  }
  plan.p = 0x1p-100;
  plan.mass = {1, 1, -2};
  const auto second = evaluate();
  check(second.primal == 0x1.ebfbdff82c58fp-202 && !second.optimal(),
        "small-power second difference lost after first-order cancellation");
}

}  // namespace

int main() {
  costlyMarginalRepair();
  gaugeInvariance();
  implicitProbabilities();
  objectiveTails();
  poweredCostTails();
  smallPowerObjectives();
  ordinaryPowerObjectives();
  signedRadicalObjectives();
  localMarginals();
  normalizedMarginalRange();
  pairCostRange();
  rootResidualRange();
  return 0;
}
