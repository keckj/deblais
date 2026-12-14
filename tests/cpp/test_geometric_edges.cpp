// SPDX-License-Identifier: MIT OR Apache-2.0
#include <deblais/deblais.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void check(bool passed, const char* message) {
  if (!passed) throw std::runtime_error(message);
}

void lineFlows() {
  const std::vector<double> x{0, std::ldexp(1.0, 27)}, y{0, 0};
  for (double small : {std::ldexp(1.0, -54), std::ldexp(1.0, -180)}) {
    const std::vector<double> a{1, small};
    for (const std::vector<double>& b : {a, std::vector<double>{small, 1}}) {
      const auto p = deblais::solve<1>({x.data(), 2, a.data()}, {y.data(), 2, b.data()});
      check(p.cost == small * x[1] * x[1], "the last source must contribute its full cost");
      check(p.source.back() == 1 && p.mass.back() == small, "lost positive source mass");
      if (b[0] == small)
        check(p.size() == 3 && p.target.front() == 0 && p.mass.front() == small, "lost positive target mass");
    }
  }

  // The totals round to the same double but differ by one ulp of the
  // final mass. Normalization introduces a cross shipment of magnitude
  // |tiny-last|/(1+last), which rounds to |tiny-last| at this scale.
  const double tiny = std::ldexp(1.0, -80);
  const double a[] = {1, tiny};
  for (double last : {std::nextafter(tiny, 0.0), std::nextafter(tiny, 1.0)}) {
    const double b[] = {1, last};
    const auto p = deblais::solve<1>({x.data(), 2, a}, {y.data(), 2, b});
    check(p.size() == 3 && p.mass.back() == std::min(tiny, last), "lost terminal overlap");
    check(p.source[1] == (last < tiny ? 1 : 0) && p.target[1] == (last < tiny ? 0 : 1) &&
              p.mass[1] == std::abs(tiny - last),
          "incorrect normalized cross shipment");
  }

  const double R = x[1], target[] = {0, R + 1};
  const deblais::Cloud source{x.data(), 2}, shifted{target, 2};
  const auto p = deblais::solve<1>(source, shifted);
  check(p.cost == 0.5 && deblais::certify<1>(source, shifted, p).optimal(), "nonoptimal line potentials");

  // Anchoring the first (distant, light) source makes the unit costs on
  // the two heavy arcs disappear from the dual in double precision.
  const double far[] = {-R, 0, 1}, near[] = {0, 1, 2};
  const double weights[] = {std::ldexp(1.0, -54), 1, 1};
  const deblais::Cloud X{far, 3, weights}, Y{near, 3, weights};
  const auto repaired = deblais::solve<1>(X, Y);
  const auto certificate = deblais::certify<1>(X, Y, repaired);
  check(repaired.status == deblais::Status::optimal && repaired.cost == 3, "line dual recovery status");
  check(certificate.dual == 3 && certificate.optimal(), "line dual recovery value");

  // Unit-cost arcs in both clusters and a positive cross-cluster shipment.
  // A representable offset for one cluster loses units in the other.
  const double H = std::ldexp(1.0, 30);
  const double left[] = {0, 1, 1, H, H + 1}, right[] = {1, 2, H, H + 1, H + 2};
  const double bridge[] = {1, 1, std::ldexp(1.0, -60), 1, 1};
  const deblais::Cloud L{left, 5, bridge}, T{right, 5, bridge};
  const auto stalled = deblais::solve<1>(L, T);
  check(stalled.status == deblais::Status::stalled && stalled.stats.max_violation >= 1, "unresolved line dual");
  check(!deblais::certify<1>(L, T, stalled).optimal(), "unresolved line certificate");
}

void normalizedLineCut() {
  const double points[] = {0, 0x1p30};
  const double a[] = {1, 1}, b[] = {1, std::nextafter(1., 2.)};
  const deblais::Cloud X{points, 2, a}, Y{points, 2, b};
  for (auto orientation : {deblais::Orientation::as_given, deblais::Orientation::swapped}) {
    deblais::Options o;
    o.orientation = orientation;
    const auto plan = deblais::solve<1>(X, Y, o);
    // The target total is 2 + 2^-52. The cross shipment is 2^-52 / total.
    check(plan.size() == 3 && plan.source[1] == 0 && plan.target[1] == 1 && plan.mass[1] == std::nextafter(0x1p-53, 0.),
          "normalized line shipment rounding");
    check(plan.cost == std::nextafter(128., 0.) && deblais::certify<1>(X, Y, plan).optimal(),
          "normalized line cut objective");
  }
}

void lineDualRounding(std::size_t n) {
  // Moving a small surplus from the first source to the last target makes
  // adjacent rows share a target. Costs stay small along the staircase,
  // while absolute prices grow through hundreds of spacing increments.
  const double surplus = std::ldexp(1.0, -12);
  std::vector<double> x(n), a(n, 1), b(n, 1);
  a.front() += surplus;
  a.back() -= surplus;
  double expected = 0;
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = (double)i + (double)(i % 7) * 0.07;
    if (i > 0) {
      const double dx = x[i] - x[i - 1];
      expected += surplus * dx * dx;
    }
  }
  const deblais::Cloud X{x.data(), n, a.data()}, Y{x.data(), n, b.data()};
  const auto plan = deblais::solve<1>(X, Y);
  check(plan.status == deblais::Status::optimal, "rounded staircase dual status");
  check(std::abs(plan.cost - expected) <= 1e-14 * expected, "adjacent shipment cost");
  check(deblais::certify<1>(X, Y, plan).optimal(), "rounded staircase dual certificate");
}

void euclideanNorm() {
  deblais::Options options;
  options.p = 1;
  const double origin[] = {0, 0}, mass[] = {1, 0};
  for (double d : {1e-200, 1e200}) {
    const double y[] = {d, d, 0, 0};
    const auto line = deblais::solve<1>({origin, 1}, {y, 1}, options);
    check(line.cost == d && line.potential_target[0] + line.potential_source[0] == d, "1D norm");
    const auto plane = deblais::solve<2>({origin, 1}, {y, 2, mass}, options);
    check(std::abs(plane.cost / std::hypot(d, d) - 1) < 1e-14, "2D norm");
    check(plane.potential_target[1] + plane.potential_source[0] == 0, "inactive target potential");
  }
}

void poweredNorm() {
  const double origin[] = {0, 0}, mass[] = {1, 0};
  for (double p : {0.5, 1.5}) {
    deblais::Options options;
    options.p = p;
    for (double d : {1e-200, 1e200}) {
      const double target[] = {d, d, 0, 0};
      const auto line = deblais::solve<1>({origin, 1}, {target, 1}, options);
      check(line.cost == std::pow(d, p), "powered distance on the line");
      const auto plane = deblais::solve<2>({origin, 1}, {target, 2, mass}, options);
      const double expected = std::pow(std::hypot(d, d), p);
      check(std::abs(plane.cost / expected - 1) < 1e-14, "powered distance in the plane");
      check(plane.potential_target[1] + plane.potential_source[0] == 0, "inactive target at zero distance");
    }
  }
}

template <int D>
void geometricCostRange() {
  const double origin[D] = {};
  double y[D] = {};
  for (bool potentials : {true, false}) {
    deblais::Options o;
    o.potentials = potentials;
    for (int sign : {-1, 1}) {
      y[0] = std::ldexp(1., sign * 600);
      const double mass = std::ldexp(1., -sign * 700);
      const deblais::Cloud source{origin, 1, &mass}, target{y, 1, &mass};
      const auto p = deblais::solve<D>(source, target, o);
      check(p.cost == std::ldexp(1., sign * 500), "weighted geometric cost outside the unit price range");
      if (potentials) {
        const auto c = deblais::certify<D>(source, target, p);
        check(c.primal == p.cost && (p.status == deblais::Status::stalled || c.optimal()),
              "unverified range-limited plan");
      }
      bool range_error = false;
      try {
        deblais::solve<D>({origin, 1}, {y, 1}, o);
      } catch (const std::overflow_error&) {
        range_error = sign > 0;
      } catch (const std::underflow_error&) {
        range_error = sign < 0;
      }
      check(range_error, "positive objective outside the double range");
    }
  }

  // Distinct coordinates at one inactive site overflow the unit cost. The
  // active zero objective still has the feasible all-zero dual.
  double x[2 * D] = {};
  x[D] = 0x1p600;
  const double mass[] = {1, 0};
  const deblais::Cloud source{x, 2, mass}, target{origin, 1};
  const auto identity = deblais::solve<D>(source, target);
  check(identity.cost == 0 && deblais::certify<D>(source, target, identity).optimal(0), "inactive far potential");
}

void poweredUnitResiduals() {
  deblais::Options o;
  o.threads = 1;
  o.p = 0x1p500;
  const double one = 1;
  for (double x : {-0x1p-500, 0x1p-500}) {
    const deblais::Cloud X{&x, 1}, Y{&one, 1};
    const auto plan = deblais::solve<1>(X, Y, o);
    const auto c = deblais::certify<1>(X, Y, plan);
    const double expected = std::exp(x < 0 ? 1. : -1.);
    check(std::abs(plan.cost - expected) < 1e-14 && plan.cost == c.primal, "powered axial residual");
    check(plan.status != deblais::Status::optimal || c.optimal(), "unverified powered axial distance");
  }

  o.p = 0x1p1000;
  const double zero[] = {0, 0}, point[] = {1, 0x1p-500};
  const deblais::Cloud A{zero, 1}, B{point, 1};
  const auto plane = deblais::solve<2>(A, B, o);
  check(std::abs(plane.cost - std::exp(.5)) < 1e-14 && deblais::certify<2>(A, B, plane).primal == plane.cost,
        "powered transverse residual");

  // (1-u)^2 + (r-s)^2 = 1 + u^2 - 2*r*s + s^2, since r^2=2*u.
  // Choosing r*s=u^2 switches the sign of the residual, whose leading
  // magnitude 2^-1198 lies below binary64. Both objectives are just
  // on the side of their respective midpoint nearest 1+2^-52.
  for (bool negative : {false, true}) {
    const double u = 0x1p-599, r = 0x1p-299, s = negative ? 0x1p-899 : 0.;
    const double expected = std::nextafter(1., 2.);
    const double weights[] = {negative ? expected : 1., 0x1p-53};
    const double x[] = {u, s, 0, u, s, 0}, y[] = {u, s, 1, 1, r, 0};
    const deblais::Cloud X{x, 2, weights}, Y{y, 2, weights};
    const auto plan = deblais::solve<3>(X, Y, o);
    check(plan.cost == expected && deblais::certify<3>(X, Y, plan).primal == expected,
          "powered arc correction lost before weighting");
  }

  // The change in the powered price is itself below binary64. Opposite
  // unit-price shipments cancel, exposing the representable weighted change.
  const double points[] = {1, 0, 1, 0x1p-800};
  deblais::Plan signed_plan;
  signed_plan.p = 0x1p500;
  signed_plan.source = {0, 0};
  signed_plan.target = {0, 1};
  signed_plan.mass = {-0x1p700, 0x1p700};
  signed_plan.potential_source = {0};
  signed_plan.potential_target = {0, 0};
  const auto signed_cost = deblais::certify<2>(A, {points, 2}, signed_plan);
  check(signed_cost.primal == 0x1p-401 && !signed_cost.optimal(), "underflowed weighted price correction");

  // Cancel the linear terms too: (1+4d)^n - 4(1+d)^n + 3 has
  // leading coefficient 6n(n-1)d² for d=2^-1530 and n=2^501.
  const double three[] = {1, 0, 1, 0x1p-765, 1, 0x1p-764};
  signed_plan.p = 0x1p502;
  signed_plan.source = {0, 0, 0};
  signed_plan.target = {0, 1, 2};
  signed_plan.mass = {3 * 0x1p1020, -0x1p1022, 0x1p1020};
  signed_plan.potential_target = {0, 0, 0};
  const auto second = deblais::certify<2>(A, {three, 3}, signed_plan);
  check(second.primal == 6 * 0x1p-1038 && !second.optimal(), "signed quadratic change in powered shipments");
}

void weightedUnitMidpoints() {
  deblais::Options o;
  o.p = 0x1p90;
  o.threads = 1;
  for (int exponent : {-500, -1021}) {
    const double base = std::ldexp(1., exponent);
    const double weights[] = {base, std::ldexp(base, -53)};
    for (double d : {-0x1p-740, 0x1p-740}) {
      const double x[] = {d, 0, d, 0}, y[] = {d, 1, 1, 0};
      const deblais::Cloud X{x, 2, weights}, Y{y, 2, weights};
      const auto plan = deblais::solve<2>(X, Y, o);
      const double expected = d < 0 ? std::nextafter(base, 1.) : base;
      check(plan.cost == expected && deblais::certify<2>(X, Y, plan).primal == expected,
            "a weighted change from unit price did not resolve the midpoint");
    }
  }

  deblais::Plan plan;
  plan.p = o.p;
  plan.potential_source = {0};
  plan.potential_target = {0, 0};
  for (double d : {-0x1p-590, 0x1p-590}) {
    const double x[] = {d, 0}, y[] = {d, 1, 1, 0};
    const deblais::Cloud X{x, 1}, Y{y, 2};
    for (double sign : {-1., 1.}) {
      // The signed price difference times 2^-575 has magnitude just
      // above half a subnormal for d < 0 and just below it for d > 0.
      plan.source = {0, 0};
      plan.target = {0, 1};
      plan.mass = {-sign * 0x1p-575, sign * 0x1p-575};
      const double small = d < 0 ? sign * std::numeric_limits<double>::denorm_min() : -sign * 0.;
      const auto low = deblais::certify<2>(X, Y, plan, false);
      check(low.primal == small && std::signbit(low.primal) == std::signbit(small),
            "signed weighted change at half a subnormal");

      // Start at the overflow midpoint and add the same signed price
      // difference. The partial base sum can overflow before the change.
      const double max = std::numeric_limits<double>::max();
      plan.source = {0, 0, 0, 0};
      plan.target = {0, 0, 0, 1};
      plan.mass = {sign * max, sign * 0x1p970, -sign * 0x1p-575, sign * 0x1p-575};
      const auto high = deblais::certify<2>(X, Y, plan, false);
      check(high.primal == sign * (d < 0 ? std::numeric_limits<double>::infinity() : max),
            "signed weighted change at the overflow midpoint");
    }
  }

  // The competing shipment on the last route lies below binary64
  // range. Its magnitude determines which change wins at the midpoint.
  const double d = 0x1p-740, pair[] = {d, 0, 0, 0}, targets[] = {d, 1, 1, 0, .5, 0};
  plan.p = 2049;
  plan.source = {0, 0, 1};
  plan.target = {0, 1, 2};
  plan.potential_source = {0, 0};
  plan.potential_target = {0, 0, 0};
  for (double sign : {-1., 1.}) {
    for (int exponent : {700, 900}) {
      plan.mass = {sign * 0x1p-500, sign * 0x1p-553, std::ldexp(sign, exponent)};
      const auto mixed = deblais::certify<2>({pair, 2}, {targets, 3}, plan, false);
      check(mixed.primal == sign * (exponent == 700 ? 0x1p-500 : std::nextafter(0x1p-500, 1.)),
            "underflowed competing shipment at a unit-price midpoint");
    }
  }

  // The departure from unit radius spans several ulps. Subtract the
  // two shipments before rounding 1 - (1-3*2^-51)^1025.5.
  const double offsets[] = {0, 3 * 0x1p-51}, endpoint = 1.;
  plan.p = 1025.5;
  plan.source = {0, 1};
  plan.target = {0, 0};
  plan.mass = {1, -1};
  plan.potential_target = {0};
  const auto fractional = deblais::certify<1>({offsets, 2}, {&endpoint, 1}, plan, false);
  check(fractional.primal == 0x1.808ffffffedf7p-40, "signed near-unit noninteger power");

  // Weights cancel the constant, linear and quadratic terms of (1+i²d)^n.
  // The leading cubic is 60*n*(n-1)*(n-2)*d³ with d=2^-600.
  const double r = 0x1p-300, x[] = {0, 0}, y[] = {1, 0, 1, r, 1, 2 * r, 1, 3 * r};
  plan.p = 0x1p91;
  plan.potential_source = {0};
  plan.source = {0, 0, 0, 0};
  plan.target = {0, 1, 2, 3};
  plan.mass = {-10 * 0x1p500, 15 * 0x1p500, -6 * 0x1p500, 0x1p500};
  plan.potential_target = {0, 0, 0, 0};
  const auto cubic = deblais::certify<2>({x, 1}, {y, 4}, plan, false);
  check(cubic.primal == 60 * 0x1p-1030, "cancelled weighted unit-price corrections");
}

void underflowedSimplexPrices() {
  const double d = 0x1p-600;
  const double x[] = {0, 0, d, 0}, y[] = {d, 0, 0, 0}, m[] = {0x1p700, 0x1p700};
  const deblais::Cloud source{x, 2, m}, target{y, 2, m};
  for (bool potentials : {true, false}) {
    deblais::Options o;
    o.potentials = potentials;
    const auto p = deblais::solve<2>(source, target, o);
    // The true optimum matches equal sites. Each mismatched unit shipment
    // costs 2^-1200 per unit and contributes exactly 2^-500 in mass units.
    double cost = 0;
    for (std::size_t k = 0; k < p.size(); ++k)
      if (x[2 * p.source[k]] != y[2 * p.target[k]]) cost += std::ldexp(p.mass[k], -1200);
    check(p.cost == cost && (cost == 0 || p.status == deblais::Status::stalled), "zero-price simplex claimed optimal");
  }
}

void simplexPriceRange() {
  for (auto orientation : {deblais::Orientation::as_given, deblais::Orientation::swapped}) {
    deblais::Options o;
    o.orientation = orientation;
    o.threads = 1;
    o.method = deblais::Method::simplex;
    for (double p : {1.5, 2., 7.}) {
      o.p = p;
      const double r = p == 1.5 ? 1e250 : p == 2 ? 1e172 : 1e75;
      const double m = p == 1.5 ? 1e-90 : p == 2 ? 1e-130 : 1e-300;
      const double x[] = {r, 0, 4 * r, 0}, y[] = {3 * r, 0, 0, 0}, a[] = {m, 2 * m}, b[] = {2 * m, m};
      const double expected = p == 1.5 ? 1e285 : p == 2 ? 1e214 : 1e225;
      for (bool potentials : {true, false}) {
        o.potentials = potentials;
        const auto single = deblais::solve<2>({x, 1, a}, {y + 2, 1, a}, o);
        check(std::abs(single.cost / expected - 1) < 1e-13, "range-limited singleton price");
        check(single.status == deblais::Status::stalled, "unrepresentable singleton dual");
        const auto plan = deblais::solve<2>({x, 2, a}, {y, 2, b}, o);
        check(plan.size() == 2 && plan.target[0] == 1 && plan.target[1] == 0 && plan.mass[0] == m &&
                  plan.mass[1] == 2 * m,
              "range-limited weighted assignment");
        check(std::abs(plan.cost / (3 * expected) - 1) < 1e-13 && plan.status == deblais::Status::stalled,
              "range-limited geometric objective or status");
      }
    }
    // The distance in this 3-4-5 triangle can be raised in normalized
    // coordinates even if its square or its unit price is out of range.
    o.potentials = true;
    for (double p : {.5, 1., 1.1, 1.5, 2.1, 3.}) {
      o.p = p;
      for (int e : {-601, 601}) {
        const double r = std::ldexp(1., e), x[] = {3 * r, 4 * r}, y[] = {0, 0};
        const int mass_exponent = (int)(-e * p / 2);
        const double m = std::ldexp(1., mass_exponent);
        const double expected = std::pow(5., p) * std::exp2(e * p + mass_exponent);
        const deblais::Cloud X{x, 1, &m}, Y{y, 1, &m};
        const auto plan = deblais::solve<2>(X, Y, o);
        const auto c = deblais::certify<2>(X, Y, plan);
        check(std::abs(plan.cost / expected - 1) < 3e-13 && std::abs(c.primal / expected - 1) < 3e-13,
              "normalized powered shipment");
        check(plan.status != deblais::Status::optimal || c.optimal(), "unverified powered shipment");
      }
    }
    o.p = 2;
    o.flows = deblais::Flows::real;
    for (int exponent : {-500, -537}) {
      const double d = std::ldexp(1., exponent);
      const double x[] = {0, 0}, y[] = {2 * d, d};
      const double mass[] = {0x1p-100, exponent == -537 ? .75 : .5};
      const auto plan = deblais::solve<1>({x, 2, mass}, {y, 2, mass}, o);
      const double expected = exponent == -537 ? std::numeric_limits<double>::denorm_min() : 0x1p-1001;
      check(plan.cost == expected, "small simplex prices discarded a feasible basis");
    }
    const double d = 0x1p66, x[] = {-d, 0, d, 0}, y[] = {0, d, 0, -d};
    const deblais::Cloud X{x, 2}, Y{y, 2};
    const auto normal = deblais::solve<2>(X, Y, o);
    check(normal.cost == 2 * d * d && normal.status == deblais::Status::optimal &&
              deblais::certify<2>(X, Y, normal).optimal(),
          "float overflow screened all routes");

    // The artificial price exceeds double, but the original dual fits.
    o.p = 1.5;
    const double far[] = {0x1p682, 0}, near[] = {0, 0}, m[] = {0x1p-700};
    const deblais::Cloud A{far, 1, m}, B{near, 1, m};
    const auto certified = deblais::solve<2>(A, B, o);
    check(certified.cost == 0x1p323 && certified.status == deblais::Status::optimal &&
              deblais::certify<2>(A, B, certified).optimal(),
          "rescaled representable dual");
  }
}

void ordinaryPowerShipments() {
  const double x[] = {1, 0x1p-50, 1, 0}, y[] = {0, 0}, a[] = {1, 0x1p-53}, b[] = {1};
  const deblais::Cloud source{x, 2, a}, target{y, 1, b};
  deblais::Options o;
  o.threads = 1;
  o.flows = deblais::Flows::real;
  for (double p : {.5, 1., 2., 4., 16., 1024.}) {
    o.p = p;
    const auto q = deblais::solve<2>(source, target, o);
    check(q.mass.size() == 2 && q.mass[0] == 1 && q.mass[1] == 0x1p-53, "forced ordinary shipments");
    check(q.cost == std::nextafter(1., 2.) && deblais::certify<2>(source, target, q).primal == q.cost,
          "rounded ordinary-power physical objective");
  }
}

void smallPowerShipments() {
  const double x[] = {1.5, 2}, y[] = {0}, a[] = {1, 0x1p-53}, b[] = {1};
  deblais::Options o;
  o.p = 0x1p-100;
  o.threads = 1;
  o.flows = deblais::Flows::real;
  for (auto orientation : {deblais::Orientation::as_given, deblais::Orientation::swapped}) {
    o.orientation = orientation;
    const auto q = deblais::solve<1>({x, 2, a}, {y, 1, b}, o);
    check(q.cost == std::nextafter(1., 2.) && q.size() == 2, "small-power physical shipment rounding");
  }
}

void separatedPoweredRoutes() {
  deblais::Options o;
  o.threads = 1;
  for (auto orientation : {deblais::Orientation::as_given, deblais::Orientation::swapped}) {
    o.orientation = orientation;
    // The true cost scale is set by the four one-unit shipments. The
    // price of the unused seven-unit route cannot fit into binary64.
    o.p = 1000;
    o.potentials = false;
    const double x[] = {0, 0, 2, 0, 4, 0, 6, 0}, y[] = {7, 0, 5, 0, 3, 0, 1, 0};
    const auto shifted = deblais::solve<2>({x, 4}, {y, 4}, o);
    check(shifted.cost == 1, "unused far route hid a finite powered assignment");

    o.p = 3;
    o.potentials = true;
    const double far[] = {0, 0, 0x1p342, 0, 0x1p742, 0};
    const double mass[] = {1, 1, 1};
    const auto identity = deblais::solve<2>({far, 3, mass}, {far, 3, mass}, o);
    check(identity.cost == 0 && identity.status == deblais::Status::optimal, "artificial nonzero identity route");

    // The rounded squared norms of all four routes are one. Their actual
    // powered prices are one on the diagonal and approximately exp(.5) off it.
    o.p = 0x1p100;
    const double d = 0x1p-50, left[] = {0, 0, 0, d}, right[] = {1, 0, 1, d};
    const double weights[] = {1, 1};
    const deblais::Cloud X{left, 2, weights}, Y{right, 2, weights};
    const auto near = deblais::solve<2>(X, Y, o);
    check(near.cost == 2 && near.mass.size() == 2 && deblais::certify<2>(X, Y, near).optimal(),
          "lost a powered price difference near unit radius");

    // The projections on each coordinate can cross between separated
    // clusters. All supplies have a distinct nearby target at radius sqrt(.5).
    o.p = 1000;
    const double grid[] = {0, 0, 0, 10, 10, 0, 10, 10};
    const double displaced[] = {9.5, 9.5, .5, 9.5, 10.5, .5, -.5, .5};
    const auto matched = deblais::solve<2>({grid, 4}, {displaced, 4}, o);
    check(std::abs(matched.cost / 0x1p-500 - 1) < 1e-14, "displaced powered grid assignment");

    // A row's nearest target cannot receive its full mass. Each cluster
    // must move one surplus to its neighbour; crossing clusters costs 10^p.
    const double source_mass[] = {2, 1, 1, 2}, target_mass[] = {1, 2, 2, 1};
    const double clusters[] = {0, 0, 1, 0, 0, 10, 1, 10};
    const auto split = deblais::solve<2>({clusters, 4, source_mass}, {clusters, 4, target_mass}, o);
    check(split.cost == 2, "powered coupling required split shipments");
  }
}

void strictMassTolerance() {
  const double positions[] = {0, 0, 0, 0}, a[] = {1, 0x1p-53, 0x1p-64, 0x1p-64};
  const double b[] = {a[3], a[2], a[1], a[0]}, high[] = {1, 0x1p-60};
  for (double tol : {0., 1e-20}) {
    deblais::Options o;
    o.mass_tolerance = tol;
    const auto exact = deblais::solve<1>({positions, 4, a}, {positions, 4, b}, o);
    check(exact.cost == 0 && exact.status == deblais::Status::optimal, "equal totals depend on atom order");
    bool rejected = false;
    try {
      deblais::solve<1>({positions, 1}, {positions, 2, high}, o);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    check(rejected, "explicit mass tolerance lost an excess of 2^-60");
  }
}

void costlyMarginalCut() {
  const double t = 0x1p-54, far = 0x1p27;
  const double x[] = {0, 0, 0, 0, far, 0}, y[] = {0, 0, far, 0, far, 0};
  const double a[] = {t, 1, 1}, b[] = {1, t, 1};
  const deblais::Cloud source{x, 3, a}, target{y, 3, b};
  for (auto orientation : {deblais::Orientation::as_given, deblais::Orientation::swapped}) {
    deblais::Options o;
    o.orientation = orientation;
    o.threads = 1;
    const auto p = deblais::solve<2>(source, target, o);
    check(p.cost == 1 && p.status == deblais::Status::optimal, "geometric cut lost an expensive small shipment");
    check(deblais::certify<2>(source, target, p).optimal(), "repaired geometric cut was not certified");
    const double points[] = {0, 0, 0x1p30, 0}, wa[] = {1, 1}, wb[] = {1, std::nextafter(1., 2.)};
    const deblais::Cloud X{points, 2, wa}, Y{points, 2, wb};
    const auto normalized = deblais::solve<2>(X, Y, o);
    check(normalized.cost == std::nextafter(128., 0.) && deblais::certify<2>(X, Y, normalized).optimal(),
          "rescaling the original target lost a cross-component shipment");
    for (const int exponent : {-600, 600}) {
      const double scale = std::ldexp(1., exponent);
      const double large_a[] = {scale, scale}, large_b[] = {scale, std::nextafter(scale, 2 * scale)};
      const auto scaled = deblais::solve<2>({points, 2, large_a}, {points, 2, large_b}, o);
      const double cross = std::ldexp(std::nextafter(0x1p-53, 0.), exponent);
      check(scaled.size() == 3 && scaled.mass[1] == cross &&
                scaled.cost == std::ldexp(std::nextafter(128., 0.), exponent),
            "normalized forest lost a shipment when both mass scales changed");
    }
  }
}

void roundedCyclePrices() {
  // The target total exceeds 20 by 7 * 2^-53. At the tightened pricing
  // threshold two reverse basis exchanges used to look strictly improving.
  const double points[] = {-1, 0, 0, 1, 1, 2, 2, 0, 3, 1};
  const double a[] = {6, 7, 4, 2, 1};
  const double b[] = {std::nextafter(6., 7.), 7, 4, 2, std::nextafter(1., 0.)};
  const deblais::Cloud X{points, 5, a}, Y{points, 5, b};
  // A rounded negative basic flow can pass both marginal sum checks.
  // This support requires a negative shipment even in exact arithmetic.
  deblais::detail::Side side;
  side.index = {0, 1};
  side.mass = {1 - 0x1p-52, 1};
  deblais::detail::Raw signed_tree;
  signed_tree.i = {0, 0, 1};
  signed_tree.j = {0, 1, 0};
  signed_tree.flow = {-0x1p-52, 1, 1};
  signed_tree.mean_transport_cost = signed_tree.price_bound = 1;
  check(!deblais::detail::restoreGeometricFlows(signed_tree, side, side, {points, 2, side.mass.data()}, false),
        "a negative basic shipment passed the marginal check");
  {
    // The normalized target needs a shipment of e / (43 + 80 e) from point 1 to point 0, which
    // the working masses, rounded, do not: the forest with the degenerate arc would ship it
    // below zero, and reading it as none must not cost more than the plan allows.
    const double e = 0x1p-52, ends[] = {0, 1}, ma[] = {17. / 16, 26. / 16}, mb[] = {ma[0] + 2 * e, ma[1] + 3 * e};
    const double delta = (double)((long double)e / (43 + 80 * (long double)e));
    deblais::Options o;
    o.p = 1;
    o.method = deblais::Method::simplex;
    o.flows = deblais::Flows::real;
    o.threads = 1;
    for (const bool flip : {false, true}) {
      const deblais::Cloud A{ends, 2, ma}, B{ends, 2, mb};
      const auto plan = flip ? deblais::solve<1>(B, A, o) : deblais::solve<1>(A, B, o);
      bool crossed = false;
      for (std::size_t k = 0; k < plan.size(); ++k)
        crossed |= plan.source[k] != plan.target[k] && std::abs(plan.mass[k] - delta) <= 1e-6 * delta;
      check(crossed && plan.status == deblais::Status::optimal &&
                (flip ? deblais::certify<1>(B, A, plan) : deblais::certify<1>(A, B, plan)).optimal(),
            "a shipment below the rounding of the totals was read as none");
    }
  }

  const double optimum = 551. / 180143985094819847.;
  for (bool force_simplex : {false, true}) {
    deblais::Options o;
    o.threads = 1;
    if (force_simplex) {
      o.method = deblais::Method::simplex;
      o.flows = deblais::Flows::real;
    }
    for (auto orientation :
         {deblais::Orientation::automatic, deblais::Orientation::as_given, deblais::Orientation::swapped}) {
      o.orientation = orientation;
      const auto plan = deblais::solve<2>(X, Y, o);
      const auto c = deblais::certify<2>(X, Y, plan);
      check(c.local_marginal_error < 1e-14 && plan.cost == c.primal, "infeasible recovered geometric flows");
      for (double f : plan.mass) check(f > 0, "nonpositive recovered geometric shipment");
      check(plan.cost >= optimum * (1 - 1e-12) && (plan.status == deblais::Status::stalled ||
                                                   (c.optimal() && std::abs(plan.cost - optimum) < 1e-12 * optimum)),
            "unverified geometric pivot cycle");
    }
  }
}

void smallPowerAssignment() {
  const double x[] = {0, 0, 2, 0}, y[] = {0, 1, 2, 1}, mass[] = {1, 1};
  const deblais::Cloud X{x, 2, mass}, Y{y, 2, mass};
  deblais::Options o;
  o.threads = 1;
  for (auto orientation : {deblais::Orientation::as_given, deblais::Orientation::swapped}) {
    o.orientation = orientation;
    for (double p : {0x1p-30, 0x1p-52, std::numeric_limits<double>::denorm_min()}) {
      o.p = p;
      const auto q = deblais::solve<2>(X, Y, o);
      const auto cert = deblais::certify<2>(X, Y, q);
      check(
          q.status == deblais::Status::optimal && cert.optimal() && q.target[0] == 0 && q.target[1] == 1 && q.cost == 2,
          "small-power assignment lost its distance ordering");
      o.potentials = false;
      const auto plain = deblais::solve<2>(X, Y, o);
      check(plain.status == q.status && plain.target == q.target && plain.cost == q.cost &&
                plain.potential_target.empty(),
            "small-power price check without returned potentials");
      o.potentials = true;
    }
  }

  // Diagonal and crossed products of the two radii are both 1.5.
  // Their sums of logarithms tie; strict convexity in log(radius)
  // favors the diagonal (1.5,1) over the more dispersed (3,0.5).
  const double line[] = {-1, 1}, dest[] = {.5, 2};
  for (double p : {0x1p-30, 0x1p-120}) {
    o.p = p;
    const auto q = deblais::solve<1>({line, 2, mass}, {dest, 2, mass}, o);
    check(q.target[0] == 0 && q.target[1] == 1, "equal log products need the next price term");
  }

  // One shared site has unequal marginals and must keep all of the
  // available supply; the remaining unit-cost routes still need pricing.
  const double pts[] = {0, 0, 2, 0, 4, 0}, to[] = {0, 0, 2, 1, 4, 1};
  const double a[] = {1, 2, 1}, b[] = {2, 1, 1};
  const deblais::Cloud A{pts, 3, a}, B{to, 3, b};
  o.p = 0x1p-52;
  const auto q = deblais::solve<2>(A, B, o);
  check(q.size() == 4 && q.source[0] == 0 && q.target[0] == 0 && q.source[1] == 1 && q.target[1] == 0 &&
            q.source[2] == 1 && q.target[2] == 1 && q.source[3] == 2 && q.target[3] == 2 &&
            std::all_of(q.mass.begin(), q.mass.end(), [](double m) { return m == 1; }) &&
            deblais::certify<2>(A, B, q).optimal(),
        "coincident routes lost the remaining small-power costs");
}

void relayShipments() {
  const double delta = 0x1p-52, x[] = {0, 0, 0, 2, 2, 2, 2, 4};
  const double y[] = {0, 0, 2, 4, 2, 2, 0, 2}, a[] = {1, 1, 1, 1}, b[] = {1 - delta, 1 + delta, 1, 1};
  const deblais::Cloud X{x, 4, a}, Y{y, 4, b};
  deblais::Options o;
  o.p = 1060;
  o.threads = 1;
  for (auto orientation : {deblais::Orientation::as_given, deblais::Orientation::swapped}) {
    o.orientation = orientation;
    const auto plan = deblais::solve<2>(X, Y, o);
    // Each unit price 2^1060 overflows. Three adjacent relays each move
    // only 2^-52; any longer hop costs more than all three moves combined.
    check(plan.cost == 3 * 0x1p1008, "finite cost of a relayed cut");
    const auto cert = deblais::certify<2>(X, Y, plan);
    check(cert.primal == plan.cost && cert.local_marginal_error == 0 &&
              (plan.status == deblais::Status::stalled || cert.optimal()),
          "relay marginals and certificate");
  }
  const double t = 0x1p-950, supply[] = {t, 1, t, t};
  const double ports[] = {2.5, 1.5, 0, 0, 2.5, .5, 1.5, -2.5};
  const double berths[] = {1.5, 0, 0, 0, 2, -1, 1.5, -2};
  o.p = 1280;
  const auto plan = deblais::solve<2>({ports, 4, supply}, {berths, 4, supply}, o);
  // The diagonal is optimal. Its three nonzero prices are (13/4)^640,
  // (5/2)^640, and (1/4)^640, each carrying exactly 2^-950 units.
  const double expected = 0x1.3723d08f9585ap+138;
  check(std::abs(plan.cost - expected) < 1e-13 * expected, "finite optimum of the small remote shipments");
}

void terminalPricingResidual() {
  const double d = 0x1p-50, x[] = {0, 0, 0, d}, y[] = {1, 0, 1, d}, mass[] = {1, 1};
  const deblais::Cloud X{x, 2, mass}, Y{y, 2, mass};
  deblais::Plan plan;
  plan.p = 0x1p100;
  plan.source = {0, 1};
  plan.target = {0, 1};
  plan.mass = {1, 1};
  plan.potential_source = {0, 0};
  plan.potential_target = {1, 1};
  double residual = -1;
  const auto diagonal = deblais::detail::originalCertificate<2>(X, Y, plan, false, true, &residual);
  check(diagonal.optimal() && residual == 0, "exactly tight occupied routes");
  plan.target = {1, 0};
  const auto crossed = deblais::detail::originalCertificate<2>(X, Y, plan, false, true, &residual);
  check(!crossed.optimal() && residual > .6487 && residual < .6488, "powered occupied-route slack");
  deblais::detail::originalCertificate<2>(X, Y, plan, false, false, &residual);
  check(std::isinf(residual), "unverified price residual");

  // Source and target share coordinates here. The occupied routes cost one
  // and are exactly tight, but each unused diagonal violates its dual by one.
  const double axis[] = {0, 1};
  const deblais::Cloud Z{axis, 2, mass};
  plan.p = 2;
  deblais::detail::originalCertificate<1>(Z, Z, plan, true, true, &residual);
  check(residual >= 1 && residual <= std::nextafter(1., 2.), "unused-route dual violation");

  deblais::Options options;
  options.threads = 1;
  options.p = 0x1p100;
  for (bool potentials : {false, true}) {
    options.potentials = potentials;
    const auto solved = deblais::solve<2>(X, Y, options);
    if (solved.cost > 3) {
      check(solved.status == deblais::Status::stalled && solved.stats.max_violation >= .6487,
            "powered basis lost its physical residual");
    } else {
      check(solved.cost == 2, "unit-price diagonal objective");
    }
  }
}

void verticalAuction() {
  const int n = 64;
  std::mt19937 gen(4);
  std::vector<double> x(2 * n), y(2 * n), xs(n), ys(n);
  double expected = 0;
  for (int i = 0; i < n; ++i) {
    xs[i] = x[2 * i + 1] = (double)(gen() % 200);
    y[2 * i] = (double)(gen() % 200);
    ys[i] = y[2 * i + 1] = (double)(gen() % 200);
    expected += y[2 * i] * y[2 * i];
  }
  std::sort(xs.begin(), xs.end());
  std::sort(ys.begin(), ys.end());
  for (int i = 0; i < n; ++i) expected += (xs[i] - ys[i]) * (xs[i] - ys[i]);

  deblais::Options o;
  o.method = deblais::Method::decomposition;
  o.min_size = 16;
  o.threads = 1;
  const auto p = deblais::solve<2>({x.data(), (size_t)n}, {y.data(), (size_t)n}, o);
  check(p.cost == expected / n && p.stats.auction_bids > 0, "vertical auction failed");

  using Cost = deblais::detail::SqEuclideanCost<2>;
  const Cost cost(x.data(), n, y.data(), n);
  std::vector<int> assignment(n);
  std::iota(assignment.begin(), assignment.end(), 0);
  std::vector<double> offsets(n);
  std::atomic<bool> stop(true);
  deblais::detail::AuctionOptions ao;
  ao.eps0 = ao.eps1 = ao.pool_thr = 1;
  ao.stop = &stop;
  deblais::detail::Auction<Cost> cancelled(cost, n, ao);
  cancelled.run(assignment, offsets);
  check(cancelled.aborted && cancelled.bids == 0, "cancelled auction kept bidding");
  stop.store(false);
  deblais::detail::Auction<Cost> rescan(cost, n, ao);
  rescan.reload(assignment, assignment, std::vector<double>(n, -1e20));
  // At this price, adding the pool width rounds back to the same threshold.
  rescan.cnt[0] = 0;
  rescan.L[0] = 1e20;
  check(std::isfinite(rescan.bestValue(0)), "rounded pool threshold did not expand");
  rescan.cnt[0] = 0;
  stop.store(true);
  check(std::isinf(rescan.bestValue(0)), "cancelled row rescan continued");
  stop.store(false);
  ao.eps0 = ao.eps1 = ao.pool_thr = 0;
  deblais::detail::Auction<Cost> flat(cost, n, ao);
  flat.run(assignment, offsets);
  check(flat.aborted && flat.bids == 0, "zero-scale auction kept bidding");
}
}  // namespace

int main() {
  lineFlows();
  normalizedLineCut();
  lineDualRounding(512);
  if constexpr (std::numeric_limits<long double>::digits == std::numeric_limits<double>::digits) lineDualRounding(1024);
  euclideanNorm();
  poweredNorm();
  geometricCostRange<1>();
  geometricCostRange<2>();
  poweredUnitResiduals();
  weightedUnitMidpoints();
  smallPowerShipments();
  smallPowerAssignment();
  ordinaryPowerShipments();
  underflowedSimplexPrices();
  simplexPriceRange();
  separatedPoweredRoutes();
  strictMassTolerance();
  costlyMarginalCut();
  roundedCyclePrices();
  relayShipments();
  terminalPricingResidual();
  verticalAuction();
  return 0;
}
