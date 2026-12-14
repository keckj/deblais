// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_PENALTY_CERTIFICATE_HPP
#define DEBLAIS_DETAIL_PENALTY_CERTIFICATE_HPP

// The certificate of a plan of unbalanced or partial transport, by duality: nothing of the
// solver. The primal of a plan P is
//   J(P) = <C, P> + sum_i F_i(r_i) + sum_j G_j(s_j),
// r and s its marginals, F_i and G_j the penalties of the points (an indicator for a fixed side
// or a capacity). For potentials f, g with f_i + g_j <= C_ij on every pair, the dual
//   L(f, g) = sum_i Phi_i(f_i) + sum_j Psi_j(g_j),   Phi_i(u) = inf_{r >= 0} F_i(r) + u r,
// is a lower bound of the optimum, and
//   J - L = sum_ij P_ij (C_ij - f_i - g_j) + sum_i [F_i(r_i) + f_i r_i - Phi_i(f_i)] + same for j,
// a sum of terms that are all nonnegative (Fenchel-Young): the gap is computed term by term,
// which keeps its precision where J and L agree to many digits. The potentials of the plan are
// first made feasible: each row of one side is lowered by its largest violation, found by the
// scan of every pair of the balanced certificate.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "../options.hpp"
#include "../plan.hpp"
#include "certificate_blocks.hpp"
#include "certificate_power.hpp"
#include "expansion.hpp"
#include "parallel.hpp"

namespace deblais::detail {

/// The penalty of the marginal of one side, as the certificate reads it.
struct SidePenalty {
  enum Kind {
    fixed,             // r = a
    capacity,          // r <= a (partial transport)
    total_variation,   // weight |r - a|
    kullback_leibler,  // weight (r log(r / a) - r + a)
    quadratic,         // weight / 2 (r - a)^2
    custom,            // weight D(r | a), D given by its function
  };
  Kind kind = fixed;
  double weight = 0;
  PenaltyFunction function;
};

/// A sum of long doubles kept exact, as an expansion: its value does not depend on the order
/// of the terms but for its last rounding. A carried rounding (Neumaier) lost a mass of
/// 2^-140 between flows of 1 and 2^-53, and a plan short of it summed to its mass.
struct CarefulSum {
  Expansion<long double> terms;
  void add(long double x) { terms.add(x); }
  void add(const CarefulSum& other, long double sign) { terms.addScaled(other.terms, sign); }
  long double value() const { return terms.value(); }
};

/// (1 + x) log(1 + x) - x, x >= -1: the divergence of Kullback and Leibler of (1 + x) a from a, over a.
inline long double klShape(long double x) {
  if (x == -1) return 1;
  if (std::abs(x) < 1e-3L) {
    // sum_k>=2 (-x)^k / (k (k - 1))
    long double term = x * x, sum = 0;
    for (int k = 2; k <= 9; ++k, term *= -x) sum += term / (k * (k - 1.L));
    return sum;
  }
  return (1 + x) * std::log1p(x) - x;
}

/// t - 1 + exp(-t): the divergence of Kullback and Leibler of r from r exp(-t), over r.
inline long double klTail(long double t) {
  if (std::abs(t) < 1e-3L) {
    // sum_k>=2 (-t)^k / k!
    long double term = t * t / 2, sum = 0;
    for (int k = 2; k <= 9; ++k) {
      sum += term;
      term *= -t / (k + 1);
    }
    return sum;
  }
  return t + std::expm1(-t);
}

/// A divergence of the user at r, with the limits at zero and the values a rounding before a
/// wall, as the solver reads it. Returns false where r is outside its domain.
inline bool customAt(const PenaltyFunction& f, double r, double a, double at[3]) {
  at[0] = at[1] = at[2] = std::numeric_limits<double>::quiet_NaN();
  if (r == 0) {
    f.evaluate(0.0, a, at, f.context);
    if (at[0] != at[0]) {
      double near[3];
      f.evaluate(std::max(a * 1e-200, std::numeric_limits<double>::min()), a, near, f.context);
      at[0] = near[0];
    }
    // At a point without mass, the slope just above zero, as the solver reads it (curveAtZero).
    if (a == 0 && std::isfinite(at[0])) {
      double near[3];
      f.evaluate(std::numeric_limits<double>::min(), a, near, f.context);
      if (near[1] == near[1] && !(at[1] >= near[1])) at[1] = near[1];
    }
    if (!(at[1] == at[1]) || !std::isfinite(at[0])) at[1] = -std::numeric_limits<double>::infinity();
    return std::isfinite(at[0]);
  }
  f.evaluate(r, a, at, f.context);
  // Past a ceiling the formula may still give numbers, on another branch: a value that is
  // not one, or a curvature that bends down, is out of the domain.
  if (r > a && (!std::isfinite(at[0]) || at[2] * r < -1e-6 * (1 + std::abs(at[1])))) return false;
  return std::isfinite(at[0]) && at[1] == at[1];
}

/// The divergence of the user at the marginal r of a plan, as customAt; infinite where it cannot
/// be evaluated there. No value taken beside r bounds it: on a wall, one taken nearer the mass
/// certified a plan 8.7 from the optimum, and two taken on either side of a pole, where the
/// formula went on past its ceiling with a positive curvature, one 2^18 from it.
inline long double customValue(const PenaltyFunction& f, double r, double a) {
  double at[3];
  return customAt(f, r, a, at) ? at[0] : std::numeric_limits<long double>::infinity();
}

/// A lower bound of inf_{0 <= x <= cap} weight D(x | a) + u x, for a divergence of the user
/// (convex in x): the tangents at the two ends of a bracket of its minimum. hint: a mass near
/// the minimum. -infinity when no bracket is found (a slope that stays below -u / weight).
inline long double customDual(const PenaltyFunction& f, double weight, double a, long double u, long double cap,
                              double hint) {
  constexpr long double inf = std::numeric_limits<long double>::infinity();
  struct Point {
    long double x = 0, value = inf, slope = inf, curvature = 0;
    bool inside = false;
  };
  // Each point is a double, the one the function is evaluated at: a value at one point and a
  // potential times another would mix two masses. The cap rounded up keeps a lower bound.
  if (std::isfinite(cap) && (long double)(double)cap < cap) cap = std::nextafter((double)cap, (double)inf);
  const auto at = [&](long double x) {
    Point p;
    p.x = (double)x;
    double v[3];
    if (customAt(f, (double)p.x, a, v)) {
      p.inside = true;
      p.value = weight * (long double)v[0] + u * x;
      p.slope = weight * (long double)v[1] + u;
      p.curvature = weight * (long double)v[2];
    }
    return p;
  };
  const Point zero = at(0);
  if (zero.inside && zero.slope >= 0) return zero.value;
  // The lower end: a point inside the domain where the slope is negative.
  Point low, high;
  long double x = hint > 0 ? hint : a > 0 ? a : 1;
  if (std::isfinite(cap)) x = std::min(x, cap);
  Point p = at(x);
  if (p.inside && p.slope < 0) {
    low = p;
    for (int k = 0; k < 4200; ++k) {
      if (std::isfinite(cap) && low.x >= cap) return low.value;  // the minimum is at the cap
      long double next = low.x * 2;
      if (std::isfinite(cap)) next = std::min(next, cap);
      if (!(next < std::numeric_limits<double>::max())) return -inf;
      p = at(next);
      if (!p.inside || p.slope >= 0) {
        high = p;
        break;
      }
      low = p;
    }
    if (high.x == 0) return -inf;
  } else {
    high = p;
    for (int k = 0; k < 4200; ++k) {
      const long double next = high.x / 2;
      if (!(next >= std::numeric_limits<double>::min())) break;
      p = at(next);
      if (p.inside && p.slope < 0) {
        low = p;
        break;
      }
      high = p;
    }
    if (!low.inside) {
      if (!zero.inside) return -inf;
      low = zero;
    }
  }
  const auto lowerBound = [&]() {
    long double bound = -inf;
    const long double width = high.x - low.x;
    if (low.inside && std::isfinite(low.value) && std::isfinite(low.slope))
      bound = std::max(bound, low.value + low.slope * width);
    if (high.inside && std::isfinite(high.value) && std::isfinite(high.slope))
      bound = std::max(bound, high.value - high.slope * width);
    return bound;
  };
  for (int round = 0; round < 200; ++round) {
    const long double bound = lowerBound();
    const long double best = std::min(low.value, high.inside ? high.value : inf);
    if (std::isfinite(bound) &&
        best - bound <= 1e-15L * (std::abs(best) + std::abs(u) * high.x + weight * std::abs(low.value - u * low.x)))
      break;
    const long double width = high.x - low.x;
    if (!(width > 0) || width <= 4 * std::numeric_limits<double>::epsilon() * high.x) break;
    long double next = std::numeric_limits<long double>::quiet_NaN();
    // Newton from the lower end, where the slope and the curvature are numbers.
    if (low.curvature > 0 && std::isfinite(low.slope)) next = low.x - low.slope / low.curvature;
    if (!(next > low.x + width / 64 && next < high.x - width / 64))
      next = low.x > 0 && high.x > 4 * low.x ? std::sqrt(low.x * high.x) : low.x + width / 2;
    if (!(next > low.x && next < high.x)) break;
    p = at(next);
    if (p.inside && p.slope < 0)
      low = p;
    else
      high = p;
  }
  return lowerBound();
}

/// A mixture of Kullback-Leibler divergences without shift, read from its law: the shares and
/// the rates. Empty when the function is not one.
struct KlMixture {
  std::vector<long double> share, rate;
  explicit KlMixture(const PenaltyFunction& f) {
    if (f.evaluate != &ExpSumDivergence::kernel || !f.context) return;
    const auto& law = *static_cast<const ExpSumDivergence*>(f.context);
    if (!law.fixed.empty() || law.scaled.size() != law.rates.size()) return;
    for (std::size_t k = 0; k < law.rates.size(); ++k) {
      if (law.degrees[k] != 0 || !(law.rates[k] < 0) || !(law.scaled[k] > 0)) {
        share.clear();
        rate.clear();
        return;
      }
      share.push_back(law.scaled[k]);
      rate.push_back(-law.rates[k]);
    }
  }
  bool empty() const { return share.empty(); }
};

/// What one point gives to the certificate: its penalty in the primal, its Fenchel-Young gap,
/// and the part of its marginal that breaks a hard constraint.
struct PointTerms {
  long double primal = 0, gap = 0, broken = 0;
};

/// The side of the certificate: its penalty, its masses and the lowest potential that keeps
/// its dual term finite.
struct CertifiedSide {
  SidePenalty penalty;
  const Cloud* cloud = nullptr;
  std::size_t size = 0;
  KlMixture mixture{PenaltyFunction{}};
  long double cap = std::numeric_limits<long double>::infinity();  // a bound of every marginal
  bool zero_part = false;  // a divergence of the user's that is finite at a point without mass
  long double far_slope = std::numeric_limits<long double>::infinity();       // its slope without end
  long double far_slope_zero = std::numeric_limits<long double>::infinity();  // the same without mass

  void read(const SidePenalty& side) {
    penalty = side;
    if (side.kind != SidePenalty::custom || !side.function.evaluate) return;
    mixture = KlMixture(side.function);
    double at[3] = {std::numeric_limits<double>::quiet_NaN(), 0, 0};
    side.function.evaluate(1.0, 0.0, at, side.function.context);
    zero_part = std::isfinite(at[0]);
    // A divergence that ends in a line, as the total variation, has its slope there at 1e30 and
    // at 1e60 times the mass: below minus the weight times it no potential has a finite dual
    // term, and a potential found a few digits below by rounding is raised to it.
    // A point without mass has its own line, as 2 r for a squared Hellinger distance.
    const auto line = [&](double a) {
      double near[3] = {0, 0, 0}, far[3] = {0, 0, 0};
      side.function.evaluate(1e30, a, near, side.function.context);
      side.function.evaluate(1e60, a, far, side.function.context);
      return std::isfinite(near[1]) && near[1] > 0 && far[1] == near[1] ? (long double)near[1]
                                                                        : std::numeric_limits<long double>::infinity();
    };
    far_slope = line(1.0);
    if (zero_part) far_slope_zero = line(0.0);
  }

  /// A cloud without masses is the uniform probability 1 / size exactly, as partial transport
  /// and the total variation solve it (MatrixMarginals); otherwise each point holds the double
  /// 1 / size, as the smooth penalties solve it.
  bool exact = false;

  /// The mass of point i: the double 1 / size for a cloud without masses (only an estimate
  /// when exact: excessOf and total then read it exactly).
  double mass(std::size_t i) const { return cloud->masses ? cloud->masses[i] : 1. / (double)size; }
  /// The marginal r of point i minus its mass. Exact, but for an exact uniform probability:
  /// (size r - 1) / size, of exact sign, rounded away from zero. Rounded to nearest, an excess
  /// of 5 2^-34 / 3 lost 2^-97 / 3, the very amount a plan failed to move 2^50 away.
  CarefulSum excessOf(std::size_t i, const CarefulSum& r) const {
    CarefulSum e = r;
    if (cloud->masses || !exact) {
      e.add(-(long double)mass(i));
      return e;
    }
    const long double n = (long double)size;
    CarefulSum scaled;
    scaled.terms.addScaled(r.terms, n);
    scaled.add(-1);
    long double q = scaled.value() / n;
    constexpr long double inf = std::numeric_limits<long double>::infinity();
    for (int k = 0; k < 4 && q != 0 && std::isfinite(q); ++k) {
      // The residual size r - 1 - size q, exact: of the sign of q while q falls short.
      CarefulSum rest = scaled;
      rest.terms.product(-q, n);
      const long double v = rest.value();
      if (!(q > 0 ? v > 0 : v < 0)) break;
      q = std::nextafter(q, q > 0 ? inf : -inf);
    }
    CarefulSum out;
    out.add(q);
    return out;
  }
  /// The marginal error of a break at point i, relative to its mass, rounded up.
  long double relativeBreak(std::size_t i, long double broken) const {
    const double a = mass(i);
    if (!(a > 0)) return std::numeric_limits<long double>::infinity();
    const long double x = !cloud->masses && exact ? broken * (long double)size : broken / a;
    return x * (1 + 4 * std::numeric_limits<long double>::epsilon());
  }
  /// The total of the masses, exactly: 1 for an exact uniform probability.
  CarefulSum total() const {
    CarefulSum sum;
    if (!cloud->masses && exact) {
      sum.add(1);
      return sum;
    }
    for (std::size_t i = 0; i < size; ++i) sum.add(mass(i));
    return sum;
  }

  bool free() const {
    return penalty.kind != SidePenalty::fixed && penalty.kind != SidePenalty::capacity && penalty.weight == 0;
  }

  /// A point whose dual term does not depend on its potential: no marginal is allowed there.
  bool excluded(std::size_t i) const {
    const double a = mass(i);
    if (a != 0 || free()) return false;
    const auto k = penalty.kind;
    return k == SidePenalty::fixed || k == SidePenalty::capacity || k == SidePenalty::kullback_leibler ||
           (k == SidePenalty::custom && !zero_part);
  }

  /// The highest potential worth keeping: above it the dual term no longer grows.
  long double ceiling() const {
    if (free()) return 0;
    if (penalty.kind == SidePenalty::total_variation) return penalty.weight;
    if (penalty.kind == SidePenalty::capacity) return 0;
    return std::numeric_limits<long double>::infinity();
  }

  /// The lowest potential at which the dual term of point i is finite.
  long double floor(std::size_t i) const {
    if (free()) return 0;
    if (penalty.kind == SidePenalty::total_variation) return -(long double)penalty.weight;
    if (penalty.kind == SidePenalty::custom && penalty.weight > 0)
      return -penalty.weight * (mass(i) == 0 ? far_slope_zero : far_slope);
    return -std::numeric_limits<long double>::infinity();
  }

  /// The terms of point i, of marginal r (r - a given apart, to keep its digits), at the
  /// potential u. conditional: set when the terms trust the function of the user.
  /// beside: r minus the double nearest r, exactly (r is a sum of doubles, rounded here).
  PointTerms terms(std::size_t i, long double r, long double excess, long double u, bool& conditional,
                   long double beside = 0) const {
    PointTerms t;
    const long double a = mass(i), lambda = penalty.weight;
    constexpr long double inf = std::numeric_limits<long double>::infinity();
    if (excluded(i)) {
      t.broken = r;
      return t;
    }
    if (free()) return t;  // u = 0: no penalty, no gap
    switch (penalty.kind) {
      case SidePenalty::fixed:
        t.broken = std::abs(excess);
        t.gap = u * excess;
        return t;
      case SidePenalty::capacity:
        t.broken = std::max(excess, 0.L);
        t.gap = u * excess;
        return t;
      case SidePenalty::total_variation:
        t.primal = lambda * std::abs(excess);
        t.gap = excess > 0 ? (lambda + u) * excess : (lambda - u) * -excess;
        return t;
      case SidePenalty::quadratic: {
        t.primal = lambda / 2 * excess * excess;
        const long double rho = a - u / lambda;
        if (rho >= 0) {
          const long double d = excess + u / lambda;
          t.gap = lambda / 2 * d * d;
        } else {
          t.gap = lambda * r * (r / 2 - rho);
        }
        return t;
      }
      case SidePenalty::kullback_leibler: {
        // Near a, r - a keeps the digits that r itself loses; far below a, r - a has lost those
        // of r, and the ratio is read from r.
        const long double x = excess / a, ratio = r / a;
        const bool near = x > -0.5L;
        const long double log_ratio = near ? std::log1p(x) : r > 0 ? std::log(ratio) : -inf;
        t.primal = lambda * a * (near ? klShape(x) : r > 0 ? ratio * log_ratio - ratio + 1 : 1.L);
        if (r == 0) {
          t.gap = lambda * a * std::exp(-u / lambda);
        } else {
          const long double shift = log_ratio + u / lambda;  // log(r / (a exp(-u / lambda)))
          t.gap = lambda * r * klTail(shift);
        }
        return t;
      }
      case SidePenalty::custom:
        break;
    }
    if (!mixture.empty()) {
      // Phi(u) = sum_k lambda / c_k A_k (1 - exp(-c_k q)), A_k = a w_k, q = u / lambda. The
      // divergence at r is at most that of the split r_k = R rho_k, rho_k = A_k exp(-c_k q),
      // R = r / sum rho, whose gap is (R log R - R + 1) lambda sum rho_k / c_k.
      const long double q = u / lambda;
      // Near the balance, the split r_k = rho_k (1 + c_k d / V), d = r - sum rho, V = sum c_k rho_k,
      // is the one of least divergence to the second order, where the split in proportion to rho
      // overstates the gap by sum w c sum w / c, 4.3 % under shares of 0.32 and 0.68 and rates
      // 1 and 1.56: enough, on an optimum of 2e-28 between points that coincide, to sit above the
      // rounding of the plan. Both values are those of the same split, so the primal still bounds
      // the divergence at r from above; far from the balance, the split in proportion stands.
      constexpr long double local = 2e-4L;
      if (a > 0 && r > 0 && std::abs(excess) <= local * a) {
        CarefulSum off, slope;  // d / a and V / a
        off.add(1);
        off.add(excess / a);
        bool near = true;
        for (std::size_t k = 0; k < mixture.share.size(); ++k) {
          const long double w = mixture.share[k], c = mixture.rate[k];
          if (!(std::abs(c * q) <= local)) {
            near = false;
            break;
          }
          const long double m1 = std::expm1(-c * q);
          off.add(-w);
          off.add(-w * m1);
          slope.add(w * c * (1 + m1));
        }
        if (near && std::isnormal(slope.value()) && slope.value() > 0) {
          const long double step = off.value() / slope.value();
          CarefulSum primal, gap;
          for (std::size_t k = 0; near && k < mixture.share.size(); ++k) {
            const long double w = mixture.share[k], c = mixture.rate[k], m1 = std::expm1(-c * q);
            const long double y = c * step, factor = lambda * a * w / c;  // y = r_k / rho_k - 1
            near = std::isfinite(step) && std::abs(y) <= local && std::isnormal(factor);
            if (!near) break;
            primal.add(factor * klShape(std::fma(m1, y, m1 + y)));  // r_k / A_k - 1
            gap.add(factor * (1 + m1) * klShape(y));
          }
          if (near && std::isfinite(primal.value()) && std::isfinite(gap.value())) {
            t.primal = primal.value();
            t.gap = gap.value();
            return t;
          }
        }
      }
      long double top = -inf;
      for (std::size_t k = 0; k < mixture.share.size(); ++k)
        top = std::max(top, std::log(a * mixture.share[k]) - mixture.rate[k] * q);
      long double total = 0, over = 0, dual = 0, at_zero = 0;
      for (std::size_t k = 0; k < mixture.share.size(); ++k) {
        const long double e = std::exp(std::log(a * mixture.share[k]) - mixture.rate[k] * q - top);
        total += e;
        over += e / mixture.rate[k];
        dual -= lambda * a * mixture.share[k] * std::expm1(-mixture.rate[k] * q) / mixture.rate[k];
        at_zero += lambda * a * mixture.share[k] / mixture.rate[k];
      }
      // sum rho_k = exp(top) total; R log R - R + 1 = 1 + e^s (s - 1), s = log R. Far from the
      // potential of r, exp(top) leaves the range of a long double, below or above, while
      // exp(top) e^s = r / total does not: the gap and the primal are written with the latter,
      // which also keeps exp(top) out of the primal, the divergence at r of the split.
      if (r == 0) {
        t.gap = lambda * std::exp(top) * over;
        t.primal = at_zero;
        return t;
      }
      const long double s = std::log(r) - top - std::log(total);
      if (std::abs(s) < 1e-3L) {
        long double term = s * s / 2, shape = 0;  // sum_k>=2 (k - 1) s^k / k!
        for (int k = 2; k <= 9; ++k) {
          shape += (k - 1) * term;
          term *= s / (k + 1);
        }
        t.gap = lambda * shape * std::exp(top) * over;
        t.primal = t.gap - u * r + dual;
      } else {
        const long double split = r / total * (s - 1);
        t.gap = lambda * over * (std::exp(top) + split);
        t.primal = lambda * over * split - u * r + at_zero;
      }
      return t;
    }
    conditional = true;
    // A marginal between two doubles: a convex function stays below its chord between them,
    // where the nearest double alone may miss all of it (2^-55 off one, under a weight 2^111).
    // beside is exact: r itself, a long double, may have lost the tail that puts it off a double.
    const double near = (double)r;
    long double value = customValue(penalty.function, near, (double)a);
    if (beside != 0 && std::isfinite(value)) {
      const double beyond = std::nextafter(near, beside > 0 ? (double)inf : -(double)inf);
      // The end of the chord is that double or nothing: a value taken nearer the mass, where
      // the function overflows at the double beyond (2^60 times the excess, to the fourth),
      // bounded nothing.
      const long double far = customValue(penalty.function, beyond, (double)a);
      const long double theta = std::abs(beside) / std::abs((long double)beyond - near), rise = far - value;
      value = far == inf ? inf : value + theta * rise + std::abs(theta * rise) * 1e-15L;
    }
    t.primal = lambda * value;
    const long double phi = customDual(penalty.function, penalty.weight, (double)a, u, cap, (double)r);
    t.gap = std::isfinite(t.primal) && phi > -inf ? t.primal + u * r - phi : inf;
    return t;
  }
};

/// The cost of a pair as an interval [low, high] of long doubles.
template <int D>
struct PairPrice {
  double p;
  CertificatePower power;
  explicit PairPrice(double p_) : p(p_), power(p_) {}

  EnclosedCost enclose(const double* x, const double* y) const {
    if (p == 1) {
      auto norm = certificateNorm<D>(x, y);
      if (std::isfinite(norm.width)) return norm;
    }
    if (!canExpandSquares<D>(x, y)) return scaledCertificatePower<D>(x, y, p, power);
    auto squared = squaredCertificateCost<D>(x, y);
    if (p == 2) return {std::move(squared)};
    return power(squared);
  }

  void bounds(const double* x, const double* y, long double& low, long double& high) const {
    const auto c = enclose(x, y);
    const long double v = c.lower.value();
    const long double eps = 2 * std::numeric_limits<long double>::epsilon();
    low = std::max(0.L, v - eps * std::abs(v));
    high = (v + c.width) + eps * std::abs(v + c.width);
    if (!std::isfinite(c.width)) high = std::numeric_limits<long double>::infinity();
  }
};

/// For each point i of `rows` (potential row[i] + shift, a long double), an upper bound of
/// max_j row_i + col_j - C_ij over the points j of `cols`, -infinity for an excluded row;
/// and the largest cost seen. The cost is symmetric: the same scan serves either side.
template <int D>
void rowViolations(const Cloud& rows, const std::vector<long double>& row, const Cloud& cols,
                   const std::vector<double>& col, double p, std::vector<long double>& out, long double& largest) {
  const std::size_t n = rows.size, m = cols.size;
  constexpr long double inf = std::numeric_limits<long double>::infinity();
  const long double eps = (8.L * D + 16) * std::numeric_limits<long double>::epsilon();
  out.assign(n, -inf);
  long double far = 0;
  const auto squared = [&](const double* x, std::size_t j) {
    long double s = 0;
    for (int d = 0; d < D; ++d) {
      const long double e = (long double)x[d] - cols.points[j * D + d];
      s += e * e;
    }
    return s;
  };
  if (p == 2 && (double)n * (double)m > 64.0 * D * (double)(n + m)) {
    const CertificateBlocks<D> blocks(cols, col);
    DEBLAIS_OMP(parallel for schedule(dynamic, 64) reduction(max : far))
    for (long i = 0; i < (long)n; ++i) {
      const long double f = row[(std::size_t)i];
      if (f == -inf) continue;
      const double* x = rows.points + (std::size_t)i * D;
      // The rounding of each pair is bounded with its own scale: a far pair, of a cost much
      // larger than the potentials, says nothing of the error of the near ones.
      out[(std::size_t)i] = blocks.largestViolation(x, f, [&](std::size_t j) {
        const long double c = squared(x, j), g = col[j];
        if (g == -inf) return -inf;
        return ((f - c) + g) + eps * std::max({std::abs(f), std::abs(g), c});
      });
      far = blocks.largestCost(x, far, [&](std::size_t j) { return squared(x, j); });
    }
  } else {
    DEBLAIS_OMP(parallel for schedule(dynamic, 16) reduction(max : far))
    for (long i = 0; i < (long)n; ++i) {
      const long double f = row[(std::size_t)i];
      if (f == -inf) continue;
      const double* x = rows.points + (std::size_t)i * D;
      long double best = -inf;
      for (std::size_t j = 0; j < m; ++j) {
        const long double s = squared(x, j);
        const long double c = p == 2 ? s : powerCostFloor(s, p, eps);
        far = std::max(far, p == 2 ? s : std::pow(s, (long double)p / 2));
        const long double g = col[j];
        if (g == -inf) continue;
        best = std::max(best, ((f - c) + g) + eps * std::max({std::abs(f), std::abs(g), c}));
      }
      out[(std::size_t)i] = best;
    }
  }
  largest = far;
}

}  // namespace deblais::detail
#endif
