// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_CERTIFICATE_POWER_HPP
#define DEBLAIS_DETAIL_CERTIFICATE_POWER_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "dyadic_objective.hpp"
#include "expansion.hpp"

namespace deblais::detail {

  using CertificateSum = Expansion<long double>;

  template <int D>
  CertificateSum squaredCertificateCost(const double* x, const double* y) {
    CertificateSum sum;
    for (int d = 0; d < D; ++d) addSquaredDifference(sum, x[d], y[d]);
    return sum;
  }

  // The actual cost lies between lower and lower + width. Adding offset
  // to lower gives the estimate used for the displayed primal.
  struct EnclosedCost {
    CertificateSum lower;
    long double width = 0, offset = 0;
  };

  // On platforms where long double has the exponent range of double,
  // products in the squared expansion can underflow or overflow. Retain
  // a scalar estimate for display and leave the certificate unresolved.
  template <int D>
  bool canExpandSquares(const double* x, const double* y) {
    using Wide = std::numeric_limits<long double>;
    using Input = std::numeric_limits<double>;
    if constexpr (Wide::max_exponent > 2 * Input::max_exponent + 64 &&
                  Wide::min_exponent < 2 * (Input::min_exponent - Input::digits) - 128) return true;
    for (int d = 0; d < D; ++d) {
      if (x[d] == y[d]) continue;
      for (double v : {x[d], y[d]}) {
        if (v == 0) continue;
        const int e = std::ilogb(v);
        if (e < Wide::min_exponent / 2 + Wide::digits + 2 || e > Wide::max_exponent / 2 - 32) return false;
      }
    }
    return true;
  }

  // Above this exponent, rounding a near-unit norm to binary64 alone
  // can change the price by more than 2.3e-13 in relative value.
  inline bool sensitivePower(double p) { return p > 1024; }

  // For a radius near one, a squared displacement can lie below the
  // working exponent range while p*(S-1) has an ordinary magnitude.
  // Multiply exactly before rounding, then apply log1p(d)/d for d=S-1.
  inline DyadicObjective dyadicUnitResidual(const double* x, const double* y, int dim) {
    auto delta = dyadicSquaredCost(x, y, dim);
    delta.add(DyadicObjective(1), -1);
    return delta;
  }

  inline long double dyadicNearUnitLog(const DyadicObjective& delta, double p) {
    const DyadicObjective one(1);
    DyadicObjective linear;
    linear.addProduct(delta, DyadicObjective(0.5 * p));
    const long double t = roundedDyadicRatio(linear, one);
    const long double d = roundedDyadicRatio(delta, one);
    return d == 0 ? t : t * (std::log1p(d) / d);
  }

  inline long double dyadicNearUnitLog(const double* x, const double* y, int dim, double p) {
    return dyadicNearUnitLog(dyadicUnitResidual(x, y, dim), p);
  }

  inline bool sensitiveUnitRadius(long double radius, double p) {
    return sensitivePower(p) && radius >= 0.75L && radius <= 1.25L;
  }

  template <int D>
  EnclosedCost unresolvedPower(const double* x, const double* y, double p) {
    long double norm = 0;
    for (int d = 0; d < D; ++d) norm = std::hypot(norm, (long double)x[d] - y[d]);
    if (sensitiveUnitRadius(norm, p))
      return {CertificateSum(0), std::numeric_limits<long double>::infinity(), std::exp(dyadicNearUnitLog(x, y, D, p))};
    return {CertificateSum(0), std::numeric_limits<long double>::infinity(), std::pow(norm, (long double)p)};
  }

  // Coordinates differ on at least one axis. Scaling by the largest
  // displacement keeps the norm near one, even across opposite endpoints
  // whose subtraction overflows before scaling.
  inline int displacementExponent(const double* x, const double* y, int dim) {
    int exponent = std::numeric_limits<int>::min();
    for (int d = 0; d < dim; ++d) {
      if (x[d] == y[d]) continue;
      const long double diff = (long double)x[d] - y[d];
      exponent = std::max(exponent, std::isfinite(diff) ? std::ilogb(diff) : std::numeric_limits<double>::max_exponent);
    }
    return exponent;
  }

  template <int D>
  int displacementExponent(const double* x, const double* y) {
    return displacementExponent(x, y, D);
  }

  inline EnclosedCost enclosedNorm(const CertificateSum& squared) {
    const long double h = std::sqrt(squared.value());
    if (h == 0) return {CertificateSum(0)};
    if (!std::isfinite(h)) return {CertificateSum(0), h};
    CertificateSum root(h);
    for (int k = 0;; ++k) {
      if constexpr (std::numeric_limits<long double>::max_exponent == std::numeric_limits<double>::max_exponent) {
        // A refinement can introduce a component whose square, or the
        // low bits of that square, lie below the working range. Recover
        // S-root² before deciding whether the interval has zero width.
        using Limits = std::numeric_limits<double>;
        using Work = std::numeric_limits<long double>;
        const long double threshold = std::ldexp(1.L, (Work::min_exponent + Work::digits) / 2);
        if (root.anyTerm([&](long double t) { return t != 0 && std::abs(t) < threshold; })) {
          DyadicObjective exact_root, residual;
          root.forEachTerm([&](long double v) { exact_root.add(DyadicObjective::fromFloating(v)); });
          squared.forEachTerm([&](long double v) { residual.add(DyadicObjective::fromFloating(v)); });
          residual.addProduct(exact_root, exact_root, -1);
          const int sign = residual.sign();
          if (!sign) return {root};
          DyadicObjective twice_root = exact_root;
          twice_root.add(exact_root);
          const double correction = roundedDyadicRatio(residual, twice_root);
          if (k < 2 && correction != 0 && std::isfinite(correction)) {
            root.add(correction);
            continue;
          }
          // |sqrt(S)-root| = |S-root²| / (sqrt(S)+root) <= |S-root²|/root.
          const double error = std::nextafter(std::abs(roundedDyadicRatio(residual, exact_root)), Limits::infinity());
          if (!std::isfinite(error)) return {CertificateSum(0), error, h};
          if (sign > 0) return {root, error, 0};
          root.add(-error);
          return {root, error, error};
        }
      }
      CertificateSum negative;
      negative.addScaled(root, -1);
      CertificateSum residual = squared;
      residual.addProduct(root, negative);
      const long double r = residual.value();
      if (r == 0) return {root};
      if (k == 2) {
        // |sqrt(S)-root| = |S-root²|/(sqrt(S)+root). Using only
        // root in the denominator and a factor of two covers rounding.
        const long double error = std::nextafter(2 * std::abs(r) / root.value(),
                                                std::numeric_limits<long double>::infinity());
        root.add(-error);
        return {root, 2 * error, error};
      }
      root.add((r / root.value()) / 2);
    }
  }

  template <int D>
  EnclosedCost certificateNorm(const double* x, const double* y) {
    int axis = -1;
    for (int d = 0; d < D; ++d) {
      if (x[d] == y[d]) continue;
      if (axis >= 0) {
        if (!canExpandSquares<D>(x, y)) return unresolvedPower<D>(x, y, 1);
        return enclosedNorm(squaredCertificateCost<D>(x, y));
      }
      axis = d;
    }
    CertificateSum norm;
    if (axis >= 0) {
      norm.add(std::max(x[axis], y[axis]));
      norm.add(-std::min(x[axis], y[axis]));
    }
    return {norm};
  }

  // Conservative scalar bounds screen most pairs before the expansion
  // calculation. Half-integer powers only need square roots and products.
  inline long double powerCostFloor(long double squared, double p, long double eps) {
    const long double lower = squared * (1 - eps);
    if (!(lower >= std::numeric_limits<long double>::min()) || !std::isfinite(lower)) return 0;
    if (p == 1 || p == 0.5 || p == 1.5 || p == 3) {
      const long double norm = std::sqrt(lower);
      long double cost = norm;
      if (p == 0.5) cost = std::sqrt(norm);
      if (p == 1.5) cost = norm * std::sqrt(norm);
      if (p == 3) cost = lower * norm;
      if (std::isfinite(cost)) return std::nextafter(cost * (1 - eps), 0.L);
    }
    // For 0 <= t <= 1, concavity gives log2(1+t) >= t, and the
    // tangent of the exponential gives 2^t >= 1 + 0.69*t.
    int exponent;
    const long double mantissa = 2 * std::frexp(lower, &exponent);
    const long double log_floor = (exponent - 1.L) + (mantissa - 1);
    const long double e = std::nextafter((log_floor - eps * (1 + std::abs(log_floor))) * (0.5L * p),
                                         -std::numeric_limits<long double>::infinity());
    if (e >= std::numeric_limits<long double>::max_exponent) return std::numeric_limits<long double>::max();
    if (e < std::numeric_limits<long double>::min_exponent) return 0;
    const long double whole = std::floor(e);
    return std::ldexp((1 + 0.69L * (e - whole)) * (1 - eps), (int)whole);
  }

  inline long double poweredSquareEstimate(const CertificateSum& squared, long double half_p) {
    const long double s = squared.value();
    if (s >= 0.5L && s <= 2.L) {
      CertificateSum delta = squared;
      delta.add(-1);
      return std::exp(half_p * std::log1p(delta.value()));
    }
    return std::pow(s, half_p);
  }

  struct CostInterval {
    long double low, high;
  };

  // Expand rounded endpoints outwards. All bases and factors are nonnegative.
  inline CostInterval widenPower(long double low, long double high) {
    return {std::nextafter(low, 0.L), std::nextafter(high, std::numeric_limits<long double>::infinity())};
  }

  inline CostInterval multiplyPower(CostInterval a, CostInterval b) {
    if (a.low == 1 && a.high == 1) return b;
    if (b.low == 1 && b.high == 1) return a;
    return widenPower(a.low * b.low, a.high * b.high);
  }

  inline CostInterval rootPower(CostInterval a) {
    if (a.low == 1 && a.high == 1) return a;
    return widenPower(std::sqrt(a.low), std::sqrt(a.high));
  }

  // A finite positive double exponent is significand * 2^exponent.
  // Read its fractional bits from low to high. Each square root damps
  // the preceding error, even for an exponent with many fractional bits.
  class CertificatePower {
    double p_;
    int exponent_;
    std::uint64_t significand_;

   public:
    explicit CertificatePower(double p) : p_(p) {
      const double fraction = std::frexp(p, &exponent_);
      const int digits = std::numeric_limits<double>::digits;
      significand_ = static_cast<std::uint64_t>(std::ldexp(fraction, digits));
      exponent_ -= digits + 1;  // the base is the squared norm
      while ((significand_ & 1) == 0) {
        significand_ >>= 1;
        ++exponent_;
      }
    }

    EnclosedCost operator()(const CertificateSum& squared) const {
      const long double s = squared.value();
      if (!std::isfinite(s)) return {CertificateSum(0), std::numeric_limits<long double>::infinity()};
      if (s == 0) return {CertificateSum(0)};
      CertificateSum tail = squared;
      tail.add(-s);
      CostInterval base{s, s};
      if (tail.value() != 0) base = widenPower(s, s);
      if (base.low == base.high) {
        int base_exponent;
        if (std::frexp(s, &base_exponent) == 0.5L) {
          const long double k = base_exponent - 1;
          const long double product = k * significand_;
          const long double e = std::ldexp(product, exponent_);
          if (std::fma(k, (long double)significand_, -product) == 0 && (e != 0 || k == 0) &&
              e == std::floor(e) && e >= std::numeric_limits<long double>::min_exponent &&
              e < std::numeric_limits<long double>::max_exponent)
            return {CertificateSum(std::ldexp(1.L, (int)e))};
        }
      }
      int exponent = exponent_;
      const long double half_p = 0.5L * p_;
      const bool near_one = sensitivePower(p_) && s >= 0.5L && s <= 2.L;
      if (near_one) {
        // Squaring the rounded norm near one magnifies an absolute ulp
        // at every step. Instead square 1+d by updating d to 2d+d².
        // fma rounds each monotone endpoint once, before widening it.
        CertificateSum residual = squared;
        residual.add(-1);
        const long double d = residual.value();
        const auto infinity = std::numeric_limits<long double>::infinity();
        long double low = std::nextafter(d, -infinity), high = std::nextafter(d, infinity);
        for (long double remaining = half_p; remaining > 2 && low > -0.25L && high < 0.25L; remaining *= 0.5L) {
          low = std::nextafter(std::fma(low, low, 2 * low), -infinity);
          high = std::nextafter(std::fma(high, high, 2 * high), infinity);
          --exponent;
        }
        base = widenPower(1 + low, 1 + high);
      }
      auto bits = significand_;
      CostInterval result{1, 1};
      if (exponent < 0) {
        const CostInterval root_base = rootPower(base);
        // sqrt(result)*sqrt(base) avoids overflowing the intermediate product.
        for (; exponent < 0; ++exponent, bits >>= 1) {
          result = rootPower(result);
          if (bits & 1) result = multiplyPower(result, root_base);
        }
      }
      for (; exponent > 0; --exponent) base = multiplyPower(base, base);
      while (bits) {
        if (bits & 1) result = multiplyPower(result, base);
        bits >>= 1;
        if (bits) base = multiplyPower(base, base);
      }
      const long double width = std::nextafter(result.high - result.low,
                                               std::numeric_limits<long double>::infinity());
      long double offset = std::isfinite(width) ? width / 2 : 0;
      if (near_one) {
        const long double estimate = poweredSquareEstimate(squared, half_p);
        offset = std::clamp(estimate, result.low, result.high) - result.low;
      }
      return {CertificateSum(result.low), width, offset};
    }
  };

  // Enclose a price whose squared norm cannot be formed in the working
  // type. Change coordinate units exactly and restore their p-th power
  // after evaluating the normalized cost.
  template <int D>
  EnclosedCost scaledCertificatePower(const double* x, const double* y, double p, const CertificatePower& power) {
    const auto unresolved = [&] { return unresolvedPower<D>(x, y, p); };
    const int e = displacementExponent<D>(x, y);
    const long double z = (long double)e * p;
    if (!std::isfinite(z) || std::abs(z) > 2 * std::numeric_limits<double>::max_exponent) return unresolved();
    double nx[D], ny[D];
    for (int d = 0; d < D; ++d) {
      nx[d] = ny[d] = 0;
      if (x[d] == y[d]) continue;
      nx[d] = std::ldexp(x[d], -e);
      ny[d] = std::ldexp(y[d], -e);
      if (std::ldexp(nx[d], e) != x[d] || std::ldexp(ny[d], e) != y[d]) return unresolved();
    }
    if (!canExpandSquares<D>(nx, ny)) return unresolved();
    const auto squared = squaredCertificateCost<D>(nx, ny);
    auto price = p == 2 ? EnclosedCost{squared} : p == 1 ? enclosedNorm(squared) : power(squared);
    if (!std::isfinite(price.lower.value()) || !std::isfinite(price.width)) return unresolved();

    const long double infinity = std::numeric_limits<long double>::infinity();
    const long double residual = std::fma((long double)e, (long double)p, -z);
    const long double low = residual < 0 ? std::nextafter(z, -infinity) : z;
    const long double high = residual > 0 ? std::nextafter(z, infinity) : z;
    const int whole = (int)std::floor(low);
    if (low != whole || high != whole) {
      // The exact fractional power of two lies between the enclosures
      // for 4^(fraction/2) at the two outward-rounded exponents.
      const auto fraction = [&](long double t, bool upper) {
        double f = (double)(t - whole);
        if (upper && f < t - whole) f = std::nextafter(f, 2.);
        if (!upper && f > t - whole) f = std::nextafter(f, 0.);
        if (f == 0) return 1.L;
        const auto factor = CertificatePower(f)(CertificateSum(4));
        return upper ? std::nextafter(factor.lower.value() + factor.width, infinity) : factor.lower.value();
      };
      const long double lower = std::nextafter(price.lower.value(), 0.L);
      const long double upper = std::nextafter(std::nextafter(price.lower.value(), infinity) + price.width, infinity);
      const auto interval = multiplyPower({lower, upper}, {fraction(low, false), fraction(high, true)});
      const long double estimate = (price.lower.value() + price.offset) * std::exp2((z - whole) + residual);
      price.lower = CertificateSum(interval.low);
      price.width = std::nextafter(interval.high - interval.low, infinity);
      price.offset = std::clamp(estimate, interval.low, interval.high) - interval.low;
    }
    bool exact = true;
    const auto restore = [&](long double v) {
      const long double out = std::ldexp(v, whole);
      if (!std::isfinite(out) || std::ldexp(out, -whole) != v) exact = false;
      return out;
    };
    EnclosedCost result;
    price.lower.forEachTerm([&](long double v) { result.lower.add(restore(v)); });
    result.width = restore(price.width);
    result.offset = restore(price.offset);
    if (exact && std::isfinite(result.lower.value())) return result;
    // The price can be normal even when the last term of its enclosure
    // underflows. Restore outward-rounded endpoints instead of dropping
    // that term or losing the entire certificate.
    const long double lo = std::nextafter(std::ldexp(std::nextafter(price.lower.value(), 0.L), whole), 0.L);
    const long double top = std::nextafter(std::nextafter(price.lower.value(), infinity) + price.width, infinity);
    const long double hi = std::nextafter(std::ldexp(top, whole), infinity);
    if (!std::isfinite(lo) || !std::isfinite(hi)) return unresolved();
    const long double estimate = std::ldexp(price.lower.value() + price.offset, whole);
    return {CertificateSum(lo), std::nextafter(hi - lo, infinity), std::clamp(estimate, lo, hi) - lo};
  }

}  // namespace deblais::detail

#endif
