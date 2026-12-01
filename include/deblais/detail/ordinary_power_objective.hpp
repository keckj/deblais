// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_ORDINARY_POWER_OBJECTIVE_HPP
#define DEBLAIS_DETAIL_ORDINARY_POWER_OBJECTIVE_HPP

#include "certificate_power.hpp"
#include "small_power_objective.hpp"

namespace deblais::detail {

  // A positive dyadic interval. The exponent is carried by the radix
  // digits, so a unit price need not fit in the working floating type.
  struct PowerEndpoints {
    DyadicObjective low, high;
  };

  inline DyadicObjective objectiveProduct(const DyadicObjective& a, const DyadicObjective& b) {
    DyadicObjective c;
    c.addProduct(a, b);
    return c;
  }

  inline PowerEndpoints multiplyEndpoints(const PowerEndpoints& a, const PowerEndpoints& b, int bits) {
    auto lo = objectiveProduct(a.low, b.low);
    if (!a.low.compare(a.high) && !b.low.compare(b.high))
      return {lo.roundedMantissa(bits, false), lo.roundedMantissa(bits, true)};
    return {lo.roundedMantissa(bits, false), objectiveProduct(a.high, b.high).roundedMantissa(bits, true)};
  }

  // Compute a close root at fixed precision, then prove its enclosing
  // endpoints by squaring them against the exact normalized radicand.
  inline PowerEndpoints objectiveRoot(const DyadicObjective& positive, int bits) {
    const int e = positive.binaryExponent();
    const int shift = e / 2 - (e % 2 < 0);
    const auto m = positive.shifted(-2 * shift);
    const DyadicObjective one(1), step = one.shifted(-bits);
    const SmallPowerSeries arithmetic{bits};
    const double guess = std::sqrt(roundedDyadicRatio(m, one));
    const DyadicObjective initial(guess);
    if (!objectiveProduct(initial, initial).compare(m)) return {initial.shifted(shift), initial.shifted(shift)};
    DyadicObjective inverse(1 / guess);
    for (int valid = 48; valid < bits + 8; valid *= 2) {
      auto residual = one;
      residual.add(arithmetic.product(m, arithmetic.product(inverse, inverse)), -1);
      inverse.add(arithmetic.product(inverse, residual).shifted(-1));
      inverse.truncateFraction(bits);
    }
    auto lo = arithmetic.product(m, inverse);
    auto side = [&](const DyadicObjective& a) { return objectiveProduct(a, a).compare(m); };
    while (side(lo) > 0) lo.add(step, -1);
    auto hi = lo;
    for (;;) {
      if (side(lo) == 0) return {lo.shifted(shift), lo.shifted(shift)};
      hi.add(step);
      if (side(hi) > 0) return {lo.shifted(shift), hi.shifted(shift)};
      lo = hi;
    }
  }

  // Every binary64 half-power is an integer times a power of two.
  // Take roots before raising to the integer, keeping intermediate binary
  // exponents within the original radius/price range for ordinary p.
  struct BinaryPower {
    std::uint64_t numerator;
    int exponent;
    explicit BinaryPower(double half_power) {
      numerator = (std::uint64_t)std::ldexp(std::frexp(half_power, &exponent), 53);
      exponent -= 53;
      while ((numerator & 1) == 0) {
        numerator >>= 1;
        ++exponent;
      }
    }
  };

  inline PowerEndpoints objectivePower(const DyadicObjective& square, BinaryPower power, int bits) {
    const DyadicObjective one(1);
    if (!square.compare(one)) return {one, one};
    auto numerator = power.numerator;
    const int exponent = power.exponent;
    PowerEndpoints base{square, square};
    for (int k = 0; k < -exponent; ++k) {
      auto root = objectiveRoot(base.low, bits);
      if (base.low.compare(base.high)) root.high = objectiveRoot(base.high, bits).high;
      base = std::move(root);
    }
    for (int k = 0; k < exponent; ++k) base = multiplyEndpoints(base, base, bits);
    PowerEndpoints result{DyadicObjective(1), DyadicObjective(1)};
    for (;;) {
      if (numerator & 1) result = multiplyEndpoints(result, base, bits);
      numerator >>= 1;
      if (!numerator) return result;
      base = multiplyEndpoints(base, base, bits);
    }
  }

  // The cheap estimate is useful on platforms with extra significand
  // bits. On narrow platforms use the exact square/interval path directly.
  template <int D>
  bool estimatedOrdinaryObjective(const Cloud& source, const Cloud& target, const Plan& plan, double& value) {
    if constexpr (std::numeric_limits<long double>::digits <= std::numeric_limits<double>::digits) return false;
    CertificateSum sum;
    long double magnitude = 0;
    for (std::size_t k = 0; k < plan.size(); ++k) {
      const auto* x = source.points + std::size_t(plan.source[k]) * D;
      const auto* y = target.points + std::size_t(plan.target[k]) * D;
      if (plan.mass[k] == 0 || std::equal(x, x + D, y)) continue;
      long double s = 0;
      for (int d = 0; d < D; ++d) {
        const long double diff = (long double)x[d] - y[d];
        s += diff * diff;
      }
      const long double price = std::pow(s, (long double)plan.p / 2);
      if (!std::isnormal(price) || !std::isnormal(price * plan.mass[k])) return false;
      sum.product(price, plan.mass[k]);
      magnitude += std::abs(price * plan.mass[k]);
    }
    if (!std::isfinite(magnitude)) return false;
    const long double error = (8.L * D + 16) * (1 + plan.p) * std::numeric_limits<long double>::epsilon() * magnitude;
    auto low = sum, high = sum;
    low.add(-error);
    high.add(error);
    const CertificateSum one(1);
    value = roundedQuotient(low, one);
    const double upper = roundedQuotient(high, one);
    return value == upper && std::signbit(value) == std::signbit(upper);
  }

  template <int D>
  double roundedOrdinaryPowerCost(const Cloud& source, const Cloud& target, const Plan& plan) {
    double estimate;
    if (estimatedOrdinaryObjective<D>(source, target, plan, estimate)) return estimate;
    const double half_power = plan.p / 2;
    const BinaryPower power(half_power);
    // More than 12 denominator bits exceed the full binary64 range of
    // squared displacements. In that case no nonzero shift is integral.
    const int stride = 1 << std::min(12, std::max(0, -power.exponent));
    std::vector<WeightedSquare> routes;
    for (std::size_t k = 0; k < plan.size(); ++k) {
      if (!plan.mass[k]) continue;
      const auto* x = source.points + std::size_t(plan.source[k]) * D;
      const auto* y = target.points + std::size_t(plan.target[k]) * D;
      auto square = dyadicSquaredCost<D>(x, y);
      if (!square.sign()) continue;
      // Factor powers of two whose powered value is an exact dyadic scale.
      // Opposite shipments at equivalent radii then cancel before pricing.
      const int shift = square.binaryExponent() / stride * stride;
      routes.push_back({square.shifted(-shift), DyadicObjective(plan.mass[k]).shifted((int)(shift * half_power))});
    }
    combineEqualSquares(routes);
    const DyadicObjective one(1);
    for (int bits = 96; ; bits *= 2) {
      DyadicObjective low, high;
      for (const auto& r : routes) {
        if (!r.mass.sign()) continue;
        const auto price = objectivePower(r.square, power, bits);
        low.addProduct(r.mass, r.mass.sign() > 0 ? price.low : price.high);
        high.addProduct(r.mass, r.mass.sign() > 0 ? price.high : price.low);
      }
      const double a = roundedDyadicRatio(low, one), b = roundedDyadicRatio(high, one);
      if (a == b) {
        if (std::signbit(a) == std::signbit(b)) return a;
        low.add(high);
        return std::copysign(0., low.sign());
      }
      // Exact algebraic cancellations can leave an interval straddling a
      // rounding boundary. As in the small-power path, bound the precision
      // of the displayed estimate; the certificate keeps its own enclosure.
      if (bits >= 6144) {
        low.add(high);
        return roundedDyadicRatio(low, DyadicObjective(2));
      }
    }
  }
}  // namespace deblais::detail

#endif
