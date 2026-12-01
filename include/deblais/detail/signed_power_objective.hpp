// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_SIGNED_POWER_OBJECTIVE_HPP
#define DEBLAIS_DETAIL_SIGNED_POWER_OBJECTIVE_HPP

#include "ordinary_power_objective.hpp"

namespace deblais::detail {

  // Bound the effort spent diagnosing an infeasible signed plan. A
  // published finite value or infinity must be determined by its interval.
  constexpr int signedPowerPrecision = 16368;  // multiple of the radix width

  inline DyadicObjective oddGcd(DyadicObjective a, DyadicObjective b) {
    const DyadicObjective one(1);
    for (;;) {
      if (!a.compare(one) || !b.compare(one)) return one;
      const int order = a.compare(b);
      if (!order) return a;
      if (order < 0) std::swap(a, b);
      a.add(b, -1);
      a = a.shifted(-a.lowestBit());
    }
  }

  inline DyadicObjective exactIntegerQuotient(DyadicObjective remainder, const DyadicObjective& divisor) {
    const DyadicObjective one(1);
    if (!divisor.compare(one)) return remainder;
    DyadicObjective result;
    const int base = divisor.binaryExponent();
    while (remainder.sign()) {
      int e = remainder.binaryExponent() - base;
      auto step = divisor.shifted(e);
      if (step.compare(remainder) > 0) step = divisor.shifted(--e);
      remainder.add(step, -1);
      result.add(one.shifted(e));
    }
    return result;
  }

  inline bool exactRadicalFactor(DyadicObjective integer, const BinaryPower& power, DyadicObjective& result) {
    const DyadicObjective one(1);
    for (int i = 0; i < -power.exponent && integer.compare(one); ++i) {
      // A perfect root of an integer is an integer; these endpoints carry
      // enough fractional bits in normalized units to include it exactly.
      const int bits = 24 * (integer.binaryExponent() / 48 + 2);
      const auto root = objectiveRoot(integer, bits);
      if (root.low.compare(root.high) || root.low.lowestBit() < 0) return false;
      integer = root.low;
    }
    result = one;
    if (!integer.compare(one)) return true;
    if (power.exponent > 15 || power.numerator > signedPowerPrecision) return false;
    auto n = power.numerator << std::max(0, power.exponent);
    if (n * (integer.binaryExponent() + 1) > signedPowerPrecision) return false;
    while (n) {
      if (n & 1) result = objectiveProduct(result, integer);
      n >>= 1;
      if (n) integer = objectiveProduct(integer, integer);
    }
    return true;
  }

  // S1=G*A and S2=G*B, with coprime positive integers A and B. When
  // A^(p/2) and B^(p/2) are integers, aggregate their signed weights on
  // the common irrational price G^(p/2) before that price is evaluated.
  inline bool mergeRadical(WeightedSquare& a, const WeightedSquare& b, const BinaryPower& power) {
    const int ea = a.square.lowestBit(), eb = b.square.lowestBit();
    const auto odd_a = a.square.shifted(-ea), odd_b = b.square.shifted(-eb);
    const auto divisor = oddGcd(odd_a, odd_b);
    const int e = std::min(ea, eb);
    DyadicObjective factor_a, factor_b;
    if (!exactRadicalFactor(exactIntegerQuotient(odd_a, divisor).shifted(ea - e), power, factor_a) ||
        !exactRadicalFactor(exactIntegerQuotient(odd_b, divisor).shifted(eb - e), power, factor_b)) return false;
    auto mass = objectiveProduct(a.mass, factor_a);
    mass.addProduct(b.mass, factor_b);
    a = {divisor.shifted(e), std::move(mass)};
    return true;
  }

  inline void combineSignedRadicals(std::vector<WeightedSquare>& routes, const BinaryPower& power) {
    // Except for equal radii, a nontrivial integer factor cannot be a
    // perfect root of order >8192 for squared binary64 coordinates.
    if (power.exponent < -13 || power.exponent > 15 || power.numerator > signedPowerPrecision) return;
    // Bound the optional symbolic search on a large rejected plan. All
    // unmerged routes still participate in the adaptive interval sum.
    std::size_t budget = std::max<std::size_t>(4096, 8 * routes.size());
    std::size_t kept = 0;
    for (std::size_t i = 0; i < routes.size(); ++i) {
      std::size_t j = budget ? 0 : kept;
      for (; j < kept; ++j) {
        --budget;
        if (routes[j].mass.sign() && mergeRadical(routes[j], routes[i], power)) break;
        if (!budget) { j = kept; break; }
      }
      if (j == kept) {
        if (kept != i) routes[kept] = std::move(routes[i]);
        ++kept;
      }
    }
    routes.resize(kept);
    combineEqualSquares(routes);
  }

  // For S in [.5,2], |S-1|/2 <= |log2(S)| <= 3 |S-1|.
  // Outside it floor(log2(S)) bounds its logarithm within one bit.
  // Nonzero classes have |log2(price)| > 32768; class zero is safe for
  // dyadic exponentiation even if p itself is close to DBL_MAX.
  inline int signedPriceRange(const DyadicObjective& square, const DyadicObjective& half_power) {
    const int e = square.binaryExponent();
    DyadicObjective scale;
    if (e == 0 || e == -1) {
      scale = square;
      scale.add(DyadicObjective(1), -1);
    } else {
      scale = DyadicObjective(e);
    }
    auto size = objectiveProduct(scale, half_power);
    const int sign = size.sign();
    DyadicObjective absolute;
    absolute.add(size, sign);
    return absolute.compare(DyadicObjective(65536)) > 0 ? sign : 0;
  }

  // Enclose a ratio in [0,1] at an absolute binary precision. Checking
  // both candidate endpoints by exact multiplication also handles a ratio
  // extremely close to one on a narrow platform.
  inline PowerEndpoints unitRatio(const DyadicObjective& a, const DyadicObjective& b, int bits) {
    const DyadicObjective one(1), step = one.shifted(-bits);
    if (!a.compare(b)) return {one, one};
    const int e = b.binaryExponent();
    const auto den = b.shifted(-e), num = a.shifted(-e);
    const SmallPowerSeries arithmetic{bits};
    auto low = arithmetic.product(num, arithmetic.reciprocal(den));
    auto side = [&](const DyadicObjective& x) { return objectiveProduct(x, den).compare(num); };
    while (side(low) > 0) low.add(step, -1);
    auto high = low;
    while (side(low) < 0) {
      high.add(step);
      if (side(high) > 0) return {low, high};
      low = high;
    }
    return {low, low};
  }

  inline PowerEndpoints relativeSignedPrice(const DyadicObjective& square, const DyadicObjective& reference,
                                           const BinaryPower& power, const DyadicObjective& half_power, int bits) {
    // (S/R)^h <= exp(-h*(R-S)/R). Skip a tiny ratio before squaring
    // can move its working exponent outside the bounded integer index.
    auto delta = reference;
    delta.add(square, -1);
    if (objectiveProduct(delta, half_power).compare(reference.shifted(16)) > 0)
      return {DyadicObjective(), DyadicObjective(1).shifted(-65536)};
    const auto ratio = unitRatio(square, reference, bits);
    const auto endpoint = [&](const DyadicObjective& v) {
      return v.sign() ? objectivePower(v, power, bits) : PowerEndpoints{DyadicObjective(), DyadicObjective()};
    };
    auto bound = endpoint(ratio.low);
    if (ratio.high.compare(ratio.low)) bound.high = endpoint(ratio.high).high;
    return bound;
  }

  inline double enclosedSignedObjective(std::vector<WeightedSquare> routes, double p) {
    combineEqualSquares(routes);
    const DyadicObjective one(1), h(.5 * p);
    const BinaryPower power(.5 * p);
    // p can amplify the radius uncertainty by up to 1023 bits. Include
    // these bits before the first square so its exponent stays in range.
    int bits = 96 + 24 * ((std::max(0, std::ilogb(p)) + 23) / 24);
    bool simplified = false;
    for (;;) {
      if (routes.empty()) return 0;
      const auto& reference = routes.back().square;  // sorted by square
      const int ref_range = signedPriceRange(reference, h);
      DyadicObjective low, high;
      bool omitted = false;
      for (const auto& route : routes) {
        PowerEndpoints price;
        if (ref_range) {
          price = relativeSignedPrice(route.square, reference, power, h, bits);
        } else if (signedPriceRange(route.square, h) < 0) {
          price.high = one.shifted(-32768);
          omitted = true;
        } else {
          price = objectivePower(route.square, power, bits);
        }
        low.addProduct(route.mass, route.mass.sign() > 0 ? price.low : price.high);
        high.addProduct(route.mass, route.mass.sign() > 0 ? price.high : price.low);
      }
      if (!ref_range) {
        const double a = roundedDyadicRatio(low, one, omitted ? 1 : 0);
        const double b = roundedDyadicRatio(high, one, omitted ? -1 : 0);
        if (a == b && std::signbit(a) == std::signbit(b)) return a;
        if (!low.sign() && !high.sign()) return 0;
      } else {
        const int sign = low.sign() > 0 ? 1 : (high.sign() < 0 ? -1 : 0);
        if (!low.sign() && !high.sign()) return 0;
        if (sign) {
          if (ref_range < 0) {
            DyadicObjective maximum;
            maximum.add(sign > 0 ? high : low, sign);
            if (maximum.binaryExponent() < 31693) return std::copysign(0., sign);
          }
          // The true reference price exceeds 2^32768. Prove the
          // magnitude as well as the sign before reporting infinity.
          DyadicObjective minimum;
          minimum.add(sign > 0 ? low : high, sign);
          if (ref_range > 0 && minimum.binaryExponent() >= -31743)
            return std::copysign(std::numeric_limits<double>::infinity(), sign);
        }
      }
      if (!simplified) {
        combineSignedRadicals(routes, power);
        simplified = true;
      } else if (bits >= signedPowerPrecision) {
        return std::numeric_limits<double>::quiet_NaN();
      } else {
        bits = std::min(2 * bits, signedPowerPrecision);
      }
    }
  }
}  // namespace deblais::detail

#endif
