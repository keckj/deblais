// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_PYTHON_POWERED_ARC_SLOPE_HPP
#define DEBLAIS_PYTHON_POWERED_ARC_SLOPE_HPP

#include <tuple>
#include <utility>

#include <deblais/detail/certificate_power.hpp>

namespace deblais::detail {

  // Out of reach even after all the binary64 factors in the VJP. Leave room
  // in Torch's int32 exponent for the displacement and upstream scales.
  inline constexpr int saturatedSlopeExponent = 1 << 20;

  // Evaluate exp(logarithm) without overflowing before the mass and the
  // coordinate displacement have had the chance to restore a finite slope.
  inline std::pair<long double, int> splitSlopeExp(long double logarithm) {
    if (std::abs(logarithm) < 500) return {std::exp(logarithm), 0};
    // A coefficient this extreme stays outside binary64 after multiplication
    // by any binary64 mass, displacement and upstream derivative.
    if (std::abs(logarithm) > 65536) return {1, logarithm > 0 ? saturatedSlopeExponent : -saturatedSlopeExponent};
    constexpr long double log2_high = 0x1.62e42fefa39efp-1L, log2_low = 0x1.abc9e3b39803fp-56L;
    const int whole = (int)std::floor(logarithm / log2_high);
    const long double residual = std::fma(-whole, log2_low, std::fma(-whole, log2_high, logarithm));
    return {std::exp(residual), whole};
  }

  // m*p*|x-y|^(p-2), returned in binary parts for the Torch backward.
  inline std::pair<double, int> poweredArcSlope(const double* x, const double* y, int dim, double mass, double p) {
    const int scale = displacementExponent(x, y, dim);
    if (mass == 0 || scale == std::numeric_limits<int>::min()) return {0., 0};

    // Normalize endpoints before subtracting. A nonzero binary64 difference
    // loses at most 53 leading bits to cancellation. Even opposite endpoints
    // near DBL_MAX and subnormal distances can now be squared safely.
    CertificateSum squared;
    for (int d = 0; d < dim; ++d)
      if (x[d] != y[d])
        addSquaredDifference(squared, std::ldexp((long double)x[d], -scale), std::ldexp((long double)y[d], -scale));
    const long double s = squared.value();
    int shift;
    long double base = std::frexp(s, &shift);
    if (base < 0.75L) {
      base *= 2;
      --shift;
    }
    const int squared_power = 2 * scale + shift;
    long double price;
    int price_power = 0;
    const long double near_squared = std::abs(squared_power) <= 1 ? std::ldexp(base, squared_power) : 0;
    if (sensitivePower(p) && near_squared >= 0.75L * 0.75L && near_squared <= 1.25L * 1.25L) {
      long double logarithm;
      if constexpr (std::numeric_limits<long double>::max_exponent == std::numeric_limits<double>::max_exponent) {
        logarithm = dyadicNearUnitLog(x, y, dim, p);
      } else {
        squared.add(-std::ldexp(1.L, -2 * scale));
        logarithm = (0.5L * p) * std::log1p(std::ldexp(squared.value(), 2 * scale));
      }
      std::tie(price, price_power) = splitSlopeExp(logarithm);
    } else {
      // Outside [0.75, 1.25], such a power moves the price by more than
      // 20,000 binary orders. Limit the exponent before converting to int.
      if (p > 65536) {
        const bool growing = squared_power > 0 || (squared_power == 0 && base > 1);
        return {0.5, growing ? saturatedSlopeExponent : -saturatedSlopeExponent};
      }
      const long double binary = (0.5L * squared_power) * p;
      price_power = (int)std::floor(binary);
      const long double fraction = (binary - price_power) + std::fma(0.5L * squared_power, p, -binary);
      price = std::exp2(fraction);
      if (sensitivePower(p)) {
        // Form base-1 from the expansion before taking the logarithm.
        squared.add(-std::ldexp(1.L, shift));
        const auto factor = splitSlopeExp((0.5L * p) * std::log1p(std::ldexp(squared.value(), -shift)));
        price *= factor.first;
        price_power += factor.second;
      } else {
        price *= std::pow(base, 0.5L * p);
      }
    }
    int mass_power, p_power, shift_power;
    const long double mass_fraction = std::frexp(mass, &mass_power), p_fraction = std::frexp(p, &p_power);
    const long double coefficient = mass_fraction * p_fraction * price / base;
    const auto mantissa = (double)std::frexp(coefficient, &shift_power);
    return {mantissa, mass_power + p_power + shift_power + price_power - squared_power};
  }

}  // namespace deblais::detail

#endif
