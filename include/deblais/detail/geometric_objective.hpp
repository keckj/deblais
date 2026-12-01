// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_GEOMETRIC_OBJECTIVE_HPP
#define DEBLAIS_DETAIL_GEOMETRIC_OBJECTIVE_HPP

#include <algorithm>
#include <cmath>
#include <limits>

#include "../plan.hpp"
#include "certificate_power.hpp"

namespace deblais::detail {

  // Rare path for a subnormal total or an underflowed shipment. Keep
  // separate rounding tails until all positive shipments have been added.
  template <int D>
  double roundedGeometricCost(const Cloud& source, const Cloud& target, const Plan& plan, bool subnormal) {
    const int shift = subnormal ? std::numeric_limits<double>::max_exponent - 1 : 0;
    const CertificateSum scale(std::ldexp(1.L, shift));
    CertificateSum total;
    bool positive_tail = false;
    for (std::size_t k = 0; k < plan.size(); ++k) {
      const double mass = plan.mass[k];
      const double* x = source.points + std::size_t(plan.source[k]) * D;
      const double* y = target.points + std::size_t(plan.target[k]) * D;
      if (mass == 0 || std::equal(x, x + D, y)) continue;

      long double price, log_price = 0;
      if (canExpandSquares<D>(x, y)) {
        const auto squared = squaredCertificateCost<D>(x, y);
        const long double weight = std::ldexp((long double)mass, shift);
        if (std::isfinite(weight)) {
          if (plan.p == 2) {
            total.addScaled(squared, weight);
            continue;
          }
          if (plan.p == 1) {
            const auto norm = certificateNorm<D>(x, y);
            total.addScaled(norm.lower, weight);
            total.product(norm.offset, weight);
            continue;
          }
          // A low bit of the squared distance can put a powered route
          // just below or just above a midpoint. Add its correction
          // separately from the price of the rounded squared distance.
          const long double base = squared.value();
          const long double base_price = std::pow(base, 0.5L * plan.p);
          if (std::isnormal(base_price) && std::isfinite(base_price * weight)) {
            auto delta = squared;
            delta.add(-base);
            const long double correction = 0.5L * plan.p * std::log1p(delta.value() / base);
            if (std::abs(correction) < 0.25L) {
              total.product(weight, base_price);
              total.product(weight * base_price, std::expm1(correction));
              continue;
            }
          }
        }
        price = poweredSquareEstimate(squared, 0.5L * plan.p);
        if (!std::isnormal(price)) {
          const long double s = squared.value();
          if (s > 0.5L && s < 2.L) {
            auto delta = squared;
            delta.add(-1);
            log_price = 0.5L * plan.p * std::log1p(delta.value()) / std::log(2.L);
          } else {
            log_price = 0.5L * plan.p * std::log2(s);
          }
        }
      } else {
        long double radius = 0;
        for (int d = 0; d < D; ++d) radius = std::hypot(radius, (long double)x[d] - y[d]);
        price = std::pow(radius, (long double)plan.p);
        if (!std::isnormal(price)) log_price = plan.p * std::log2(radius);
      }

      // Combine exponents before multiplying. A weight can rescue a
      // price which alone would lie outside the floating-point range.
      int mass_exponent, price_exponent;
      const long double weight = 2 * std::frexp(mass, &mass_exponent);
      --mass_exponent;
      long double scaled_price;
      if (std::isnormal(price)) {
        const long double fraction = std::frexp(price, &price_exponent);
        scaled_price = std::ldexp(fraction, price_exponent + mass_exponent + shift);
      } else {
        scaled_price = std::exp2(log_price + (mass_exponent + shift));
      }
      if (scaled_price == 0) positive_tail = true;
      else total.product(weight, scaled_price);
    }
    return roundedQuotient(total, scale, positive_tail);
  }

}  // namespace deblais::detail

#endif
