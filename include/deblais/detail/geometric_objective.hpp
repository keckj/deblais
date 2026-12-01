// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_GEOMETRIC_OBJECTIVE_HPP
#define DEBLAIS_DETAIL_GEOMETRIC_OBJECTIVE_HPP

#include <algorithm>
#include <cmath>
#include <limits>

#include "../plan.hpp"
#include "certificate_power.hpp"

namespace deblais::detail {

  // If n*d is subnormal, only the linear and quadratic terms of
  // (1+d)^n-1 can reach binary64 range after multiplication by a finite
  // binary64 weight. Signed shipments can cancel the linear terms.
  inline void addTinyPowerChange(DyadicObjective& sum, const DyadicObjective& delta, double n, long double weight) {
    DyadicObjective exponent(n), linear, weighted;
    linear.addProduct(exponent, delta);
    weighted.addProduct(linear, DyadicObjective::fromFloating(weight));
    sum.add(weighted);
    exponent.add(DyadicObjective(1), -1);
    DyadicObjective factor, quadratic;
    factor.addProduct(exponent, delta);
    quadratic.addProduct(weighted, factor);
    sum.addProduct(quadratic, DyadicObjective(0.5));
  }

  // Rare path for a subnormal total or an underflowed shipment. Keep
  // separate rounding tails until all shipments have been added.
  template <int D>
  double roundedGeometricCost(const Cloud& source, const Cloud& target, const Plan& plan, bool subnormal) {
    const int shift = subnormal ? std::numeric_limits<double>::max_exponent - 1 : 0;
    const CertificateSum scale(std::ldexp(1.L, shift));
    CertificateSum total;
    DyadicObjective tiny_changes;
    // External certificate plans may contain negative shipments. Opposite
    // tails below working precision leave their combined sign unresolved.
    int tail = 0;
    const auto omitted = [&](double mass) {
      const int sign = mass < 0 ? -1 : 1;
      tail = tail == 0 || tail == sign ? sign : 2;
    };
    for (std::size_t k = 0; k < plan.size(); ++k) {
      const double mass = plan.mass[k];
      const double* x = source.points + std::size_t(plan.source[k]) * D;
      const double* y = target.points + std::size_t(plan.target[k]) * D;
      if (mass == 0 || std::equal(x, x + D, y)) continue;

      // If long double has binary64 range, a squared displacement may
      // already have underflowed. Normalize before computing its low bits;
      // translate the power of two into the exponent of the shipment.
      // Beyond twice the binary64 exponent range, keep the near-one
      // distance in its original units for the large-power estimate.
      int mass_exponent;
      long double fraction_mass = 2 * std::frexp(mass, &mass_exponent);
      mass_exponent += shift - 1;
      double scaled_x[D], scaled_y[D];
      if (std::numeric_limits<long double>::max_exponent == std::numeric_limits<double>::max_exponent &&
          plan.p <= 2 * std::numeric_limits<double>::max_exponent) {
        const int e = displacementExponent<D>(x, y);
        for (int d = 0; d < D; ++d) {
          scaled_x[d] = x[d] == y[d] ? 0 : std::ldexp(x[d], -e);
          scaled_y[d] = x[d] == y[d] ? 0 : std::ldexp(y[d], -e);
          if (x[d] != y[d] && scaled_x[d] == scaled_y[d]) omitted(mass);
        }
        x = scaled_x;
        y = scaled_y;
        const long double exponent = (long double)e * plan.p;
        const int whole = (int)std::floor(exponent);
        const long double exponent_error = std::fma((long double)e, (long double)plan.p, -exponent);
        fraction_mass *= std::exp2((exponent - whole) + exponent_error);
        mass_exponent += whole;
      }

      long double price, log_price = 0;
      if (canExpandSquares<D>(x, y)) {
        const auto squared = squaredCertificateCost<D>(x, y);
        const long double weight = std::ldexp(fraction_mass, mass_exponent);
        if (std::isnormal(weight)) {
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
              if (base == 1 && sensitivePower(plan.p) && std::abs(correction) < std::numeric_limits<double>::min() &&
                  delta.value() != 0) {
                const auto residual = dyadicUnitResidual(x, y, D);
                addTinyPowerChange(tiny_changes, residual, 0.5 * plan.p, weight);
                omitted(mass * residual.sign());
              } else {
                total.product(weight * base_price, std::expm1(correction));
              }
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
        if (sensitiveUnitRadius(radius, plan.p)) {
          const auto delta = dyadicUnitResidual(x, y, D);
          const long double exponent = dyadicNearUnitLog(delta, plan.p);
          const long double weight = std::ldexp(fraction_mass, mass_exponent);
          if (std::isnormal(weight) && std::abs(exponent) < 0.25L) {
            // Keep the change from unit cost until after accumulation, even
            // when the powered distance itself rounds to exactly one.
            total.add(weight);
            if (std::abs(exponent) < std::numeric_limits<double>::min()) {
              addTinyPowerChange(tiny_changes, delta, 0.5 * plan.p, weight);
              if (delta.sign() != 0) omitted(mass * delta.sign());
            } else {
              total.product(weight, std::expm1(exponent));
            }
            continue;
          }
          price = std::exp(exponent);
          log_price = exponent / std::log(2.L);
        } else {
          price = std::pow(radius, (long double)plan.p);
          if (!std::isnormal(price)) log_price = plan.p * std::log2(radius);
        }
      }

      // Combine exponents before multiplying. A weight can rescue a
      // price which alone would lie outside the floating-point range.
      int price_exponent;
      long double scaled_price;
      if (std::isnormal(price)) {
        const long double fraction = std::frexp(price, &price_exponent);
        scaled_price = std::ldexp(fraction, price_exponent + mass_exponent);
      } else {
        scaled_price = std::exp2(log_price + mass_exponent);
      }
      if (scaled_price == 0) omitted(mass);
      else total.product(fraction_mass, scaled_price);
    }
    if (tiny_changes.sign() != 0 && std::isfinite(total.value())) {
      const auto divisor = DyadicObjective::fromFloating(scale.value());
      DyadicObjective numerator;
      total.forEachTerm([&](long double t) { numerator.add(DyadicObjective::fromFloating(t)); });
      numerator.add(tiny_changes);
      return roundedDyadicRatio(numerator, divisor, std::abs(tail) == 1 ? tail : 0);
    }
    if (tail == -1) {
      CertificateSum opposite;
      opposite.addScaled(total, -1);
      return -roundedQuotient(opposite, scale, true);
    }
    return roundedQuotient(total, scale, tail == 1);
  }

}  // namespace deblais::detail

#endif
