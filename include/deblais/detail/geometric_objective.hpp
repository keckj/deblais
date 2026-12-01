// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_GEOMETRIC_OBJECTIVE_HPP
#define DEBLAIS_DETAIL_GEOMETRIC_OBJECTIVE_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "../plan.hpp"
#include "certificate_power.hpp"
#include "signed_power_objective.hpp"

namespace deblais::detail {

  // A weighted change from unit price may decide a midpoint even when
  // its exponent, its weighted product, or the sum of base weights is
  // outside the working range. Keep signed corrections in the same units.
  struct UnitPowerTerm {
    DyadicObjective delta, coefficient;
  };

  inline double roundedUnitPowers(DyadicObjective sum, DyadicObjective divisor, std::vector<UnitPowerTerm>& terms,
                                  double half_p, int tail, bool signed_plan = false) {
    // Combine equal prices before expanding. Opposite shipments on the
    // same route can leave an exact midpoint with no correction at all.
    std::sort(terms.begin(), terms.end(), [](const auto& a, const auto& b) { return a.delta.compare(b.delta) < 0; });
    std::size_t kept = 0;
    for (std::size_t i = 0; i < terms.size(); ++i) {
      if (kept && terms[kept - 1].delta.compare(terms[i].delta) == 0) {
        terms[kept - 1].coefficient.add(terms[i].coefficient);
      } else {
        if (kept != i) terms[kept] = std::move(terms[i]);
        ++kept;
      }
    }
    terms.resize(kept);
    if (terms.empty()) return roundedDyadicRatio(sum, divisor, tail);

    // The kth numerator represents k! times the partial binomial sum.
    // With |n log(1+d)| < 1/4 and n > 512, |n*d| < 0.251.
    // The ratio of any two successive terms after the first is below
    // 1/3, so twice the first omitted magnitude bounds each signed tail.
    DyadicObjective power(half_p);
    for (int k = 1; ; ++k) {
      DyadicObjective num, den, lower_error, upper_error;
      const DyadicObjective order(k);
      num.addProduct(sum, order);
      den.addProduct(divisor, order);
      for (auto& term : terms) {
        DyadicObjective factor, next;
        factor.addProduct(power, term.delta);
        next.addProduct(term.coefficient, factor);
        if (next.sign() < 0) lower_error.add(next);
        else upper_error.add(next);
        term.coefficient = std::move(next);
      }
      // Starting at order k-1, the remainder has the sign of the
      // kth term, including alternating series and negative shipments.
      auto low = num, high = num;
      low.add(lower_error.shifted(1));
      high.add(upper_error.shifted(1));
      const double a = roundedDyadicRatio(low, den, tail), b = roundedDyadicRatio(high, den, tail);
      if (a == b && std::signbit(a) == std::signbit(b)) return a;
      num.add(lower_error);
      num.add(upper_error);
      sum = std::move(num);
      divisor = std::move(den);
      power.add(DyadicObjective(1), -1);

      // At an algebraic equality the two bounds can straddle the same
      // midpoint indefinitely. After more than the binary64 exponent
      // span of guard bits, resolve that last boundary with ties to even.
      if (signed_plan && k >= std::numeric_limits<double>::max_exponent)
        return std::numeric_limits<double>::quiet_NaN();
      if (k >= std::numeric_limits<double>::max_exponent &&
          (a == b || std::nextafter(a, std::numeric_limits<double>::infinity()) == b)) {
        std::uint64_t encoding;
        std::memcpy(&encoding, &a, sizeof(a));
        return (encoding & 1) ? b : a;
      }
    }
  }

  template <int D>
  double roundedSignedPowerCost(const Cloud& source, const Cloud& target, const Plan& plan) {
    if (smallPower(plan.p)) return roundedSmallPowerCost<D>(source, target, plan);
    const DyadicObjective one(1), h(.5 * plan.p), quarter(.25);
    std::vector<WeightedSquare> routes;
    bool near_unit = sensitivePower(plan.p);
    for (std::size_t k = 0; k < plan.size(); ++k) {
      if (!plan.mass[k]) continue;
      const auto* x = source.points + std::size_t(plan.source[k]) * D;
      const auto* y = target.points + std::size_t(plan.target[k]) * D;
      auto square = dyadicSquaredCost<D>(x, y);
      if (!square.sign()) continue;
      if (near_unit) {
        auto delta = square;
        delta.add(one, -1);
        DyadicObjective absolute;
        absolute.add(delta, delta.sign());
        near_unit = objectiveProduct(absolute, h).compare(quarter) <= 0;
      }
      routes.push_back({std::move(square), DyadicObjective(plan.mass[k])});
    }
    if (near_unit) {
      DyadicObjective sum;
      std::vector<UnitPowerTerm> terms;
      for (auto& route : routes) {
        sum.add(route.mass);
        route.square.add(one, -1);
        if (route.square.sign()) terms.push_back({std::move(route.square), std::move(route.mass)});
      }
      return roundedUnitPowers(std::move(sum), one, terms, .5 * plan.p, 0, true);
    }
    return enclosedSignedObjective(std::move(routes), plan.p);
  }

  // Rare path for a subnormal total or an underflowed shipment. Keep
  // separate rounding tails until all shipments have been added.
  template <int D>
  double roundedGeometricCost(const Cloud& source, const Cloud& target, const Plan& plan, bool subnormal) {
    if (smallPower(plan.p)) return roundedSmallPowerCost<D>(source, target, plan);
    if (plan.p != 2 && !sensitivePower(plan.p)) return roundedOrdinaryPowerCost<D>(source, target, plan);
    const int shift = subnormal ? std::numeric_limits<double>::max_exponent - 1 : 0;
    const CertificateSum scale(std::ldexp(1.L, shift));
    CertificateSum total;
    DyadicObjective dyadic_sum;
    std::vector<UnitPowerTerm> unit_terms;
    const bool signed_plan = sensitivePower(plan.p) &&
        std::any_of(plan.mass.begin(), plan.mass.end(), [](double m) { return m < 0; });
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
        int e = displacementExponent<D>(x, y);
        if (sensitivePower(plan.p) && e < 0 && e >= -D) {
          // A radius just below one may have largest component below
          // one. Keep its residual in physical units before powering.
          long double radius = 0;
          for (int d = 0; d < D; ++d) radius = std::hypot(radius, (long double)x[d] - y[d]);
          if (sensitiveUnitRadius(radius, plan.p)) e = 0;
        }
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

      const long double weight = std::ldexp(fraction_mass, mass_exponent);
      // The exponential correction can be normal while multiplying it by
      // the shipment loses low bits. Also protect a rescaled weight or a
      // sum of base weights bordering overflow, including signed plans.
      const auto add_unit = [&](long double logarithm, const DyadicObjective* residual = nullptr) {
        const long double small = std::ldexp(std::numeric_limits<double>::min(), 2 * std::numeric_limits<double>::digits);
        const long double large = std::numeric_limits<long double>::max() / 4;
        if (!signed_plan && std::isnormal(weight) && std::abs(weight) < large && std::abs(total.value()) < large &&
            (logarithm == 0 ? !residual || residual->sign() == 0 :
             std::abs(logarithm) >= std::numeric_limits<long double>::epsilon() && std::abs(weight * logarithm) >= small)) {
          total.add(weight);
          total.product(weight, std::expm1(logarithm));
        } else {
          auto w = DyadicObjective::fromFloating(fraction_mass).shifted(mass_exponent);
          dyadic_sum.add(w);
          auto delta = residual ? *residual : dyadicUnitResidual(x, y, D);
          if (delta.sign() != 0) unit_terms.push_back({std::move(delta), std::move(w)});
        }
      };
      long double price, log_price = 0;
      if (canExpandSquares<D>(x, y)) {
        const auto squared = squaredCertificateCost<D>(x, y);
        if (sensitivePower(plan.p) && squared.value() > 0.5L && squared.value() < 2.L) {
          auto delta = squared;
          delta.add(-1);
          const long double logarithm = (0.5L * plan.p) * std::log1p(delta.value());
          if (std::abs(logarithm) < 0.25L) {
            add_unit(logarithm);
            continue;
          }
        }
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
        if (sensitiveUnitRadius(radius, plan.p)) {
          const auto delta = dyadicUnitResidual(x, y, D);
          const long double exponent = dyadicNearUnitLog(delta, plan.p);
          if (std::abs(exponent) < 0.25L) {
            add_unit(exponent, &delta);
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
      // Another route below the floating-point range can outweigh a
      // near-unit correction of opposite sign. Keep its magnitude in the
      // joint sum whenever its binary exponent fits the dyadic index.
      if (sensitivePower(plan.p) && !std::isnormal(scaled_price)) {
        long double fraction;
        if (std::isnormal(price)) {
          fraction = std::frexp(price, &price_exponent);
        } else if (std::abs(log_price) < std::numeric_limits<int>::max() / 2) {
          price_exponent = (int)std::floor(log_price);
          fraction = std::exp2(log_price - price_exponent);
        } else {
          fraction = 0;
        }
        if (fraction != 0) {
          DyadicObjective shipment;
          shipment.addProduct(DyadicObjective::fromFloating(fraction_mass), DyadicObjective::fromFloating(fraction));
          dyadic_sum.add(shipment.shifted(price_exponent + mass_exponent));
          continue;
        }
      }
      if (scaled_price == 0) omitted(mass);
      else total.product(fraction_mass, scaled_price);
    }
    if ((dyadic_sum.sign() != 0 || !unit_terms.empty()) && std::isfinite(total.value())) {
      total.forEachTerm([&](long double t) { dyadic_sum.add(DyadicObjective::fromFloating(t)); });
      return roundedUnitPowers(std::move(dyadic_sum), DyadicObjective::fromFloating(scale.value()), unit_terms,
                               0.5 * plan.p, std::abs(tail) == 1 ? tail : 0);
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
