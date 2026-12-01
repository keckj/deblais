// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_QUADRATIC_OBJECTIVE_HPP
#define DEBLAIS_DETAIL_QUADRATIC_OBJECTIVE_HPP

#include "certificate_power.hpp"

namespace deblais::detail {

  // Two scalar sums for the final objective. The leading addition is
  // error-free with its residual. Only the accumulated residuals and the
  // estimated shipment prices need an outward error allowance.
  struct QuadraticSum {
    long double high = 0, tail = 0, absolute_tail = 0;
    std::size_t additions = 0;
    bool unsafe = false;

    void add(long double v) {
      const long double next = high + v;
      const long double low = std::abs(high) >= std::abs(v) ? v - (next - high) : high - (next - v);
      high = next;
      tail += low;
      absolute_tail += std::abs(low);
      ++additions;
    }

    bool rounded(long double error, double& value) const {
      constexpr long double eps = std::numeric_limits<long double>::epsilon();
      const long double n_eps = additions * eps;
      if (unsafe || n_eps >= 0.125L || !std::isfinite(high) || !std::isfinite(absolute_tail)) return false;
      error = 2 * (error + n_eps * absolute_tail);
      if (!std::isfinite(error)) return false;
      CertificateSum low(high);
      low.add(tail);
      auto upper = low;
      low.add(-error);
      upper.add(error);
      value = roundedQuotient(low, CertificateSum(1));
      return value == roundedQuotient(upper, CertificateSum(1));
    }
  };

  template <int D>
  long double addQuadraticShipment(QuadraticSum& sum, const double* x, const double* y, double weight) {
    long double price = 0;
    for (int d = 0; d < D; ++d) {
      const long double delta = (long double)x[d] - y[d];
      price += delta * delta;
    }
    const long double shipment = weight * price;
    if constexpr (std::numeric_limits<long double>::max_exponent == std::numeric_limits<double>::max_exponent) {
      if ((price == 0 && !std::equal(x, x + D, y)) || (price != 0 &&
          (price < 0x1p-800L || shipment < 0x1p-800L))) sum.unsafe = true;
    }
    sum.add(shipment);
    return price;
  }

  template <int D>
  double roundedQuadraticCost(const Cloud& source, const Cloud& target, const Plan& plan, const QuadraticSum& first) {
    constexpr long double eps = std::numeric_limits<long double>::epsilon();
    double value;
    if (first.rounded((2.L * D + 8) * eps * first.high, value)) return value;

    // Recover each subtraction, square and multiplication residual without
    // allocating on a route. The remaining error in a corrected shipment
    // is second order in eps. Exponent-range failures go to exact dyadics.
    QuadraticSum sum;
    long double inexact = 0;
    for (std::size_t k = 0; k < plan.size() && !sum.unsafe; ++k) {
      const long double w = plan.mass[k];
      if (!w) continue;
      const double* x = source.points + std::size_t(plan.source[k]) * D;
      const double* y = target.points + std::size_t(plan.target[k]) * D;
      for (int d = 0; d < D; ++d) {
        const long double a = x[d], b = -y[d];
        const long double v = a + b;
        if (v == 0) continue;
        const long double square = v * v, weighted = square * w;
        if constexpr (std::numeric_limits<long double>::max_exponent == std::numeric_limits<double>::max_exponent) {
          if (!(square > 0x1p-800L && weighted > 0x1p-800L && std::isfinite(weighted) && std::isfinite(square))) {
            sum.unsafe = true;
            break;
          }
        }
        const long double dv = std::abs(a) >= std::abs(b) ? b - (v - a) : a - (v - b);
        const long double ds = std::fma(v, v, -square), dw = std::fma(w, square, -weighted);
        sum.add(weighted);
        if (dv || ds || dw) {
          const long double correction = dw + w * (ds + 2 * (v * dv) + dv * dv);
          sum.add(correction);
          inexact += weighted;
        }
      }
    }
    if (sum.rounded(48 * eps * eps * inexact, value)) return value;
    return roundedDyadicRatio(squaredObjective<D>(source, target, plan), DyadicObjective(1));
  }
}  // namespace deblais::detail

#endif
