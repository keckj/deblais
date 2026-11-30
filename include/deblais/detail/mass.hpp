// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_MASS_HPP
#define DEBLAIS_DETAIL_MASS_HPP

#include <cmath>
#include <stdexcept>

namespace deblais {
  namespace detail {

    // Rescale one target mass without losing a representable product when
    // the ratio of the two totals overflows or underflows in double.
    inline double rescaleMass(double mass, double source_total, double target_total) {
      if (mass == 0 || source_total == target_total) return mass;
      const double ratio = source_total / target_total;
      double scaled;
      if (std::isnormal(ratio)) {
        scaled = mass * ratio;
      } else {
        int em, es, et;
        const double m = std::frexp(mass, &em), s = std::frexp(source_total, &es), t = std::frexp(target_total, &et);
        scaled = std::scalbn(m * s / t, em + es - et);
      }
      if (scaled == 0)
        throw std::invalid_argument("deblais: a positive normalized target mass is below the floating-point range");
      if (std::fpclassify(scaled) == FP_SUBNORMAL) {
        int em, es, et;
        const double m = std::frexp(mass, &em), s = std::frexp(source_total, &es), t = std::frexp(target_total, &et);
        const double relative = std::scalbn(scaled, et - em - es) * t / (m * s);
        if (std::abs(relative - 1) > 1e-9)
          throw std::invalid_argument("deblais: a normalized target mass loses precision in the subnormal range");
      }
      return scaled;
    }

  }  // namespace detail
}  // namespace deblais

#endif
