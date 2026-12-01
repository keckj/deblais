// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_SMALL_POWER_PRICING_HPP
#define DEBLAIS_DETAIL_SMALL_POWER_PRICING_HPP

#include "cost.hpp"
#include "relative_power_cost.hpp"
#include "small_power_objective.hpp"

namespace deblais::detail {

  // On a positive route r^p = 1 + p h, h=expm1(p log r)/p.
  // Keep the unit separate: its contribution to a cycle cancels even if
  // p is subnormal. A coincident pair costs exactly zero instead.
  inline DyadicObjective smallPowerUnitPrice(const double* x, const double* y, int dim, double p) {
    const auto h = transportLogRadius(x, y, dim) * std::log(2.L);
    if (!std::isfinite(h)) return DyadicObjective();
    DyadicObjective price(1);
    price.addProduct(DyadicObjective(p), DyadicObjective::fromFloating(smallPowerCorrection(h, (long double)p)));
    return price;
  }

  struct SmallPowerDual {
    std::vector<double> source, target;
    bool resolved = true;
  };

  // Group identical squared radii before resolving a nearly tied difference
  // cycle. Equal multisets give a genuine tie at every positive exponent.
  struct SmallPowerCycle {
    struct Less {
      bool operator()(const DyadicObjective& a, const DyadicObjective& b) const { return a.compare(b) < 0; }
    };
    std::map<DyadicObjective, int, Less> counts;
    int base = 0;

    void add(const double* x, const double* y, int dim, int sign) {
      auto square = dyadicSquaredCost(x, y, dim);
      if (!square.sign()) return;
      base += sign;
      if (!square.compare(DyadicObjective(1))) return;
      auto entry = counts.try_emplace(std::move(square), 0).first;
      entry->second += sign;
      if (!entry->second) counts.erase(entry);
    }

    // -1/0/1 describes the original reduced cost. 2 means that our upper
    // precision limit was insufficient to separate it from zero.
    int sign(double p) const {
      if (counts.empty()) return (base > 0) - (base < 0);
      const DyadicObjective power(p);
      int size = 0;
      for (const auto& entry : counts) size += std::abs(entry.second);
      for (int bits = 96; bits <= 6144; bits *= 2) {
        SmallPowerSeries series{bits};
        DyadicObjective sum, center(base), error;
        for (const auto& [square, multiplicity] : counts)
          sum.addProduct(series.correction(square, power), DyadicObjective(multiplicity));
        center.addProduct(sum, power);
        // Same fixed-point truncation bound as roundedSmallPowerCost.
        error.addProduct(power, DyadicObjective(size).shifted(26 - bits));
        if (center.compare(error) > 0) return 1;
        center.add(error);
        if (center.sign() < 0) return -1;
      }
      return 2;
    }
  };

}  // namespace deblais::detail
#endif
