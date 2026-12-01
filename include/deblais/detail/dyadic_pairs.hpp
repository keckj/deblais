// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_DYADIC_PAIRS_HPP
#define DEBLAIS_DETAIL_DYADIC_PAIRS_HPP

#include <utility>
#include "dyadic_objective.hpp"

namespace deblais::detail {

  // A pair's squared cost, the sum of its potentials, or its violation can
  // exceed binary64 even when the relative violation and dual repair fit.
  // Keep the row maximum, the price scale and the repair in exact units.
  template <int D>
  std::pair<double, double> dyadicPairBounds(const Cloud& source, const Cloud& target, const Plan& plan) {
    DyadicObjective largest, worst, repair;
    for (std::size_t i = 0; i < source.size; ++i) {
      const DyadicObjective f(plan.potential_source[i]);
      DyadicObjective row;
      for (std::size_t j = 0; j < target.size; ++j) {
        const auto cost = dyadicSquaredCost<D>(source.points + i * D, target.points + j * D);
        if (cost.compare(largest) > 0) largest = cost;
        auto violation = f;
        violation.add(DyadicObjective(plan.potential_target[j]));
        violation.add(cost, -1);
        if (j == 0 || violation.compare(row) > 0) row = std::move(violation);
      }
      if (i == 0 || row.compare(worst) > 0) worst = row;
      if (row.sign() > 0) repair.addProduct(row, DyadicObjective(source.masses ? source.masses[i] : 1.));
    }
    const auto relative = [](const DyadicObjective& n, const DyadicObjective& d) {
      const double q = roundedDyadicRatio(n, d);
      return q == 0 && n.sign() > 0 ? std::numeric_limits<double>::denorm_min() : q;
    };
    const double violation = relative(worst, largest.sign() ? largest : DyadicObjective(1));

    // D has denominator B*d, where B is the raw target total and d the
    // implicit source divisor. The unnormalized row repair above has
    // denominator d, hence its numerator needs one factor of B.
    const DyadicDual dual(source, target, plan);
    const auto primal = squaredObjective<D>(source, target, plan);
    DyadicObjective scaled_primal, b;
    scaled_primal.addProduct(primal, dual.denominator);
    for (std::size_t j = 0; j < target.size; ++j) b.add(DyadicObjective(target.masses ? target.masses[j] : 1.));
    auto gap = scaled_primal;
    gap.add(dual.numerator, -1);
    gap.addProduct(repair, b);
    DyadicObjective magnitude;
    magnitude.add(gap, gap.sign());
    return {violation, relative(magnitude, primal.sign() > 0 ? scaled_primal : dual.denominator)};
  }

}  // namespace deblais::detail
#endif
