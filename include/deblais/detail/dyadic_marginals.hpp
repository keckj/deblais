// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_DYADIC_MARGINALS_HPP
#define DEBLAIS_DETAIL_DYADIC_MARGINALS_HPP

#include <algorithm>

#include "dyadic_objective.hpp"

namespace deblais::detail {

  // On binary64 long double, normal input weights can have products
  // outside the working range. Use B*d units for every requested and
  // shipped marginal: row i requests B*a_i, column j requests A*b_j.
  class DyadicMarginals {
    DyadicObjective missing_, flow_scale_;

    static double relative(const DyadicObjective& n, const DyadicObjective& d) {
      if (!n.sign()) return 0;
      if (!d.sign()) return std::numeric_limits<double>::infinity();
      return std::max(std::numeric_limits<double>::denorm_min(), roundedDyadicRatio(n, d));
    }

   public:
    double global = 0, local = 0;

    DyadicMarginals(const Cloud& source, const Cloud& target, const Plan& plan) {
      const auto weight = [](const Cloud& c, std::size_t i) { return DyadicObjective(c.masses ? c.masses[i] : 1.); };
      DyadicObjective a, b;
      for (std::size_t i = 0; i < source.size; ++i) a.add(weight(source, i));
      for (std::size_t j = 0; j < target.size; ++j) b.add(weight(target, j));
      flow_scale_.addProduct(b, DyadicObjective(source.masses ? 1. : (double)source.size));
      DyadicObjective total;
      total.addProduct(a, b);
      std::vector<DyadicObjective> row(source.size), col(target.size);
      for (std::size_t k = 0; k < plan.size(); ++k) {
        const DyadicObjective shipment(plan.mass[k]);
        row[plan.source[k]].add(shipment);
        col[plan.target[k]].add(shipment);
        if (plan.mass[k] < 0) global = std::numeric_limits<double>::infinity();
      }
      const auto measure = [&](const DyadicObjective& flow, const DyadicObjective& raw,
                               const DyadicObjective& scale, bool source_side) {
        DyadicObjective requested, residual;
        requested.addProduct(raw, scale);
        residual.addProduct(flow, flow_scale_);
        residual.add(requested, -1);
        const int sign = residual.sign();
        if (!sign) return;
        DyadicObjective magnitude;
        magnitude.add(residual, sign);
        if ((sign < 0) == source_side) missing_.add(magnitude);
        global = std::max(global, relative(magnitude, total));
        local = std::max(local, relative(magnitude, requested));
      };
      for (std::size_t i = 0; i < row.size(); ++i) measure(row[i], weight(source, i), b, true);
      for (std::size_t j = 0; j < col.size(); ++j) measure(col[j], weight(target, j), a, false);
    }

    // Bound the repair by the price at the bounding-box diameter. Use
    // the exact squared primal or a lower bound from each shipped arc.
    // The total price and primal scale need only fit after dividing.
    template <int D, class Enclose>
    double repairBound(const Cloud& source, const Cloud& target, const Plan& plan, Enclose enclose) const {
      if (!missing_.sign()) return 0;
      double low[D], high[D];
      DyadicObjective diameter;
      for (int d = 0; d < D; ++d) {
        double lo = source.points[d], hi = lo;
        for (const Cloud* s : {&source, &target})
          for (std::size_t i = 0; i < s->size; ++i) {
            lo = std::min(lo, s->points[i * D + d]);
            hi = std::max(hi, s->points[i * D + d]);
          }
        low[d] = lo;
        high[d] = hi;
        if (plan.p == 2) {
          DyadicObjective length(hi);
          length.add(DyadicObjective(lo), -1);
          diameter.addProduct(length, length);
        }
      }
      if (std::equal(low, low + D, high)) return 0;
      DyadicObjective primal;
      if (plan.p == 2) {
        primal = squaredObjective<D>(source, target, plan);
      } else {
        const auto bound = enclose(low, high);
        const double infinity = std::numeric_limits<double>::infinity();
        if (!std::isfinite(bound.lower.value()) || !std::isfinite(bound.width)) return infinity;
        bound.lower.forEachTerm([&](long double v) { diameter.add(DyadicObjective::fromFloating(v)); });
        diameter.add(DyadicObjective::fromFloating(bound.width));
        bool nonzero = false;
        for (std::size_t k = 0; k < plan.size(); ++k) {
          if (plan.mass[k] == 0) continue;
          if (plan.mass[k] < 0) return infinity;
          const double* x = source.points + std::size_t(plan.source[k]) * D;
          const double* y = target.points + std::size_t(plan.target[k]) * D;
          if (std::equal(x, x + D, y)) continue;
          nonzero = true;
          const auto arc = enclose(x, y);
          if (!std::isfinite(arc.lower.value())) return infinity;
          const DyadicObjective flow(plan.mass[k]);
          arc.lower.forEachTerm([&](long double v) { primal.addProduct(DyadicObjective::fromFloating(v), flow); });
        }
        if (nonzero && primal.sign() <= 0) return infinity;
        if (diameter.sign() <= 0) return infinity;
      }
      DyadicObjective cost, scale;
      cost.addProduct(missing_, diameter);
      if (primal.sign() > 0) scale.addProduct(flow_scale_, primal);
      else scale = flow_scale_;
      double result = relative(cost, scale);
      if (std::isfinite(result)) {
        cost.addProduct(DyadicObjective(result), scale, -1);
        if (cost.sign() > 0) result = std::nextafter(result, std::numeric_limits<double>::infinity());
      }
      return result;
    }
  };

}  // namespace deblais::detail
#endif
