// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file certificate.hpp
 * @brief Independent check of a plan: marginals, duality gap and dual feasibility.
 *
 * Floating-point diagnostics for geometric plans, including externally supplied plans.
 */
#ifndef DEBLAIS_CERTIFICATE_HPP
#define DEBLAIS_CERTIFICATE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "detail/certificate_blocks.hpp"
#include "detail/certificate_power.hpp"
#include "detail/dyadic_marginals.hpp"
#include "detail/dyadic_pairs.hpp"
#include "detail/forest_marginals.hpp"
#include "detail/geometric_objective.hpp"
#include "detail/parallel.hpp"
#include "plan.hpp"

namespace deblais {

namespace detail {
template <int D>
long double certificateCost(const double* x, const double* y, double p) {
  long double c = 0;
  for (int d = 0; d < D; ++d) {
    const long double e = (long double)x[d] - y[d];
    c += e * e;
  }
  return p == 2 ? c : p == 1 ? std::sqrt(c) : std::pow(c, (long double)p / 2);
}
}  // namespace detail

/**
 * @brief Measured optimality of a plan, as returned by certify().
 *
 * Marginal errors use the total mass and each site's requested mass.
 * Gaps use the primal objective when positive. Dual violations use the
 * largest arc cost when positive. For nonsquared powered distances,
 * gaps include unresolved rounding uncertainty and dual repairs use
 * lower bounds on the arc costs.
 */
struct Certificate {
  /** @brief Sum of `mass * |x - y|^p` over the plan. NaN when the
   * rounding of an infeasible signed sum remains unresolved. */
  double primal = 0;
  /** @brief Dual value: @f$\sum_i a_i f_i + \sum_j b_j g_j@f$. */
  double dual = 0;
  /** @brief Duality gap `|primal - dual| / primal`. */
  double gap = 0;
  /** @brief Largest `|row or column sum - mass| / total mass`. Infinite if an arc has a negative mass. */
  double marginal_error = 0;
  /**
   * @brief Largest @f$f_i + g_j - |x_i - y_j|^p@f$ over all the pairs,
   *        relative to the largest cost.
   *
   * Non positive up to rounding for an optimal plan. NaN when the check of
   * all the pairs was skipped (`all_pairs = false` in certify()).
   */
  double dual_violation = 0;
  /** @brief Gap to a feasible dual obtained by reducing each source potential
   * by its largest positive violation. Relative to the primal when positive,
   * absolute otherwise. NaN when the pair check was skipped. */
  double feasible_gap = 0;
  /** @brief Largest marginal error relative to that site's requested mass.
   * A nonzero residual at a zero-mass site gives infinity. */
  double local_marginal_error = 0;
  /** @brief Upper bound on the extra cost needed to restore the requested
   * marginals. Uses the same units as feasible_gap. NaN for a partial check. */
  double marginal_cost_bound = 0;

  /**
   * @brief Tells whether every measured error is below a tolerance.
   * @param tol Relative tolerance.
   * @return True when both marginal errors and every measured dual diagnostic
   *         are at most @p tol.
   */
  bool optimal(double tol = 1e-9) const {
    return std::isfinite(tol) && tol >= 0 && std::isfinite(primal) && std::isfinite(dual) && gap <= tol &&
           marginal_error <= tol && local_marginal_error <= tol &&
           ((std::isnan(dual_violation) && std::isnan(feasible_gap) && std::isnan(marginal_cost_bound)) ||
            (dual_violation <= tol && feasible_gap + marginal_cost_bound <= tol &&
             (primal > 0 || marginal_cost_bound == 0)));
  }
};

namespace detail {
template <int D>
Certificate measureCertificate(const Cloud&, const Cloud&, const Plan&, bool all_pairs, double* price_residual);
}

/**
 * @brief Certifies a plan against the problem it is meant to solve.
 *
 * The check uses nothing of the solver: it recomputes the marginals of the
 * plan, its cost, the value of the dual and, optionally, the dual
 * constraint on every pair of points.
 *
 * @tparam D        Dimension of the points.
 * @param source    Source cloud given to solve().
 * @param target    Target cloud given to solve().
 * @param plan      Plan to check. It must carry its potentials.
 * @param all_pairs Also check the dual constraint on the `n1 * n2` pairs.
 *                  This is the costly part (quadratic, run in parallel):
 *                  leave it out on large problems, where solve() has
 *                  already checked every pair with pruning.
 * @return The measured errors.
 * @throws std::invalid_argument if the plan has no potentials.
 */
template <int D>
Certificate certify(const Cloud& source, const Cloud& target, const Plan& plan, bool all_pairs = true) {
  return detail::measureCertificate<D>(source, target, plan, all_pairs, nullptr);
}

template <int D>
Certificate detail::measureCertificate(const Cloud& source, const Cloud& target, const Plan& plan, bool all_pairs,
                                       double* price_residual) {
  if (plan.transported_mass)
    throw std::invalid_argument("deblais: certify() currently supports balanced geometric plans only");
  const std::size_t n1 = source.size, n2 = target.size;
  if (!(plan.p > 0) || !std::isfinite(plan.p))
    throw std::invalid_argument("deblais: certify() requires a geometric cost exponent");
  if (plan.potential_source.size() != n1 || plan.potential_target.size() != n2)
    throw std::invalid_argument("deblais: certify() needs the potentials of the plan");
  if (!n1 || !n2 || !source.points || !target.points)
    throw std::invalid_argument("deblais: certify() requires two nonempty point clouds");
  if (plan.source.size() != plan.size() || plan.target.size() != plan.size())
    throw std::invalid_argument("deblais: certify() needs an index pair for each flow");
  auto check_side = [](const Cloud& cloud, const std::vector<double>& potentials) {
    for (std::size_t i = 0; i < cloud.size; ++i) {
      if (!std::isfinite(potentials[i]) ||
          (cloud.masses && (!(cloud.masses[i] >= 0) || !std::isfinite(cloud.masses[i]))))
        throw std::invalid_argument("deblais: certify() requires finite potentials and finite nonnegative masses");
      for (int d = 0; d < D; ++d)
        if (!std::isfinite(cloud.points[i * D + d]))
          throw std::invalid_argument("deblais: certify() requires finite coordinates");
    }
  };
  check_side(source, plan.potential_source);
  check_side(target, plan.potential_target);
  const auto cost = [&](std::size_t i, std::size_t j) {
    return detail::certificateCost<D>(source.points + i * D, target.points + j * D, plan.p);
  };
  using Sum = detail::CertificateSum;
  const detail::CertificatePower power(plan.p);
  const auto enclose = [&](const double* x, const double* y) -> detail::EnclosedCost {
    if (plan.p == 1) {
      auto norm = detail::certificateNorm<D>(x, y);
      if (std::isfinite(norm.width)) return norm;
    }
    if (!detail::canExpandSquares<D>(x, y)) return detail::scaledCertificatePower<D>(x, y, plan.p, power);
    auto squared = detail::squaredCertificateCost<D>(x, y);
    if (plan.p == 2) return {std::move(squared)};
    return power(squared);
  };
  const auto enclosedCost = [&](std::size_t i, std::size_t j) {
    return enclose(source.points + i * D, target.points + j * D);
  };
  const auto exactViolation = [&](std::size_t i, std::size_t j) {
    Sum v(plan.potential_source[i]);
    v.add(plan.potential_target[j]);
    v.addScaled(enclosedCost(i, j).lower, -1);
    return v;
  };
  const auto weight = [](const Cloud& c, std::size_t i) { return c.masses ? c.masses[i] : 1.; };
  const long double source_divisor = source.masses ? 1 : n1;

  const auto relative = [](long double value, long double denominator) {
    const double result = (double)(value / denominator);
    if (result == 0 && value > 0) return std::numeric_limits<double>::denorm_min();
    return result;
  };

  Certificate r;
  long double support_slack = 0;
  if (price_residual) *price_residual = std::numeric_limits<double>::infinity();
  Sum total_a, total_b;
  for (std::size_t i = 0; i < n1; ++i) total_a.add(weight(source, i));
  for (std::size_t j = 0; j < n2; ++j) total_b.add(weight(target, j));
  if (!(total_a.value() > 0 && total_b.value() > 0))
    throw std::invalid_argument("deblais: certify() requires a positive total mass on both sides");

  // With raw weights a,b and their totals A,B, physical row and column
  // masses are a_i/d and b_j A/(B d). An implicit source has d=n and
  // unit weights. The implicit target divisor cancels in normalization.
  Sum imbalance = total_a;
  imbalance.addScaled(total_b, -1);
  const bool balanced = imbalance.value() == 0;
  const Sum source_scale = balanced ? Sum(1) : total_b;
  const Sum target_scale = balanced ? Sum(1) : total_a;
  Sum flow_scale;
  flow_scale.addScaled(source_scale, source_divisor);
  const auto marginal = [&](long double error, long double expected, long double total) {
    r.marginal_error = std::max(r.marginal_error, relative(error, total));
    if (error > 0)
      r.local_marginal_error = std::max(
          r.local_marginal_error, expected > 0 ? relative(error, expected) : std::numeric_limits<double>::infinity());
  };

  constexpr bool narrow = std::numeric_limits<long double>::max_exponent == std::numeric_limits<double>::max_exponent;
  bool primal_range = false, dual_range = false, uncertainty_range = false, signed_plan = false;
  const auto riskyProduct = [](long double a, long double b) {
    if (a == 0 || b == 0) return false;
    const long double v = std::abs(a * b);
    if (!std::isfinite(v)) return true;
    // Exact low products can lie 106 bits below the leading bit.
    if (v >= std::ldexp(std::numeric_limits<double>::min(), 106)) return false;
    int ea, eb;
    const long double ma = std::frexp(a, &ea), mb = std::frexp(b, &eb);
    const long double high = ma * mb, low = std::fma(ma, mb, -high);
    const auto losesBits = [e = ea + eb](long double f) { return f != 0 && std::ldexp(std::ldexp(f, e), -e) != f; };
    return losesBits(high) || losesBits(low);
  };
  const auto riskyExpansionProduct = [&](const Sum& a, const Sum& b) {
    return a.anyTerm([&](long double x) { return b.anyTerm([&](long double y) { return riskyProduct(x, y); }); });
  };
  std::vector<Sum> row(n1), col(n2);
  Sum primal, primal_uncertainty, source_dual, target_dual, row_deficit, col_surplus;
  for (std::size_t k = 0; k < plan.size(); ++k) {
    const std::size_t i = plan.source[k], j = plan.target[k];
    if (i >= n1 || j >= n2 || !std::isfinite(plan.mass[k]))
      throw std::invalid_argument("deblais: certify() requires valid arc indices and finite flows");
    row[i].add(plan.mass[k]);
    col[j].add(plan.mass[k]);
    const auto arc = enclosedCost(i, j);
    if (price_residual && plan.mass[k] > 0) {
      // The global dual scan bounds f+g-C. On a used arc we also
      // need the other sign, so use the upper endpoint of its price.
      Sum slack = arc.lower;
      slack.add(-plan.potential_source[i]);
      slack.add(-plan.potential_target[j]);
      slack.add(arc.width);
      const long double value = slack.value();
      support_slack =
          std::isfinite(value) ? std::max(support_slack, value) : std::numeric_limits<long double>::infinity();
    }
    if constexpr (narrow) {
      // An enclosure extending into the subnormal range can lose the
      // unit price even before multiplication by the shipped mass.
      const bool uncertain_price = arc.width != 0 && (plan.p == 2 || !std::isfinite(arc.width) ||
                                                      arc.lower.value() <= std::numeric_limits<double>::min());
      uncertainty_range = uncertainty_range || riskyProduct(arc.width, plan.mass[k]);
      primal_range = primal_range || (plan.mass[k] != 0 && uncertain_price) ||
                     arc.lower.anyTerm([&](long double x) { return riskyProduct(x, plan.mass[k]); }) ||
                     riskyProduct(arc.offset, plan.mass[k]);
    }
    primal.addScaled(arc.lower, plan.mass[k]);
    primal.product(arc.offset, plan.mass[k]);
    primal_uncertainty.product(arc.width, std::abs(plan.mass[k]));
    if (plan.mass[k] < 0) {
      signed_plan = true;
      r.marginal_error = std::numeric_limits<double>::infinity();
    }
  }
  const long double total = total_a.value(), scaled_total = total * source_scale.value(),
                    denominator = flow_scale.value();
  bool marginal_range = false;
  if constexpr (narrow)
    marginal_range =
        !std::isfinite(scaled_total) || !std::isfinite(denominator) || riskyExpansionProduct(total_a, source_scale);
  for (std::size_t i = 0; i < n1; ++i) {
    const double a = weight(source, i);
    Sum residual(-a);
    residual.addScaled(row[i], source_divisor);
    const long double error = residual.value();
    if constexpr (narrow)
      marginal_range = marginal_range || !std::isfinite(error) ||
                       source_scale.anyTerm([&](long double t) { return riskyProduct(t, a); });
    if (error < 0) row_deficit.addScaled(residual, -1);
    marginal(std::abs(error), a, total);
    if constexpr (narrow) dual_range = dual_range || riskyProduct(a, plan.potential_source[i]);
    source_dual.product(a, plan.potential_source[i]);
  }
  for (std::size_t j = 0; j < n2; ++j) {
    const double b = weight(target, j);
    Sum residual;
    residual.addProduct(col[j], flow_scale);
    residual.addScaled(target_scale, -b);
    if constexpr (narrow)
      marginal_range = marginal_range || !std::isfinite(residual.value()) ||
                       riskyExpansionProduct(col[j], flow_scale) ||
                       target_scale.anyTerm([&](long double t) { return riskyProduct(t, b); });
    if (residual.value() > 0) col_surplus.addScaled(residual, 1);
    marginal(std::abs(residual.value()), b * target_scale.value(), scaled_total);
    if constexpr (narrow) dual_range = dual_range || riskyProduct(b, plan.potential_target[j]);
    target_dual.product(b, plan.potential_target[j]);
  }
  std::optional<detail::DyadicMarginals> exact_margins;
  if constexpr (narrow) {
    if (marginal_range || !std::isfinite(col_surplus.value()) || riskyExpansionProduct(row_deficit, source_scale)) {
      exact_margins.emplace(source, target, plan);
      r.marginal_error = exact_margins->global;
      r.local_marginal_error = exact_margins->local;
    }
  }
  Sum dual, difference;
  dual.addProduct(source_dual, source_scale);
  dual.addProduct(target_dual, target_scale);
  difference.addProduct(primal, flow_scale);
  const long double scaled_primal = difference.value();
  const long double scale = scaled_primal > 0 ? scaled_primal : denominator;
  difference.addScaled(dual, -1);
  if constexpr (narrow) {
    dual_range = dual_range || riskyExpansionProduct(source_dual, source_scale) ||
                 riskyExpansionProduct(target_dual, target_scale) || !std::isfinite(dual.value()) ||
                 !std::isfinite(denominator);
    primal_range = primal_range || !std::isfinite(primal.value());
  }
  if (signed_plan) {
    r.primal = plan.p == 2 ? detail::roundedDyadicRatio(detail::squaredObjective<D>(source, target, plan),
                                                        detail::DyadicObjective(1))
                           : detail::roundedSignedPowerCost<D>(source, target, plan);
  } else if (detail::smallPower(plan.p)) {
    r.primal = detail::roundedSmallPowerCost<D>(source, target, plan);
  } else if (plan.p != 2 && !detail::sensitivePower(plan.p)) {
    // If the entire enclosure rounds to one value it already decides the
    // published objective. Otherwise price the weighted routes separately.
    bool decided = false;
    if (!primal_range && !uncertainty_range && std::isfinite(primal.value()) &&
        std::isfinite(primal_uncertainty.value())) {
      Sum low = primal, high = primal;
      low.addScaled(primal_uncertainty, -1);
      high.addScaled(primal_uncertainty, 1);
      r.primal = detail::roundedQuotient(low, Sum(1));
      const double upper = detail::roundedQuotient(high, Sum(1));
      decided = r.primal == upper && std::signbit(r.primal) == std::signbit(upper);
    }
    if (!decided) r.primal = detail::roundedOrdinaryPowerCost<D>(source, target, plan);
  } else if (primal_range && plan.p == 2) {
    r.primal =
        detail::roundedDyadicRatio(detail::squaredObjective<D>(source, target, plan), detail::DyadicObjective(1));
  } else if (primal_range || detail::sensitivePower(plan.p)) {
    const double tiny = std::numeric_limits<double>::min();
    const bool subnormal = std::abs(primal.value()) <= tiny;
    r.primal = detail::roundedGeometricCost<D>(source, target, plan, subnormal);
    if ((!subnormal && std::abs(r.primal) <= tiny) || (subnormal && !std::isfinite(r.primal)))
      r.primal = detail::roundedGeometricCost<D>(source, target, plan, !subnormal);
  } else {
    r.primal = detail::roundedQuotient(primal, Sum(1));
  }
  if (dual_range ||
      (narrow && dual.value() != 0 && std::abs(dual.value() / denominator) <= std::numeric_limits<double>::min())) {
    const detail::DyadicDual exact(source, target, plan);
    r.dual = detail::roundedDyadicRatio(exact.numerator, exact.denominator);
  } else {
    r.dual = detail::roundedQuotient(dual, flow_scale);
  }
  const bool lost_gap =
      primal_range || dual_range || uncertainty_range ||
      (narrow && (riskyExpansionProduct(primal, flow_scale) || riskyExpansionProduct(primal_uncertainty, flow_scale)));
  const auto gap = [&](long double delta) {
    // Displayed objectives can be recovered beyond the working range,
    // but their original gap and row repairs may have lost product tails.
    if (lost_gap || !std::isfinite(delta) || !std::isfinite(scale)) return std::numeric_limits<double>::infinity();
    const long double uncertainty = primal_uncertainty.value() * denominator;
    if (uncertainty == 0) return relative(std::abs(delta), scale);
    if (!(scaled_primal > uncertainty)) return std::numeric_limits<double>::infinity();
    return relative(std::abs(delta) + uncertainty, scaled_primal - uncertainty);
  };
  r.gap = gap(difference.value());

  if (!all_pairs) {
    r.dual_violation = r.feasible_gap = r.marginal_cost_bound = std::numeric_limits<double>::quiet_NaN();
    return r;
  }
  long double worst = -std::numeric_limits<long double>::infinity(), largest = 0;
  std::vector<Sum> repairs(n1);
  std::vector<char> lost_repairs(narrow ? n1 : 0), wide_pairs(narrow ? n1 : 0);
  const auto repairRow = [&](std::size_t i, const Sum& violation) {
    if (!(violation.value() > 0)) return;
    const double a = weight(source, i);
    if constexpr (narrow) lost_repairs[i] = violation.anyTerm([&](long double v) { return riskyProduct(v, a); });
    repairs[i].addScaled(violation, a);
  };
  // Find each row's true largest violation. Disjoint error intervals
  // decide most comparisons without constructing either expansion.
  const auto checkRow = [&](std::size_t i, const auto& visit) {
    const long double f = plan.potential_source[i];
    std::size_t best = n2;
    long double lower = -std::numeric_limits<long double>::infinity(), upper = lower;
    const auto consider = [&](std::size_t j, long double c) {
      const long double g = plan.potential_target[j], v = (f - c) + g;
      if constexpr (narrow) {
        const double* x = source.points + i * D;
        if (!std::isfinite(c) || !std::isfinite(v) || !std::isfinite(f + g) ||
            (c <= std::numeric_limits<double>::min() && !std::equal(x, x + D, target.points + j * D))) {
          wide_pairs[i] = 1;
          return lower;
        }
      }
      if (!std::isfinite(c)) return lower;
      const long double err =
          (8.L * D + 16) * std::numeric_limits<long double>::epsilon() * std::max({std::abs(f), std::abs(g), c});
      if (best == n2 || v + err >= lower) {
        bool better = best == n2 || v - err > upper;
        if (!better) {
          Sum diff = exactViolation(i, j);
          diff.addScaled(exactViolation(i, best), -1);
          better = diff.value() > 0;
        }
        if (better) {
          best = j;
          lower = v - err;
          upper = v + err;
        }
      }
      return lower;
    };
    visit(consider);
    if (best == n2) return -std::numeric_limits<long double>::infinity();
    const Sum violation = exactViolation(i, best);
    const long double value = violation.value();
    repairRow(i, violation);
    return value;
  };
  const auto finish = [&]() {
    Sum repair;
    for (const auto& v : repairs) repair.addScaled(v, 1);
    difference.addProduct(repair, source_scale);
    r.dual_violation = relative(worst, largest > 0 ? largest : 1);
    r.feasible_gap = gap(difference.value());
    if constexpr (narrow) {
      if (riskyExpansionProduct(repair, source_scale) ||
          std::find(lost_repairs.begin(), lost_repairs.end(), 1) != lost_repairs.end())
        r.feasible_gap = std::numeric_limits<double>::infinity();
      if (!std::isfinite(largest) || std::find(wide_pairs.begin(), wide_pairs.end(), 1) != wide_pairs.end()) {
        if (plan.p == 2) {
          const auto bounds = detail::dyadicPairBounds<D>(source, target, plan);
          r.dual_violation = bounds.first;
          r.feasible_gap = bounds.second;
        } else {
          // The interval calculation could not compare this pair or
          // normalize its violation in the working exponent range.
          r.dual_violation = r.feasible_gap = std::numeric_limits<double>::infinity();
        }
      }
    }
    if (price_residual && std::isfinite(worst) &&
        std::find(wide_pairs.begin(), wide_pairs.end(), 1) == wide_pairs.end()) {
      const long double bound = std::max(support_slack, worst);
      // Positive bounds round outward, including subnormal residuals.
      *price_residual = bound > 0 ? std::nextafter((double)bound, std::numeric_limits<double>::infinity()) : 0.;
    }
    // Trim overfull rows, then overfull columns. Filling the resulting
    // deficits moves at most the initial row deficit plus the initial
    // column surplus. The diagonal of the joint bounding box bounds
    // every unit price from above, also for a non-integral power.
    if constexpr (narrow) {
      if (exact_margins) {
        r.marginal_cost_bound = exact_margins->repairBound<D>(source, target, plan, enclose);
        return r;
      }
    }
    Sum missing = col_surplus;
    missing.addProduct(row_deficit, source_scale);
    if (missing.value() > 0) {
      double lo[D], hi[D];
      std::copy_n(source.points, D, lo);
      std::copy_n(source.points, D, hi);
      for (const Cloud* side : {&source, &target})
        for (std::size_t k = 0; k < side->size; ++k)
          for (int d = 0; d < D; ++d) {
            lo[d] = std::min(lo[d], side->points[k * D + d]);
            hi[d] = std::max(hi[d], side->points[k * D + d]);
          }
      const auto bound = enclose(lo, hi);
      Sum worst_repair;
      worst_repair.addProduct(missing, bound.lower);
      worst_repair.addScaled(missing, bound.width);
      const long double lower_scale =
          scaled_primal > 0 ? std::max(0.L, scaled_primal - primal_uncertainty.value() * denominator) : denominator;
      const auto relative_repair = [&](long double delta) {
        if (!(delta > 0)) return delta == 0 ? 0. : std::numeric_limits<double>::infinity();
        return lower_scale > 0 ? relative(delta, lower_scale) : std::numeric_limits<double>::infinity();
      };
      if constexpr (narrow) {
        if (!std::isfinite(worst_repair.value()) || riskyExpansionProduct(missing, bound.lower) ||
            missing.anyTerm([&](long double m) { return riskyProduct(m, bound.width); })) {
          const detail::DyadicMarginals exact(source, target, plan);
          r.marginal_cost_bound = exact.repairBound<D>(source, target, plan, enclose);
          return r;
        }
      }
      r.marginal_cost_bound = relative_repair(worst_repair.value());
      if (r.marginal_cost_bound > 1e-12 || (r.primal == 0 && r.marginal_cost_bound > 0)) {
        // A forest often needs only a rounding adjustment on its existing
        // arcs. Bound the exact cost change using each arc's price interval.
        Sum corrected;
        bool lost_correction = false;
        const bool feasible = detail::normalizedForestFlows(
            n1, n2, plan.source, plan.target, [&](std::size_t i) { return weight(source, i); },
            [&](std::size_t j) { return weight(target, j); }, false,
            [&](std::size_t k, const Sum& flow, const Sum&) {
              Sum delta = flow;
              delta.addScaled(flow_scale, -plan.mass[k]);
              const auto arc = enclosedCost(plan.source[k], plan.target[k]);
              if constexpr (narrow)
                lost_correction =
                    lost_correction || !std::isfinite(delta.value()) ||
                    flow_scale.anyTerm([&](long double s) { return riskyProduct(s, plan.mass[k]); }) ||
                    riskyExpansionProduct(arc.lower, delta) ||
                    (delta.value() > 0 && delta.anyTerm([&](long double v) { return riskyProduct(v, arc.width); }));
              corrected.addProduct(arc.lower, delta);
              if (delta.value() > 0) corrected.addScaled(delta, arc.width);
            });
        if (feasible && !lost_correction && std::isfinite(corrected.value()))
          r.marginal_cost_bound = relative_repair(std::max(corrected.value(), 0.L));
      }
    }
    return r;
  };
  if (plan.p != 2) {
    // A lower bound on each cost suffices to construct a feasible dual.
    // Screen pairs with cheap bounds before enclosing the powered norm.
    const long double eps = (8.L * D + 16) * std::numeric_limits<long double>::epsilon();
    DEBLAIS_OMP(parallel for schedule(static) reduction(max : worst, largest))
    for (long i = 0; i < (long)n1; ++i) {
      const double* x = source.points + i * D;
      const long double f = plan.potential_source[i];
      long double best_value = -std::numeric_limits<long double>::infinity(), farthest = -1;
      Sum best;
      std::size_t far = 0;
      for (std::size_t j = 0; j < n2; ++j) {
        const long double s = detail::certificateCost<D>(x, target.points + j * D, 2);
        if (s > farthest) {
          farthest = s;
          far = j;
        }
        const long double floor = detail::powerCostFloor(s, plan.p, eps);
        const long double g = plan.potential_target[j];
        const long double prices = f + g;
        if constexpr (narrow) {
          if (!std::isfinite(prices)) {
            wide_pairs[i] = 1;
            continue;
          }
        }
        const long double upper = prices - floor;
        const long double error = eps * std::max({std::abs(prices), floor, std::abs(best_value)});
        if (upper + error < best_value) continue;
        Sum candidate = exactViolation(i, j);
        if constexpr (narrow) {
          if (!std::isfinite(candidate.value())) {
            wide_pairs[i] = 1;
            continue;
          }
        }
        Sum delta = candidate;
        delta.addScaled(best, -1);
        if (j == 0 || delta.value() > 0) {
          best = std::move(candidate);
          best_value = best.value();
        }
      }
      repairRow(i, best);
      worst = std::max(worst, best_value);
      largest = std::max(largest, enclosedCost(i, far).lower.value());
    }
    // A positive but unresolved largest cost cannot normalize a violation.
    // The absolute-unit fallback applies only if all points coincide.
    if (largest == 0 && worst > 0) {
      for (const Cloud* side : {&source, &target})
        for (std::size_t k = 0; k < side->size; ++k)
          for (int d = 0; d < D; ++d)
            if (side->points[k * D + d] != target.points[d]) worst = std::numeric_limits<long double>::infinity();
    }
    return finish();
  }
  // On lattices, bound groups of targets independently of the solver's
  // envelope calculations. All unpruned pairs use the same reduced cost.
  if (plan.p == 2 && (double)n1 * (double)n2 > 64.0 * D * (double)(n1 + n2))
    if (const auto A = detail::findLattice<D>(source)) {
      if (const auto B = detail::findLattice<D>(target)) {
        const detail::CertificateBlocks<D> blocks(target, *B, plan.potential_target);
        DEBLAIS_OMP(parallel for schedule(static) reduction(max : worst))
        for (long i = 0; i < (long)n1; ++i) {
          const long double v = checkRow(i, [&](const auto& consider) {
            blocks.largestViolation(source.points + i * D, plan.potential_source[i],
                                    [&](std::size_t j) { return consider(j, cost(i, j)); });
          });
          worst = std::max(worst, v);
        }
        for (int d = 0; d < D; ++d) {
          const long double e = std::max(std::abs((long double)A->axis[d].back() - B->axis[d].front()),
                                         std::abs((long double)B->axis[d].back() - A->axis[d].front()));
          largest += e * e;
        }
        return finish();
      }
    }
  if (plan.p == 2 && (double)n1 * (double)n2 > 64.0 * D * (double)(n1 + n2)) {
    // Two clouds: the same blocks over a median split of the targets, and the
    // largest cost by a search of the farthest target from each source that
    // skips the boxes no farther than the farthest one found.
    // MEASURE: one thread, 20 000 sources and 40 000 targets, uniform cubes and two Gaussians apart,
    // the same plan: 1.6 to 1.8 s instead of 3.6 to 4.4 s for cubes, 0.75 to 1.1 s instead of 2.8 to
    // 3.4 s for Gaussians in dimension 2 and 3; every field of the certificate equal bit for bit.
    const detail::CertificateBlocks<D> blocks(target, plan.potential_target);
    DEBLAIS_OMP(parallel for schedule(static) reduction(max : worst, largest))
    for (long i = 0; i < (long)n1; ++i) {
      const double* x = source.points + i * D;
      const long double v = checkRow(i, [&](const auto& consider) {
        blocks.largestViolation(x, plan.potential_source[i], [&](std::size_t j) { return consider(j, cost(i, j)); });
      });
      worst = std::max(worst, v);
      largest = blocks.largestCost(x, largest, [&](std::size_t j) { return cost(i, j); });
    }
    return finish();
  }
  const long rows = (long)n1;
  DEBLAIS_OMP(parallel for schedule(static) reduction(max : worst, largest))
  for (long i = 0; i < rows; ++i) {
    long double row_largest = 0;
    const long double v = checkRow(i, [&](const auto& consider) {
      for (std::size_t j = 0; j < n2; ++j) {
        const long double c = cost(i, j);
        row_largest = std::max(row_largest, c);
        consider(j, c);
      }
    });
    largest = std::max(largest, row_largest);
    worst = std::max(worst, v);
  }
  return finish();
}

}  // namespace deblais

#endif
