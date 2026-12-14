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
#include <array>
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
#include "detail/penalty_certificate.hpp"
#include "options.hpp"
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
   * @return True when the pairs were checked, and both marginal errors and every
   *         measured dual diagnostic are at most @p tol. A check that skipped the pairs
   *         measured no dual and certifies nothing: false.
   */
  bool optimal(double tol = 1e-9) const {
    return std::isfinite(tol) && tol >= 0 && std::isfinite(primal) && std::isfinite(dual) && gap <= tol &&
           marginal_error <= tol && local_marginal_error <= tol && dual_violation <= tol &&
           feasible_gap + marginal_cost_bound <= tol && (primal > 0 || marginal_cost_bound == 0);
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
  // The plan states its cost; a NaN or an infinity there is no plan of this primal.
  if (!std::isfinite(plan.cost)) r.gap = std::numeric_limits<double>::infinity();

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

/**
 * @brief Measured optimality of a plan of unbalanced or partial transport, as returned by
 *        certify() with the options of the solve.
 *
 * The potentials of the plan are made feasible first, each one of a side lowered by its
 * largest violation on every pair, and the gap is the one between the primal of the plan and
 * the dual of these potentials: an upper bound of the distance of the plan to the optimum.
 * It is computed as a sum of nonnegative terms, one per arc and one per point (the gaps of
 * Fenchel and Young of each penalty), which keeps its digits where the primal and the dual
 * agree to many of them. Relative values are over the primal when it is positive.
 */
struct PenaltyCertificate {
  /** @brief The objective of the plan, @f$\langle C, P\rangle@f$ plus the penalties of its
   * marginals, computed again. A mixture of Kullback-Leibler divergences is counted at a split
   * of each marginal, never below its value. */
  double primal = 0;
  /** @brief The dual value of the repaired potentials: a lower bound of the optimum. */
  double dual = 0;
  /** @brief `(primal - dual) / primal`: a bound of the relative distance to the optimum. */
  double gap = 0;
  /** @brief The part of the gap on the arcs, @f$\sum P_{ij} (C_{ij} - f_i - g_j)@f$. */
  double transport_gap = 0;
  /** @brief The part of the gap of the penalty of the sources (with the transported mass for
   * a partial plan). */
  double source_gap = 0;
  /** @brief The part of the gap of the penalty of the targets. */
  double target_gap = 0;
  /** @brief Largest break of a hard constraint over the total mass of its side: a fixed
   * marginal, a capacity, the transported mass, a marginal where a point without mass may
   * hold none. Infinite for a negative flow. */
  double marginal_error = 0;
  /** @brief The same break over the mass of its point; infinite at a point without mass. */
  double local_marginal_error = 0;
  /** @brief Largest @f$f_i + g_j - C_{ij}@f$ of the potentials of the plan over all the pairs
   * (after the clipping that keeps their dual value), relative to the largest cost. NaN when
   * the pairs were not checked. */
  double dual_violation = 0;
  /** @brief `|plan.cost - primal|` over the primal, past the rounding of the plan. */
  double cost_error = 0;
  /** @brief What optimal() compares to its tolerance: `primal - dual` with no allowance for
   * rounding, plus repair_cost, over the primal when it is positive (absolute otherwise). */
  double strict_gap = 0;
  /** @brief A bound of what completing the plan to its hard constraints would cost (fixed
   * marginals, capacities, transported mass), over the primal: the largest cost times the mass
   * to move, plus the slope of the penalty of the other side for a mass it must take or give.
   * Infinite where it cannot be priced: a point that may hold no mass and holds some, breaks on
   * both sides, or a divergence of the user's. Zero for a plan that meets them exactly. */
  double repair_cost = 0;
  /** @brief `|plan.cost - primal|` over the primal, with no allowance for rounding. */
  double strict_cost_error = 0;
  /** @brief A divergence of the user's was read through its function: the gap trusts the
   * values and slopes it gives. */
  bool conditional = false;

  /**
   * @brief Tells whether every measured error is below a tolerance.
   * @param tol Relative tolerance.
   * @return True when the pairs were checked, strict_gap, the marginal errors and
   *         strict_cost_error are at most @p tol, and no part of the gap is below -@p tol:
   *         each one is nonnegative, so one below its rounding says that the primal or the
   *         dual is wrong. The allowance for rounding of gap and cost_error is never used: a
   *         plan whose optimum is near zero against its rounding is refused, never certified.
   */
  bool optimal(double tol = 1e-9) const {
    return std::isfinite(tol) && tol >= 0 && std::isfinite(primal) && std::isfinite(dual) && strict_gap <= tol &&
           gap >= -tol && transport_gap >= -tol && source_gap >= -tol && target_gap >= -tol && marginal_error <= tol &&
           local_marginal_error <= tol && strict_cost_error <= tol && !std::isnan(dual_violation);
  }
};

namespace detail {

template <int D>
PenaltyCertificate certifySides(const Cloud& source, const Cloud& target, const Plan& plan, const SidePenalty& sp,
                                const SidePenalty& tp, std::optional<double> mass, bool all_pairs,
                                double mass_sum_epsilon = std::numeric_limits<double>::epsilon(),
                                bool exact_uniform = false) {
  constexpr long double inf = std::numeric_limits<long double>::infinity();
  const std::size_t n1 = source.size, n2 = target.size;
  if (!(plan.p > 0) || !std::isfinite(plan.p))
    throw std::invalid_argument("deblais: certify() requires a geometric cost exponent");
  if (plan.potential_source.size() != n1 || plan.potential_target.size() != n2 || (mass && !plan.potential_mass))
    throw std::invalid_argument("deblais: certify() needs the potentials of the plan");
  if (!n1 || !n2 || !source.points || !target.points)
    throw std::invalid_argument("deblais: certify() requires two nonempty point clouds");
  if (plan.source.size() != plan.size() || plan.target.size() != plan.size())
    throw std::invalid_argument("deblais: certify() needs an index pair for each flow");
  for (const auto* side : {&sp, &tp})
    if (side->kind != SidePenalty::fixed && side->kind != SidePenalty::capacity &&
        (!(side->weight >= 0) || !std::isfinite(side->weight) ||
         (side->kind == SidePenalty::custom && side->weight > 0 && !side->function.evaluate)))
      throw std::invalid_argument(
          "deblais: certify() needs a finite nonnegative weight, and its function for a divergence");
  const auto check_side = [](const Cloud& cloud, const std::vector<double>& potentials) {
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
  const long double h = mass ? (long double)*plan.potential_mass : 0;
  if (!std::isfinite(h)) throw std::invalid_argument("deblais: certify() requires finite potentials");

  CertifiedSide S, T;
  S.read(sp), S.cloud = &source, S.size = n1, S.exact = exact_uniform;
  T.read(tp), T.cloud = &target, T.size = n2, T.exact = exact_uniform;
  const CarefulSum total_a = S.total(), total_b = T.total();
  // A fixed side bounds every marginal of the other one by its total.
  if (tp.kind == SidePenalty::fixed) S.cap = total_b.value();
  if (sp.kind == SidePenalty::fixed) T.cap = total_a.value();
  // The amount as the solver reads it (MatrixMarginals, Options::mass_sum_epsilon): within the
  // rounding of a sum of the explicit masses of the smaller side, it is that total exactly; equal
  // totals snap on either side with explicit masses, the larger count, whatever the orientation.
  // Passing sum(a) as the amount is the common call, and its rounding up would leave it out of
  // reach. A side without masses holds 1, exactly.
  CarefulSum amount;
  if (mass) {
    amount.add(*mass);
    CarefulSum difference = total_a;
    difference.add(total_b, -1);
    const long double d = difference.value();
    const bool smaller = d > 0;
    const auto count_positive = [](const Cloud& side) {
      std::size_t positive = 0;
      if (side.masses)
        for (std::size_t k = 0; k < side.size; ++k) positive += side.masses[k] > 0;
      return positive > 1 ? positive : 0;
    };
    std::size_t positive = count_positive(smaller ? target : source);
    if (d == 0) positive = std::max(positive, count_positive(smaller ? source : target));
    if (*mass > 0 && positive > 1 && mass_sum_epsilon >= 0 && mass_sum_epsilon < 1) {
      const CarefulSum& limit = smaller ? total_b : total_a;
      CarefulSum error = amount;
      error.add(limit, -1);
      if (error.value() < 0) {
        CarefulSum flipped;
        flipped.add(error, -1);
        error = flipped;
      }
      const double count = (double)positive;
      const double epsilon =
          mass_sum_epsilon + std::numeric_limits<double>::epsilon() * std::max(4 * std::ceil(std::log2(count)), count);
      error.add(limit, -(long double)epsilon);
      if (error.value() <= 0) amount = limit;
    }
  }

  PenaltyCertificate r;
  const PairPrice<D> price(plan.p);
  std::vector<CarefulSum> row(n1), col(n2);
  CarefulSum transport, shipped;
  bool negative = false;
  for (std::size_t k = 0; k < plan.size(); ++k) {
    const std::size_t i = (std::size_t)plan.source[k], j = (std::size_t)plan.target[k];
    if (i >= n1 || j >= n2 || !std::isfinite(plan.mass[k]))
      throw std::invalid_argument("deblais: certify() requires valid arc indices and finite flows");
    const double m = plan.mass[k];
    negative = negative || m < 0;
    row[i].add(m);
    col[j].add(m);
    shipped.add(m);
    const auto c = price.enclose(source.points + i * D, target.points + j * D);
    transport.add(m * (c.lower.value() + c.offset));
  }
  // A bound of every cost: that of the diagonal of the box of both clouds, the price of a unit
  // of mass moved anywhere when a plan off its hard constraints is completed.
  long double reach = 0;
  {
    std::array<double, D> low, high;
    for (int d = 0; d < D; ++d) {
      low[d] = source.points[d];
      high[d] = source.points[d];
    }
    for (const Cloud* cloud : {&source, &target})
      for (std::size_t i = 0; i < cloud->size; ++i)
        for (int d = 0; d < D; ++d) {
          low[d] = std::min(low[d], cloud->points[i * D + d]);
          high[d] = std::max(high[d], cloud->points[i * D + d]);
        }
    long double below;
    price.bounds(low.data(), high.data(), below, reach);
  }

  // The potentials, clipped to the range where their dual value is worth having.
  std::vector<long double> f(n1), g(n2);
  const auto clip = [](const CertifiedSide& side, std::size_t i, double u) -> long double {
    if (side.excluded(i)) return -inf;
    return std::clamp((long double)u, side.floor(i), side.ceiling());
  };
  for (std::size_t i = 0; i < n1; ++i) f[i] = clip(S, i, plan.potential_source[i]);
  for (std::size_t j = 0; j < n2; ++j) g[j] = clip(T, j, plan.potential_target[j]);

  bool feasible = true;
  if (all_pairs) {
    // Under a capacity a potential is at most zero and weighs its mass: a residue of rounding
    // below zero, as -2^-58 left by potentials of 0.03, costs 3.5e-12 on a mass of 1e6. It is
    // raised to zero: the scan below sees what that breaks and lowers it again, so the dual
    // stays a bound whatever the potentials are; this only picks better ones.
    long double magnitude = std::abs(h);
    for (std::size_t k = 0; k < plan.size(); ++k) {
      long double low, high;
      price.bounds(source.points + (std::size_t)plan.source[k] * D, target.points + (std::size_t)plan.target[k] * D,
                   low, high);
      if (std::isfinite(high)) magnitude = std::max(magnitude, high);
    }
    for (const auto* u : {&f, &g})
      for (long double x : *u)
        if (std::isfinite(x)) magnitude = std::max(magnitude, std::abs(x));
    const long double residue = 64 * (long double)std::numeric_limits<double>::epsilon() * magnitude;
    const auto raise = [&](const CertifiedSide& side, std::vector<long double>& u) {
      if (side.penalty.kind != SidePenalty::capacity) return;
      for (auto& x : u)
        if (x < 0 && x >= -residue) x = 0;
    };
    raise(S, f);
    raise(T, g);

    // Lower the rows of one side by their largest violation: the side that is fixed, whose dual
    // term is linear and has no floor, or else the sources. Under a transported mass both sides
    // are capacities, and lowering a potential costs the mass of its point: the lighter side is
    // lowered, as a violation of rounding times the mass of the other may be most of the gap.
    const bool by_targets =
        mass ? total_b.value() < total_a.value() : tp.kind == SidePenalty::fixed && sp.kind != SidePenalty::fixed;
    const Cloud& rows = by_targets ? target : source;
    const Cloud& cols = by_targets ? source : target;
    CertifiedSide& R = by_targets ? T : S;
    CertifiedSide& Q = by_targets ? S : T;
    std::vector<long double>& u = by_targets ? g : f;
    std::vector<long double>& v = by_targets ? f : g;
    std::vector<long double> shifted(u);
    for (auto& x : shifted) x += h;
    // The scan reads the columns in double: rounded up, a violation is never missed.
    std::vector<double> other(v.size());
    for (std::size_t j = 0; j < v.size(); ++j) {
      other[j] = (double)v[j];
      if ((long double)other[j] < v[j]) other[j] = std::nextafter(other[j], (double)inf);
    }
    std::vector<long double> violation;
    long double largest = 0;
    rowViolations<D>(rows, shifted, cols, other, plan.p, violation, largest);
    long double worst = -inf;
    std::vector<std::size_t> pinned;
    for (std::size_t i = 0; i < rows.size; ++i) {
      worst = std::max(worst, violation[i]);
      if (!(violation[i] > 0)) continue;
      u[i] = std::nextafter(u[i] - violation[i], -inf);
      if (u[i] < R.floor(i)) {
        u[i] = R.floor(i);
        pinned.push_back(i);
      }
    }
    r.dual_violation = (double)(worst / (largest > 0 ? largest : 1));
    // A row held at its floor: the columns it violates go down instead.
    const long double eps = (8.L * D + 16) * std::numeric_limits<long double>::epsilon();
    for (std::size_t i : pinned)
      for (std::size_t j = 0; j < cols.size; ++j) {
        if (v[j] == -inf) continue;
        long double low, high;
        price.bounds(rows.points + i * D, cols.points + j * D, low, high);
        const long double w = (u[i] + h + v[j]) - low;
        const long double over = w + eps * std::max({std::abs(u[i] + h), std::abs(v[j]), low});
        if (over > 0) v[j] = std::nextafter(v[j] - over, -inf);
      }
    for (std::size_t j = 0; j < cols.size; ++j) feasible = feasible && !(v[j] < Q.floor(j));
  } else {
    r.dual_violation = std::numeric_limits<double>::quiet_NaN();
  }

  // The gap on the arcs. noise: what the plan weighs in units of its potentials and costs,
  // sum P (|C| + |f| + |g| + |h|) plus sum |u| (a + r) over the points, and the rounding of the
  // penalties (see side_terms): a plan of doubles
  // resolves its objective and its gap to a few units of rounding of it, and no better.
  // The part of the potentials is apart: a dual of potentials zero has no rounding of them.
  CarefulSum arcs, transport_upper;
  long double noise = 0, potential_noise = 0;
  {
    const long double eps = 4 * std::numeric_limits<long double>::epsilon();
    for (std::size_t k = 0; k < plan.size(); ++k) {
      const std::size_t i = (std::size_t)plan.source[k], j = (std::size_t)plan.target[k];
      const double m = plan.mass[k];
      if (m == 0) continue;
      long double low, high;
      price.bounds(source.points + i * D, target.points + j * D, low, high);
      const long double c = m > 0 ? high : low;
      transport_upper.add(m * c * (1 + std::numeric_limits<long double>::epsilon()));
      const long double slack = ((c - f[i]) - g[j]) - h;
      noise += std::abs(m) * c;
      potential_noise += std::abs(m) * (std::abs(f[i]) + std::abs(g[j]) + std::abs(h));
      arcs.add(m * (slack + (m > 0 ? 1 : -1) * eps * std::max({c, std::abs(f[i]), std::abs(g[j]), std::abs(h)})));
    }
  }

  // The terms of the points.
  const auto side_terms = [&](const CertifiedSide& side, const std::vector<CarefulSum>& marginal,
                              const std::vector<long double>& potential, CarefulSum& primal, CarefulSum& gap,
                              long double& read_noise, long double& own_noise, long double& own_total_variation,
                              long double& broken_total, long double& broken_local, CarefulSum& over, CarefulSum& under,
                              bool& lost, bool& conditional) {
    const std::size_t n = side.size;
    std::vector<PointTerms> t(n);
    std::vector<long double> off(n);
    bool cond = false;
    DEBLAIS_OMP(parallel for schedule(dynamic, 256) reduction(|| : cond))
    for (long i = 0; i < (long)n; ++i) {
      const std::size_t k = (std::size_t)i;
      off[k] = side.excessOf(k, marginal[k]).value();
      bool c = false;
      CarefulSum beside = marginal[k];
      beside.add(-(long double)(double)marginal[k].value());
      t[k] = side.terms(k, marginal[k].value(), off[k], potential[k], c, beside.value());
      cond = cond || c;
    }
    // The breaks of the hard constraints, by their sign: what completing the plan has to move.
    // A point of a divergence that may hold no mass and holds some cannot be priced.
    // Each excess is kept exact: rounded, a tail of 2^-100 under a lead of 2^-32 would vanish.
    const bool hard = side.penalty.kind == SidePenalty::fixed || side.penalty.kind == SidePenalty::capacity;
    for (std::size_t i = 0; i < n; ++i) {
      if (!(t[i].broken > 0)) continue;
      if (!hard) {
        lost = true;
        continue;
      }
      const CarefulSum excess = side.excessOf(i, marginal[i]);
      if (excess.value() > 0) over.add(excess, 1);
      if (side.penalty.kind == SidePenalty::fixed && excess.value() < 0) under.add(excess, -1);
    }
    conditional = conditional || cond;
    for (std::size_t i = 0; i < n; ++i) {
      primal.add(t[i].primal);
      gap.add(t[i].gap);
      const long double held = side.mass(i) + std::abs(marginal[i].value());
      if (std::isfinite(potential[i])) potential_noise += std::abs(potential[i]) * held;
      // A marginal off its mass by a unit of its last digit costs the weight times that unit
      // under a total variation, and its square under a smooth divergence, whose slope there
      // the potential already counts: a part of the noise where the costs are nothing, as
      // between points that coincide. A smooth divergence counts it with a margin, and still
      // some thirty digits below a gap of the plan. A divergence of the user's read through its
      // function gives its values and its dual in doubles, each rounded to a unit of the weight
      // times the mass (22 points that coincide under a mixture with a shift, of weight 110: a
      // gap of 2.4e-15 against an optimum of 1e-29). That rounding is in its own terms only:
      // it is forgiven to the gap of its side, never to the arcs nor to the cost, which a heavy
      // weight would otherwise hide (of weight 2^50, a plan two from the optimum would pass).
      const SidePenalty& pen = side.penalty;
      const bool read = pen.kind == SidePenalty::custom && side.mixture.empty();
      if (pen.kind != SidePenalty::fixed && pen.kind != SidePenalty::capacity && std::isfinite(pen.weight)) {
        const long double unit = std::abs(pen.weight) * held * (pen.kind == SidePenalty::quadratic ? held : 1.L);
        const long double rounding =
            unit * (pen.kind == SidePenalty::total_variation ? 1.L : 256 * std::numeric_limits<double>::epsilon());
        noise += rounding;
        own_noise += rounding;
        if (pen.kind == SidePenalty::total_variation) own_total_variation += rounding;
        if (read) read_noise += unit;
      }
      if (t[i].broken > 0) {
        broken_total = std::max(broken_total, t[i].broken);
        broken_local = std::max(broken_local, side.relativeBreak(i, t[i].broken));
      }
    }
  };
  CarefulSum source_penalties, target_penalties, source_gap, target_gap;
  long double source_broken = 0, source_local = 0, target_broken = 0, target_local = 0;
  long double source_read = 0, target_read = 0, source_noise = 0, target_noise = 0;
  long double source_total_variation = 0, target_total_variation = 0;
  const long double cost_noise = noise;
  CarefulSum source_over, source_under, target_over, target_under;
  bool lost = false;
  side_terms(S, row, f, source_penalties, source_gap, source_read, source_noise, source_total_variation, source_broken,
             source_local, source_over, source_under, lost, r.conditional);
  side_terms(T, col, g, target_penalties, target_gap, target_read, target_noise, target_total_variation, target_broken,
             target_local, target_over, target_under, lost, r.conditional);
  // A side gap within the rounding of a divergence read through its function is none. The
  // dual is the one the potentials give, the forgiven part included.
  long double forgiven = 0, source_forgiven = 0, target_forgiven = 0;
  const auto forgive = [&](CarefulSum& gap, long double read, long double& own) {
    const long double x = gap.value(), within = 16 * (long double)std::numeric_limits<double>::epsilon() * read;
    if (!(within > 0 && x > 0)) return;
    gap.add(-std::min(x, within));
    own = std::min(x, within);
    forgiven += own;
  };
  forgive(source_gap, source_read, source_forgiven);
  forgive(target_gap, target_read, target_forgiven);
  long double mass_error = 0;
  if (mass) {
    // The dual pays h for each unit of the transported mass: the plan ships sum P.
    CarefulSum moved = shipped;
    moved.add(amount, -1);
    source_gap.add(h * moved.value());
    mass_error = std::abs(moved.value()) / (amount.value() > 0 ? amount.value() : 1.L);
  }

  CarefulSum all = transport;
  all.add(source_penalties, 1);
  all.add(target_penalties, 1);
  const long double primal = all.value();
  const long double raw_gap = arcs.value() + source_gap.value() + target_gap.value();
  // Sixteen units of rounding of the double: under them a part of the gap or a cost error says
  // nothing. They count where the optimum is near zero against the potentials (points that
  // coincide, under a heavy penalty), and are far under any tolerance elsewhere.
  const long double unit = 16 * (long double)std::numeric_limits<double>::epsilon();
  const auto within = [](long double x, long double floor) {
    return x > floor ? x - floor : x < -floor ? x + floor : 0.L;
  };
  // The rounding of the potentials shows in every part: a potential read from the costs to its
  // last digit leaves its rounding in the gap of its point, one read from a smooth divergence
  // in the gaps of its arcs. A marginal off its mass by a unit of its last digit under a total
  // variation costs the weight times that unit in its own side only: of weight 2^50 it would
  // hide a cost of transport (two crossed points, 10 against an optimum of 2, were certified).
  const long double shared = noise + potential_noise - source_total_variation - target_total_variation;
  long double transport_gap = within(arcs.value(), unit * shared),
              source_part = within(source_gap.value(), unit * (shared + source_total_variation)),
              target_part = within(target_gap.value(), unit * (shared + target_total_variation));
  long double cost_resolution = unit * (noise + potential_noise);
  // The potentials zero are a dual too: the costs of a cloud are nonnegative, and so is every
  // penalty but a divergence of the user's, so no plan that meets the hard constraints costs
  // less than nothing. Where the potentials of the plan are only roundings, it is the better
  // one: 1224 sources and 238 targets at one point under the quadratic have slopes of 2.3e-21
  // and -2.0e-21, read from marginals off their masses by less than their last digit, a dual
  // of -2.6e-22 against a primal of 7e-35. The plan is then measured by its primal alone, each
  // part against nothing, and to the rounding of its costs and penalties only: potentials of
  // 2^50 never buy a resolution for it. A plan that breaks a fixed marginal, a capacity or the
  // transported mass, even within the tolerance, keeps its own potentials, which see what
  // completing it would cost.
  const long double zero_transport = within(transport.value(), unit * cost_noise),
                    zero_source = within(source_penalties.value(), unit * source_noise),
                    zero_target = within(target_penalties.value(), unit * target_noise);
  const bool zero_admissible = feasible && !negative && sp.kind != SidePenalty::custom &&
                               tp.kind != SidePenalty::custom && primal >= 0 && source_broken == 0 &&
                               target_broken == 0 && mass_error == 0;
  const bool zero =
      zero_admissible && zero_transport + zero_source + zero_target < transport_gap + source_part + target_part;
  if (zero) {
    transport_gap = zero_transport;
    source_part = zero_source;
    target_part = zero_target;
    cost_resolution = unit * noise;
  }
  const long double gap = transport_gap + source_part + target_part;
  const long double scale = primal > 0 ? primal : 1;

  // What optimal() decides on: the gap with no allowance for rounding, the forgiven part and
  // the floors included, plus what completing the plan to its hard constraints may cost. A plan
  // off its constraints is near a feasible one that costs at most that much more, and whose
  // distance to the optimum is then at most this sum. Under a capacity, the excess is trimmed
  // and the transported mass refilled, at most the largest cost per unit. Under a fixed side,
  // the excess of a point is moved to the lack of another, at most the largest cost per unit,
  // and what remains of either changes the marginals of the other side by as much, at the
  // largest slope of its penalty there. A divergence of the user's is not priced.
  const long double eps_ld = std::numeric_limits<long double>::epsilon();
  const auto completion = [&](const CarefulSum& over, const CarefulSum& under, const CarefulSum& total,
                              const CertifiedSide& other, const std::vector<CarefulSum>& marginal) -> long double {
    const long double up = over.value(), down = under.value();
    if (!(up > 0) && !(down > 0)) return 0;
    long double cost = reach * std::max(up, down);
    // The net change, exact: what is shipped against the total of the fixed side.
    CarefulSum net = shipped;
    net.add(total, -1);
    const long double change = net.value();
    if (change == 0) return cost;
    const long double delta = std::abs(change) * (1 + 4 * eps_ld);
    if (other.free()) return cost + (change < 0 ? reach * delta : 0);
    const auto kind = other.penalty.kind;
    if (kind != SidePenalty::total_variation && kind != SidePenalty::quadratic &&
        kind != SidePenalty::kullback_leibler && kind != SidePenalty::custom)
      return inf;
    const long double lambda = other.penalty.weight;
    // The slope of the penalty of point j at the marginal s; a convex penalty has its largest
    // slope over [r - delta, r] or [r, r + delta] at the end.
    // The slope at the marginal r + step, from the exact excess r - a of the point: a step
    // of 2^-100 on a marginal of 1 must still move it. Rounded up when adding (up = true), down
    // when removing, a callback evaluated at the double beyond.
    const auto slope_at = [&](std::size_t j, long double step, bool up_end) -> long double {
      const long double a = other.mass(j);
      const long double x = other.excessOf(j, marginal[j]).value() + step;
      const long double out = up_end ? 1 + 8 * eps_ld : 1 - 8 * eps_ld;
      switch (kind) {
        case SidePenalty::total_variation:
          return lambda;
        case SidePenalty::quadratic: {
          const long double v = lambda * x;
          return v * (v > 0 ? out : 2 - out);
        }
        case SidePenalty::kullback_leibler: {
          if (!(a > 0)) return marginal[j].value() + step > 0 ? inf : -inf;
          if (!(x > -a)) return -inf;
          const long double v = lambda * std::log1p(x / a);
          return v * (v > 0 ? out : 2 - out);
        }
        default: {
          // The double beyond the exact marginal r + step: rounded first, a step of 2^-100 would
          // be gone before the comparison.
          CarefulSum point = marginal[j];
          point.add(step);
          double sd = (double)point.value();
          CarefulSum beyond = point;
          beyond.add(-(long double)sd);
          if (up_end && beyond.value() > 0) sd = std::nextafter(sd, (double)inf);
          if (!up_end && beyond.value() < 0) sd = std::nextafter(sd, -(double)inf);
          double at[3];
          return customAt(other.penalty.function, sd, (double)a, at) ? lambda * (long double)at[1]
                                                                     : (up_end ? inf : -inf);
        }
      }
    };
    // Removing: either from the points the arcs reach, at the worst of their slopes, or moved
    // first to the point that holds delta at the best one, for reach more. Adding: from the
    // point of the best slope, for reach.
    const bool removing = change > 0;
    long double worst = 0, best = inf;
    for (std::size_t j = 0; j < other.size; ++j) {
      const long double held = marginal[j].value();
      if (removing) {
        if (!(held > 0)) continue;
        if (kind == SidePenalty::total_variation) {
          worst = std::max(worst, lambda);
          best = std::min(best, lambda);
          continue;
        }
        const long double v = held > delta ? -slope_at(j, -delta, false) : inf;
        worst = std::max(worst, v != v ? inf : v);
        if (held > delta && v == v) best = std::min(best, v);
      } else {
        const long double v = slope_at(j, delta, true);
        if (v == v) best = std::min(best, v);
      }
    }
    const long double per = removing ? std::min(worst, reach + std::max(best, 0.L)) : reach + std::max(best, 0.L);
    return cost + delta * per;
  };
  long double repair = 0;
  if (lost || negative) {
    repair = inf;
  } else if (mass && !(*mass >= 0)) {
    repair = inf;
  } else if (mass && ![&] {
               // Exactly: an amount above a total by less than its rounding is still out of reach.
               CarefulSum room_a = total_a, room_b = total_b;
               room_a.add(amount, -1);
               room_b.add(amount, -1);
               return room_a.value() >= 0 && room_b.value() >= 0;
             }()) {
    repair = inf;
  } else if (mass) {
    CarefulSum need;
    need.add(amount, 1);
    need.add(shipped, -1);
    need.add(source_over, 1);
    need.add(target_over, 1);
    repair = reach * std::max(0.L, need.value());
  } else {
    const bool source_off = source_over.value() > 0 || source_under.value() > 0,
               target_off = target_over.value() > 0 || target_under.value() > 0;
    if (source_off && target_off) {
      repair = inf;
    } else {
      if (sp.kind == SidePenalty::fixed) repair += completion(source_over, source_under, total_a, T, col);
      if (tp.kind == SidePenalty::fixed) repair += completion(target_over, target_under, total_b, S, row);
      if ((source_off && sp.kind != SidePenalty::fixed) || (target_off && tp.kind != SidePenalty::fixed)) repair = inf;
    }
  }
  if (!std::isnan(repair)) repair *= 1 + 64 * eps_ld;
  // The gap of the plan's own potentials before any allowance, or the primal itself against the
  // potentials zero where they are a dual (see above): the smaller one.
  // Each part is nonnegative in exact arithmetic: a negative one is an error of the primal or
  // of the dual, and counts as much as a positive one, never against it.
  // Against the potentials zero, the primal read from the upper bounds of the prices: a price
  // left as an interval [0, 2^-16000] is not a zero.
  long double strict = std::abs(arcs.value()) + std::abs(source_gap.value() + source_forgiven) +
                       std::abs(target_gap.value() + target_forgiven);
  if (zero_admissible) {
    CarefulSum upper = transport_upper;
    upper.add(source_penalties, 1);
    upper.add(target_penalties, 1);
    strict = std::min(strict, upper.value());
  }
  // Rounded up to a double: a positive bound of 2^-20000 is not a zero.
  const auto above = [](long double x) {
    const double y = (double)x;
    return (long double)y < x ? std::nextafter(y, std::numeric_limits<double>::infinity()) : y;
  };
  // The sum and the ratio round in long double: widened by a few of its ulps, so a relative
  // gap just past a tolerance of 1e-9 does not round onto it. A zero stays a zero.
  const long double widen = 1 + 8 * eps_ld;
  r.repair_cost = !feasible ? std::numeric_limits<double>::infinity() : above(repair / scale * widen);
  r.strict_gap = !feasible || std::isnan(strict) ? std::numeric_limits<double>::infinity()
                                                 : above((strict + repair) / scale * widen);
  if (std::isnan(r.strict_gap)) r.strict_gap = std::numeric_limits<double>::infinity();
  CarefulSum stated = all;
  stated.add(-(long double)plan.cost);
  r.strict_cost_error = above(std::abs(stated.value()) / scale);
  if (!std::isfinite(plan.cost) || std::isnan(r.strict_cost_error))
    r.strict_cost_error = std::numeric_limits<double>::infinity();
  const auto relative = [&](long double x) {
    if (!feasible) return std::numeric_limits<double>::infinity();
    return (double)(x / scale);
  };
  r.primal = (double)primal;
  r.dual = !feasible ? -std::numeric_limits<double>::infinity() : zero ? 0. : (double)(primal - raw_gap - forgiven);
  r.gap = relative(gap);
  r.transport_gap = relative(transport_gap);
  r.source_gap = relative(source_part);
  r.target_gap = relative(target_part);
  if (std::isnan(r.gap)) r.gap = std::numeric_limits<double>::infinity();
  const long double ta = total_a.value(), tb = total_b.value();
  // Rounded up: a relative error of 2^-1075 is not a zero.
  const long double up = 1 + 4 * std::numeric_limits<long double>::epsilon();
  r.marginal_error =
      above(std::max({source_broken / (ta > 0 ? ta : 1), target_broken / (tb > 0 ? tb : 1), mass_error}) * up);
  r.local_marginal_error = above(std::max(source_local, target_local));
  if (negative) r.marginal_error = r.local_marginal_error = std::numeric_limits<double>::infinity();
  r.cost_error = (double)(std::max(0.L, std::abs((long double)plan.cost - primal) - cost_resolution) / scale);
  if (!std::isfinite(plan.cost)) r.cost_error = std::numeric_limits<double>::infinity();
  // An infinite primal (a divergence of the user's out of its domain) leaves its parts undefined:
  // reported as the worst, never as a NaN that compares false.
  for (double* part : {&r.transport_gap, &r.source_gap, &r.target_gap, &r.cost_error})
    if (std::isnan(*part)) *part = std::numeric_limits<double>::infinity();
  if (std::isnan(r.dual)) r.dual = -std::numeric_limits<double>::infinity();
  return r;
}

inline SidePenalty sidePenalty(const Options& options, double weight, bool target) {
  SidePenalty side;
  if (std::isinf(weight)) return side;  // fixed
  side.weight = weight;
  switch (options.penalty) {
    case Penalty::total_variation:
      side.kind = SidePenalty::total_variation;
      break;
    case Penalty::kullback_leibler:
      side.kind = SidePenalty::kullback_leibler;
      break;
    case Penalty::quadratic:
      side.kind = SidePenalty::quadratic;
      break;
    case Penalty::custom:
      side.kind = SidePenalty::custom;
      side.function = target && options.penalty_function_target.evaluate ? options.penalty_function_target
                                                                         : options.penalty_function;
      // A penalty of the package given as the function of a side is read as that penalty.
      if (side.function.evaluate == &PenaltyFunction::totalVariationAt) side.kind = SidePenalty::total_variation;
      if (side.function.evaluate == &PenaltyFunction::kullbackLeiblerAt) side.kind = SidePenalty::kullback_leibler;
      if (side.function.evaluate == &PenaltyFunction::quadraticAt) side.kind = SidePenalty::quadratic;
      break;
  }
  return side;
}

}  // namespace detail

/**
 * @brief Certifies a plan of any problem that solve() takes, by the options of its solve.
 *
 * Balanced transport (neither Options::unbalanced nor Options::transported_mass) is checked
 * by certify(source, target, plan, all_pairs). Partial transport checks the capacities, the
 * transported mass, and the gap to the dual @f$a\cdot f + b\cdot g + m h@f$ of the potentials
 * of the plan made feasible (@f$f, g \le 0@f$). Unbalanced transport checks the fixed sides
 * and the gap to the dual of every penalty: total variation, Kullback-Leibler, quadratic, and
 * a divergence of the user's, whose dual is bracketed from its function. A mixture of
 * Kullback-Leibler divergences (ExpSumDivergence::kl_mixture without shift) is read from its
 * law, and needs no trust in a function.
 *
 * @tparam D        Dimension of the points.
 * @param source    Source cloud given to solve().
 * @param target    Target cloud given to solve().
 * @param plan      Plan to check, with its potentials.
 * @param options   The options of the solve: the penalties, their weights and functions, or
 *                  the transported mass.
 * @param all_pairs Check the dual constraint on every pair and repair the potentials. Without
 *                  it the gap is that of the potentials as they are, and optimal() is false.
 * @return The measured errors.
 * @throws std::invalid_argument if the plan has no potentials, or a penalty no function.
 */
template <int D>
PenaltyCertificate certify(const Cloud& source, const Cloud& target, const Plan& plan, const Options& options,
                           bool all_pairs = true) {
  using detail::SidePenalty;
  if (options.transported_mass) {
    SidePenalty side;
    side.kind = SidePenalty::capacity;
    return detail::certifySides<D>(source, target, plan, side, side, options.transported_mass, all_pairs,
                                   options.mass_sum_epsilon, true);
  }
  if (options.unbalanced) {
    const double ls = *options.unbalanced, lt = options.unbalanced_target.value_or(ls);
    // The total variation is solved as partial transport, on exact uniform probabilities; the
    // smooth penalties on the doubles 1 / n.
    return detail::certifySides<D>(source, target, plan, detail::sidePenalty(options, ls, false),
                                   detail::sidePenalty(options, lt, true), std::nullopt, all_pairs,
                                   options.mass_sum_epsilon, options.penalty == Penalty::total_variation);
  }
  const Certificate c = certify<D>(source, target, plan, all_pairs);
  PenaltyCertificate r;
  r.primal = c.primal;
  r.dual = c.dual;
  r.gap = all_pairs ? std::max(c.gap, c.feasible_gap + c.marginal_cost_bound) : c.gap;
  r.transport_gap = r.gap;
  r.marginal_error = c.marginal_error;
  r.local_marginal_error = c.local_marginal_error;
  r.dual_violation = c.dual_violation;
  r.cost_error = c.primal > 0 ? std::abs(plan.cost - c.primal) / c.primal : std::abs(plan.cost - c.primal);
  r.strict_gap = r.gap;
  r.repair_cost = all_pairs ? c.marginal_cost_bound : std::numeric_limits<double>::quiet_NaN();
  r.strict_cost_error = r.cost_error;
  return r;
}

}  // namespace deblais

#endif
