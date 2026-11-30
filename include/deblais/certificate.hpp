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
#include <stdexcept>
#include <vector>

#include "detail/certificate_blocks.hpp"
#include "detail/parallel.hpp"
#include "plan.hpp"

namespace deblais {

  namespace detail {
    // Preserve small terms when geometric costs and potentials nearly cancel.
    struct CertificateSum {
      long double sum = 0, correction = 0;
      void add(long double x) {
        const long double next = sum + x;
        correction += std::abs(sum) >= std::abs(x) ? (sum - next) + x : (x - next) + sum;
        sum = next;
      }
      long double value() const { return sum + correction; }
    };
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
   * All the errors are relative: to the total mass for the marginals, to the
   * cost for the gap, and to the largest cost of an arc for the dual
   * violation.
   */
  struct Certificate {
    /** @brief Primal value: sum of `mass * |x - y|^p` over the arcs of the plan. */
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

    /**
     * @brief Tells whether every measured error is below a tolerance.
     * @param tol Relative tolerance.
     * @return True when the marginal error and every measured dual diagnostic
     *         are at most @p tol.
     */
    bool optimal(double tol = 1e-9) const {
      return std::isfinite(primal) && std::isfinite(dual) && gap <= tol && marginal_error <= tol &&
             ((std::isnan(dual_violation) && std::isnan(feasible_gap)) ||
              (dual_violation <= tol && feasible_gap <= tol));
    }
  };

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
    const auto slack = [&](std::size_t i, std::size_t j, long double c) {
      const long double f = plan.potential_source[i], g = plan.potential_target[j];
      const long double reduced = (c - f) - g;
      const long double scale = std::max({c, std::abs(f), std::abs(g)});
      if (std::abs(reduced) > (D + 3) * std::numeric_limits<long double>::epsilon() * scale)
        return reduced;
      detail::CertificateSum sum;
      if (plan.p == 2) {
        for (int d = 0; d < D; ++d) {
          const long double e = (long double)source.points[i * D + d] - target.points[j * D + d];
          const long double x = source.points[i * D + d], y = target.points[j * D + d];
          // Error-free difference and square on platforms with the exponent
          // range of extended precision. Include the small terms in the slack.
          const long double v = x - e;
          const long double tail = (x - (e + v)) + (v - y);
          const long double square = e * e;
          sum.add(square);
          sum.add(std::fma(e, e, -square));
          if (tail != 0) {
            sum.add(2 * e * tail);
            sum.add(tail * tail);
          }
        }
      } else {
        sum.add(c);
      }
      sum.add(-f);
      sum.add(-g);
      return sum.value();
    };
    const auto mass = [](const Cloud& c, std::size_t i) { return c.masses ? c.masses[i] : 1.0 / (double)c.size; };

    const auto relative = [](long double value, long double denominator) {
      const double result = (double)(value / denominator);
      if (result == 0 && value > 0) return std::numeric_limits<double>::denorm_min();
      return result;
    };

    Certificate r;
    long double total_a = 0, total_b = 0;
    for (std::size_t i = 0; i < n1; ++i) total_a += mass(source, i);
    for (std::size_t j = 0; j < n2; ++j) total_b += mass(target, j);
    if (!(total_a > 0 && total_b > 0))
      throw std::invalid_argument("deblais: certify() requires a positive total mass on both sides");
    const double ratio = (double)(total_a / total_b);  // solve() rescales the targets

    std::vector<long double> row(n1, 0), col(n2, 0);
    long double primal = 0, dual = 0;
    detail::CertificateSum difference;
    for (std::size_t k = 0; k < plan.size(); ++k) {
      const std::size_t i = plan.source[k], j = plan.target[k];
      if (i >= n1 || j >= n2 || !std::isfinite(plan.mass[k]))
        throw std::invalid_argument("deblais: certify() requires valid arc indices and finite flows");
      row[i] += plan.mass[k];
      col[j] += plan.mass[k];
      const long double c = cost(i, j);
      primal += plan.mass[k] * c;
      difference.add(plan.mass[k] * slack(i, j, c));
      if (plan.mass[k] < 0) r.marginal_error = std::numeric_limits<double>::infinity();
    }
    for (std::size_t i = 0; i < n1; ++i) {
      difference.add((row[i] - mass(source, i)) * plan.potential_source[i]);
      dual += (long double)mass(source, i) * plan.potential_source[i];
      r.marginal_error = std::max(r.marginal_error, relative(std::abs(row[i] - mass(source, i)), total_a));
    }
    for (std::size_t j = 0; j < n2; ++j) {
      difference.add((col[j] - (long double)mass(target, j) * ratio) * plan.potential_target[j]);
      dual += (long double)mass(target, j) * ratio * plan.potential_target[j];
      r.marginal_error = std::max(r.marginal_error, relative(std::abs(col[j] - (long double)mass(target, j) * ratio), total_a));
    }
    r.primal = (double)primal;
    r.dual = (double)dual;
    const long double scale = primal > 0 ? primal : 1;
    r.gap = relative(std::abs(difference.value()), scale);

    if (!all_pairs) {
      r.dual_violation = r.feasible_gap = std::numeric_limits<double>::quiet_NaN();
      return r;
    }
    long double worst = -std::numeric_limits<long double>::infinity(), largest = 0, repair = 0;
    // Subtracting each row's positive violation from f makes the dual feasible.
    const auto finish = [&]() {
      r.dual_violation = relative(worst, largest > 0 ? largest : 1);
      r.feasible_gap = relative(std::abs(difference.value() + repair), scale);
      return r;
    };
    // On lattices, bound groups of targets independently of the solver's
    // envelope calculations. All unpruned pairs use the same reduced cost.
    if (plan.p == 2 && (double)n1 * (double)n2 > 64.0 * D * (double)(n1 + n2))
      if (const auto A = detail::findLattice<D>(source)) {
        if (const auto B = detail::findLattice<D>(target)) {
          const detail::CertificateBlocks<D> blocks(target, *B, plan.potential_target);
          DEBLAIS_OMP(parallel for schedule(static) reduction(max : worst) reduction(+ : repair))
          for (long i = 0; i < (long)n1; ++i) {
            const long double violation = blocks.largestViolation(
                source.points + i * D, plan.potential_source[i],
                [&](std::size_t j) { return -slack(i, j, cost(i, j)); });
            worst = std::max(worst, violation);
            repair += mass(source, i) * std::max(0.L, violation);
          }
          for (int d = 0; d < D; ++d) {
            const long double e = std::max(std::abs((long double)A->axis[d].back() - B->axis[d].front()),
                                           std::abs((long double)B->axis[d].back() - A->axis[d].front()));
            largest += e * e;
          }
          return finish();
        }
      }
    const long rows = (long)n1;
    DEBLAIS_OMP(parallel for schedule(static) reduction(max : worst, largest) reduction(+ : repair))
    for (long i = 0; i < rows; ++i) {
      long double row_worst = -std::numeric_limits<long double>::infinity();
      for (std::size_t j = 0; j < n2; ++j) {
        const long double c = cost((std::size_t)i, j);
        row_worst = std::max(row_worst, -slack(i, j, c));
        largest = std::max(largest, c);
      }
      repair += mass(source, i) * std::max(0.L, row_worst);
      worst = std::max(worst, row_worst);
    }
    return finish();
  }

}  // namespace deblais

#endif
