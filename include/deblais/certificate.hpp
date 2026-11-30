// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file certificate.hpp
 * @brief Independent check of a plan: marginals, duality gap and dual feasibility.
 *
 * A plan that passes is optimal, whatever produced it.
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

#include "detail/cost.hpp"
#include "detail/grid.hpp"
#include "detail/parallel.hpp"
#include "plan.hpp"

namespace deblais {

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

    /**
     * @brief Tells whether every measured error is below a tolerance.
     * @param tol Relative tolerance.
     * @return True when the gap, the marginal error and, if it was measured,
     *         the dual violation are at most @p tol.
     */
    bool optimal(double tol = 1e-9) const {
      return gap <= tol && marginal_error <= tol && !(dual_violation > tol);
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
    const auto cost = [&](std::size_t i, std::size_t j) {
      double c = 0;
      for (int d = 0; d < D; ++d) {
        const double e = source.points[i * D + d] - target.points[j * D + d];
        c += e * e;
      }
      return detail::powerOfSquared(c, plan.p);
    };
    const auto mass = [](const Cloud& c, std::size_t i) { return c.masses ? c.masses[i] : 1.0 / (double)c.size; };

    Certificate r;
    long double total_a = 0, total_b = 0;
    for (std::size_t i = 0; i < n1; ++i) total_a += mass(source, i);
    for (std::size_t j = 0; j < n2; ++j) total_b += mass(target, j);
    const double ratio = (double)(total_a / total_b);  // solve() rescales the targets

    std::vector<long double> row(n1, 0), col(n2, 0);
    long double primal = 0, dual = 0;
    for (std::size_t k = 0; k < plan.size(); ++k) {
      const std::size_t i = plan.source[k], j = plan.target[k];
      row[i] += plan.mass[k];
      col[j] += plan.mass[k];
      primal += (long double)plan.mass[k] * cost(i, j);
      if (plan.mass[k] < 0) r.marginal_error = std::numeric_limits<double>::infinity();
    }
    for (std::size_t i = 0; i < n1; ++i) {
      dual += (long double)mass(source, i) * plan.potential_source[i];
      r.marginal_error = std::max(r.marginal_error, (double)(std::abs(row[i] - mass(source, i)) / total_a));
    }
    for (std::size_t j = 0; j < n2; ++j) {
      dual += (long double)mass(target, j) * ratio * plan.potential_target[j];
      r.marginal_error = std::max(r.marginal_error, (double)(std::abs(col[j] - mass(target, j) * ratio) / total_a));
    }
    r.primal = (double)primal;
    r.dual = (double)dual;
    r.gap = primal > 0 ? (double)(std::abs(primal - dual) / primal) : (double)std::abs(dual);

    if (!all_pairs) {
      r.dual_violation = std::numeric_limits<double>::quiet_NaN();
      return r;
    }
    double worst = -std::numeric_limits<double>::infinity(), largest = 0;
    // Two grids and the squared cost: the worst pair of each source by the
    // separable c-transform (detail/grid.hpp), its value recomputed exactly,
    // and the largest cost from the extremes of the axes.
    if (plan.p == 2 && (double)n1 * (double)n2 > 64.0 * D * (double)(n1 + n2))
      if (const auto A = detail::findLattice<D>(source)) {
        if (const auto B = detail::findLattice<D>(target)) {
          std::vector<double> h(n2), out;
          std::vector<std::int64_t> arg;
          for (std::size_t b = 0; b < n2; ++b) h[b] = -plan.potential_target[B->point[b]];
          detail::separableTransform<D>(*B, h, *A, out, arg);
          const long cells = (long)n1;
          DEBLAIS_OMP(parallel for schedule(static) reduction(max : worst))
          for (long a = 0; a < cells; ++a) {
            const std::size_t i = A->point[a], j = B->point[arg[a]];
            worst = std::max(worst, plan.potential_source[i] + plan.potential_target[j] - cost(i, j));
          }
          for (int d = 0; d < D; ++d) {
            const double e = std::max(std::abs(A->axis[d].back() - B->axis[d].front()),
                                      std::abs(B->axis[d].back() - A->axis[d].front()));
            largest += e * e;
          }
          r.dual_violation = largest > 0 ? worst / largest : worst;
          return r;
        }
      }
    const long rows = (long)n1;
    DEBLAIS_OMP(parallel for schedule(static) reduction(max : worst, largest))
    for (long i = 0; i < rows; ++i)
      for (std::size_t j = 0; j < n2; ++j) {
        const double c = cost((std::size_t)i, j);
        worst = std::max(worst, plan.potential_source[i] + plan.potential_target[j] - c);
        largest = std::max(largest, c);
      }
    r.dual_violation = largest > 0 ? worst / largest : worst;
    return r;
  }

}  // namespace deblais

#endif
