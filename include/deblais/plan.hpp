// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file plan.hpp
 * @brief Input and output types of solve(): Cloud and Plan.
 */
#ifndef DEBLAIS_PLAN_HPP
#define DEBLAIS_PLAN_HPP

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "options.hpp"

namespace deblais {

  /**
   * @brief A weighted point cloud: a non-owning view of the data of the caller.
   *
   * The coordinates are stored point after point (`x0 y0 x1 y1 ...` in
   * dimension 2). The dimension is not part of the view: it is given to
   * solve(). The arrays must stay alive during the call that uses the view.
   */
  struct Cloud {
    /** @brief `size * D` coordinates, point after point. */
    const double* points = nullptr;
    /** @brief Number of points. */
    std::size_t size = 0;
    /**
     * @brief `size` non negative masses, or `nullptr` for the uniform
     *        probability measure (mass `1 / size` per point).
     */
    const double* masses = nullptr;

    /** @brief An empty cloud. */
    Cloud() = default;

    /**
     * @brief Views `size_` points and, optionally, their masses.
     * @param points_ `size_ * D` coordinates, point after point.
     * @param size_   Number of points.
     * @param masses_ `size_` masses, or `nullptr` for the uniform probability measure.
     */
    Cloud(const double* points_, std::size_t size_, const double* masses_ = nullptr)
        : points(points_), size(size_), masses(masses_) {}
  };

  /**
   * @brief An optimal transport plan and its dual certificate.
   *
   * The plan is sparse: it is a vertex of the transport polytope, with at
   * most `n1 + n2 - 1` arcs for `n1` sources and `n2` targets. Arc `k` ships
   * `mass[k]` from the source point `source[k]` to the target point
   * `target[k]`. The arcs are sorted by source, then by target.
   *
   * For balanced transport the potentials @f$f@f$ (sources) and @f$g@f$
   * (targets) solve the dual problem:
   * @f[
   *   f_i + g_j \le C_{ij} \ \text{for every allowed pair,} \qquad
   *   \text{cost} = \sum_i a_i f_i + \sum_j b_j g_j ,
   * @f]
   * with equality on the arcs of an optimal plan. For geometric costs,
   * certify() checks these conditions independently.
   */
  struct Plan {
    /** @brief Outcome of the solve. */
    Status status = Status::optimal;
    /** @brief Method that ran, never Method::automatic. */
    Method method = Method::simplex;
    /**
     * @brief Transport cost @f$\sum_k \text{mass}_k\,C_{\text{source}_k,\text{target}_k}@f$.
     *
     * For matrix and callable costs this sum uses the normalized shipments before
     * rounding the individual values stored in mass. For geometric costs and
     * probability measures, this is the Wasserstein-p distance to the
     * power p: the squared Wasserstein-2 distance for the default p = 2.
     */
    double cost = 0;
    /** @brief Geometric cost exponent. NaN for precomputed and callable costs. */
    double p = 2;

    /** @brief Index of the source point of every arc. */
    std::vector<std::int32_t> source;
    /** @brief Index of the target point of every arc. */
    std::vector<std::int32_t> target;
    /** @brief Mass shipped along every arc, in the units of the source masses. */
    std::vector<double> mass;

    /** @brief Kantorovich potential @f$f@f$ of every source point. Empty when Options::potentials is false. */
    std::vector<double> potential_source;
    /** @brief Kantorovich potential @f$g@f$ of every target point. Empty when Options::potentials is false. */
    std::vector<double> potential_target;

    /** @brief Transported mass for a partial or unbalanced problem; unset for balanced transport.
     * Partial requests at a capacity total are snapped within summation roundoff.
     * An unbalanced plan chooses this amount, and its cost includes the penalties:
     * cost = <C,P> + unbalanced * (sum(a) + sum(b) - 2 * transported_mass). Its
     * potentials satisfy f_i + g_j <= C_ij, |f_i| <= unbalanced, |g_j| <= unbalanced.
     * With a penalty per side (Options::unbalanced_target), each side pays its own:
     * cost = <C,P> + unbalanced * |P1 - a|_1 + unbalanced_target * |P^T1 - b|_1,
     * |f_i| <= unbalanced, |g_j| <= unbalanced_target, and the amount counts the mass
     * that the cheaper side holds beyond its own.
     * With Penalty::kullback_leibler or Penalty::quadratic the cost holds that penalty instead,
     * the potentials are not bounded by it, and the marginals of the plan follow them:
     * a_i exp(-f_i / unbalanced), or max(a_i - f_i / unbalanced, 0). */
    std::optional<double> transported_mass;
    /** @brief Partial dual multiplier h: f <= 0, g <= 0, f_i + g_j + h <= C_ij.
     * The dual objective is a.f + b.g + transported_mass * h. Unset without potentials,
     * and for an unbalanced plan. */
    std::optional<double> potential_mass;

    /** @brief Counters and timings of the solve. */
    Stats stats;

    /**
     * @brief Number of arcs of the plan.
     * @return The size of Plan::mass.
     */
    std::size_t size() const { return mass.size(); }
  };

}  // namespace deblais

#endif
