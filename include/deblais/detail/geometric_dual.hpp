// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_GEOMETRIC_DUAL_HPP
#define DEBLAIS_DETAIL_GEOMETRIC_DUAL_HPP

#include <deque>
#include "../certificate.hpp"

namespace deblais::detail {

  // A transpose exchanges the indices but preserves the public source's
  // mass units. Verify against the original inputs, including their totals.
  template <int D>
  Certificate originalCertificate(const Cloud& x, const Cloud& y, Plan& plan, bool transposed, bool full = true,
                                  double* price_residual = nullptr) {
    if (!transposed) return measureCertificate<D>(x, y, plan, full, price_residual);
    const auto flip = [&] {
      std::swap(plan.source, plan.target);
      std::swap(plan.potential_source, plan.potential_target);
    };
    flip();
    try {
      const auto result = measureCertificate<D>(y, x, plan, full, price_residual);
      flip();
      return result;
    } catch (...) {
      flip();
      throw;
    }
  }

  // On an occupied arc (i,k), tightness requires f[i] = C(i,k) - g[k].
  // Every other target then gives a difference constraint
  // g[j] <= g[k] + C(i,j) - C(i,k). Starting from zero avoids carrying
  // large arbitrary offsets from zero-flow edges of the simplex tree.
  template <int D>
  bool repairGeometricDual(const Cloud& x, const Cloud& y, Plan& plan, bool require_full = false, bool transposed = false) {
    const auto cost = [&](std::size_t i, std::size_t j) {
      return certificateCost<D>(x.points + i * D, y.points + j * D, plan.p);
    };
    long double error = 0, max_slack = 0;
    for (std::size_t k = 0; k < plan.size(); ++k) {
      const auto i = plan.source[k], j = plan.target[k];
      CertificateSum slack;
      slack.add(cost(i, j));
      slack.add(-plan.potential_source[i]);
      slack.add(-plan.potential_target[j]);
      const auto residual = std::abs(slack.value());
      error += plan.mass[k] * residual;
      max_slack = std::max(max_slack, residual);
    }
    // Keep numerical recovery bounded on large ill-conditioned inputs. For
    // moderate problems check even the unoccupied arcs before accepting a
    // dual with small support residuals.
    std::size_t budget = std::max<std::size_t>(1000000, 64 * (x.size + y.size));
    const bool full_scan = x.size <= budget / y.size;
    if (error <= 1e-10L * plan.cost && ((!require_full && !full_scan) || (full_scan && originalCertificate<D>(x, y, plan, transposed).optimal()))) return true;
    plan.stats.max_violation = (double)max_slack;
    if (!full_scan) return false;
    std::vector<std::vector<std::size_t>> incoming(y.size);
    for (std::size_t k = 0; k < plan.size(); ++k) incoming[plan.target[k]].push_back(k);
    std::vector<long double> g(y.size);
    std::vector<bool> queued(y.size, true);
    std::deque<std::size_t> queue;
    for (std::size_t j = 0; j < y.size; ++j) queue.push_back(j);
    while (!queue.empty()) {
      const std::size_t k = queue.front();
      queue.pop_front();
      queued[k] = false;
      for (const auto arc : incoming[k]) {
        if (budget < y.size) return false;
        budget -= y.size;
        const auto i = plan.source[arc];
        const long double ck = cost(i, k);
        for (std::size_t j = 0; j < y.size; ++j) {
          const long double candidate = g[k] + (cost(i, j) - ck);
          if (candidate >= g[j]) continue;
          g[j] = candidate;
          if (!queued[j]) {
            queue.push_back(j);
            queued[j] = true;
          }
        }
      }
    }
    for (std::size_t j = 0; j < y.size; ++j) plan.potential_target[j] = (double)g[j];
    for (std::size_t i = 0; i < x.size; ++i) {
      long double best = std::numeric_limits<long double>::infinity();
      for (std::size_t j = 0; j < y.size; ++j)
        best = std::min(best, cost(i, j) - plan.potential_target[j]);
      plan.potential_source[i] = (double)best;
    }
    const bool valid = originalCertificate<D>(x, y, plan, transposed).optimal();
    if (valid) plan.stats.max_violation = 0;
    return valid;
  }

}  // namespace deblais::detail
#endif
