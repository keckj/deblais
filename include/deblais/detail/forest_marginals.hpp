// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_FOREST_MARGINALS_HPP
#define DEBLAIS_DETAIL_FOREST_MARGINALS_HPP

#include <cstddef>
#include <vector>

#include "expansion.hpp"

namespace deblais::detail {

  // Upper bound on the mass fraction that must be reassigned to restore
  // both marginals. Row deficits and column surpluses are accumulated
  // before division, including the normalization of the caller's target.
  template <class Sources, class Targets, class SourceMass, class TargetMass>
  long double marginalRepairFraction(std::size_t n, std::size_t m, const Sources& rows, const Targets& cols,
                                     const std::vector<double>& flow, SourceMass a, TargetMass b, bool transposed) {
    using Sum = Expansion<long double>;
    Sum total_a, total_b;
    for (std::size_t i = 0; i < n; ++i) total_a.add(a(i));
    for (std::size_t j = 0; j < m; ++j) total_b.add(b(j));
    const Sum& denominator = transposed ? total_a : total_b;
    const auto unfilled = [&](std::size_t count, const auto& indices, const auto& mass, const Sum& scale, int sign) {
      std::vector<Sum> sums(count);
      for (std::size_t k = 0; k < flow.size(); ++k) sums[indices[k]].add(flow[k]);
      Sum missing;
      for (std::size_t u = 0; u < count; ++u) {
        Sum residual;
        residual.addScaled(scale, sign * mass(u));
        Sum shipped;
        shipped.addProduct(sums[u], denominator);
        residual.addScaled(shipped, -sign);
        if (residual.value() > 0) missing.addScaled(residual, 1);
      }
      return missing.value();
    };
    return (unfilled(n, rows, a, total_b, 1) + unfilled(m, cols, b, total_a, -1)) /
           (total_a.value() * total_b.value());
  }

  // On a forest, the leaf's marginal uniquely determines its shipment.
  // Compute all flows in common numerator units, so a rounded normalization
  // factor cannot change the balance of a connected component. Mass getters
  // refer to the caller's original values in the order of the supplied nodes.
  // emit may see a partial forest when this function returns false.
  template <class Sources, class Targets, class SourceMass, class TargetMass, class Emit>
  bool normalizedForestFlows(std::size_t n, std::size_t m, const Sources& rows, const Targets& cols,
                             SourceMass a, TargetMass b, bool transposed, Emit emit) {
    using Sum = Expansion<long double>;
    Sum total_a, total_b;
    for (std::size_t i = 0; i < n; ++i) total_a.add(a(i));
    for (std::size_t j = 0; j < m; ++j) total_b.add(b(j));
    Sum difference = total_a;
    difference.addScaled(total_b, -1);
    const bool balanced = difference.value() == 0;
    const Sum row_scale = balanced ? Sum(1) : total_b;
    const Sum col_scale = balanced ? Sum(1) : total_a;
    const long double denominator = transposed ? col_scale.value() : row_scale.value();
    std::vector<Sum> net(n + m);
    for (std::size_t i = 0; i < n; ++i) net[i].addScaled(row_scale, a(i));
    for (std::size_t j = 0; j < m; ++j) net[n + j].addScaled(col_scale, -b(j));
    std::vector<std::size_t> degree(n + m), incident(n + m);
    for (std::size_t k = 0; k < rows.size(); ++k) {
      const std::size_t i = rows[k], j = n + cols[k];
      ++degree[i];
      ++degree[j];
      incident[i] ^= k;
      incident[j] ^= k;
    }
    for (std::size_t start = 0; start < net.size(); ++start) {
      std::size_t u = start;
      while (degree[u] == 1) {
        const std::size_t k = incident[u], v = u < n ? n + cols[k] : rows[k];
        Sum shipment;
        shipment.addScaled(net[u], u < n ? 1 : -1);
        if (shipment.value() < 0) return false;
        emit(k, shipment, denominator);
        net[v].addScaled(net[u], 1);
        net[u].clear();
        degree[u] = 0;
        --degree[v];
        incident[v] ^= k;
        u = v;
      }
    }
    for (std::size_t u = 0; u < net.size(); ++u)
      if (degree[u] || net[u].value() != 0) return false;
    return true;
  }

}  // namespace deblais::detail
#endif
