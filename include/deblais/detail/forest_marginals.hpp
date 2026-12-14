// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_FOREST_MARGINALS_HPP
#define DEBLAIS_DETAIL_FOREST_MARGINALS_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "dyadic_objective.hpp"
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
  return (unfilled(n, rows, a, total_b, 1) + unfilled(m, cols, b, total_a, -1)) / (total_a.value() * total_b.value());
}

// Eliminate leaves once in either arithmetic representation. A component
// is feasible exactly when its last node has zero remaining demand.
// tolerate(u, v, shipment), if given, may accept a negative shipment from the
// leaf u to v: the arc then ships nothing, and v takes the rest of the leaf as
// if it did, which leaves both u and v off by that shipment.
template <class Sum, class Sources, class Targets, class Sign, class Add, class Emit, class Tolerate>
bool eliminateMarginalForest(std::size_t n, std::size_t m, const Sources& rows, const Targets& cols,
                             std::vector<Sum>& net, Sign sign, Add add, Emit emit, Tolerate tolerate) {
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
      add(shipment, net[u], u < n ? 1 : -1);
      if (sign(shipment) < 0) {
        if (!tolerate(u, v, shipment)) return false;
        shipment = Sum();
      }
      emit(k, shipment);
      add(net[v], net[u], 1);
      net[u] = Sum();
      degree[u] = 0;
      --degree[v];
      incident[v] ^= k;
      u = v;
    }
  }
  for (std::size_t u = 0; u < net.size(); ++u)
    if (degree[u] || sign(net[u]) != 0) return false;
  return true;
}

template <class Sum, class Sources, class Targets, class Sign, class Add, class Emit>
bool eliminateMarginalForest(std::size_t n, std::size_t m, const Sources& rows, const Targets& cols,
                             std::vector<Sum>& net, Sign sign, Add add, Emit emit) {
  return eliminateMarginalForest(n, m, rows, cols, net, sign, add, emit,
                                 [](std::size_t, std::size_t, const Sum&) { return false; });
}

// On a forest, the leaf's marginal uniquely determines its shipment.
// Compute all flows in common numerator units, so a rounded normalization
// factor cannot change the balance of a connected component. Mass getters
// refer to the caller's original values in the order of the supplied nodes.
// emit may see a partial forest when this function returns false.
// slack: a negative shipment is taken as none while all those so taken stay within a few
// roundings of the total mass, and within this share of the mass of each node they touch,
// which they leave off by that much: the forest of an optimal simplex has degenerate arcs,
// which the rounding of the two totals, when they differ in their last digit, may leave at
// -5e-18 of a total of one. The budgets are spent, not granted again to each arc. clipped, if
// given, sums the shipments so taken, as shares of the total mass, for the caller to price
// what they leave.
template <class Sources, class Targets, class SourceMass, class TargetMass, class Emit>
bool normalizedForestFlows(std::size_t n, std::size_t m, const Sources& rows, const Targets& cols, SourceMass a,
                           TargetMass b, bool transposed, Emit emit, long double slack = 0,
                           long double* clipped = nullptr) {
  using Sum = Expansion<long double>;
  Sum total_a, total_b;
  for (std::size_t i = 0; i < n; ++i) total_a.add(a(i));
  for (std::size_t j = 0; j < m; ++j) total_b.add(b(j));
  Sum difference = total_a;
  difference.addScaled(total_b, -1);
  const bool balanced = difference.value() == 0;
  const Sum row_scale = balanced ? Sum(1) : total_b;
  const Sum col_scale = balanced ? Sum(1) : total_a;
  const Sum& denominator = transposed ? col_scale : row_scale;
  std::vector<Sum> net(n + m);
  for (std::size_t i = 0; i < n; ++i) net[i].addScaled(row_scale, a(i));
  for (std::size_t j = 0; j < m; ++j) net[n + j].addScaled(col_scale, -b(j));
  std::vector<long double> left;
  long double total = 0;
  if (slack > 0) {
    left.resize(n + m);
    for (std::size_t u = 0; u < n + m; ++u) left[u] = slack * std::abs(net[u].value());
    for (std::size_t i = 0; i < n; ++i) total += std::abs(net[i].value());
  }
  long double rounding = 8 * std::numeric_limits<double>::epsilon() * total;
  return eliminateMarginalForest(
      n, m, rows, cols, net, [](const Sum& v) { return v.value(); },
      [](Sum& v, const Sum& delta, int sign) { v.addScaled(delta, sign); },
      [&](std::size_t k, const Sum& flow) { emit(k, flow, denominator); },
      [&](std::size_t u, std::size_t v, const Sum& shipment) {
        const long double size = std::abs(shipment.value());
        if (!(slack > 0 && size <= rounding && size <= left[u] && size <= left[v])) return false;
        rounding -= size;
        left[u] -= size;
        left[v] -= size;
        if (clipped) *clipped += size / total;
        return true;
      });
}

template <class Sources, class Targets, class SourceMass, class TargetMass, class Emit>
bool normalizedDyadicForestFlows(std::size_t n, std::size_t m, const Sources& rows, const Targets& cols, SourceMass a,
                                 TargetMass b, bool transposed, Emit emit) {
  DyadicObjective A, B;
  for (std::size_t i = 0; i < n; ++i) A.add(DyadicObjective(a(i)));
  for (std::size_t j = 0; j < m; ++j) B.add(DyadicObjective(b(j)));
  const auto& divisor = transposed ? A : B;
  std::vector<DyadicObjective> net(n + m);
  for (std::size_t i = 0; i < n; ++i) net[i].addProduct(DyadicObjective(a(i)), B);
  for (std::size_t j = 0; j < m; ++j) net[n + j].addProduct(DyadicObjective(b(j)), A, -1);
  return eliminateMarginalForest(
      n, m, rows, cols, net, [](const DyadicObjective& v) { return v.sign(); },
      [](DyadicObjective& v, const DyadicObjective& delta, int sign) { v.add(delta, sign); },
      [&](std::size_t k, const DyadicObjective& flow) { emit(k, flow, divisor); });
}

}  // namespace deblais::detail
#endif
