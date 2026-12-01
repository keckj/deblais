// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_RANGE_TRANSPORT_HPP
#define DEBLAIS_DETAIL_RANGE_TRANSPORT_HPP

#include <numeric>
#include <tuple>

#include "../options.hpp"
#include "forest_marginals.hpp"
#include "parallel.hpp"
#include "small_power_pricing.hpp"

namespace deblais::detail {

  // A last resort when the ordinary simplex has found no finite physical
  // objective. A very small shipment can afford a unit price above DBL_MAX.
  // Keep the exponent of each price separately and never divide all prices
  // by a single reference. Only the significands are approximate: the
  // original objective and certificate still decide acceptance.
  inline DyadicObjective rangeUnitPrice(const double* x, const double* y, int dim, double p) {
    const long double radius = transportLogRadius(x, y, dim);
    if (!std::isfinite(radius)) return DyadicObjective();
    const long double log_price = sensitivePower(p) && std::abs(radius) < 0.25L
        ? dyadicNearUnitLog(x, y, dim, p) / std::log(2.L) : p * radius;
    // Above this exponent even the least positive binary64 shipment would
    // overflow. Below its negative even the largest total mass contributes
    // less than half a subnormal. Leave another bit clear on each side.
    constexpr int limit = std::numeric_limits<double>::max_exponent -
        (std::numeric_limits<double>::min_exponent - std::numeric_limits<double>::digits) + 2;
    if (log_price >= limit) return DyadicObjective(1).shifted(limit);
    if (log_price <= -limit) return DyadicObjective();
    const int exponent = (int)std::floor(log_price);
    return DyadicObjective((double)std::exp2(log_price - exponent)).shifted(exponent);
  }

  // Original costs, exact cut masses, and Bland's rule. The
  // (n+m-1)-edge basis supports streamed pricing even on a dense problem.
  template <class SourceMass, class TargetMass, class Emit>
  bool rangeTransportForest(const std::vector<double>& x, int n, const std::vector<double>& y, int m, int dim,
                            double p, SourceMass a, TargetMass b, const std::vector<int>& rows, const std::vector<int>& cols,
                            Stats& stats, const std::atomic<bool>* stop, Emit emit,
                            SmallPowerDual* small_dual = nullptr) {
    DyadicObjective A, B;
    for (int i = 0; i < n; ++i) A.add(DyadicObjective(a(i)));
    for (int j = 0; j < m; ++j) B.add(DyadicObjective(b(j)));
    std::vector<DyadicObjective> supply(n), demand(m);
    for (int i = 0; i < n; ++i) supply[i].addProduct(DyadicObjective(a(i)), B);
    for (int j = 0; j < m; ++j) demand[j].addProduct(DyadicObjective(b(j)), A);
    const bool small = smallPower(p);
    const auto point = [dim](const std::vector<double>& cloud, int i) { return &cloud[(std::size_t)i * dim]; };
    const auto price = [&](int i, int j) {
      return small ? smallPowerUnitPrice(point(x, i), point(y, j), dim, p) :
                     rangeUnitPrice(point(x, i), point(y, j), dim, p);
    };
    struct Edge { int i, j; DyadicObjective flow, cost; };
    std::vector<Edge> basis;
    const int count = n + m;
    std::vector<DyadicObjective> net = supply;
    for (const auto& w : demand) {
      net.emplace_back();
      net.back().add(w, -1);
    }
    const bool warm = eliminateMarginalForest(n, m, rows, cols, net,
        [](const DyadicObjective& f) { return f.sign(); },
        [](DyadicObjective& f, const DyadicObjective& change, int sign) { f.add(change, sign); },
        [&](std::size_t k, const DyadicObjective& f) {
          basis.push_back({rows[k], cols[k], f, price(rows[k], cols[k])});
        });
    if (warm) {
      // Retain every feasible shipment. Connect forest components with zero
      // arcs so that repricing can exchange flow between them.
      std::vector<int> component(count);
      std::iota(component.begin(), component.end(), 0);
      const auto root = [&](int u) {
        while (component[u] != u) {
          component[u] = component[component[u]];
          u = component[u];
        }
        return u;
      };
      for (const auto& e : basis) component[root(e.i)] = root(n + e.j);
      for (int j = 0; j < m; ++j) {
        const int c = root(n + j), r = root(0);
        if (c == r) continue;
        component[c] = r;
        basis.push_back({0, j, DyadicObjective(), price(0, j)});
      }
    } else {
      basis.clear();
      for (int i = 0, j = 0; i < n && j < m;) {
        const bool exhaust_row = supply[i].compare(demand[j]) <= 0;
        const auto flow = exhaust_row ? supply[i] : demand[j];
        basis.push_back({i, j, flow, price(i, j)});
        supply[i].add(flow, -1);
        demand[j].add(flow, -1);
        // Keep a zero basic edge at a simultaneous exhaustion until the tree
        // has connected every row and column.
        if ((exhaust_row && i < n - 1) || j == m - 1) ++i;
        else ++j;
      }
    }
    // Each log radius is at most 760 in magnitude. Account for the
    // rounded norm, logarithm and expm1, and for all prices on the cycle.
    DyadicObjective guard;
    if (small) guard.addProduct(DyadicObjective(p), DyadicObjective((dim + 1.) * count * 0x1p-39));
    for (;;) {
      if (stopRequested(stop)) return false;
      std::vector<std::vector<int>> incident(count);
      for (int e = 0; e < (int)basis.size(); ++e) {
        incident[basis[e].i].push_back(e);
        incident[n + basis[e].j].push_back(e);
      }
      std::vector<int> parent(count, -1), edge(count), depth(count), order{0};
      std::vector<DyadicObjective> dual(count);
      parent[0] = 0;
      for (std::size_t k = 0; k < order.size(); ++k) {
        const int u = order[k];
        for (int e : incident[u]) {
          const int v = u < n ? n + basis[e].j : basis[e].i;
          if (parent[v] >= 0) continue;
          parent[v] = u;
          depth[v] = depth[u] + 1;
          edge[v] = e;
          dual[v] = basis[e].cost;
          dual[v].add(dual[u], -1);
          order.push_back(v);
        }
      }
      bool uncertain = false;
      int row = -1, col = -1;
      DyadicObjective entering;
      for (int i = 0; i < n && row < 0; ++i) {
        if (stopRequested(stop)) return false;
        for (int j = 0; j < m; ++j) {
          if (parent[i] == n + j || parent[n + j] == i) continue;
          auto cost = price(i, j);
          auto reduced = cost;
          reduced.add(dual[i], -1);
          reduced.add(dual[n + j], -1);
          int sign = reduced.sign();
          if (small && reduced.compare(guard) <= 0) {
            auto high = reduced;
            high.add(guard);
            if (high.sign() >= 0) {
              SmallPowerCycle cycle;
              cycle.add(point(x, i), point(y, j), dim, 1);
              int s = i, t = n + j;
              while (s != t) {
                const bool forward = depth[s] > depth[t];
                int& u = forward ? s : t;
                const auto& arc = basis[edge[u]];
                cycle.add(point(x, arc.i), point(y, arc.j), dim, (u < n) == forward ? -1 : 1);
                u = parent[u];
              }
              sign = cycle.sign(p);
              uncertain |= sign == 2;
            }
          }
          if (sign < 0) {
            row = i;
            col = j;
            entering = std::move(cost);
            break;
          }
        }
      }
      // Stats::passes counts complete scans. Bland can choose an entering
      // arc before the scan is complete, including on an interrupted solve.
      if (row < 0 || (row == n - 1 && col == m - 1)) ++stats.passes;
      if (row < 0) {
        if (small_dual) {
          small_dual->resolved = !uncertain;
          small_dual->source.resize(n);
          small_dual->target.resize(m);
          const DyadicObjective one(1);
          for (int i = 0; i < n; ++i) small_dual->source[i] = -roundedDyadicRatio(dual[i], one);
          for (int j = 0; j < m; ++j) small_dual->target[j] = roundedDyadicRatio(dual[n + j], one);
        }
        break;
      }
      int leave = -1;
      std::vector<std::pair<int, int>> path;
      const auto climb = [&](int u, bool forward) {
        const int e = edge[u];
        const bool subtract = (u < n) == forward;
        path.emplace_back(e, subtract ? -1 : 1);
        if (subtract) {
          const auto& arc = basis[e];
          const int cmp = leave < 0 ? -1 : arc.flow.compare(basis[leave].flow);
          if (cmp < 0 || (cmp == 0 && std::tie(arc.i, arc.j) < std::tie(basis[leave].i, basis[leave].j))) leave = e;
        }
        return parent[u];
      };
      int s = row, t = n + col;
      while (s != t) {
        if (depth[s] > depth[t]) s = climb(s, true);
        else t = climb(t, false);
      }
      const auto step = basis[leave].flow;
      for (auto [e, sign] : path) basis[e].flow.add(step, sign);
      basis[leave] = {row, col, step, std::move(entering)};
      ++stats.pivots;
    }
    for (const auto& arc : basis)
      if (arc.flow.sign() > 0) emit(arc.i, arc.j);
    return true;
  }
}  // namespace deblais::detail
#endif
