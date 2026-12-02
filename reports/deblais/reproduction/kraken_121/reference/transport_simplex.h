/* -*- mode: C++; indent-tabs-mode: nil; -*-
 *
 * Primal network simplex specialized for the dense bipartite transport
 * problem (no capacities). Derived from network_simplex_simple.h
 * (Nicolas Bonneel, 2013-2018), itself adapted from network_simplex.h of
 * LEMON, a generic C++ optimization library.
 *
 * Differences with network_simplex_simple.h:
 *  - no per-arc state at all: sources/targets are implied by the arc index
 *    (arc (i,j) = i*n2 + j), non-tree arcs always carry zero flow so there is
 *    no state array, and the flow lives on the tree nodes (flow of the arc
 *    towards the parent). Everything but the cost is O(n1 + n2).
 *  - pricing is done row by row (one source, all targets): contiguous,
 *    gather-free, vectorizable.
 *  - the cost is a policy: dense matrix, float32 filter in front of an exact
 *    cost, or squared Euclidean cost computed on the fly (no O(n1*n2) memory).
 *
 **** Original file Copyright Notice :
 *
 * Copyright (C) 2003-2010
 * Egervary Jeno Kombinatorikus Optimalizalasi Kutatocsoport
 * (Egervary Research Group on Combinatorial Optimization, EGRES).
 *
 * Permission to use, modify and distribute this software is granted
 * provided that this copyright notice appears in all copies. For
 * precise terms see the accompanying LICENSE file.
 *
 * This software is provided "AS IS" with no warranty of any kind,
 * express or implied, and with no claim as to its suitability for any
 * purpose.
 *
 */

#ifndef TRANSPORT_SIMPLEX_H
#define TRANSPORT_SIMPLEX_H

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace ts {

  // ---------------------------------------------------------------------
  // Pricing kernel: min and argmin over j in [0, n) of rc(j).
  // The min is computed chunk by chunk with a SIMD reduction, and the
  // argmin is located afterwards inside the best chunk only.
  // The argmin is only searched when the min is negative.
  // ---------------------------------------------------------------------
  template <typename RC>
  static inline double rowArgmin(int n, int &jbest, RC rc) {
    const int CH = 256;
    double best = std::numeric_limits<double>::max();
    int best_chunk = 0;
    for (int j0 = 0; j0 < n; j0 += CH) {
      const int j1 = std::min(j0 + CH, n);
      double m = std::numeric_limits<double>::max();
#pragma omp simd reduction(min : m)
      for (int j = j0; j < j1; ++j) {
        const double r = rc(j);
        m = r < m ? r : m;
      }
      if (m < best) {
        best = m;
        best_chunk = j0;
      }
    }
    if (!(best < 0)) return best;
    const int j1 = std::min(best_chunk + CH, n);
    double m = std::numeric_limits<double>::max();
    int jb = best_chunk;
    for (int j = best_chunk; j < j1; ++j) {
      const double r = rc(j);
      if (r < m) {
        m = r;
        jb = j;
      }
    }
    jbest = jb;
    return m;
  }

  // ---------------------------------------------------------------------
  // Cost policies.
  //
  //   cost(i, j)                      exact cost of arc (i, j)
  //   maxCost()                       upper bound on the costs
  //   rowCosts(i, buf)                exact costs of row i (may return buf)
  //   rowCostsRange(i, j0, j1, buf)   exact costs of the arcs (i, j0..j1-1) (may return buf)
  //   priceRowExact(i, ui, v, j)      min_j cost(i,j) + ui - v[j], exact cost
  //   priceRow(i, ui, v, j)           same, possibly with an approximate cost
  //   has_filter                      true if priceRow is approximate
  // ---------------------------------------------------------------------

  /// Dense row-major cost matrix, 8 bytes read per arc.
  struct DenseCost {
    static const bool has_filter = false;
    const double *c;
    int n1, n2;
    DenseCost(const double *c_, int n1_, int n2_) : c(c_), n1(n1_), n2(n2_) {}

    double cost(int i, int j) const { return c[(int64_t)i * n2 + j]; }
    double maxCost() const {
      double m = 0;
      const int64_t sz = (int64_t)n1 * n2;
      for (int64_t k = 0; k < sz; ++k) m = c[k] > m ? c[k] : m;
      return m;
    }
    const double *rowCosts(int i, double *) const { return c + (int64_t)i * n2; }
    const double *rowCostsRange(int i, int j0, int, double *) const { return c + (int64_t)i * n2 + j0; }
    double priceRowExact(int i, double ui, const double *v, int &jbest) const {
      const double *row = c + (int64_t)i * n2;
      return rowArgmin(n2, jbest, [=](int j) { return (row[j] + ui) - v[j]; });
    }
    double priceRow(int i, double ui, const double *v, int &jbest) const {
      return priceRowExact(i, ui, v, jbest);
    }
  };

  /// Squared Euclidean cost between two point clouds, computed on the fly:
  /// nothing is read per arc besides the coordinates and the potentials.
  template <int D>
  struct SqEuclideanCost {
    static const bool has_filter = false;
    int n1, n2;
    std::vector<double> xs[D], ys[D];  // structure of arrays

    /// x: n1 points, y: n2 points, both interleaved (x0 y0 x1 y1 ...)
    SqEuclideanCost(const double *x, int n1_, const double *y, int n2_) : n1(n1_), n2(n2_) {
      for (int d = 0; d < D; ++d) {
        xs[d].resize(n1);
        ys[d].resize(n2);
        for (int i = 0; i < n1; ++i) xs[d][i] = x[(size_t)i * D + d];
        for (int j = 0; j < n2; ++j) ys[d][j] = y[(size_t)j * D + d];
      }
    }

    /// Moves the points (same numbers of points), e.g. before ColGenSimplex::rerun()
    void setPoints(const double *x, const double *y) {
      for (int d = 0; d < D; ++d) {
        for (int i = 0; i < n1; ++i) xs[d][i] = x[(size_t)i * D + d];
        for (int j = 0; j < n2; ++j) ys[d][j] = y[(size_t)j * D + d];
      }
    }

    double cost(int i, int j) const {
      double s = 0;
      for (int d = 0; d < D; ++d) {
        const double t = xs[d][i] - ys[d][j];
        s += t * t;
      }
      return s;
    }
    double maxCost() const {
      double s = 0;
      for (int d = 0; d < D; ++d) {
        const double xmin = *std::min_element(xs[d].begin(), xs[d].end());
        const double xmax = *std::max_element(xs[d].begin(), xs[d].end());
        const double ymin = *std::min_element(ys[d].begin(), ys[d].end());
        const double ymax = *std::max_element(ys[d].begin(), ys[d].end());
        const double t = std::max(std::abs(xmax - ymin), std::abs(ymax - xmin));
        s += t * t;
      }
      return s;
    }
    const double *rowCosts(int i, double *buf) const {
      double xi[D];
      const double *yp[D];
      for (int d = 0; d < D; ++d) {
        xi[d] = xs[d][i];
        yp[d] = ys[d].data();
      }
#pragma omp simd
      for (int j = 0; j < n2; ++j) {
        double s = 0;
        for (int d = 0; d < D; ++d) {
          const double t = xi[d] - yp[d][j];
          s += t * t;
        }
        buf[j] = s;
      }
      return buf;
    }
    /// Exact costs of the arcs (i, j0..j1-1), written to buf[0..j1-j0-1]
    const double *rowCostsRange(int i, int j0, int j1, double *buf) const {
      double xi[D];
      const double *yp[D];
      for (int d = 0; d < D; ++d) {
        xi[d] = xs[d][i];
        yp[d] = ys[d].data() + j0;
      }
      const int len = j1 - j0;
#pragma omp simd
      for (int j = 0; j < len; ++j) {
        double s = 0;
        for (int d = 0; d < D; ++d) {
          const double t = xi[d] - yp[d][j];
          s += t * t;
        }
        buf[j] = s;
      }
      return buf;
    }
    double priceRowExact(int i, double ui, const double *v, int &jbest) const {
      double xi[D];
      const double *yp[D];
      for (int d = 0; d < D; ++d) {
        xi[d] = xs[d][i];
        yp[d] = ys[d].data();
      }
      return rowArgmin(n2, jbest, [=](int j) {
        double s = 0;
        for (int d = 0; d < D; ++d) {
          const double t = xi[d] - yp[d][j];
          s += t * t;
        }
        return (s + ui) - v[j];
      });
    }
    double priceRow(int i, double ui, const double *v, int &jbest) const {
      return priceRowExact(i, ui, v, jbest);
    }
  };

  /// float32 copy of an exact cost, used as a pricing filter (4 bytes read
  /// per arc, arithmetic still done in double). Every candidate is checked
  /// against the exact cost, and optimality is proven with the exact cost.
  template <typename Exact>
  struct FloatFilterCost {
    static const bool has_filter = true;
    const Exact &ex;
    int n1, n2;
    std::vector<float> cf;

    FloatFilterCost(const Exact &ex_) : ex(ex_), n1(ex_.n1), n2(ex_.n2), cf((size_t)ex_.n1 * ex_.n2) {
      std::vector<double> buf(n2);
      for (int i = 0; i < n1; ++i) {
        const double *row = ex.rowCosts(i, buf.data());
        float *out = cf.data() + (size_t)i * n2;
        for (int j = 0; j < n2; ++j) out[j] = (float)row[j];
      }
    }
    double cost(int i, int j) const { return ex.cost(i, j); }
    double maxCost() const { return ex.maxCost(); }
    const double *rowCosts(int i, double *buf) const { return ex.rowCosts(i, buf); }
    const double *rowCostsRange(int i, int j0, int j1, double *buf) const { return ex.rowCostsRange(i, j0, j1, buf); }
    double priceRowExact(int i, double ui, const double *v, int &jbest) const {
      return ex.priceRowExact(i, ui, v, jbest);
    }
    double priceRow(int i, double ui, const double *v, int &jbest) const {
      const float *row = cf.data() + (size_t)i * n2;
      return rowArgmin(n2, jbest, [=](int j) { return ((double)row[j] + ui) - v[j]; });
    }
  };

  // ---------------------------------------------------------------------
  // The solver.
  //
  // Nodes: sources 0..n1-1, targets n1..n1+n2-1, artificial root n1+n2.
  // Arcs:  (i, j) -> i*n2 + j            real arcs, source i to target j
  //        m + u                         artificial/slack arc of node u
  //        m + n + u                     second artificial arc of node u
  // Reduced cost of (i, j): cost(i,j) + pi[i] - pi[n1+j].
  // ---------------------------------------------------------------------
  template <typename CostPolicy>
  class TransportSimplex {
  public:
    enum Status { INFEASIBLE, OPTIMAL, UNBOUNDED };

    struct Stats {
      size_t pivots = 0;           ///< pivots of the main loop
      size_t initial_pivots = 0;   ///< heuristic initial pivots
      size_t rows_scanned = 0;     ///< rows priced with the vector kernel
      size_t rescans = 0;          ///< rows priced again with a masked column
      size_t fallback_scans = 0;   ///< rows priced again by the scalar scan
      size_t filter_rejects = 0;   ///< filter candidates refused by the exact check
      size_t exact_phase_pivots = 0;  ///< pivots done after the filter ran dry
      size_t refinements = 0;         ///< potentials rebuilt from the tree
      size_t refinement_pivots = 0;   ///< pivots found after such a rebuild
      double t_init = 0, t_initial_pivots = 0, t_price = 0, t_tree = 0;
      double max_artificial_flow = 0;
    };

    /// \param cost the cost policy (kept by reference)
    TransportSimplex(const CostPolicy &cost, int n1, int n2)
      : _cost(cost), _n1(n1), _n2(n2), _n(n1 + n2), _root(n1 + n2), _m((int64_t)n1 * n2),
        MAX(std::numeric_limits<double>::max()) {
      const int all = _n + 1;
      _supply.assign(all, 0);
      _pi.resize(all);
      _nflow.resize(all);
      _parent.resize(all);
      _pred.resize(all);
      _thread.resize(all);
      _rev_thread.resize(all);
      _succ_num.resize(all);
      _last_succ.resize(all);
      _forward.resize(all);
    }

    /// Supplies of the n1 sources and of the n2 targets. Same convention as
    /// NetworkSimplexSimple: a demand is a negative supply.
    void supply(const double *s1, const double *s2) {
      for (int i = 0; i < _n1; ++i) _supply[i] = s1[i];
      for (int j = 0; j < _n2; ++j) _supply[_n1 + j] = s2[j];
    }

    Status run() {
      typedef std::chrono::steady_clock clk;
      _stats = Stats();
      clk::time_point t0 = clk::now();
      if (!init()) return INFEASIBLE;
      clk::time_point t1 = clk::now();
      _stats.t_init = sec(t0, t1);
      if (!initialPivots()) return UNBOUNDED;
      clk::time_point t2 = clk::now();
      _stats.t_initial_pivots = sec(t1, t2);

      const int nblocks = _n1 + (_slack_sign != 0 ? 1 : 0);
      int next_block = 0;
      bool filter = CostPolicy::has_filter;
      bool dirty = true;
      while (true) {
        clk::time_point p0 = clk::now();
        bool found = false;
        for (int k = 0; k < nblocks && !found; ++k) {
          const int b = next_block;
          if (++next_block == nblocks) next_block = 0;
          found = b < _n1 ? priceRow(b, filter) : priceSlack();
        }
        clk::time_point p1 = clk::now();
        _stats.t_price += sec(p0, p1);
        if (!found) {
          if (filter) {
            filter = false;  // the filter ran dry: prove optimality with the exact cost
            continue;
          }
          // The potentials were updated incrementally while they were at the
          // scale of the artificial cost: rebuild them from the tree and
          // price again, until a full pass on clean potentials finds nothing.
          if (!dirty || _stats.refinements == 20) break;
          recomputePotentials();
          ++_stats.refinements;
          dirty = false;
          continue;
        }
        dirty = true;
        ++_stats.pivots;
        if (_stats.refinements) ++_stats.refinement_pivots;
        if (!filter && CostPolicy::has_filter) ++_stats.exact_phase_pivots;
        if (!pivot()) return UNBOUNDED;
        _stats.t_tree += sec(p1, clk::now());
      }

      // Feasibility: no flow may remain on the costly artificial arcs
      double total = 0, residual = 0;
      for (int u = 0; u < _n; ++u) {
        total += std::abs(_supply[u]);
        if (_pred[u] >= _priced_end && _nflow[u] > residual) residual = _nflow[u];
      }
      _stats.max_artificial_flow = residual;
      if (residual > 1e-9 * total) return INFEASIBLE;

      // Shift potentials to meet the requirements of the GEQ optimality conditions
      if (_slack_sign == 0) {
        double max_pot = -MAX;
        for (int u = 0; u < _n; ++u) max_pot = _pi[u] > max_pot ? _pi[u] : max_pot;
        if (max_pot > 0)
          for (int u = 0; u < _n; ++u) _pi[u] -= max_pot;
      }
      return OPTIMAL;
    }

    /// Total cost of the transport plan
    double totalCost() const {
      double c = 0;
      for (int u = 0; u < _n; ++u)
        if (_pred[u] < _m) c += _nflow[u] * _cost.cost((int)(_pred[u] / _n2), (int)(_pred[u] % _n2));
      return c;
    }

    /// Calls f(i, j, amount) for every arc carrying flow (at most n1+n2-1 arcs)
    template <typename F>
    void forEachFlow(F f) const {
      for (int u = 0; u < _n; ++u)
        if (_pred[u] < _m && _nflow[u] != 0) f((int)(_pred[u] / _n2), (int)(_pred[u] % _n2), _nflow[u]);
    }

    /// Dual value of source i / target j
    double potentialSource(int i) const { return _pi[i]; }
    double potentialTarget(int j) const { return _pi[_n1 + j]; }

    const Stats &stats() const { return _stats; }

  private:
    const CostPolicy &_cost;
    const int _n1, _n2, _n, _root;
    const int64_t _m;
    const double MAX;

    std::vector<double> _supply, _pi, _nflow;
    std::vector<int> _parent, _thread, _rev_thread, _succ_num, _last_succ, _dirty_revs;
    std::vector<int64_t> _pred;
    std::vector<char> _forward;

    double _sum_supply, _art_cost;
    int _slack_sign;       // 0: no slack arcs, +1: u->root (rc = pi[u]), -1: root->u (rc = -pi[u])
    int64_t _priced_end;   // arcs >= _priced_end are costly artificial arcs

    // Current pivot
    int64_t in_arc;
    int in_s, in_t;
    double in_c, in_flow, delta;
    int join, u_in, v_in, u_out, v_out;

    Stats _stats;

    static double sec(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
      return std::chrono::duration<double>(b - a).count();
    }

    bool init() {
      if (_n == 0) return false;
      _sum_supply = 0;
      for (int u = 0; u < _n; ++u) _sum_supply += _supply[u];

      const double ART_COST = (_cost.maxCost() + 1) * _n;
      _art_cost = ART_COST;

      _parent[_root] = -1;
      _pred[_root] = -1;
      _thread[_root] = 0;
      _rev_thread[0] = _root;
      _succ_num[_root] = _n + 1;
      _last_succ[_root] = _root - 1;
      _supply[_root] = -_sum_supply;
      _pi[_root] = 0;
      _nflow[_root] = 0;

      for (int u = 0; u < _n; ++u) {
        _parent[u] = _root;
        _thread[u] = u + 1;
        _rev_thread[u + 1] = u;
        _succ_num[u] = 1;
        _last_succ[u] = u;
      }

      const int64_t e0 = _m, f0 = _m + _n;
      if (_sum_supply == 0) {
        // EQ supply constraints: artificial arcs only
        _slack_sign = 0;
        _priced_end = _m;
        for (int u = 0; u < _n; ++u) {
          _pred[u] = e0 + u;
          if (_supply[u] >= 0) {
            _forward[u] = true;
            _pi[u] = 0;
            _nflow[u] = _supply[u];
          } else {
            _forward[u] = false;
            _pi[u] = ART_COST;
            _nflow[u] = -_supply[u];
          }
        }
      } else if (_sum_supply > 0) {
        // LEQ supply constraints: zero-cost slack arc u->root for every node
        _slack_sign = 1;
        _priced_end = _m + _n;
        for (int u = 0; u < _n; ++u) {
          if (_supply[u] >= 0) {
            _forward[u] = true;
            _pi[u] = 0;
            _pred[u] = e0 + u;
            _nflow[u] = _supply[u];
          } else {
            _forward[u] = false;
            _pi[u] = ART_COST;
            _pred[u] = f0 + u;
            _nflow[u] = -_supply[u];
          }
        }
      } else {
        // GEQ supply constraints: zero-cost slack arc root->u for every node
        _slack_sign = -1;
        _priced_end = _m + _n;
        for (int u = 0; u < _n; ++u) {
          if (_supply[u] <= 0) {
            _forward[u] = false;
            _pi[u] = 0;
            _pred[u] = e0 + u;
            _nflow[u] = -_supply[u];
          } else {
            _forward[u] = true;
            _pi[u] = -ART_COST;
            _pred[u] = f0 + u;
            _nflow[u] = _supply[u];
          }
        }
      }
      return true;
    }

    void setEnteringArc(int i, int j, double c) {
      in_arc = (int64_t)i * _n2 + j;
      in_s = i;
      in_t = _n1 + j;
      in_c = c;
    }

    bool isTreeArc(int i, int j) const {
      const int64_t e = (int64_t)i * _n2 + j;
      return _pred[i] == e || _pred[_n1 + j] == e;
    }

    // Entering test of the original code: relative tolerance on the reduced cost
    static bool eligible(double rc, double c, double ps, double pt) {
      double a = std::abs(ps) > std::abs(pt) ? std::abs(ps) : std::abs(pt);
      a = a > std::abs(c) ? a : std::abs(c);
      return rc < -std::numeric_limits<double>::epsilon() * a;
    }

    // Price the arcs of source i. Returns true if an entering arc was found.
    bool priceRow(int i, bool filter) {
      const double eps = std::numeric_limits<double>::epsilon();
      const double ui = _pi[i];
      double *v = _pi.data() + _n1;
      int j = 0;
      ++_stats.rows_scanned;
      double mn = filter ? _cost.priceRow(i, ui, v, j) : _cost.priceRowExact(i, ui, v, j);

      // The best arc of the row can be a tree arc whose reduced cost is not
      // exactly zero (rounding drift of the potentials), or miss the
      // tolerance. Such a column is masked (potential = -MAX gives a huge
      // reduced cost) and the row is priced again with the vector kernel.
      const int MAX_MASKED = 8;
      int masked_j[MAX_MASKED];
      double masked_v[MAX_MASKED];
      int nmasked = 0;
      bool found = false, give_up = false;
      // every arc of the row needs rc < -eps*max(|ui|, ...) to be eligible
      while (mn < -eps * std::abs(ui)) {
        const double c = _cost.cost(i, j);
        const double rc = (c + ui) - v[j];
        if (eligible(rc, c, ui, v[j]) && !isTreeArc(i, j)) {
          setEnteringArc(i, j, c);
          found = true;
          break;
        }
        if (filter) {
          ++_stats.filter_rejects;
          break;
        }
        if (nmasked == MAX_MASKED) {
          give_up = true;
          break;
        }
        masked_j[nmasked] = j;
        masked_v[nmasked] = v[j];
        ++nmasked;
        v[j] = -MAX;
        ++_stats.rescans;
        mn = _cost.priceRowExact(i, ui, v, j);
      }
      for (int k = 0; k < nmasked; ++k) v[masked_j[k]] = masked_v[k];
      if (!give_up) return found;

      // Last resort: scalar scan with exclusion
      ++_stats.fallback_scans;
      double best = 0, best_c = 0;
      int bj = -1;
      for (int jj = 0; jj < _n2; ++jj) {
        const double cc = _cost.cost(i, jj);
        const double r = (cc + ui) - v[jj];
        if (r < best && eligible(r, cc, ui, v[jj]) && !isTreeArc(i, jj)) {
          best = r;
          best_c = cc;
          bj = jj;
        }
      }
      if (bj < 0) return false;
      setEnteringArc(i, bj, best_c);
      return true;
    }

    // Price the zero-cost slack arcs between the nodes and the root
    bool priceSlack() {
      double best = 0;
      int bu = -1;
      const int64_t e0 = _m;
      for (int u = 0; u < _n; ++u) {
        const double rc = _slack_sign * _pi[u];
        if (rc < best && _pred[u] != e0 + u) {
          best = rc;
          bu = u;
        }
      }
      if (bu < 0) return false;
      in_arc = e0 + bu;
      in_c = 0;
      if (_slack_sign > 0) {
        in_s = bu;
        in_t = _root;
      } else {
        in_s = _root;
        in_t = bu;
      }
      return true;
    }

    // One simplex pivot on the entering arc. Returns false if unbounded.
    bool pivot() {
      findJoinNode();
      const bool change = findLeavingArc();
      if (delta >= MAX) return false;
      changeFlow();
      if (change) {
        updateTreeStructure();
        updatePotential();
      }
      return true;
    }

    void findJoinNode() {
      int u = in_s, v = in_t;
      while (u != v) {
        if (_succ_num[u] < _succ_num[v]) u = _parent[u];
        else v = _parent[v];
      }
      join = u;
    }

    // Find the leaving arc of the cycle (the entering arc is at its lower bound)
    bool findLeavingArc() {
      const int first = in_s, second = in_t;
      delta = MAX;
      int result = 0;
      double d;
      for (int u = first; u != join; u = _parent[u]) {
        d = _forward[u] ? _nflow[u] : MAX;
        if (d < delta) {
          delta = d;
          u_out = u;
          result = 1;
        }
      }
      for (int u = second; u != join; u = _parent[u]) {
        d = _forward[u] ? MAX : _nflow[u];
        if (d <= delta) {
          delta = d;
          u_out = u;
          result = 2;
        }
      }
      if (result == 1) {
        u_in = first;
        v_in = second;
      } else {
        u_in = second;
        v_in = first;
      }
      return result != 0;
    }

    // Augment along the cycle
    void changeFlow() {
      in_flow = delta;
      if (delta > 0) {
        const double val = delta;
        for (int u = in_s; u != join; u = _parent[u]) _nflow[u] += _forward[u] ? -val : val;
        for (int u = in_t; u != join; u = _parent[u]) _nflow[u] += _forward[u] ? val : -val;
      }
    }

    void updateTreeStructure() {
      const int old_rev_thread = _rev_thread[u_out];
      const int old_succ_num = _succ_num[u_out];
      const int old_last_succ = _last_succ[u_out];
      v_out = _parent[u_out];

      if (u_in == u_out) {
        _parent[u_in] = v_in;
        _pred[u_in] = in_arc;
        _nflow[u_in] = in_flow;
        _forward[u_in] = (u_in == in_s);

        if (_thread[v_in] != u_out) {
          int after = _thread[old_last_succ];
          _thread[old_rev_thread] = after;
          _rev_thread[after] = old_rev_thread;
          after = _thread[v_in];
          _thread[v_in] = u_out;
          _rev_thread[u_out] = v_in;
          _thread[old_last_succ] = after;
          _rev_thread[after] = old_last_succ;
        }
      } else {
        // Handle the case when old_rev_thread equals to v_in
        // (it also means that join and v_out coincide)
        const int thread_continue = old_rev_thread == v_in ? _thread[old_last_succ] : _thread[v_in];

        // Update _thread and _parent along the stem nodes (i.e. the nodes
        // between u_in and u_out, whose parent have to be changed)
        int stem = u_in;              // the current stem node
        int par_stem = v_in;          // the new parent of stem
        int next_stem;                // the next stem node
        int last = _last_succ[u_in];  // the last successor of stem
        int before, after = _thread[last];
        _thread[v_in] = u_in;
        _dirty_revs.clear();
        _dirty_revs.push_back(v_in);
        while (stem != u_out) {
          // Insert the next stem node into the thread list
          next_stem = _parent[stem];
          _thread[last] = next_stem;
          _dirty_revs.push_back(last);

          // Remove the subtree of stem from the thread list
          before = _rev_thread[stem];
          _thread[before] = after;
          _rev_thread[after] = before;

          // Change the parent node and shift stem nodes
          _parent[stem] = par_stem;
          par_stem = stem;
          stem = next_stem;

          // Update last and after
          last = _last_succ[stem] == _last_succ[par_stem] ? _rev_thread[par_stem] : _last_succ[stem];
          after = _thread[last];
        }
        _parent[u_out] = par_stem;
        _thread[last] = thread_continue;
        _rev_thread[thread_continue] = last;
        _last_succ[u_out] = last;

        // Remove the subtree of u_out from the thread list except for
        // the case when old_rev_thread equals to v_in
        if (old_rev_thread != v_in) {
          _thread[old_rev_thread] = after;
          _rev_thread[after] = old_rev_thread;
        }

        // Update _rev_thread using the new _thread values
        for (int i = 0; i != int(_dirty_revs.size()); ++i) {
          const int u = _dirty_revs[i];
          _rev_thread[_thread[u]] = u;
        }

        // Update _pred, _nflow, _forward, _last_succ and _succ_num for the
        // stem nodes from u_out to u_in
        int tmp_sc = 0, tmp_ls = _last_succ[u_out];
        for (int u = u_out, p = _parent[u]; u != u_in; u = p, p = _parent[u]) {
          _pred[u] = _pred[p];
          _nflow[u] = _nflow[p];
          _forward[u] = !_forward[p];
          tmp_sc += _succ_num[u] - _succ_num[p];
          _succ_num[u] = tmp_sc;
          _last_succ[p] = tmp_ls;
        }
        _pred[u_in] = in_arc;
        _nflow[u_in] = in_flow;
        _forward[u_in] = (u_in == in_s);
        _succ_num[u_in] = old_succ_num;
      }

      // Update _last_succ from v_in towards the root
      const int up_limit_out = _last_succ[join] == v_in ? join : -1;
      const int last_succ_out = _last_succ[u_out];
      for (int u = v_in; u != -1 && _last_succ[u] == v_in; u = _parent[u]) {
        _last_succ[u] = last_succ_out;
      }

      // Update _last_succ from v_out towards the root
      if (join != old_rev_thread && v_in != old_rev_thread) {
        for (int u = v_out; u != up_limit_out && _last_succ[u] == old_last_succ; u = _parent[u]) {
          _last_succ[u] = old_rev_thread;
        }
      } else if (last_succ_out != old_last_succ) {
        for (int u = v_out; u != up_limit_out && _last_succ[u] == old_last_succ; u = _parent[u]) {
          _last_succ[u] = last_succ_out;
        }
      }

      // Update _succ_num from v_in to join
      for (int u = v_in; u != join; u = _parent[u]) _succ_num[u] += old_succ_num;
      // Update _succ_num from v_out to join
      for (int u = v_out; u != join; u = _parent[u]) _succ_num[u] -= old_succ_num;
    }

    void updatePotential() {
      const double sigma = _pi[v_in] - _pi[u_in] - (_forward[u_in] ? in_c : -in_c);
      const int end = _thread[_last_succ[u_in]];
      for (int u = u_in; u != end; u = _thread[u]) _pi[u] += sigma;
    }

    // Rebuild the potentials from the tree (reduced cost of a tree arc = 0),
    // in thread order so that a parent is always set before its children.
    void recomputePotentials() {
      for (int u = _thread[_root]; u != _root; u = _thread[u]) {
        const int64_t e = _pred[u];
        const double c = e < _m ? _cost.cost((int)(e / _n2), (int)(e % _n2)) : (e < _priced_end ? 0 : _art_cost);
        _pi[u] = _forward[u] ? _pi[_parent[u]] - c : _pi[_parent[u]] + c;
      }
    }

    // Heuristic initial pivots: cheapest arc of each demand (or supply) node
    bool initialPivots() {
      double total = 0;
      for (int u = 0; u < _n; ++u)
        if (_supply[u] > 0) total += _supply[u];
      if (_sum_supply > 0) total -= _sum_supply;
      if (total <= 0) return true;

      std::vector<double> buf(_n2);
      std::vector<int> arc_i, arc_j;
      if (_sum_supply >= 0) {
        // Cheapest incoming arc of every demand node (column minima)
        std::vector<double> col_min(_n2, MAX);
        std::vector<int> col_arg(_n2, -1);
        double *cm = col_min.data();
        int *ca = col_arg.data();
        for (int i = 0; i < _n1; ++i) {
          const double *row = _cost.rowCosts(i, buf.data());
          for (int j = 0; j < _n2; ++j) {
            if (row[j] < cm[j]) {
              cm[j] = row[j];
              ca[j] = i;
            }
          }
        }
        for (int j = 0; j < _n2; ++j) {
          if (_supply[_n1 + j] < 0 && ca[j] >= 0) {
            arc_i.push_back(ca[j]);
            arc_j.push_back(j);
          }
        }
      } else {
        // Cheapest outgoing arc of every supply node (row minima)
        for (int i = 0; i < _n1; ++i) {
          if (!(_supply[i] > 0)) continue;
          const double *row = _cost.rowCosts(i, buf.data());
          int bj = 0;
          for (int j = 1; j < _n2; ++j)
            if (row[j] < row[bj]) bj = j;
          arc_i.push_back(i);
          arc_j.push_back(bj);
        }
      }

      for (size_t k = 0; k < arc_i.size(); ++k) {
        const int i = arc_i[k], j = arc_j[k];
        const double c = _cost.cost(i, j);
        if ((c + _pi[i]) - _pi[_n1 + j] >= 0 || isTreeArc(i, j)) continue;
        setEnteringArc(i, j, c);
        ++_stats.initial_pivots;
        if (!pivot()) return false;
      }
      return true;
    }
  };

}  // namespace ts

#endif  // TRANSPORT_SIMPLEX_H
