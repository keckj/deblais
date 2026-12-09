// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Multiscale warm start of PoolSimplex for point clouds.
//
// The points must be sorted along a space filling curve (Hilbert): a cluster
// is then a group of consecutive points. The clusters (centroid, total mass)
// define a coarse transport problem, solved first (recursively). Its optimal
// plan is turned into a feasible basis of the fine problem: the coarse arcs
// are taken in a leaf elimination order of the coarse plan (a forest), and
// for each coarse arc (A, B) the fine arcs between the points of A and of B
// ship greedily. When a coarse arc is processed one of its ends is a leaf, so
// the greedy ships exactly the coarse flow, and the fine flow is feasible
// (up to rounding, left on artificial arcs that the simplex removes).
//
// Domain decomposition sweeps (MultiscaleOptions::sweeps > 0): before the
// global simplex of a level, the refined plan is improved by sweeps of
// independent local problems. The sources are split into the cells of a grid,
// each cell keeps the mass it currently sends to every target, and the
// transport between the cell and "its" targets is solved exactly. The cells
// of a sweep share no source and each one owns its share of the target
// masses: the local problems are independent and run in parallel. Two
// staggered grids alternate. The union of the local bases can contain cycles;
// they are cancelled (never increasing the cost) to get a forest, handed to
// the global simplex in a leaf elimination order. The global simplex and its
// full pricing passes keep the optimality certificate: the sweeps only have
// to be fast, not to converge.
#ifndef DEBLAIS_DETAIL_MULTISCALE_HPP
#define DEBLAIS_DETAIL_MULTISCALE_HPP

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>
#include "parallel.hpp"

#include "auction.hpp"
#include "cost.hpp"
#include "pool_simplex.hpp"
#include "pricing.hpp"

namespace deblais::detail {

  struct MultiscaleOptions {
    // Assignment problems (n1 == n2, equal masses), in any dimension: the
    // levels and the local problems of the sweeps are solved by an auction
    // (auction.hpp) instead of the simplex, which only runs at the end, from a
    // starting tree made of the assignment and of the tight arcs of the auction.
    bool auction = true;
    /// Cells of the sweeps with equal numbers of sources along each axis (quantiles) instead of
    /// a regular grid of their box: for clouds that crowd a small part of it.
    bool even_cells = false;
    double p = 2;  ///< exponent of the cost |x - y|^p, see the transforms of cost.hpp
    double auc_e0 = 3e-2, auc_e1 = 1e-3, auc_theta = 6;  // first and last eps and their ratio, eps in units of h^p (h: mean spacing of the points)
    double auc_thr = 4;                                  // first pools of the auction, in units of h^p
    int auc_min = 2000;                                  // levels with at least this many sources
    int auc_local = 64;                                  // local problems with at least this many sources (0: none)
    // The auction is turned off once auc_aborts auctions were given up and
    // the given up ones exceed auc_rate times max(auctions started,
    // auc_grace) (auc_aborts = 0: never off). A few price wars early on are
    // common, and turning the auction off for them cost up to 4x on 500 000
    // points concentrated against uniform; a solve where most auctions fail
    // still turns it off.
    int auc_aborts = 3;
    double auc_rate = 0.05;
    int auc_grace = 400;
    // AuctionOptions::fr_first and fr_stage of every auction (Options::reverse_bids)
    double auc_fr_first = 48, auc_fr_stage = 0;
    int level_cap = 48;  // arcs per pool of the auction of a whole level (AuctionOptions::cap): fewer rescans when the prices climb far
    int group;     ///< points per cluster
    /// Levels with at most group_switch points per side use group_coarse
    /// points per cluster instead: a small factor gives a better start (fewer
    /// pivots of the sequential simplex) but more levels, which only pays
    /// when the simplex of the level is expensive.
    int group_coarse, group_switch;
    int min_size;  ///< below this number of points the problem is solved from the artificial star
    /// Optional pricer of a coarse level (points interleaved, D coordinates),
    /// for instance one that runs on a GPU. Unset, or returning an empty
    /// Pricer: OpenMP pricer.
    std::function<Pricer(const double *x, int n1, const double *y, int n2, int D)> coarse_pricer;
    /// Optional pricer of a local problem of the domain decomposition, same
    /// contract. Called concurrently from several threads.
    std::function<Pricer(const double *x, int n1, const double *y, int n2, int D)> local_pricer;
    int sweeps;    ///< domain decomposition sweeps per level (0: none)
    int cell;      ///< sources per basic cell of the grid (a local problem: 4 basic cells)
    /// Cascade of grids: after the sweeps on the cells of size cell, the same
    /// number of sweeps is done on cells cell_growth times larger, and so on
    /// while the cells have at most cell_max sources and the grid at least
    /// grid_min x grid_min cells. The large local problems start from a plan
    /// that is already optimal at the smaller scale. cell_growth = 1: a
    /// single grid.
    /// cell_max = 0: 8192, or with 32 threads or more 131072 (the pricing
    /// passes of the few large problems then run on the spare threads, and
    /// what they leave to the sequential simplex of the whole problem is
    /// what limits the speedup).
    /// Above 8192 sources per cell (reached with many threads only) the
    /// cells grow by cell_growth_large instead: these stages are the ones
    /// that decide how many pivots are left to the sequential simplex of the
    /// whole problem, and going through twice as many of them is cheaper
    /// than a last stage on a 4 x 4 grid, whose few huge problems are mostly
    /// sequential themselves.
    int cell_growth, cell_growth_large, cell_max, grid_min;
    /// When a sweep has fewer local problems than threads, the spare threads
    /// go to the pricing passes of the problems, at most one per inner_rows
    /// sources: the nested teams are created at each pass, which costs more
    /// than the pass itself on small problems.
    int inner_rows;
    /// Experimental: plan (i, j, flow) of the finest level (start_n1 x start_n2
    /// points) used instead of the refined coarse plan, before the sweeps.
    const std::vector<int> *start_i, *start_j;
    const std::vector<double> *start_f;
    int start_n1, start_n2;
    MultiscaleOptions() : group(2), group_coarse(4), group_switch(60000), min_size(3000), sweeps(0), cell(512), cell_growth(4), cell_growth_large(2), cell_max(0), grid_min(5), inner_rows(8000), start_i(0), start_j(0), start_f(0), start_n1(0), start_n2(0) {}
  };

  struct MultiscaleStats {
    std::vector<int> n1, n2;        // per level, coarsest first
    std::vector<size_t> pivots;
    std::vector<double> time;
    // domain decomposition sweeps, all levels
    size_t dd_problems, dd_pivots, dd_cycles, dd_max_nodes;
    double dd_time;
    // auctions of the levels (assignment problems)
    size_t auc_bids;
    double auc_time;
    // auctions given up (price war, see AuctionOptions::phase_bids), levels and
    // local problems, out of auc_tries started: see MultiscaleOptions::auc_aborts
    int auc_aborts, auc_tries;
    MultiscaleStats()
        : dd_problems(0), dd_pivots(0), dd_cycles(0), dd_max_nodes(0), dd_time(0), auc_bids(0), auc_time(0),
          auc_aborts(0), auc_tries(0) {}
    /// Whether the auction is still on (read concurrently by the local problems).
    bool aucOn(const MultiscaleOptions &mo) const {
      int ab, tr;
      DEBLAIS_OMP(atomic read)
      ab = auc_aborts;
      DEBLAIS_OMP(atomic read)
      tr = auc_tries;
      if (mo.auc_aborts <= 0 || ab < mo.auc_aborts) return true;
      return mo.auc_rate > 0 && ab <= mo.auc_rate * std::max(tr, mo.auc_grace);
    }
  };


    struct PlanArc {
      int i, j;
      double f;
    };

    // cost h(|x_i - y_j|^2) of two interleaved points
    template <int D, typename Tr>
    inline double sqDist(const Tr &h, const double *x, int i, const double *y, int j) {
      return radialValue<D>(h, [&](int d) { return x[(size_t)i * D + d] - y[(size_t)j * D + d]; });
    }

    // Ships the arcs greedily in the order of the list (same rule as PoolSimplex::greedyTree)
    inline void greedyShip(const double *a, int n1, const double *b, int n2, const std::vector<int> &ai,
                           const std::vector<int> &aj, std::vector<PlanArc> &plan) {
      std::vector<double> ra(a, a + n1), rb(n2);
      for (int j = 0; j < n2; ++j) rb[j] = -b[j];
      plan.clear();
      for (size_t e = 0; e < ai.size(); ++e) {
        const int i = ai[e], j = aj[e];
        if (!(ra[i] > 0) || !(rb[j] > 0)) continue;
        PlanArc r = {i, j, std::min(ra[i], rb[j])};
        ra[i] -= r.f;
        rb[j] -= r.f;
        plan.push_back(r);
      }
    }

    // Turns a feasible plan into a forest with the same marginals and a cost
    // that is not larger (every cycle of the support is cancelled in its
    // descending direction), and returns its arcs in a leaf elimination order:
    // shipped greedily in that order they give back the flows of the forest.
    // Nodes: sources 0..n1-1, targets n1..n1+n2-1.
    template <int D, typename Tr>
    struct ForestBuilder {
      std::vector<int> parent, uf, stamp, pa, pb;
      std::vector<double> pflow;
      int tick;
      size_t cycles;
      Tr cost_h;  // cost transform (see cost.hpp)
      ForestBuilder() : tick(0), cycles(0) {}

      int find(int u) {
        while (uf[u] >= 0) {
          if (uf[uf[u]] >= 0) uf[u] = uf[uf[u]];
          u = uf[u];
        }
        return u;
      }
      void evert(int s) {
        int prev = -1, cur = s;
        double pf = 0;
        while (cur != -1) {
          const int nxt = parent[cur];
          const double nf = pflow[cur];
          parent[cur] = prev;
          pflow[cur] = pf;
          prev = cur;
          pf = nf;
          cur = nxt;
        }
      }

      void build(const double *x, int n1, const double *y, int n2, const std::vector<PlanArc> &arcs, std::vector<int> &oi,
                 std::vector<int> &oj) {
        buildWithCost(n1, n2, arcs, oi, oj, [&](int i, int j) { return sqDist<D>(cost_h, x, i, y, j); });
      }

      template <class Price>
      void buildWithCost(int n1, int n2, const std::vector<PlanArc>& arcs, std::vector<int>& oi,
                         std::vector<int>& oj, Price price) {
        const int n = n1 + n2;
        parent.assign(n, -1);
        pflow.assign(n, 0);
        uf.assign(n, -1);
        stamp.assign(n, 0);
        tick = 0;
        for (size_t e = 0; e < arcs.size(); ++e) {
          const int i = arcs[e].i, j = n1 + arcs[e].j;
          double f = arcs[e].f;
          if (!(f > 0)) continue;
          const int ri = find(i), rj = find(j);
          if (ri != rj) {
            // link: the smaller tree is rerooted at its end of the arc
            if (uf[ri] < uf[rj]) {
              evert(j);
              parent[j] = i;
              pflow[j] = f;
              uf[ri] += uf[rj];
              uf[rj] = ri;
            } else {
              evert(i);
              parent[i] = j;
              pflow[i] = f;
              uf[rj] += uf[ri];
              uf[ri] = rj;
            }
            continue;
          }
          // cycle: paths from i and from j to their common ancestor (alternate walk)
          ++cycles;
          pa.clear();
          pb.clear();
          const int ta = ++tick, tb = ++tick;
          int a = i, b = j, lca = -1;
          stamp[a] = ta;
          stamp[b] = tb;
          while (lca < 0) {
            if (a >= 0 && parent[a] >= 0) {
              pa.push_back(a);
              a = parent[a];
              if (stamp[a] == tb) lca = a;
              else stamp[a] = ta;
            } else if (a >= 0) a = -1;
            if (lca >= 0) break;
            if (b >= 0 && parent[b] >= 0) {
              pb.push_back(b);
              b = parent[b];
              if (stamp[b] == ta) lca = b;
              else stamp[b] = tb;
            } else if (b >= 0) b = -1;
          }
          // truncate the path of the other side at the common ancestor
          {
            size_t k = 0;
            while (k < pa.size() && pa[k] != lca) ++k;
            pa.resize(k);
            k = 0;
            while (k < pb.size() && pb[k] != lca) ++k;
            pb.resize(k);
          }
          // More flow on (i, j): the arcs of even rank on both paths lose it, the odd ones gain it
          double rc = price(i, j - n1), dn_even = std::numeric_limits<double>::infinity(), dn_odd = dn_even;
          int w_even = -1, w_odd = -1, side_even = 0, side_odd = 0;
          for (int s = 0; s < 2; ++s) {
            const std::vector<int> &p = s ? pb : pa;
            for (size_t k = 0; k < p.size(); ++k) {
              const int u = p[k], q = parent[u];
              const double c = u < n1 ? price(u, q - n1) : price(q, u - n1), fl = pflow[u];
              if (k & 1) {
                rc += c;
                if (fl < dn_odd) dn_odd = fl, w_odd = u, side_odd = s;
              } else {
                rc -= c;
                if (fl < dn_even) dn_even = fl, w_even = u, side_even = s;
              }
            }
          }
          double d;  // change of the flow of (i, j)
          int w, side;
          if (rc < 0) {
            d = dn_even;
            w = w_even;
            side = side_even;
          } else if (f <= dn_odd) {
            d = -f;
            w = -1;
            side = 0;
          } else {
            d = -dn_odd;
            w = w_odd;
            side = side_odd;
          }
          for (int s = 0; s < 2; ++s) {
            const std::vector<int> &p = s ? pb : pa;
            for (size_t k = 0; k < p.size(); ++k) pflow[p[k]] += (k & 1) ? d : -d;
          }
          f += d;
          if (w < 0) continue;  // (i, j) is dropped
          // the arc of w leaves, (i, j) enters
          pflow[w] = 0;
          parent[w] = -1;
          if (side == 0) {
            evert(i);
            parent[i] = j;
            pflow[i] = f;
          } else {
            evert(j);
            parent[j] = i;
            pflow[j] = f;
          }
        }
        // leaf elimination order (a leaf: a node whose children are all removed)
        std::vector<int> nchild(n, 0), queue;
        for (int u = 0; u < n; ++u)
          if (parent[u] >= 0) ++nchild[parent[u]];
        for (int u = 0; u < n; ++u)
          if (nchild[u] == 0 && parent[u] >= 0) queue.push_back(u);
        oi.clear();
        oj.clear();
        for (size_t h = 0; h < queue.size(); ++h) {
          const int u = queue[h], p = parent[u];
          oi.push_back(u < n1 ? u : p);
          oj.push_back((u < n1 ? p : u) - n1);
          if (--nchild[p] == 0 && parent[p] >= 0) queue.push_back(p);
        }
      }

      // After buildWithCost: hang the trees of the forest on one another by
      // arcs without flow, then give the leaf elimination order again. Such
      // an arc must have its source as the child, so that the greedy flows
      // of the simplex keep it: a tree takes at most one, from any of its
      // nodes, and is rerooted there. The arcs without flow towards a
      // target come before the ones that fill it.
      void tie(int n1, const std::vector<PlanArc>& ties, std::vector<int>& oi, std::vector<int>& oj) {
        const int n = (int)parent.size();
        std::vector<int> tree(n);
        for (int u = 0; u < n; ++u) tree[u] = find(u);
        std::vector<char> hung(n, 0);
        bool any = false;
        for (const auto& arc : ties) {
          const int s = arc.i, t = n1 + arc.j;
          if (hung[tree[s]]) continue;
          const int rs = find(s), rt = find(t);
          if (rs == rt) continue;
          evert(s);
          parent[s] = t;
          pflow[s] = 0;
          hung[tree[s]] = 1;
          uf[rt] += uf[rs];
          uf[rs] = rt;
          any = true;
        }
        if (!any) return;
        std::vector<int> first(n + 1, 0), child(n), next(n);
        for (int u = 0; u < n; ++u)
          if (parent[u] >= 0) ++first[parent[u] + 1];
        for (int u = 0; u < n; ++u) first[u + 1] += first[u];
        std::vector<int> fill(first.begin(), first.end() - 1);
        for (int pass = 0; pass != 2; ++pass)
          for (int u = 0; u < n; ++u)
            if (parent[u] >= 0 && (pflow[u] > 0) == (pass == 1)) child[fill[parent[u]]++] = u;
        oi.clear();
        oj.clear();
        std::vector<int> stack;
        for (int r = 0; r < n; ++r) {
          if (parent[r] >= 0 || first[r] == first[r + 1]) continue;
          stack.push_back(r);
          next[r] = first[r];
          while (!stack.empty()) {
            const int u = stack.back();
            if (next[u] != first[u + 1]) {
              const int w = child[next[u]++];
              next[w] = first[w];
              stack.push_back(w);
              continue;
            }
            stack.pop_back();
            const int q = parent[u];
            if (q < 0) continue;
            oi.push_back(u < n1 ? u : q);
            oj.push_back((u < n1 ? q : u) - n1);
          }
        }
      }
    };

    // Keep the calibrated first-axis scale on ordinary clouds. A constant
    // first coordinate still allows a spread along any of the other axes.
    template <int D, typename Tr>
    double auctionSpacingCost(const RadialCost<D, Tr>& cost, int sites, double width) {
      if (width == 0) {
        for (int d = 1; d < D; ++d) {
          const auto bounds = std::minmax_element(cost.xs[d].begin(), cost.xs[d].end());
          width = std::max(width, *bounds.second - *bounds.first);
        }
      }
      if constexpr (!Tr::squared)
        return radialValue<1>(cost.h, [&](int) { return width / std::pow((double)sites, 1.0 / D); });
      return cost.h(width * width / std::pow((double)sites, 2.0 / D));
    }

    // Coordinates that the grid of the domain decomposition splits: up to 3.
    template <int D>
    constexpr int ddDims() { return D < 3 ? D : 3; }

    // One sweep: grid of G basic cells per direction over the bounding box of
    // the sources (first ddDims<D>() coordinates), the local problems are the
    // 2 x 2 (x 2) groups of basic cells, shifted by one basic cell when
    // parity is 1.
    template <int D, typename Fl, typename Tr>
    void ddSweep(const double *x, int n1, const double *y, int /*n2*/, std::vector<PlanArc> &plan, int G, int parity,
                 const double *bbox, const SimplexOptions &opt,
                 const MultiscaleOptions &mo, MultiscaleStats &ms, std::vector<double> *gu) {
      constexpr int Dd = ddDims<D>();
      const int H = G / 2 + 1;
      int ncell = 1;
      for (int d = 0; d < Dd; ++d) ncell *= H;
      std::vector<int> cell(n1);
      const bool par_glue = plan.size() >= 200000;
      // even_cells: the G - 1 cuts of each axis, quantiles of a sample of the sources
      std::vector<double> cuts;
      if (mo.even_cells) {
        const int step = std::max(1, n1 / 65536);
        std::vector<double> v;
        cuts.resize((size_t)Dd * (G - 1));
        for (int d = 0; d < Dd; ++d) {
          v.clear();
          for (int i = 0; i < n1; i += step) v.push_back(x[(size_t)i * D + d]);
          std::sort(v.begin(), v.end());
          for (int k = 1; k < G; ++k) cuts[(size_t)d * (G - 1) + k - 1] = v[(size_t)k * v.size() / G];
        }
      }
      DEBLAIS_OMP(parallel for schedule(static) if (par_glue))
      for (int i = 0; i < n1; ++i) {
        int c = 0;
        for (int d = 0; d < Dd; ++d) {
          const double w = bbox[2 * d + 1] - bbox[2 * d];
          int q;
          if (mo.even_cells) {
            const double *cd = cuts.data() + (size_t)d * (G - 1);
            q = (int)(std::upper_bound(cd, cd + (G - 1), x[(size_t)i * D + d]) - cd);
          } else
            q = w > 0 ? (int)((x[(size_t)i * D + d] - bbox[2 * d]) / w * G) : 0;
          q = std::min(G - 1, std::max(0, q));
          c = c * H + (q + parity) / 2;
        }
        cell[i] = c;
      }
      std::vector<int> start(ncell + 1, 0);
      std::vector<PlanArc> sorted(plan.size());
      if (par_glue) {
        // stable counting sort by cell, in parallel (same order as sequentially)
#ifdef _OPENMP
        const int T = omp_get_max_threads();
#else
        const int T = 1;
#endif
        const size_t m = plan.size();
        std::vector<int> hist((size_t)T * ncell, 0);
        DEBLAIS_OMP(parallel num_threads(T))
        {
#ifdef _OPENMP
          const int t = omp_get_thread_num();
#else
          const int t = 0;
#endif
          const int active = omp_get_num_threads();
          const size_t chunk = (m + active - 1) / active;
          const size_t e0 = std::min(m, t * chunk), e1 = std::min(m, e0 + chunk);
          int *h = &hist[(size_t)t * ncell];
          for (size_t e = e0; e < e1; ++e) ++h[cell[plan[e].i]];
DEBLAIS_OMP(barrier)
          DEBLAIS_OMP(single)
          {
            int acc = 0;
            for (int c = 0; c < ncell; ++c) {
              start[c] = acc;
              for (int u = 0; u < T; ++u) {
                const int v = hist[(size_t)u * ncell + c];
                hist[(size_t)u * ncell + c] = acc;
                acc += v;
              }
            }
            start[ncell] = acc;
          }
          for (size_t e = e0; e < e1; ++e) sorted[h[cell[plan[e].i]]++] = plan[e];
        }
      } else {
        for (size_t e = 0; e < plan.size(); ++e) ++start[cell[plan[e].i] + 1];
        for (int c = 0; c < ncell; ++c) start[c + 1] += start[c];
        std::vector<int> fill(start.begin(), start.end() - 1);
        for (size_t e = 0; e < plan.size(); ++e) sorted[fill[cell[plan[e].i]]++] = plan[e];
      }
      std::vector<std::vector<PlanArc>> out(ncell);
      // Local index of the sources. The cells partition the sources, so one
      // array serves all the threads; the targets are shared between cells
      // and are looked up in the sorted list of each problem instead (an
      // array of n2 entries per thread costs more in page faults than the
      // local problems of the first stages).
      std::vector<int> ls(n1, -1);
      size_t pivots = 0, problems = 0, cycles = 0, max_nodes = 0;
      double st_full = 0, st_inner = 0, st_build = 0, st_passes = 0, st_other = 0;
      const std::chrono::steady_clock::time_point sw0 = std::chrono::steady_clock::now();
      // With fewer local problems than threads, the spare threads are given
      // to the pricing passes of the problems (nested teams), in proportion
      // to the size of each problem.
      [[maybe_unused]] int outer = 1;  // read by the OpenMP clauses only
      std::vector<int> inner(ncell, 1);
#ifdef _OPENMP
      const int threads = omp_get_max_threads(), levels = omp_get_max_active_levels();
      {
        int nonempty = 0;
        for (int c = 0; c < ncell; ++c) nonempty += start[c + 1] > start[c];
        outer = std::max(1, std::min(threads, nonempty));
        if (nonempty < threads && (!omp_in_parallel() || opt.stop)) {
          const int spare = threads - nonempty;
          for (int c = 0; c < ncell; ++c)
            inner[c] += (int)((long long)spare * (start[c + 1] - start[c]) / std::max<size_t>(1, plan.size()));
          omp_set_max_active_levels(std::max(levels, omp_get_active_level() + 2));
        }
      }
#endif
      DEBLAIS_OMP(parallel num_threads(outer) reduction(+ : pivots, problems, cycles, st_full, st_inner, st_build, st_passes, st_other))
      {
        std::vector<int> gs, gt, oi, oj;
        std::vector<double> lx, ly, la, lb, lu, lp;
        std::vector<PlanArc> larcs;
        ForestBuilder<D, Tr> fb;
        fb.cost_h = Tr::of(mo.p);
        size_t my_max = 0;
        DEBLAIS_OMP(for schedule(dynamic, 1))
        for (int c = 0; c < ncell; ++c) {
          const int e0 = start[c], e1 = start[c + 1];
          if (e0 == e1 || stopRequested(opt.stop)) continue;
          gs.clear();
          gt.clear();
          larcs.clear();
          for (int e = e0; e < e1; ++e) {
            const PlanArc &r = sorted[e];
            if (ls[r.i] < 0) {
              ls[r.i] = 0;
              gs.push_back(r.i);
            }
            gt.push_back(r.j);
          }
          // The local points keep the order of the global ones: when the
          // input is spatially sorted, the local pricing passes are too.
          std::sort(gs.begin(), gs.end());
          std::sort(gt.begin(), gt.end());
          gt.erase(std::unique(gt.begin(), gt.end()), gt.end());
          for (size_t k = 0; k < gs.size(); ++k) ls[gs[k]] = (int)k;
          for (int e = e0; e < e1; ++e) {
            const PlanArc &r = sorted[e];
            PlanArc l = {ls[r.i], (int)(std::lower_bound(gt.begin(), gt.end(), r.j) - gt.begin()), r.f};
            larcs.push_back(l);
          }
          const int ns = (int)gs.size(), nt = (int)gt.size();
          bool solved = false;
          if (ns >= 2 && nt >= 2) {
            lx.resize((size_t)D * ns);
            ly.resize((size_t)D * nt);
            la.assign(ns, 0);
            lb.assign(nt, 0);
            for (int k = 0; k < ns; ++k)
              for (int d = 0; d < D; ++d) lx[(size_t)k * D + d] = x[(size_t)gs[k] * D + d];
            for (int k = 0; k < nt; ++k)
              for (int d = 0; d < D; ++d) ly[(size_t)k * D + d] = y[(size_t)gt[k] * D + d];
            for (size_t e = 0; e < larcs.size(); ++e) {
              la[larcs[e].i] += larcs[e].f;
              lb[larcs[e].j] -= larcs[e].f;
            }
            bool by_auction = false;
            {
              // Each source and target occurs once when ns == nt == larcs.size().
              // Reassigning these arcs preserves the marginals only if their masses agree.
              const bool auc_on = ms.aucOn(mo);
              if (mo.auction && auc_on && mo.auc_local > 0 && gu && ns == nt && ns >= mo.auc_local &&
                  (int)larcs.size() == ns &&
                  std::all_of(larcs.begin(), larcs.end(), [&](const PlanArc &a) { return a.f == larcs.front().f; })) {
                const std::chrono::steady_clock::time_point q0 = std::chrono::steady_clock::now();
                std::vector<int> asg(ns);
                for (int e = 0; e < ns; ++e) asg[larcs[e].i] = larcs[e].j;
                lu.resize(ns);
                double last = 0;
                for (int k = 0; k < ns; ++k) {
                  const double g = (*gu)[gs[k]];
                  if (std::isfinite(g)) last = g;
                  lu[k] = last;
                }
                const RadialCost<D, Tr> cost(lx.data(), ns, ly.data(), nt, Tr::of(mo.p));
                AuctionOptions ao;
                ao.stop = opt.stop;
                const double hc = auctionSpacingCost(cost, n1, bbox[1] - bbox[0]);
                ao.eps0 = mo.auc_e0 * hc, ao.eps1 = mo.auc_e1 * hc, ao.theta = mo.auc_theta, ao.pool_thr = mo.auc_thr * hc;
                ao.fr_first = mo.auc_fr_first, ao.fr_stage = mo.auc_fr_stage;
#ifdef _OPENMP
                omp_set_num_threads(mo.inner_rows > 0 ? std::max(1, std::min(inner[c], ns / mo.inner_rows)) : inner[c]);
#endif
                Auction<RadialCost<D, Tr>> A(cost, ns, ao);
                A.run(asg, lu);
                if (stopRequested(opt.stop)) continue;
                DEBLAIS_OMP(atomic update)
                ++ms.auc_tries;
                DEBLAIS_OMP(atomic update)
                ms.auc_bids += A.bids;
                if (A.aborted) {
                  // price war: the simplex below solves this problem
                  DEBLAIS_OMP(atomic update)
                  ++ms.auc_aborts;
                  st_other += std::chrono::duration<double>(std::chrono::steady_clock::now() - q0).count();
                } else {
                  std::vector<PlanArc> &o = out[c];
                  const double f0 = larcs[0].f;
                  double shift = 0;
                  for (int k = 0; k < ns; ++k) {
                    PlanArc r = {gs[k], gt[A.asg[k]], f0};
                    o.push_back(r);
                    shift += lu[k] - A.u[k];
                  }
                  shift /= ns;
                  for (int k = 0; k < ns; ++k) (*gu)[gs[k]] = A.u[k] + shift;
                  solved = by_auction = true;
                  st_other += std::chrono::duration<double>(std::chrono::steady_clock::now() - q0).count();
                  ++problems;
                  my_max = std::max(my_max, (size_t)(ns + nt));
                }
              }
            }
            if (!by_auction) {
              fb.cycles = 0;
              const std::chrono::steady_clock::time_point q0 = std::chrono::steady_clock::now();
              fb.build(lx.data(), ns, ly.data(), nt, larcs, oi, oj);
              const std::chrono::steady_clock::time_point q1 = std::chrono::steady_clock::now();
              const RadialCost<D, Tr> cost(lx.data(), ns, ly.data(), nt, Tr::of(mo.p));
              PoolSimplex<RadialCost<D, Tr>, Fl> solver(cost, ns, nt);
              solver.supply(la.data(), lb.data());
              solver.initialArcs(oi, oj);
              // Source potentials of the coarse level / of the previous sweep:
              // they place the components of the forest against each other.
              if (gu) {
                lu.resize(ns);
                for (int k = 0; k < ns; ++k) lu[k] = (*gu)[gs[k]];
                solver.rootOffsets(lu.data());
              }
#ifdef _OPENMP
              omp_set_num_threads(mo.inner_rows > 0 ? std::max(1, std::min(inner[c], ns / mo.inner_rows)) : inner[c]);
#endif
              // A local problem that is not solved to optimality keeps its current (feasible) plan
              Pricer pr;
              if (mo.local_pricer) pr = mo.local_pricer(lx.data(), ns, ly.data(), nt, D);
              if (solver.run(pr ? pr : makeCpuPricer(cost), opt) == PoolSimplex<RadialCost<D, Tr>, Fl>::OPTIMAL) {
                std::vector<PlanArc> &o = out[c];
                solver.forEachFlow([&](int i, int j, double f) {
                  PlanArc r = {gs[i], gt[j], f};
                  o.push_back(r);
                });
                solved = true;
                if (gu) {
                  // the local potentials are defined up to a constant: keep the mean of the previous ones
                  double shift = 0;
                  int cnt = 0;
                  solver.sourcePotentials(lp);
                  for (int k = 0; k < ns; ++k)
                    if (std::isfinite(lp[k]) && std::isfinite(lu[k])) {
                      shift += lu[k] - lp[k];
                      ++cnt;
                    }
                  shift = cnt ? shift / cnt : 0;
                  for (int k = 0; k < ns; ++k) (*gu)[gs[k]] = lp[k] + shift;
                }
              }
              const std::chrono::steady_clock::time_point q2 = std::chrono::steady_clock::now();
              st_build += std::chrono::duration<double>(q1 - q0).count();
              st_full += solver.stats().t_full;
              st_inner += solver.stats().t_inner;
              st_passes += solver.stats().passes;
              st_other += std::chrono::duration<double>(q2 - q1).count() - solver.stats().t_full - solver.stats().t_inner;
              pivots += solver.stats().pivots;
              cycles += fb.cycles;
              ++problems;
              my_max = std::max(my_max, (size_t)(ns + nt));
            }
          }
          if (!solved) out[c].assign(sorted.begin() + e0, sorted.begin() + e1);
        }
        DEBLAIS_OMP(critical(deblais_dd_max))
        max_nodes = std::max(max_nodes, my_max);
      }
#ifdef _OPENMP
      omp_set_max_active_levels(levels);
#endif
      if (stopRequested(opt.stop)) return;
      plan.clear();
      if (par_glue) {
        std::vector<size_t> po(ncell + 1, 0);
        for (int c = 0; c < ncell; ++c) po[c + 1] = po[c] + out[c].size();
        plan.resize(po[ncell]);
        DEBLAIS_OMP(parallel for schedule(dynamic, 4))
        for (int c = 0; c < ncell; ++c) std::copy(out[c].begin(), out[c].end(), plan.begin() + po[c]);
      } else
        for (int c = 0; c < ncell; ++c) plan.insert(plan.end(), out[c].begin(), out[c].end());
#ifdef DEBLAIS_DD_STATS
      fprintf(stderr, "  sweep n1=%d G=%d: wall %.3fs, %zu problems, %zu pivots, cpu: forest %.3f full passes %.3f (%.0f) pool simplex %.3f other %.3f\n",
              n1, G, std::chrono::duration<double>(std::chrono::steady_clock::now() - sw0).count(), problems, pivots,
              st_build, st_full, st_passes, st_inner, st_other);
#else
      (void)sw0;
#endif
      ms.dd_problems += problems;
      ms.dd_pivots += pivots;
      ms.dd_cycles += cycles;
      ms.dd_max_nodes = std::max(ms.dd_max_nodes, max_nodes);
    }

    // Cascade of sweeps on the plan cur, then the ordered arcs of the forest
    template <int D, typename Fl, typename Tr>
    void ddCascade(const double *x, int n1, const double *y, int n2, std::vector<PlanArc> &cur,
                   const MultiscaleOptions &mo, const SimplexOptions &opt,
                   MultiscaleStats &ms, std::vector<int> &ai, std::vector<int> &aj, std::vector<double> *gu = 0) {
      const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
      constexpr int Dd = ddDims<D>();
      double bbox[6] = {0, 0, 0, 0, 0, 0};
      for (int d = 0; d < Dd; ++d) {
        bbox[2 * d] = bbox[2 * d + 1] = x[d];
        for (int i = 1; i < n1; ++i) {
          bbox[2 * d] = std::min(bbox[2 * d], x[(size_t)i * D + d]);
          bbox[2 * d + 1] = std::max(bbox[2 * d + 1], x[(size_t)i * D + d]);
        }
      }
      long cell_max = mo.cell_max;
      if (cell_max <= 0) {
        cell_max = 8192;
#ifdef _OPENMP
        if (omp_get_max_threads() >= 32) cell_max = 131072;
#endif
      }
      for (long cell = std::max(1, mo.cell), lvl = 0;; cell *= (cell < 8192 ? mo.cell_growth : std::max(2, mo.cell_growth_large)), ++lvl) {
        // a local problem: 2^Dd basic cells, 4 cell sources in all
        const double per_dir = Dd == 3   ? std::cbrt((double)n1 / (cell / 2.0))
                               : Dd == 2 ? std::sqrt((double)n1 / cell)
                                         : (double)n1 / cell;
        const int G = std::max(2, (int)std::floor(per_dir + 0.5));
        if (lvl > 0 && (cell > cell_max || G < mo.grid_min)) break;
        for (int s = 0; s < mo.sweeps; ++s) {
          if (stopRequested(opt.stop)) return;
          ddSweep<D, Fl, Tr>(x, n1, y, n2, cur, G, s & 1, bbox, opt, mo, ms, gu);
        }
        if (mo.cell_growth <= 1) break;
      }
      if (stopRequested(opt.stop)) return;
      ForestBuilder<D, Tr> fb;
      fb.cost_h = Tr::of(mo.p);
      fb.build(x, n1, y, n2, cur, ai, aj);
      ms.dd_cycles += fb.cycles;
      ms.dd_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    // x, y: interleaved coordinates; a >= 0, b <= 0. Fills the ordered list of
    // arcs of the starting basis of this level (empty at the coarsest level).
    // pot: source potentials of this start when it comes from an auction (else empty).
    template <int D, typename Fl, typename Tr>
    void multiscaleRec(const double *x, const double *a, int n1, const double *y, const double *b, int n2,
                         const MultiscaleOptions &mo, const SimplexOptions &opt,
                         MultiscaleStats &ms, std::vector<int> &ai, std::vector<int> &aj, std::vector<double> &pot,
                         bool try_finest_auction = false) {
      ai.clear();
      aj.clear();
      pot.clear();
      if (mo.start_i && mo.sweeps > 0 && n1 == mo.start_n1 && n2 == mo.start_n2) {
        std::vector<PlanArc> cur(mo.start_i->size());
        for (size_t e = 0; e < cur.size(); ++e) {
          cur[e].i = (*mo.start_i)[e];
          cur[e].j = (*mo.start_j)[e];
          cur[e].f = (*mo.start_f)[e];
        }
        ddCascade<D, Fl, Tr>(x, n1, y, n2, cur, mo, opt, ms, ai, aj);
        return;
      }
      const int g = std::max(2, std::max(n1, n2) <= mo.group_switch ? mo.group_coarse : mo.group);
      if (std::max(n1, n2) <= mo.min_size || std::min(n1, n2) < 2 * g) return;

      // ---- coarse problem
      const int c1 = (n1 + g - 1) / g, c2 = (n2 + g - 1) / g;
      std::vector<double> cx((size_t)c1 * D, 0), cy((size_t)c2 * D, 0), ca(c1, 0), cb(c2, 0);
      for (int side = 0; side < 2; ++side) {
        const double *p = side ? y : x, *m = side ? b : a;
        const int n = side ? n2 : n1, c = side ? c2 : c1;
        double *cp = side ? cy.data() : cx.data(), *cm = side ? cb.data() : ca.data();
        for (int k = 0; k < c; ++k) {
          const int lo = k * g, hi = std::min(n, lo + g);
          double w = 0;
          for (int q = lo; q < hi; ++q) w += std::abs(m[q]);
          for (int d = 0; d < D; ++d) {
            double s = 0;
            for (int q = lo; q < hi; ++q) s += (w > 0 ? std::abs(m[q]) / w : 1.0 / (hi - lo)) * p[(size_t)q * D + d];
            cp[(size_t)k * D + d] = s;
          }
          double sm = 0;
          for (int q = lo; q < hi; ++q) sm += m[q];
          cm[k] = sm;
        }
      }
      std::vector<PlanArc> plan;
      std::vector<double> gu;  // source potentials of the coarse solution, extended to the fine sources
      {
        std::vector<int> ci, cj;
        std::vector<double> coff;
        multiscaleRec<D, Fl, Tr>(cx.data(), ca.data(), c1, cy.data(), cb.data(), c2, mo, opt, ms, ci, cj, coff);
        if (stopRequested(opt.stop)) return;
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        const RadialCost<D, Tr> cost(cx.data(), c1, cy.data(), c2, Tr::of(mo.p));
        PoolSimplex<RadialCost<D, Tr>, Fl> solver(cost, c1, c2);
        solver.supply(ca.data(), cb.data());
        solver.initialArcs(ci, cj);
        if ((int)coff.size() == c1) solver.rootOffsets(coff.data());
        Pricer pr;
        if (mo.coarse_pricer) pr = mo.coarse_pricer(cx.data(), c1, cy.data(), c2, D);
        // a coarse level solved by auction is used as it is (within eps of the optimum), with no simplex
        const bool skip = (int)coff.size() == c1 && (int)ci.size() >= c1 && c1 == c2;
        std::vector<double> cp;
        if (skip) {
          cp = coff;
          std::vector<char> seen(c1, 0);  // the first arc of a source is its assignment
          for (size_t k = 0; k < ci.size(); ++k) {
            if (seen[ci[k]]) continue;
            seen[ci[k]] = 1;
            PlanArc fl = {ci[k], cj[k], ca[ci[k]]};
            plan.push_back(fl);
          }
        } else {
          if (solver.run(pr ? pr : makeCpuPricer(cost), opt) == decltype(solver)::CANCELLED) return;
          solver.forEachFlow([&](int i, int j, double f) {
            PlanArc fl = {i, j, f};
            plan.push_back(fl);
          });
        }
        if (mo.sweeps > 0) {
          // First order extension around the barycentric image T of the
          // coarse source X: lo(x) = lo(X) - 2 (x - X).(X - T) - |x - X|^2
          std::vector<double> img((size_t)c1 * D, 0), w(c1, 0);
          for (size_t e = 0; e < plan.size(); ++e) {
            w[plan[e].i] += plan[e].f;
            for (int d = 0; d < D; ++d) img[(size_t)plan[e].i * D + d] += plan[e].f * cy[(size_t)plan[e].j * D + d];
          }
          if (!skip) solver.sourcePotentials(cp);
          gu.assign(n1, std::numeric_limits<double>::quiet_NaN());
          for (int A = 0; A < c1; ++A) {
            const double p = cp[A];
            if (!(w[A] > 0) || !std::isfinite(p)) continue;
            for (int i = A * g; i < std::min(n1, A * g + g); ++i) {
              double s = p;
              for (int d = 0; d < D; ++d) {
                const double dx = x[(size_t)i * D + d] - cx[(size_t)A * D + d];
                s -= 2 * dx * (cx[(size_t)A * D + d] - img[(size_t)A * D + d] / w[A]) + dx * dx;
              }
              gu[i] = s;
            }
          }
        }
        ms.n1.push_back(c1);
        ms.n2.push_back(c2);
        ms.pivots.push_back(solver.stats().pivots);
        ms.time.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      }

      // ---- leaf elimination order of the coarse plan (nodes: c1 sources then c2 targets)
      const int cn = c1 + c2;
      std::vector<int> deg(cn, 0), start(cn + 1, 0);
      for (size_t e = 0; e < plan.size(); ++e) {
        ++deg[plan[e].i];
        ++deg[c1 + plan[e].j];
      }
      for (int u = 0; u < cn; ++u) start[u + 1] = start[u] + deg[u];
      std::vector<int> adj(2 * plan.size()), fill(start.begin(), start.end() - 1), queue;
      for (size_t e = 0; e < plan.size(); ++e) {
        adj[fill[plan[e].i]++] = (int)e;
        adj[fill[c1 + plan[e].j]++] = (int)e;
      }
      std::vector<char> done(plan.size(), 0);
      for (int u = 0; u < cn; ++u)
        if (deg[u] == 1) queue.push_back(u);
      std::vector<int> ord;
      ord.reserve(plan.size());
      for (size_t h = 0; h < queue.size(); ++h) {
        const int u = queue[h];
        if (deg[u] != 1) continue;  // its last arc was taken from the other end
        int e = -1;
        for (int q = start[u]; q < start[u + 1]; ++q)
          if (!done[adj[q]]) e = adj[q];
        done[e] = 1;
        ord.push_back(e);
        const int A = plan[e].i, B = plan[e].j;
        const int w = u == A ? c1 + B : A;
        --deg[u];
        if (--deg[w] == 1) queue.push_back(w);
      }
      // fine arcs of each coarse arc, cheapest first, written in parallel at
      // their offsets (same order as a sequential fill)
      const size_t no = ord.size(), base = ai.size();
      std::vector<size_t> off(no + 1);
      off[0] = base;
      for (size_t h = 0; h < no; ++h) {
        const int A = plan[ord[h]].i, B = plan[ord[h]].j;
        off[h + 1] = off[h] + (size_t)(std::min(n1, A * g + g) - A * g) * (std::min(n2, B * g + g) - B * g);
      }
      ai.resize(off[no]);
      aj.resize(off[no]);
      DEBLAIS_OMP(parallel if (no >= 100000))
      {
        std::vector<std::pair<double, int>> local;
        DEBLAIS_OMP(for schedule(static, 4096))
        for (long h = 0; h < (long)no; ++h) {
          const int A = plan[ord[h]].i, B = plan[ord[h]].j;
          const int i0 = A * g, i1 = std::min(n1, i0 + g), j0 = B * g, j1 = std::min(n2, j0 + g);
          local.clear();
          for (int i = i0; i < i1; ++i)
            for (int j = j0; j < j1; ++j) {
              double s = 0;
              for (int d = 0; d < D; ++d) {
                const double t = x[(size_t)i * D + d] - y[(size_t)j * D + d];
                s += t * t;
              }
              local.push_back(std::make_pair(s, (i - i0) * g + (j - j0)));
            }
          std::sort(local.begin(), local.end());
          size_t o = off[h];
          for (size_t q = 0; q < local.size(); ++q, ++o) {
            ai[o] = i0 + local[q].second / g;
            aj[o] = j0 + local[q].second % g;
          }
        }
      }

      // ---- domain decomposition sweeps on the plan of the greedy refinement
      if (mo.sweeps > 0) {
        std::vector<PlanArc> cur;
        greedyShip(a, n1, b, n2, ai, aj, cur);
        ddCascade<D, Fl, Tr>(x, n1, y, n2, cur, mo, opt, ms, ai, aj, gu.empty() ? 0 : &gu);
        {
          if (stopRequested(opt.stop)) return;
          // equal masses and a plan that is a permutation: auction on the whole level
          bool ok = mo.auction && (ms.aucOn(mo) || try_finest_auction) && n1 == n2 &&
                    n1 >= mo.auc_min && (int)gu.size() == n1;
          for (int i = 0; ok && i < n1; ++i) ok = a[i] == a[0] && b[i] == -a[0];
          std::vector<int> asg;
          if (ok) {
            asg.assign(n1, -1);
            std::vector<char> seen(n2, 0);
            for (size_t e = 0; ok && e < cur.size(); ++e)
              if (cur[e].f > 0) {
                if (asg[cur[e].i] >= 0 || seen[cur[e].j]) ok = false;
                asg[cur[e].i] = cur[e].j, seen[cur[e].j] = 1;
              }
            for (int i = 0; ok && i < n1; ++i) ok = asg[i] >= 0;
          }
          if (ok) {
            const std::chrono::steady_clock::time_point ta = std::chrono::steady_clock::now();
            double last = 0, lo = x[0], hi = x[0];
            for (int i = 0; i < n1; ++i) {
              if (std::isfinite(gu[i])) last = gu[i]; else gu[i] = last;
              lo = std::min(lo, x[(size_t)i * D]), hi = std::max(hi, x[(size_t)i * D]);
            }
            const RadialCost<D, Tr> cost(x, n1, y, n2, Tr::of(mo.p));
            AuctionOptions ao;
            ao.stop = opt.stop;
            const double hc = auctionSpacingCost(cost, n1, hi - lo);
            ao.eps0 = mo.auc_e0 * hc, ao.eps1 = mo.auc_e1 * hc, ao.theta = mo.auc_theta, ao.pool_thr = mo.auc_thr * hc;
            ao.fr_first = mo.auc_fr_first, ao.fr_stage = mo.auc_fr_stage;
            if (mo.level_cap > 0) ao.cap = mo.level_cap;
            Auction<RadialCost<D, Tr>> A(cost, n1, ao);
            A.run(asg, gu);
            ++ms.auc_tries;
            if (A.aborted) ++ms.auc_aborts;  // price war: keep the start of the cascade, the simplex settles the level
            else {
              // Starting forest: the assignment and the best other arc of the
              // sources that have one below their own, with no flow. greedyTree
              // takes the second arc of i when its target is still free: the
              // sources are listed before the owner of that target.
              std::vector<int> nxt(n1, -1), indeg(n1, 0), order;
              order.reserve(n1);
              for (int i = 0; i < n1; ++i)
                if (A.alt[i] >= 0) nxt[i] = A.owner[A.alt[i]], ++indeg[nxt[i]];
              for (int i = 0; i < n1; ++i)
                if (indeg[i] == 0) order.push_back(i);
              for (size_t h = 0; h < order.size(); ++h) {
                const int w = nxt[order[h]];
                if (w >= 0 && --indeg[w] == 0) order.push_back(w);
              }
              std::vector<char> in(n1, 0);
              for (size_t h = 0; h < order.size(); ++h) in[order[h]] = 1;
              for (int i = 0; i < n1; ++i)
                if (!in[i]) order.push_back(i);  // cycles
              ai.clear(), aj.clear();
              for (int h = 0; h < n1; ++h) {
                const int i = order[h];
                ai.push_back(i), aj.push_back(A.asg[i]);
                if (A.alt[i] >= 0) ai.push_back(i), aj.push_back(A.alt[i]);
              }
              pot = A.u;
            }
            ms.auc_bids += A.bids;
            ms.auc_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count();
          }
        }
      }
    }

  /// Ordered arcs of a starting basis for PoolSimplex::initialArcs()
  /// offsets: when given and not left empty, source potentials to pass to
  /// PoolSimplex::rootOffsets() with these arcs (assignment problems solved by auction)
  /// Fl: flow type of the local solvers (see PoolSimplex), an integer type
  /// for integer masses (unit masses: assignment)
  template <int D, typename Fl = double, typename Tr = Squared>
  void multiscaleStart(const double *x, const double *a, int n1, const double *y, const double *b, int n2,
                       const MultiscaleOptions &mo, const SimplexOptions &opt,
                       MultiscaleStats &ms, std::vector<int> &ai, std::vector<int> &aj, std::vector<double> *offsets = 0,
                       bool try_finest_auction = false) {
    std::vector<double> off;
    // The recursive calls use the default guard on every coarser level.
    multiscaleRec<D, Fl, Tr>(x, a, n1, y, b, n2, mo, opt, ms, ai, aj, off, try_finest_auction);
    if (offsets) offsets->swap(off);
  }


}  // namespace deblais::detail

#endif
