/* -*- mode: C++; indent-tabs-mode: nil; -*-
 *
 * Column generation network simplex for the dense bipartite transport problem.
 * The pivot rules (leaving arc, strongly feasible tree) derive from
 * network_simplex_simple.h (Nicolas Bonneel, 2013-2018), itself adapted from
 * network_simplex.h of LEMON.
 *
 * Differences with transport_simplex.h:
 *  - column generation: a full pricing pass (all n1*n2 arcs, OpenMP or GPU)
 *    returns the best arcs of every row for a fixed set of potentials. They
 *    feed a small pool of arcs (a few per row). The simplex works on the pool
 *    only, and a new full pass is done when the pool is optimal. The solution
 *    is optimal when a full pass finds nothing: it is a certificate on all arcs.
 *  - between two full passes the pool is solved by a sequential simplex
 *    (pricing a row of the pool costs a few tens of ns). Doing the pivots by
 *    batches with frozen potentials was tried and does not work: after a few
 *    pivots 97% of the candidates of a batch are stale.
 *  - the tree is stored as parent pointers plus its Euler tour, kept as a list
 *    of blocks of about sqrt(n) elements. Moving a subtree is a few splits and
 *    links of that list, and shifting its potentials adds a constant to the
 *    blocks of the subtree: O(sqrt(n)) per pivot instead of a walk of the
 *    whole subtree (80% of the tree time of the classic thread index).
 *  - the potentials are kept as (k, lo) with pi = k*ART_COST + lo, so that
 *    the artificial cost never pollutes the precision of the reduced costs.
 *    They are rebuilt exactly from the tree before each full pass.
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

#ifndef COLGEN_SIMPLEX_H
#define COLGEN_SIMPLEX_H

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <thread>
#include <vector>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#define TS_PAUSE() _mm_pause()
#else
#define TS_PAUSE()
#endif
#ifdef TS_PROFILE
#define TS_TICK(k) { const unsigned long long t_ = __rdtsc(); _prof[k] += t_ - _prof_last; _prof_last = t_; }
#else
#define TS_TICK(k)
#endif

namespace ts {

  struct Candidate {
    double rc;
    int i, j;
  };

  /// What a pricing pass receives. The reduced cost of arc (i, j) is
  ///   cost(i, j) + u[i] - (ku[i] == 0 ? v0[j] : v1[j])
  /// (two versions of the target potentials, one per value of k of the row,
  /// so that the artificial cost only shows up between different components).
  struct PricingInput {
    const double *u;         ///< n1 source potentials (lo part)
    const signed char *ku;   ///< n1 values of k (0 or 1)
    const double *v0, *v1;   ///< n2 target potentials seen from a row with k = 0 / 1
    double tol;              ///< keep an arc only if rc < -tol
    double max_abs;          ///< bound on |u|, |v| within a component (for float filters)
    int per_row;             ///< number of arcs wanted per row
  };

  /// A pricer appends the best arcs of every row (rc < -tol) to the list
  typedef std::function<void(const PricingInput &, std::vector<Candidate> &)> Pricer;

  /// Keeps the K smallest (rc, j) seen so far, sorted
  struct TopK {
    enum { MAXK = 32 };
    double rc[MAXK];
    int j[MAXK];
    int K, cnt;
    double thr;
    TopK(int k, double threshold) : K(k < (int)MAXK ? k : (int)MAXK), cnt(0), thr(threshold) {}
    inline void push(double r, int col) {
      int p = cnt < K ? cnt++ : K - 1;
      while (p > 0 && rc[p - 1] > r) {
        rc[p] = rc[p - 1];
        j[p] = j[p - 1];
        --p;
      }
      rc[p] = r;
      j[p] = col;
      if (cnt == K) thr = rc[K - 1];
    }
  };

  namespace detail {
    enum { PRICE_BLOCK = 256 };

    /// Smallest float >= d
    inline float floatUp(double d) {
      float f = (float)d;
      if ((double)f < d) f = std::nextafter(f, std::numeric_limits<float>::infinity());
      return f;
    }

    /// Exact reduced costs of the arcs (i, j0..j1-1), pushed to top when below
    /// its threshold. cb and rb: PRICE_BLOCK doubles each, so that a row never
    /// leaves the L1 cache whatever n2 is.
    template <typename CostPolicy>
    inline void priceBlock(const CostPolicy &cost, int i, int j0, int j1, double ui, const double *v, double *cb,
                           double *rb, TopK &top) {
      const double *c = cost.rowCostsRange(i, j0, j1, cb);
      const double *vv = v + j0;
      const int len = j1 - j0;
      double m = std::numeric_limits<double>::infinity();
#pragma omp simd reduction(min : m)
      for (int j = 0; j < len; ++j) {
        const double r = (c[j] + ui) - vv[j];
        rb[j] = r;
        m = r < m ? r : m;
      }
      if (m < top.thr)
        for (int j = 0; j < len; ++j)
          if (rb[j] < top.thr) top.push(rb[j], j0 + j);
    }

    inline void appendCandidates(const std::vector<Candidate> &best, const std::vector<int> &count, int K,
                                 std::vector<Candidate> &out) {
      for (size_t i = 0; i < count.size(); ++i)
        for (int k = 0; k < count[i]; ++k) out.push_back(best[i * K + k]);
    }
  }  // namespace detail

  /// OpenMP pricer built on a cost policy of transport_simplex.h. Each row is
  /// scanned by blocks of 256 columns (costs, reduced costs and minimum in
  /// one go), so the working set of a thread is 4 KB.
  namespace detail {
    /// Threads of a pricing pass over n1 rows: at most one per 64 rows, the
    /// passes of the small problems (coarse levels, local problems) are
    /// shorter than the wake-up of a large team.
    inline int passThreads(int n1) {
#ifdef _OPENMP
      return std::max(1, std::min(omp_get_max_threads(), n1 / 64));
#else
      (void)n1;
      return 1;
#endif
    }
  }

  template <typename CostPolicy>
  Pricer makeCpuPricer(const CostPolicy &cost) {
    return [&cost](const PricingInput &in, std::vector<Candidate> &out) {
      const int n1 = cost.n1, n2 = cost.n2, K = std::min<int>(in.per_row, TopK::MAXK);
      std::vector<Candidate> best((size_t)n1 * K);
      std::vector<int> count(n1);
#pragma omp parallel num_threads(detail::passThreads(n1))
      {
        double cb[detail::PRICE_BLOCK], rb[detail::PRICE_BLOCK];
#pragma omp for schedule(dynamic, 16)
        for (int i = 0; i < n1; ++i) {
          const double ui = in.u[i];
          const double *v = in.ku[i] ? in.v1 : in.v0;
          TopK top(K, -in.tol);
          for (int j0 = 0; j0 < n2; j0 += detail::PRICE_BLOCK)
            detail::priceBlock(cost, i, j0, std::min<int>(n2, j0 + detail::PRICE_BLOCK), ui, v, cb, rb, top);
          count[i] = top.cnt;
          for (int k = 0; k < top.cnt; ++k) {
            Candidate c = {top.rc[k], i, top.j[k]};
            best[(size_t)i * K + k] = c;
          }
        }
      }
      detail::appendCandidates(best, count, K, out);
    };
  }

#ifndef TS_CPU_FLOAT_FILTER
#define TS_CPU_FLOAT_FILTER true
#endif
#ifndef TS_CPU_BLOCK_PRUNE
#define TS_CPU_BLOCK_PRUNE true
#endif
#ifndef TS_CPU_FILTER_BLOCK
#define TS_CPU_FILTER_BLOCK 128  // columns priced in float between two tests (<= 256)
#endif
#ifndef TS_CPU_SUPER_BLOCK
#define TS_CPU_SUPER_BLOCK 32  // blocks per group of the two-level bound (<= 64)
#endif

  /// Same for the squared Euclidean cost, with a float32 filter: a block of
  /// columns is first priced in single precision (twice as many arcs per SIMD
  /// register, half the memory read), and recomputed in double only when the
  /// float result, minus a rigorous bound of its error, goes below the
  /// threshold. The arcs returned are exactly those of the pricer above.
  ///
  /// Before that, whole blocks of consecutive targets are discarded without
  /// being read: with B the bounding box of the block,
  ///   rc(i, j) >= dist(x_i, B)^2 + u_i - max_{j in block} v_j
  /// and nothing can enter when this bound is above the threshold. This only
  /// pays when consecutive targets are close to each other (Hilbert order).
  /// The same bound is first applied to groups of TS_CPU_SUPER_BLOCK blocks,
  /// so that a row only looks at the blocks of the groups it cannot discard.
  template <int D>
  Pricer makeCpuPricer(const SqEuclideanCost<D> &cost, bool float_filter = TS_CPU_FLOAT_FILTER) {
    if (!float_filter) return makeCpuPricer<SqEuclideanCost<D> >(cost);
    return [&cost](const PricingInput &in, std::vector<Candidate> &out) {
      enum { FB = TS_CPU_FILTER_BLOCK };
      const int n1 = cost.n1, n2 = cost.n2, K = std::min<int>(in.per_row, TopK::MAXK);
      std::vector<Candidate> best((size_t)n1 * K);
      std::vector<int> count(n1);
      // float copies (the points may have moved since the last call)
      std::vector<float> ysf[D], v0f(n2), v1f(n2);
      double M = 0;
      for (int d = 0; d < D; ++d) {
        ysf[d].resize(n2);
        for (int j = 0; j < n2; ++j) {
          ysf[d][j] = (float)cost.ys[d][j];
          M = std::max(M, std::abs(cost.ys[d][j]));
        }
        for (int i = 0; i < n1; ++i) M = std::max(M, std::abs(cost.xs[d][i]));
      }
      for (int j = 0; j < n2; ++j) {
        v0f[j] = (float)in.v0[j];
        v1f[j] = (float)in.v1[j];
      }
      // bounding box and largest potentials of every block of targets
      const bool prune = TS_CPU_BLOCK_PRUNE;
      const int nb = (n2 + FB - 1) / FB;
      std::vector<double> blo[D], bhi[D], bv0(nb), bv1(nb);
      for (int d = 0; d < D; ++d) {
        blo[d].resize(nb);
        bhi[d].resize(nb);
      }
      for (int b = 0; b < nb; ++b) {
        const int j0 = b * FB, j1 = std::min<int>(n2, j0 + FB);
        bv0[b] = *std::max_element(in.v0 + j0, in.v0 + j1);
        bv1[b] = *std::max_element(in.v1 + j0, in.v1 + j1);
        for (int d = 0; d < D; ++d) {
          blo[d][b] = *std::min_element(cost.ys[d].begin() + j0, cost.ys[d].begin() + j1);
          bhi[d][b] = *std::max_element(cost.ys[d].begin() + j0, cost.ys[d].begin() + j1);
        }
      }
      // the same for the groups of SB consecutive blocks
      enum { SB = TS_CPU_SUPER_BLOCK };
      const int ns = (nb + SB - 1) / SB;
      std::vector<double> slo[D], shi[D], sv0(ns), sv1(ns);
      for (int d = 0; d < D; ++d) {
        slo[d].resize(ns);
        shi[d].resize(ns);
      }
      for (int g = 0; g < ns; ++g) {
        const int b0 = g * SB, b1 = std::min<int>(nb, b0 + SB);
        sv0[g] = *std::max_element(bv0.begin() + b0, bv0.begin() + b1);
        sv1[g] = *std::max_element(bv1.begin() + b0, bv1.begin() + b1);
        for (int d = 0; d < D; ++d) {
          slo[d][g] = *std::min_element(blo[d].begin() + b0, blo[d].begin() + b1);
          shi[d][g] = *std::max_element(bhi[d].begin() + b0, bhi[d].begin() + b1);
        }
      }
#ifdef TS_PRICER_STATS
      long long st_bound = 0, st_float = 0, st_exact = 0;
#endif
      // Error of the float32 reduced cost, with e = 2^-24 and M = max |coordinate|
      // (same bound as gpu_pricer.cu):
      //   inputs rounded to float: relative error e each
      //   t = x - y:  |dt| <= e (|x| + |y|) + e |t| <= 4 e M       (|t| <= 2 M)
      //   t * t:      <= 2 |t| |dt| + e t^2 (+ second order) <= 21 e M^2
      //   s = sum:    <= D (21 + 4) e M^2
      //   (s + u) - v: <= e (|u| + |v|) + e |s + u| + e |rc| <= 3 e (|u| + |v|) + 2 e s
      // total <= e (33 D M^2 + 3 |u| + 3 |v|). Twice that is used, rounded up:
      //   2^-23 * 40 D M^2 + 2^-21 (|u| + |v|)
      const float margin_coord = (float)(1.0000001 * 40.0 * D * M * M / 8388608.0);
      const float c21 = 4.76837158203125e-07f;
#ifdef TS_PRICER_STATS
#pragma omp parallel reduction(+ : st_bound, st_float, st_exact)
#else
#pragma omp parallel num_threads(detail::passThreads(n1))
#endif
      {
        double cb[detail::PRICE_BLOCK], rb[detail::PRICE_BLOCK];
        std::vector<double> slbv(prune ? ns : 0);
        double *slb = slbv.data();
        double lb[SB];
#pragma omp for schedule(dynamic, 16)
        for (int i = 0; i < n1; ++i) {
          const double ui = in.u[i];
          const double *v = in.ku[i] ? in.v1 : in.v0;
          const float *vf = in.ku[i] ? v1f.data() : v0f.data();
          const double *bv = in.ku[i] ? bv1.data() : bv0.data();
          const double aui = std::abs(ui);
          double xd[D];
          const double *lo[D], *hi[D];
          for (int d = 0; d < D; ++d) {
            xd[d] = cost.xs[d][i];
            lo[d] = blo[d].data();
            hi[d] = bhi[d].data();
          }
          if (prune) {
            // lower bound of the reduced costs of every group of blocks, minus
            // a few ulps (the bound and the arcs are not rounded the same way)
            const double *sv = in.ku[i] ? sv1.data() : sv0.data();
            const double *glo[D], *ghi[D];
            for (int d = 0; d < D; ++d) {
              glo[d] = slo[d].data();
              ghi[d] = shi[d].data();
            }
#pragma omp simd
            for (int g = 0; g < ns; ++g) {
              double sq = 0;
              for (int d = 0; d < D; ++d) {
                const double a = glo[d][g] - xd[d], c = xd[d] - ghi[d][g];
                double t = a > c ? a : c;
                t = t > 0 ? t : 0;
                sq += t * t;
              }
              slb[g] = ((sq + ui) - sv[g]) - 1e-15 * (sq + aui + std::abs(sv[g]));
            }
          }
          float xf[D];
          const float *yf[D];
          for (int d = 0; d < D; ++d) {
            xf[d] = (float)cost.xs[d][i];
            yf[d] = ysf[d].data();
          }
          const float uf = (float)ui;
          const float margin_row = margin_coord + c21 * std::abs(uf);
          TopK top(K, -in.tol);
          float thr_f = detail::floatUp(top.thr);
          for (int g = 0; g < ns; ++g) {
            const int b0 = g * SB, b1 = std::min<int>(nb, b0 + SB);
            if (prune) {
              if (slb[g] >= top.thr) {
#ifdef TS_PRICER_STATS
                st_bound += b1 - b0;
#endif
                continue;
              }
              // the same bound for the blocks of the group
#pragma omp simd
              for (int b = b0; b < b1; ++b) {
                double sq = 0;
                for (int d = 0; d < D; ++d) {
                  const double a = lo[d][b] - xd[d], c = xd[d] - hi[d][b];
                  double t = a > c ? a : c;
                  t = t > 0 ? t : 0;
                  sq += t * t;
                }
                lb[b - b0] = ((sq + ui) - bv[b]) - 1e-15 * (sq + aui + std::abs(bv[b]));
              }
            }
            for (int b = b0; b < b1; ++b) {
              const int j0 = b * FB;
              if (prune && lb[b - b0] >= top.thr) {
#ifdef TS_PRICER_STATS
                ++st_bound;
#endif
                continue;
              }
              const int j1 = std::min<int>(n2, j0 + FB);
              // min over the block of rc_float - 2^-21 |v_j|
              float mf = std::numeric_limits<float>::infinity();
#pragma omp simd reduction(min : mf)
              for (int j = j0; j < j1; ++j) {
                float s = 0;
                for (int d = 0; d < D; ++d) {
                  const float t = xf[d] - yf[d][j];
                  s += t * t;
                }
                const float vj = vf[j];
                const float q = ((s + uf) - vj) - c21 * std::abs(vj);
                mf = q < mf ? q : mf;
              }
              if (mf - margin_row < thr_f) {
                detail::priceBlock(cost, i, j0, j1, ui, v, cb, rb, top);
                thr_f = detail::floatUp(top.thr);
#ifdef TS_PRICER_STATS
                ++st_exact;
#endif
              }
#ifdef TS_PRICER_STATS
              else
                ++st_float;
#endif
            }
          }
          count[i] = top.cnt;
          for (int k = 0; k < top.cnt; ++k) {
            Candidate c = {top.rc[k], i, top.j[k]};
            best[(size_t)i * K + k] = c;
          }
        }
      }
#ifdef TS_PRICER_STATS
      {
        const double tot = (double)n1 * nb;
        fprintf(stderr, "  pricer %dx%d: blocks skipped by the bound %.2f%%, by the float filter %.2f%%, priced exactly %.2f%%\n",
                n1, n2, 100 * st_bound / tot, 100 * st_float / tot, 100 * st_exact / tot);
      }
#endif
      detail::appendCandidates(best, count, K, out);
    };
  }

  template <typename CostPolicy>
  class ColGenSimplex {
  public:
    /// STALLED: the plan is feasible, but the last full pass still returned
    /// arcs with a reduced cost below -tol that the simplex could not use
    /// (rounding noise): the optimality is only certified up to
    /// stats().max_violation on the reduced costs.
    enum Status { INFEASIBLE, OPTIMAL, UNBOUNDED, STALLED };

    struct Options {
      int per_row;     ///< arcs asked per row at each full pass (0: 32, or 8 from 20000 rows on, where the passes weigh more than the pivots they save)
      int pool_cap;    ///< maximal number of pool arcs per row
      int block_rows;  ///< rows priced per pivot, the best arc of the block enters (0: 4, or 8 from 1000000 rows on)
      int block_size;  ///< Euler tour block size (0: the power of two at least sqrt(elements / 10))
      bool greedy_start;  ///< start from a greedy basis built on the first pool instead of the artificial star
      int row_group;   ///< consecutive rows visited together by the pool pricing
      int dynamic_tree_min;  ///< rows from which the pivots run on dynamic trees (link-cut tree for the cycle, Euler tour of the arcs for the potentials), 0: never
      double slack;    ///< full passes also return the arcs within slack mean violations of eligibility (0: violated arcs only, < 0: 1, or 0.5 from 20000 rows on)
      int pricing_helpers;      ///< threads that price the rows ahead of the scan of the pool simplex (at most the OpenMP threads minus one), 0: none
      int pricing_helpers_min;  ///< rows from which the pricing helpers run
      bool reenter_leaving;     ///< a leaving arc of the basis goes back to the pool of its row when there is room
      int parallel_tour_min;    ///< nodes from which the Euler tour of the starting basis is built in parallel (list ranking), 0: never
      Options()
          : per_row(0), pool_cap(48), block_rows(0), block_size(0), greedy_start(false), row_group(1), dynamic_tree_min(400000), slack(-1),
            pricing_helpers(6), pricing_helpers_min(100000), reenter_leaving(true), parallel_tour_min(1000000) {}
    };
    struct Pass {
      size_t found, added, pivots;
      double t_full, t_inner;
    };
    struct Stats {
      size_t passes = 0, pivots = 0, rows_scanned = 0, rows_skipped = 0;
      size_t found = 0, added = 0, evicted = 0, pool_arcs = 0;
      size_t cycle_nodes = 0, stem_nodes = 0, moved_elems = 0, chain_blocks = 0;
      int block_size = 0, blocks = 0;
      double t_full = 0, t_inner = 0, t_potentials = 0, t_insert = 0;
      double max_artificial_flow = 0;
      bool stalled = false;  ///< stopped on arcs that the pool pricing refuses
      double max_violation = 0;  ///< when stalled: largest violation of the reduced costs
      bool warm = false;           ///< rerun(): started from the previous basis
      bool warm_repaired = false;  ///< rerun(): the previous basis was not feasible for the new supplies
      size_t warm_bad_arcs = 0;    ///< rerun(): arcs of the previous basis with a negative flow
      std::vector<Pass> log;
    };

    ColGenSimplex(const CostPolicy &cost, int n1, int n2)
      : _cost(cost), _n1(n1), _n2(n2), _n(n1 + n2), _root(n1 + n2), _m((int64_t)n1 * n2),
        MAX(std::numeric_limits<double>::max()) {
      const int all = _n + 1;
      _supply.assign(all, 0);
      // 64-byte nodes aligned on the cache lines
      _nd_store.resize(all + 1);
      _nd = reinterpret_cast<Node *>((reinterpret_cast<uintptr_t>(_nd_store.data()) + 63) & ~(uintptr_t)63);
      for (int u = 0; u < all; ++u) _nd[u].hint = n1 + n2;
      _rh_store.resize(n1 + 1);
      _rh = reinterpret_cast<RowHead *>((reinterpret_cast<uintptr_t>(_rh_store.data()) + 63) & ~(uintptr_t)63);
      _cyc1.assign(all + 1, 0);
      _cyc2.assign(all + 1, 0);
      _pu.resize(n1);
      _pk.resize(n1);
      _v0.resize(n2);
      _v1.resize(n2);
    }

    /// Supplies of the n1 sources (>= 0) and of the n2 targets (<= 0).
    /// Excess supply is allowed (it stays at the sources for free).
    void supply(const double *s1, const double *s2) {
      for (int i = 0; i < _n1; ++i) _supply[i] = s1[i];
      for (int j = 0; j < _n2; ++j) _supply[_n1 + j] = s2[j];
      _supply_dirty = true;
    }

    /// Arcs of a starting basis, replacing the artificial star: they are taken
    /// in the given order and each one ships as much as it can (see
    /// greedyTree). Any list is valid, a good one gives a start close to the
    /// optimum (see colgen_multiscale.h).
    /// Potentials given to the sources that hang from the root in the
    /// starting tree (one per component of the initial arcs), 0 by default.
    /// The components of a warm start are then priced against each other
    /// with meaningful potentials from the first full pass on. Any values
    /// are valid (a non finite one counts as 0): they only move the cost of
    /// artificial arcs that carry no flow.
    void rootOffsets(const double *lo) {
      _root_val.assign(lo, lo + _n1);
      for (int i = 0; i < _n1; ++i)
        if (!std::isfinite(_root_val[i])) _root_val[i] = 0;
    }

    /// Potentials of the sources after run() (the reduced cost of the arc
    /// (i, j) is cost + potential of i - potential of j), up to a constant.
    /// NaN for the sources that a costly artificial arc separates from most
    /// of the others.
    void sourcePotentials(std::vector<double> &lo) const {
      long ones = 0;
      for (int i = 0; i < _n1; ++i) ones += _pk[i] == 1;
      const int kref = 2 * ones > _n1 ? 1 : 0;
      lo.resize(_n1);
      for (int i = 0; i < _n1; ++i) lo[i] = _pk[i] == kref ? _pu[i] : std::numeric_limits<double>::quiet_NaN();
    }

    void initialArcs(const std::vector<int> &ai, const std::vector<int> &aj) {
      _init_i = ai;
      _init_j = aj;
    }

    Status run(const Pricer &pricer, const Options &opt = Options()) {
      _stats = Stats();
      _ptour_min = opt.parallel_tour_min;
      init(opt, _init_i.empty());
      if (!_init_i.empty()) {
        std::vector<GArc> arcs(_init_i.size());
#pragma omp parallel for schedule(static) if (arcs.size() >= 200000)
        for (size_t a = 0; a < arcs.size(); ++a) {
          GArc g = {_cost.cost(_init_i[a], _init_j[a]), _init_i[a], _init_j[a]};
          arcs[a] = g;
        }
        greedyTree(arcs);
      }
      _pool_cap = opt.pool_cap;
      _pool_j.assign((size_t)_n1 * _pool_cap, 0);
      _pool_c.assign((size_t)_n1 * _pool_cap, 0);
      _pool_cnt.assign(_n1, 0);
      _supply_dirty = false;
      _has_basis = true;
      return solve(pricer, opt);
    }

    /// Solves again from the basis of the previous run, after a change of the
    /// supplies (supply()) and / or of the costs (cost policy modified in
    /// place; the pricer must price the new costs). The tree and the pool are
    /// kept, zero flow arcs included: the flows are recomputed from the
    /// supplies and the potentials from the costs, in O(n). If the basis is
    /// still optimal a single full pass certifies it without any pivot.
    /// If the previous basis is not feasible for the new supplies (an arc
    /// would carry a negative flow), it is repaired: its arcs ship greedily
    /// what they can, the rest goes through the artificial arcs.
    Status rerun(const Pricer &pricer, const Options &opt = Options()) {
      if (!_has_basis || opt.pool_cap != _pool_cap) return run(pricer, opt);
      _stats = Stats();
      _stats.warm = true;
      _max_cost = _cost.maxCost();
      _art_cost = (_max_cost + 1) * _n;
      _seq.clear();
      for (int b = _nd[_root].blk[0]; b >= 0; b = _bnext[b]) {
        const int *d = &_bel[(size_t)b * _C + _bstart[b]];
        _seq.insert(_seq.end(), d, d + _bsize[b]);
      }
      // Post order walk (children before parents): costs of the tree arcs,
      // and flows = net supply of the subtrees
      double total = 0;
      std::vector<double> net(_n + 1, 0);
      for (int u = 0; u < _n; ++u) {
        net[u] = _supply[u];
        total += std::abs(_supply[u]);
      }
      const double ftol = 8 * std::numeric_limits<double>::epsilon() * total;
      std::vector<int> stack;
      std::vector<GArc> arcs;
      size_t bad = 0;
      for (size_t a = 0; a < _seq.size(); ++a) {
        int u = (_seq[a] & 1) ? -1 : _seq[a] >> 1;
        if (u >= 0) {
          if (u != _root) stack.push_back(u);
          continue;
        }
        u = stack.back();
        stack.pop_back();
        Node &nd = _nd[u];
        double f = net[u];
        net[nd.parent] += f;
        if (std::abs(f) <= ftol) f = 0;
        if (nd.parent == _root) {
          // artificial arc: free towards the root (excess), costly from the root (deficit)
          if (_supply_dirty) {
            nd.forward = f >= 0;
            nd.nflow = std::abs(f);
          }
          nd.pcost = nd.forward ? 0 : _art_cost;
        } else {
          GArc g = {0, u < _n1 ? u : nd.parent, (u < _n1 ? nd.parent : u) - _n1};
          g.c = nd.pcost = _cost.cost(g.i, g.j);
          arcs.push_back(g);
          if (_supply_dirty) {
            nd.nflow = nd.forward ? f : -f;
            // (a zero flow arc must point to its parent: strongly feasible tree)
            if (nd.nflow < 0 || (nd.nflow == 0 && !nd.forward)) ++bad;
          }
        }
      }
      _supply_dirty = false;
      _stats.warm_bad_arcs = bad;
      if (bad) {
        // the post order is a leaf elimination order of the previous basis
        _stats.warm_repaired = true;
        greedyTree(arcs);
      }
      const size_t CAPs = (size_t)_pool_cap;
#pragma omp parallel for schedule(static)
      for (int i = 0; i < _n1; ++i)
        for (int k = 0; k < _pool_cnt[i]; ++k) _pool_c[i * CAPs + k] = _cost.cost(i, _pool_j[i * CAPs + k]);
      return solve(pricer, opt);
    }

  private:
    // ---- Pricing helpers. On large problems, the pool simplex spends most of
    // its scan pricing rows that turn out to have no eligible arc. Threads
    // next to the one that pivots price the rows just ahead of its scan:
    // they refresh the keys of the rows, and write for each chunk of
    // HELP_CHUNK scan positions the least key of its rows, on which the scan
    // skips the whole chunk.
    //
    // A key must bound the reduced costs of its row as the keys of the scan
    // do, so a helper must not read the tree while a pivot changes it. The
    // pivoting thread makes _hseq odd before it changes the tree (the link-cut
    // part of the dynamic pivot only reads it) and even after; a helper drops
    // what it priced if the sequence moved meanwhile. A pivot also resets the
    // key of the row whose arc leaves the tree, and the minimum of its chunk:
    // a helper that wrote one of them reads the sequence again after a full
    // fence and resets it if a pivot started.
    enum { HELP_CHUNK = 128, HELP_LEAD = 1, HELP_WINDOW = 32 };  // in chunks
    // _hseq, written twice per pivot and read by the helpers at each row,
    // and _hmain, written at each block of the scan, on their own cache lines
    char _hpad0[64];
    size_t _hseq = 0;
    char _hpad1[64];
    size_t _hmain = 0;  // scan position of the pivoting thread
    char _hpad2[64];
    int _hstop = 0;
    bool _hon = false;
    std::vector<double> _cmin;  // least key of each chunk

    void helpOdd() {
      if (_hon) __atomic_store_n(&_hseq, _hseq + 1, __ATOMIC_SEQ_CST);
    }
    void helpEven() {
      if (_hseq & 1) __atomic_store_n(&_hseq, _hseq + 1, __ATOMIC_SEQ_CST);
    }
    void helpKill(int pos) {
      if (_hon) _cmin[pos / HELP_CHUNK] = -MAX;
    }

    void helpRun(int h, int H, bool dyn) {
      const size_t CAP = (size_t)_pool_cap;
      const double eps = std::numeric_limits<double>::epsilon();
      const int n1 = _n1;
      const size_t nch = ((size_t)n1 + HELP_CHUNK - 1) / HELP_CHUNK;
      double *const keyv = _keyv.data();
      double *const cmin = _cmin.data();
      const int *const row_at = _row_at.data();
      // chunks are numbered along the scan: pass over the rows * nch + chunk
      size_t v = 0, seen = (size_t)-1;
      while (!__atomic_load_n(&_hstop, __ATOMIC_RELAXED)) {
        const size_t sq = __atomic_load_n(&_hseq, __ATOMIC_ACQUIRE);
        if (sq & 1) {
          TS_PAUSE();
          continue;
        }
        if (sq != seen) {  // after a pivot, start again right ahead of the scan
          seen = sq;
          v = 0;
        }
        const size_t ms = __atomic_load_n(&_hmain, __ATOMIC_RELAXED);
        const size_t vm = (ms / (size_t)n1) * nch + (ms % (size_t)n1) / HELP_CHUNK;
        if (v < vm + HELP_LEAD) {
          v = vm + HELP_LEAD;
          v += (size_t)((h - (int)(v % H) + H) % H);
        }
        if (v > vm + HELP_WINDOW) {
          TS_PAUSE();
          continue;
        }
        const size_t c = v % nch;
        const int p0 = (int)(c * HELP_CHUNK), p1 = (int)std::min((size_t)n1, (c + 1) * HELP_CHUNK);
        double st;
        __atomic_load(&_shift_total, &st, __ATOMIC_RELAXED);
        double cm = MAX;
        bool moved = false;
        for (int p = p0; p < p1; ++p) {
          const double kp = keyv[p];
          if (kp - st > 8 * eps * st) {
            cm = std::min(cm, kp);
            continue;
          }
          const int i = row_at[p];
          const RowHead &rh = _rh[i];
          const size_t base = (size_t)i * CAP;
          const int cnt = rh.cnt;
          const Node &ei = _nd[i];
          const double lo_i = ei.val + _blazy[ei.blk[0]];
          const int k_i = ei.k + _bklazy[ei.blk[0]];
          const uint64_t tm = rh.tmask;
          double row_min = MAX;
          for (int k = 0; k < cnt; ++k) {
            const int j = k < ROW_INLINE ? rh.j[k] : _pool_j[base + k];
            const double cc = k < ROW_INLINE ? rh.c[k] : _pool_c[base + k];
            const int t = n1 + j;
            const Node &et = _nd[t];
            const double rc = (cc + (lo_i - (et.val + _blazy[et.blk[0]]))) + (k_i - (et.k + _bklazy[et.blk[0]])) * _art_cost;
            if (rc < row_min && (dyn ? !((tm >> k) & 1) : (ei.parent != t && et.parent != i))) row_min = rc;
          }
          __atomic_thread_fence(__ATOMIC_ACQUIRE);
          if (__atomic_load_n(&_hseq, __ATOMIC_RELAXED) != sq) {
            moved = true;
            break;
          }
          const double key = row_min >= MAX ? MAX : st + row_min;
          keyv[p] = key;
          cm = std::min(cm, key);
          __atomic_thread_fence(__ATOMIC_SEQ_CST);
          if (__atomic_load_n(&_hseq, __ATOMIC_RELAXED) != sq) {
            keyv[p] = -MAX;
            moved = true;
            break;
          }
        }
        if (moved) continue;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(&_hseq, __ATOMIC_RELAXED) != sq) continue;
        cmin[c] = cm;
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (__atomic_load_n(&_hseq, __ATOMIC_RELAXED) != sq) {
          cmin[c] = -MAX;
          continue;
        }
        v += H;
      }
    }

    // Runs the helpers during one pool simplex (scope of a pass)
    struct HelpGuard {
      ColGenSimplex &s;
      std::vector<std::thread> th;
      bool on;
      HelpGuard(ColGenSimplex &s_, int H, bool dyn, size_t seq) : s(s_), on(H > 0) {
        if (!on) return;
        // the helpers read the block offsets: no reallocation while they run
        // (newBlock() stops at 65535 blocks)
        s._blazy.reserve(65536);
        s._bklazy.reserve(65536);
        s._cmin.assign((s._n1 + HELP_CHUNK - 1) / HELP_CHUNK, -s.MAX);
        s._hstop = 0;
        s._hmain = seq;
        s._hon = true;
#ifdef __linux__
        // next to the pivoting thread if it is bound to one CPU (shared cache)
        cpu_set_t self;
        const bool bound = !pthread_getaffinity_np(pthread_self(), sizeof(self), &self) && CPU_COUNT(&self) == 1;
        const int cpu = sched_getcpu();
#endif
        for (int h = 0; h < H; ++h) {
          th.push_back(std::thread(&ColGenSimplex::helpRun, &s, h, H, dyn));
#ifdef __linux__
          if (bound && cpu >= 0 && cpu + 1 + h < CPU_SETSIZE) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(cpu + 1 + h, &cs);
            pthread_setaffinity_np(th.back().native_handle(), sizeof(cs), &cs);  // may fail outside the cpuset: then unbound
          }
#endif
        }
      }
      ~HelpGuard() {
        if (!on) return;
        __atomic_store_n(&s._hstop, 1, __ATOMIC_RELAXED);
        for (size_t q = 0; q < th.size(); ++q) th[q].join();
        s._hon = false;
        if (s._hseq & 1) ++s._hseq;
      }
    };

    Status solve(const Pricer &pricer, const Options &opt) {
      typedef std::chrono::steady_clock clk;
      const int CAP = opt.pool_cap;
      std::vector<Candidate> cands;
      _next_row = 0;
      _shift_total = 0;
      _viol_sum = 0;
      _viol_cnt = 0;
#ifdef TS_PROFILE
      _prof_last = __rdtsc();
#endif
      // The rows are visited with a stride of about n1 / golden ratio, coprime
      // with n1: every row is visited once per round, but consecutive visits
      // are far apart, whatever the order of the points (a spatially sorted
      // input is good for the caches but a sequential scan of it is a very
      // bad pricing rule).
      // The rows are visited by groups of consecutive rows (their arcs share
      // the same targets when the input is spatially sorted), the groups with
      // the stride.
      const int RG = std::max(1, opt.row_group), ngroups = (_n1 + RG - 1) / RG;
      int stride = std::max(1, (int)(0.6180339887498949 * ngroups));
      while (gcd(stride, ngroups) != 1) ++stride;
      if (stride >= ngroups) stride = 1;
      // The keys of the rows are stored in the order of the visits: most of
      // the rows are skipped, and skipping one reads its key only (a
      // sequential read instead of a cache miss per row).
      _row_at.resize(_n1);
      _row_pos.resize(_n1);
      _keyv.assign(_n1, -MAX);
      {
        RowIter it0(RG, stride, ngroups, _n1);
        for (int p = 0; p < _n1; ++p) {
          const int i = it0.step();
          _row_at[p] = i;
          _row_pos[i] = p;
        }
      }
      const double *const keyv = _keyv.data();
      const int *const row_at = _row_at.data();
      int p_scan = 0, p_la = 0, p_key = 0;
#define TS_NEXT_POS(p) (p + 1 == _n1 ? 0 : p + 1)
      // Lookahead: the order of the rows is known in advance and far from
      // sequential, so a second cursor runs ahead of the scan and loads what
      // the rows it will not skip are going to read (in three stages: row,
      // nodes of the targets, their elements), and a third one loads the
      // keys ahead of the second. Hints only: the scan decides by itself.
      enum { LA_Q = 64, LA_DEPTH = 12, LA_STAGE = 4, LA_KEYS = 48 };
      const int la_max = _n1 >= 4096 ? 512 : 0;  // rows between the scan and the lookahead cursor
      int la_rows[LA_Q];
      size_t la_seq[LA_Q];
      unsigned la_head = 0, la_tail = 0;
      size_t seq = 0, seq_la = 0;
      if (la_max)
        for (int q = 0; q < LA_KEYS; ++q) {
          __builtin_prefetch(&_rh[row_at[p_key]]);
          p_key = TS_NEXT_POS(p_key);
        }
      enum { MAX_BLOCK_ROWS = 64 };
      const int BR = std::max(1, std::min<int>(opt.block_rows > 0 ? opt.block_rows : (_n1 >= 1000000 ? 8 : 4), MAX_BLOCK_ROWS));
      const double eps = std::numeric_limits<double>::epsilon();
      while (true) {
        // ---- full pass: every arc, potentials rebuilt from the tree
        clk::time_point t0 = clk::now();
        const double max_lo = rebuildPotentials();
        clk::time_point t1 = clk::now();
        _stats.t_potentials += sec(t0, t1);
        PricingInput in;
        in.u = _pu.data();
        in.ku = _pk.data();
        in.v0 = _v0.data();
        in.v1 = _v1.data();
        _tol = 16 * eps * (_max_cost + max_lo);
        // From the second pass on, the arcs that are close to violation are
        // asked too (reduced cost below slack times the mean violation of
        // the arcs that entered since the previous pass): they let the pool
        // simplex follow the cascades of small violations without a full pass.
        const bool large = _n1 >= 20000;
        const double oslack = opt.slack >= 0 ? opt.slack : (large ? 0.5 : 1.0);
        const double slack = oslack > 0 && _viol_cnt > 0 ? oslack * (_viol_sum / _viol_cnt) : 0;
        _viol_sum = 0;
        _viol_cnt = 0;
        in.tol = slack > _tol ? -slack : _tol;
        in.max_abs = max_lo;
        in.per_row = opt.per_row > 0 ? opt.per_row : (large ? 8 : 32);
        cands.clear();
        pricer(in, cands);
        clk::time_point t2 = clk::now();
        _stats.t_full += sec(t1, t2);
        ++_stats.passes;
        size_t violated = 0;
        for (size_t c = 0; c < cands.size(); ++c) violated += cands[c].rc < -_tol;
        _stats.found += violated;
        if (violated == 0) break;  // certificate: no arc with a negative reduced cost
        const size_t added = insertInPool(cands, CAP);
        clk::time_point t3 = clk::now();
        _stats.t_insert += sec(t2, t3);
        _stats.added += added;
        if (opt.greedy_start && _stats.passes == 1) greedyStart(CAP);

        syncRowHeads();
#ifdef TS_CHECK
        static const int dyn_check = getenv("TS_DYN_CHECK") ? atoi(getenv("TS_DYN_CHECK")) : 0;
#endif
        // dynamic trees: the row masks hold one bit per pool slot
        const bool dyn = opt.dynamic_tree_min > 0 && _n1 >= opt.dynamic_tree_min && CAP <= 64;
        if (dyn && !_dyn) {
          dynEnter();
        }
        TS_TICK(7)
        const bool reenter = opt.reenter_leaving;
        // ---- sequential simplex on the pool
        size_t pass_pivots = 0;
        int idle = 0;  // rows scanned since the last pivot
        int helpers = 0;
        if (opt.pricing_helpers > 0 && _n1 >= opt.pricing_helpers_min) {
#ifdef _OPENMP
          helpers = std::min(opt.pricing_helpers, omp_get_max_threads() - 1);
#endif
#ifdef TS_CHECK
          if (dyn_check > 0) helpers = 0;  // the checks leave the dynamic mode
#endif
        }
        HelpGuard hg(*this, helpers, dyn, seq);
        while (idle < _n1) {
          TS_TICK(4)
          if (hg.on) __atomic_store_n(&_hmain, seq, __ATOMIC_RELAXED);
          double best = -_tol;
          int bi = -1, bj = -1;
          // Rows of the block (the rows that cannot have an eligible arc are
          // skipped), then three stages so that the cache misses of the
          // block overlap: nodes of the targets, their elements, reduced costs.
          int rows[MAX_BLOCK_ROWS], rpos[MAX_BLOCK_ROWS], nr = 0;
          while (nr < BR && idle < _n1) {
            while (!hg.on && la_tail - la_head < LA_DEPTH && seq_la < seq + la_max) {
              if (!(keyv[p_key] - _shift_total > 8 * eps * _shift_total)) __builtin_prefetch(&_rh[row_at[p_key]]);
              p_key = TS_NEXT_POS(p_key);
              const int pl = p_la;
              p_la = TS_NEXT_POS(p_la);
              ++seq_la;
              if (keyv[pl] - _shift_total > 8 * eps * _shift_total) continue;
              const int i = row_at[pl];
              const RowHead &h = _rh[i];
              la_rows[la_tail % LA_Q] = i;
              la_seq[la_tail % LA_Q] = seq_la;
              ++la_tail;
              __builtin_prefetch(&_nd[i]);
              const int cnt = h.cnt;
              for (int k = 0; k < (cnt < ROW_INLINE ? cnt : ROW_INLINE); ++k) __builtin_prefetch(&_nd[_n1 + h.j[k]]);
              if (cnt > ROW_INLINE) {
                __builtin_prefetch(&_pool_j[(size_t)i * CAP + ROW_INLINE]);
                __builtin_prefetch(&_pool_c[(size_t)i * CAP + ROW_INLINE]);
              }
            }
            if (hg.on && p_scan % HELP_CHUNK == 0) {
              const double cm = _cmin[p_scan / HELP_CHUNK];
              if (cm - _shift_total > 8 * eps * _shift_total) {  // the whole chunk of the helpers
                const int len = std::min((int)HELP_CHUNK, _n1 - p_scan);
                p_scan = p_scan + len == _n1 ? 0 : p_scan + len;
                seq += len;
                idle += len;
                _stats.rows_scanned += len;
                _stats.rows_skipped += len;
                continue;
              }
            }
            const int ps = p_scan;
            p_scan = TS_NEXT_POS(p_scan);
            ++seq;
            while (la_head != la_tail && la_seq[la_head % LA_Q] <= seq) ++la_head;
            ++idle;
            ++_stats.rows_scanned;
#ifndef TS_NO_ROW_SKIP
            // A pivot changes a reduced cost by at most the shift of the
            // potentials of its subtree: the row cannot have an eligible arc
            // before the sum of the shifts exceeds the margin it had when it
            // was last scanned.
            if (keyv[ps] - _shift_total > 8 * eps * _shift_total) {
              ++_stats.rows_skipped;
              continue;
            }
#endif
            const int i = row_at[ps];
            rpos[nr] = ps;
            rows[nr++] = i;
            __builtin_prefetch(&_nd[i]);
          }
          for (int r = 0; r < nr; ++r) {
            const RowHead &h = _rh[rows[r]];
            const size_t base = (size_t)rows[r] * CAP;
            const int cnt = h.cnt;
            for (int k = 0; k < (cnt < ROW_INLINE ? cnt : ROW_INLINE); ++k) __builtin_prefetch(&_nd[_n1 + h.j[k]]);
            for (int k = ROW_INLINE; k < cnt; ++k) __builtin_prefetch(&_nd[_n1 + _pool_j[base + k]]);
          }
          for (int r = 0; r < nr; ++r) {
            const int i = rows[r];
            RowHead &h = _rh[i];
            const size_t base = (size_t)i * CAP;
            const int cnt = h.cnt;
            const Node &ei = _nd[i];
            const double lo_i = ei.val + _blazy[ei.blk[0]];
            const int k_i = ei.k + _bklazy[ei.blk[0]];
            double row_min = MAX;
            const uint64_t tm = h.tmask;
            for (int k = 0; k < cnt; ++k) {
              const int j = k < ROW_INLINE ? h.j[k] : _pool_j[base + k];
              const double c = k < ROW_INLINE ? h.c[k] : _pool_c[base + k];
              const int t = _n1 + j;
              const Node &et = _nd[t];
              const double rc = (c + (lo_i - (et.val + _blazy[et.blk[0]]))) + (k_i - (et.k + _bklazy[et.blk[0]])) * _art_cost;
              if (rc < row_min && (dyn ? !((tm >> k) & 1) : (ei.parent != t && et.parent != i))) {
                row_min = rc;
                if (rc < best) {
                  best = rc;
                  _bk = k;
                  bi = i;
                  bj = j;
                  in_c = c;
                }
              }
            }
            _keyv[rpos[r]] = row_min >= MAX ? MAX : _shift_total + row_min;
          }
          if (bi < 0) continue;
          in_s = bi;
          in_t = _n1 + bj;
          TS_TICK(0)
          if (dyn) {
            if (!dynPivot()) {
              dynExit();
              return UNBOUNDED;
            }
            TS_TICK(1)
#ifdef TS_CHECK
            if (dyn_check > 0 && (pass_pivots + 1) % dyn_check == 0) {
              dynExit();
              checkTree();
              checkFlows();
              dynEnter();
            }
#endif
          } else {
            findCycle();
            if (delta >= MAX) return UNBOUNDED;
            TS_TICK(1)
            helpOdd();
            changeFlow();
            TS_TICK(2)
            updateTree();
            TS_TICK(3)
          }
          // a leaving arc of the old basis may become attractive again: it
          // goes back to the pool of its row if there is room
          if (reenter && u_out != _root && v_out != _root) {
            const int i = std::min(u_out, v_out), j = std::max(u_out, v_out) - _n1;
            const size_t base = (size_t)i * CAP;
            const int cnt = _pool_cnt[i];
            bool has = false;
            for (int k = 0; k < cnt; ++k)
              if (_pool_j[base + k] == j) has = true;
            if (!has && cnt < (int)CAP) {
              const double c = _cost.cost(i, j);
              _pool_j[base + cnt] = j;
              _pool_c[base + cnt] = c;
              if (cnt < ROW_INLINE) {
                _rh[i].j[cnt] = j;
                _rh[i].c[cnt] = c;
              }
              _rh[i].cnt = _pool_cnt[i] = cnt + 1;
              if (dyn) _rh[i].tmask &= ~((uint64_t)1 << cnt);
              _keyv[_row_pos[i]] = -MAX;
              helpKill(_row_pos[i]);
            }
          }
          helpEven();
          ++pass_pivots;
          idle = 0;
#ifdef TS_CHECK
          if (!dyn) checkTree();
#endif
        }
        clk::time_point t4 = clk::now();
        _stats.t_inner += sec(t3, t4);
        _stats.pivots += pass_pivots;
        Pass p = {violated, added, pass_pivots, sec(t1, t2), sec(t3, t4)};
        _stats.log.push_back(p);
        if (pass_pivots == 0 && !((opt.greedy_start || !_init_i.empty()) && _stats.passes == 1)) {
          _stats.stalled = true;  // the full pass only returns arcs within the rounding noise
          for (size_t c = 0; c < cands.size(); ++c) _stats.max_violation = std::max(_stats.max_violation, -cands[c].rc);
          break;
        }
      }
#ifdef TS_PROFILE
      if (_n1 >= 50000) {
        const double tot = (double)(_prof[0] + _prof[1] + _prof[2] + _prof[3] + _prof[4] + _prof[5] + _prof[6]);
        fprintf(stderr, "  profile n1=%d pivots=%zu: scan %.1f%% findCycle %.1f%% changeFlow %.1f%% tour %.1f%% stem/succ %.1f%% other %.1f%% (%.2f Gcycles)\n",
                _n1, _stats.pivots, 100 * _prof[0] / tot, 100 * _prof[1] / tot, 100 * _prof[2] / tot, 100 * _prof[5] / tot,
                100 * (_prof[3] + _prof[6]) / tot, 100 * _prof[4] / tot, tot / 1e9);
      }
#endif
      for (int i = 0; i < _n1; ++i) _stats.pool_arcs += _pool_cnt[i];
      if (_dyn) {
        dynExit();
      }
      _stats.block_size = _S;
      for (int b = _nd[_root].blk[0]; b >= 0; b = _bnext[b]) ++_stats.blocks;

      // Feasibility: no flow may remain on the costly artificial arcs
      double total = 0, residual = 0;
      for (int u = 0; u < _n; ++u) {
        total += std::abs(_supply[u]);
        if (_nd[u].parent == _root && !_nd[u].forward && _nd[u].nflow > residual) residual = _nd[u].nflow;
      }
      _stats.max_artificial_flow = residual;
#ifdef TS_CHECK
      checkTree();
      checkFlows();
#endif
      if (residual > 1e-9 * total) return INFEASIBLE;
      return _stats.stalled ? STALLED : OPTIMAL;
    }

  public:

    double totalCost() const {
      double c = 0;
      for (int u = 0; u < _n; ++u)
        if (_nd[u].parent != _root) c += _nd[u].nflow * _nd[u].pcost;
      return c;
    }

    template <typename F>
    void forEachFlow(F f) const {
      for (int u = 0; u < _n; ++u)
        if (_nd[u].parent != _root && _nd[u].nflow != 0) {
          if (u < _n1) f(u, _nd[u].parent - _n1, _nd[u].nflow);
          else f(_nd[u].parent, u - _n1, _nd[u].nflow);
        }
    }

    /// Dual values (valid after run(): the potentials are rebuilt before the last pass)
    double potentialSource(int i) const { return lo(i) + (kk(i) - _kmin) * _art_cost; }
    double potentialTarget(int j) const { return lo(_n1 + j) + (kk(_n1 + j) - _kmin) * _art_cost; }

    const Stats &stats() const { return _stats; }

  private:
    const CostPolicy &_cost;
    const int _n1, _n2, _n, _root;
    int _ptour_min = 1000000;
    const int64_t _m;
    const double MAX;

    // ---- spanning tree: arc of u = arc between u and its parent
    // (the arc is artificial when the parent is the root)
    // One cache line per node: the tree walks, the pool pricing and the
    // Euler tour all read the same line.
    struct Node {
      double nflow, pcost;  // flow and cost of the arc
      double val;           // potential: lo = val + _blazy[blk[0]]
      int parent, succ_num; // parent, size of the subtree
      int k;                // potential: k = k + _bklazy[blk[0]]
      int hint;             // an ancestor of the node (may be stale: prefetch only)
      int forward;          // arc directed from the node to its parent
      unsigned short blk[2], pos[2];  // Euler tour: block and index in the block of the down and up elements
      int pad[3];
    };
    std::vector<Node> _nd_store;
    Node *_nd;
    std::vector<double> _supply, _pu, _v0, _v1;
    std::vector<signed char> _pk;

    // ---- Euler tour of the tree. Every node but the root has a "down"
    // element (entering the node, 2 * u) and an "up" element (leaving it,
    // 2 * u + 1); the subtree of u is the range [down(u), up(u)]. The root
    // has a single element, the first of the sequence. The potential of a
    // node is relative to the offset of the block of its down element.
    inline unsigned short &eblk(int h) { return _nd[h >> 1].blk[h & 1]; }
    inline unsigned short &epos(int h) { return _nd[h >> 1].pos[h & 1]; }
    inline unsigned short eblk(int h) const { return _nd[h >> 1].blk[h & 1]; }
    inline unsigned short epos(int h) const { return _nd[h >> 1].pos[h & 1]; }
    template <bool DY> inline unsigned short &gblk(int h) { return DY ? _de[h].blk : _nd[h >> 1].blk[h & 1]; }
    template <bool DY> inline unsigned short &gpos(int h) { return DY ? _de[h].pos : _nd[h >> 1].pos[h & 1]; }
    // ---- dynamic mode (large problems): the tree is a link-cut tree whose
    // nodes are the vertices and the arcs, and the elements of the Euler tour
    // belong to the arcs (2s: traversal arriving at a0, 2s+1: at a1), so that
    // a pivot never walks its cycle.
    struct DElem { unsigned short blk, pos; int own; };   // own: node whose potential follows the element
    struct DSlot { double c; int a0, a1, tl, pad; };      // tl: tail of the arc
    struct LN { int c[2], p; unsigned char rev, up, arc, pad; int sz, vt; double f, mnU, mnD, lz; };  // sz, vt: vertices of the splay subtree / of the virtual children
    std::vector<DElem> _de;
    std::vector<DSlot> _ds;
    std::vector<LN> _ln;
    std::vector<int> _anc, _lstk, _sstk, _gpos;
    bool _dyn = false;
    // arcs of the tree between a source and a target (open addressing, 0 = empty)
    struct FreeDel {
      void operator()(void *p) const { free(p); }
    };
    std::unique_ptr<uint64_t[], FreeDel> _th;  // zeroed pages, first touched by the insertions
    uint64_t _th_mask = 0;
    static inline uint64_t thKey(int i, int t) { return ((uint64_t)(unsigned)i << 32 | (unsigned)t) + 1; }
    inline uint64_t thHome(uint64_t k) const { return (k * 0x9E3779B97F4A7C15ull >> 20) & _th_mask; }
    inline bool thHas(int i, int t) const {
      const uint64_t k = thKey(i, t);
      for (uint64_t p = thHome(k);; p = (p + 1) & _th_mask) {
        if (_th[p] == k) return true;
        if (!_th[p]) return false;
      }
    }
    inline void thInsert(int i, int t) {
      const uint64_t k = thKey(i, t);
      uint64_t p = thHome(k);
      while (_th[p]) p = (p + 1) & _th_mask;
      _th[p] = k;
    }
    inline void thErase(int i, int t) {
      const uint64_t k = thKey(i, t);
      uint64_t p = thHome(k);
      while (_th[p] != k) {
        if (!_th[p]) return;
        p = (p + 1) & _th_mask;
      }
      for (uint64_t q = (p + 1) & _th_mask; _th[q]; q = (q + 1) & _th_mask) {
        const uint64_t h = thHome(_th[q]);
        if (((q - h) & _th_mask) >= ((q - p) & _th_mask)) {
          _th[p] = _th[q];
          p = q;
        }
      }
      _th[p] = 0;
    }
    int _bk = 0;
    int _sent;                    // element of the root
    int _S, _C;                   // maximal size of a merged block, capacity of a block (2 * _S)
    std::vector<int> _bel;        // elements of block b: _bel[b * _C + _bstart[b] ...], _bsize[b] of them
    std::vector<int> _bstart, _bsize, _bnext, _bprev, _bklazy, _bfree, _seq, _stem_k;
    std::vector<unsigned> _stem_pos;
    std::vector<double> _blazy, _stem_lo;

    // ---- pool: up to CAP arcs per row
    std::vector<int> _pool_j, _pool_cnt, _init_i, _init_j;
    std::vector<double> _pool_c;
    std::vector<size_t> _ins_group;
    std::vector<double> _root_val;  // rootOffsets()

    enum { HINT_DIST = 8 };
    std::vector<int> _path;
    // Nodes of the cycle of the current pivot, from in_s and from in_t up to
    // the join node (excluded): the walk that finds the cycle is the only one
    // that chases the parent pointers, the others read these arrays.
    std::vector<int> _cyc1, _cyc2;
    int _cyc1_n, _cyc2_n, _out_idx;
    // Head of a row of the pool, one cache line: what the pool pricing reads
    // (copy of the first arcs of the row, see syncRowHeads()).
    enum { ROW_INLINE = 4 };
    struct RowHead {
      uint64_t tmask;  // dynamic mode: arcs of the row that are in the tree
      int cnt;     // number of arcs of the row
      int j[5];
      double c[4];
    };
    std::vector<RowHead> _rh_store;
    RowHead *_rh;
    double _shift_total;           // sum of the potential shifts of the pivots
    double _viol_sum;              // sum and number of the violations of the arcs entered since the last full pass
    size_t _viol_cnt;
    double _art_cost, _max_cost, _tol;
    int _kmin, _next_row;
    std::vector<double> _keyv;           // key of the row visited at each position
    std::vector<int> _row_at, _row_pos;  // row of a position of the visiting order, and back
    int _pool_cap = 0;
    bool _has_basis = false, _supply_dirty = false;

    // Current pivot
    int in_s, in_t;
    double in_c, in_flow, delta;
    int join, u_in, v_in, u_out, v_out;

    Stats _stats;
#ifdef TS_PROFILE
    unsigned long long _prof[8] = {0, 0, 0, 0, 0, 0, 0, 0}, _prof_last = 0;
#endif

    // Order of the rows of the pool pricing: groups of rg consecutive rows,
    // the groups with a stride coprime with their number
    struct RowIter {
      int next, left, group;
      const int rg, stride, ngroups, n1;
      RowIter(int rg_, int stride_, int ngroups_, int n1_)
        : next(0), left(std::min(rg_, n1_)), group(0), rg(rg_), stride(stride_), ngroups(ngroups_), n1(n1_) {}
      inline int step() {
        const int i = next++;
        if (--left == 0) {
          group = group + stride >= ngroups ? group + stride - ngroups : group + stride;
          next = group * rg;
          left = std::min(rg, n1 - next);
        }
        return i;
      }
    };

    static int gcd(int a, int b) {
      while (b) {
        const int t = a % b;
        a = b;
        b = t;
      }
      return a;
    }
    static double sec(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
      return std::chrono::duration<double>(b - a).count();
    }

    inline double lo(int u) const {
      const Node &e = _nd[u];
      return e.val + _blazy[e.blk[0]];
    }
    inline int kk(int u) const {
      const Node &e = _nd[u];
      return e.k + _bklazy[e.blk[0]];
    }

    // Artificial star: sources are linked to the root by a free arc
    // (u -> root, cost 0), targets by a costly one (root -> u, cost ART_COST).
    void init(const Options &opt, bool tree = true) {
      _max_cost = _cost.maxCost();
      _art_cost = (_max_cost + 1) * _n;
      _nd[_root].parent = -1;
      _nd[_root].succ_num = _n + 1;
      _nd[_root].nflow = 0;
      _nd[_root].pcost = 0;
      _nd[_root].forward = false;
      // (sequential on purpose: the nodes stay in the memory of the thread
      // that runs the pivots)
      for (int u = 0; u < _n; ++u) {
        _nd[u].parent = _root;
        _nd[u].succ_num = 1;
        if (u < _n1) {
          _nd[u].forward = true;
          _nd[u].pcost = 0;
          _nd[u].nflow = _supply[u];
        } else {
          _nd[u].forward = false;
          _nd[u].pcost = _art_cost;
          _nd[u].nflow = -_supply[u];
        }
      }

      // Euler tour: root, then (down, up) for every node
      const int N = 2 * _n + 1;
      _sent = 2 * _n;
      _seq.clear();
      if (tree) {
        _seq.push_back(_sent);
        for (int u = 0; u < _n; ++u) {
          _seq.push_back(2 * u);
          _seq.push_back(2 * u + 1);
        }
      }
      int S = opt.block_size;
      if (S <= 0) {
        S = 32;
        while ((double)S * S < 0.1 * N) S *= 2;  // 10M points: 2048 rather than 4096
      }
      _S = std::max(4, std::min(S, 16384));
      _C = 2 * _S;
      const int nb = N / std::max(1, 3 * _S / 4) + 2 * (N / _S) + 64;
      _bel.assign((size_t)nb * _C, 0);
      _bstart.assign(nb, 0);
      _bsize.assign(nb, 0);
      _bnext.assign(nb, -1);
      _bprev.assign(nb, -1);
      _bklazy.assign(nb, 0);
      _blazy.assign(nb, 0);
      if (tree) layout();  // else greedyTree() lays its own tour out
    }

    // Greedy basis on the arcs of the pool (minimum cost rule): the arcs are
    // taken by increasing cost and each one ships as much as possible, which
    // saturates one of its ends. The shipped arcs form a forest, and each of
    // its components keeps exactly one unsaturated node, linked to the root by
    // its artificial arc. A tie removes the target and an arc never ships to a
    // target without demand, so that an arc with no flow always points to its
    // parent: the tree is strongly feasible.
    struct GArc {
      double c;
      int i, j;
    };
    void greedyStart(int CAP) {
      std::vector<GArc> arcs;
      for (int i = 0; i < _n1; ++i)
        for (int k = 0; k < _pool_cnt[i]; ++k) {
          GArc a = {_pool_c[(size_t)i * CAP + k], i, _pool_j[(size_t)i * CAP + k]};
          arcs.push_back(a);
        }
      std::sort(arcs.begin(), arcs.end(), [](const GArc &a, const GArc &b) {
        return a.c < b.c || (a.c == b.c && (a.i < b.i || (a.i == b.i && a.j < b.j)));
      });
      greedyTree(arcs);
    }

    // Euler tour of the greedy forest by list ranking (same tree as the depth
    // first search; the children of a node are visited from the slot after
    // its parent arc). The nodes are written by a sequential loop: the pages
    // of _nd stay on the NUMA node of the thread that pivots.
    template <class GE>
    void parallelTour(const std::vector<GE> &edges, const std::vector<int> &start, const std::vector<int> &adj,
                      const std::vector<double> &res, const std::vector<char> &active, double ftol) {
      const long H = 2 * (long)edges.size();
      std::vector<int> slot(H);
      std::vector<char> croot(_n, 0);
#pragma omp parallel for schedule(static)
      for (int u = 0; u < _n; ++u)
        for (int s = start[u]; s < start[u + 1]; ++s) {
          const int e = adj[s];
          slot[2 * (long)e + (edges[e].i == u ? 0 : 1)] = s;
        }
      // roots: the unsaturated node of every component (or one of its sources)
#pragma omp parallel for schedule(static)
      for (int r = 0; r < _n; ++r) {
        if (!active[r]) continue;
        int a = r;
        if (r >= _n1 && res[r] <= ftol && start[r] < start[r + 1]) a = edges[adj[start[r]]].i;
        croot[a] = r == a ? 1 : 2;
      }
      auto tailOf = [&](long h) { const GE &e = edges[h >> 1]; return (h & 1) ? e.j : e.i; };
      auto headOf = [&](long h) { const GE &e = edges[h >> 1]; return (h & 1) ? e.i : e.j; };
      auto hOfSlot = [&](int s, int u) { const int e = adj[s]; return 2 * (long)e + (edges[e].i == u ? 0 : 1); };
      auto succ = [&](long h) -> long {
        const int v = headOf(h);
        int s = slot[h ^ 1] + 1;
        if (s == start[v + 1]) {
          if (croot[v]) return -1;
          s = start[v];
        }
        return hOfSlot(s, v);
      };
      // splitters: the heads of the lists and every K-th half arc
      const long K = 256;
      std::vector<char> spl(H, 0);
      std::vector<long> L;
      for (long h = 0; h < H; h += K) {
        spl[h] = 1;
        L.push_back(h);
      }
      std::vector<int> roots;
      for (int r = 0; r < _n; ++r)
        if (active[r]) {
          const int a = croot[r] == 1 ? r : edges[adj[start[r]]].i;
          roots.push_back(a);
          if (start[a] < start[a + 1]) {
            const long h = hOfSlot(start[a], a);
            if (!spl[h]) {
              spl[h] = 1;
              L.push_back(h);
            }
          }
        }
      const long Q = (long)L.size();
      std::vector<int> sub(H), lr(H), sublen(Q), subnext(Q);
      std::vector<long> subbase(Q);
#pragma omp parallel for schedule(static)
      for (long q = 0; q < Q; ++q) sub[L[q]] = (int)q;
#pragma omp parallel for schedule(dynamic, 64)
      for (long q = 0; q < Q; ++q) {
        long h = L[q];
        int r = 0;
        do {
          sub[h] = (int)q;
          lr[h] = r++;
          h = succ(h);
        } while (h >= 0 && !spl[h]);
        sublen[q] = r;
        subnext[q] = h >= 0 ? sub[h] : -1;
      }
      // offsets in the tour, components in the order of their unsaturated node
      _seq.assign((size_t)2 * _n + 1, 0);
      _seq[0] = _sent;
      std::vector<int> csize(roots.size());
      long cur = 1;
      for (size_t c = 0; c < roots.size(); ++c) {
        const int a = roots[c];
        long acc = 0;
        if (start[a] < start[a + 1])
          for (int q = sub[hOfSlot(start[a], a)]; q >= 0; q = subnext[q]) {
            subbase[q] = cur + 1 + acc;
            acc += sublen[q];
          }
        _seq[cur] = 2 * a;
        _seq[cur + 1 + acc] = 2 * a + 1;
        csize[c] = (int)(acc / 2 + 1);
        cur += acc + 2;
      }
      std::vector<int> dedge(_n, -1), dsz(_n, 0);
#pragma omp parallel for schedule(static)
      for (long h = 0; h < H; ++h) {
        const long p = subbase[sub[h]] + lr[h], pt = subbase[sub[h ^ 1]] + lr[h ^ 1];
        if (p < pt) {
          const int w = headOf(h);
          _seq[p] = 2 * w;
          dedge[w] = (int)(h >> 1);
          dsz[w] = (int)((pt - p + 1) / 2);
        } else {
          _seq[p] = 2 * tailOf(h) + 1;
        }
      }
      if (cur != 2 * (long)_n + 1) {
        fprintf(stderr, "parallelTour: tour length %ld instead of %ld\n", cur, 2 * (long)_n + 1);
        abort();
      }
      for (size_t c = 0; c < roots.size(); ++c) dsz[roots[c]] = csize[c];
      for (int w = 0; w < _n; ++w) {
        Node &nd = _nd[w];
        nd.succ_num = dsz[w];
        nd.forward = w < _n1;
        if (croot[w]) {
          nd.parent = _root;
          nd.pcost = w < _n1 ? 0 : _art_cost;
          nd.nflow = croot[w] == 1 ? res[w] : 0;
        } else {
          const GE &e = edges[dedge[w]];
          nd.parent = e.i == w ? e.j : e.i;
          nd.pcost = e.c;
          nd.nflow = e.f;
        }
      }
    }

    // Greedy basis on a list of arcs, taken in the order of the list
    void greedyTree(const std::vector<GArc> &arcs) {
      std::vector<double> res(_n);
      std::vector<char> active(_n, 1);
      for (int u = 0; u < _n; ++u) res[u] = u < _n1 ? _supply[u] : -_supply[u];
      struct GEdge {
        int i, j;
        double f, c;
      };
      std::vector<GEdge> edges;
      std::vector<int> deg(_n + 1, 0);
      const size_t na = arcs.size();
      for (size_t a = 0; a < na; ++a) {
        if (a + 16 < na) {
          const int tp = _n1 + arcs[a + 16].j;
          __builtin_prefetch(&res[tp]);
          __builtin_prefetch(&active[tp]);
        }
        const int i = arcs[a].i, t = _n1 + arcs[a].j;
        if (!active[i] || !active[t] || !(res[t] > 0)) continue;
        GEdge e = {i, t, 0, arcs[a].c};
        if (res[i] < res[t]) {
          e.f = res[i];
          res[t] -= res[i];
          res[i] = 0;
          active[i] = 0;
        } else {
          e.f = res[t];
          res[i] -= res[t];
          res[t] = 0;
          active[t] = 0;
        }
        edges.push_back(e);
        ++deg[i];
        ++deg[t];
      }
      // adjacency of the forest
      std::vector<int> start(_n + 1, 0), adj(2 * edges.size());
      for (int u = 0; u < _n; ++u) start[u + 1] = start[u] + deg[u];
      std::vector<int> fill(start.begin(), start.end() - 1);
      for (size_t e = 0; e < edges.size(); ++e) {
        adj[fill[edges[e].i]++] = (int)e;
        adj[fill[edges[e].j]++] = (int)e;
      }
      // depth first search from the unsaturated node of every component
      double total = 0;
      for (int u = 0; u < _n1; ++u) total += std::abs(_supply[u]);
      const double ftol = 8 * std::numeric_limits<double>::epsilon() * total;
      if (_ptour_min > 0 && _n >= _ptour_min) {
        parallelTour(edges, start, adj, res, active, ftol);
      } else {
      _seq.clear();
      _seq.push_back(_sent);
      std::vector<int> stack, it(_n);
      for (int r = 0; r < _n; ++r) {
        if (!active[r]) continue;
        int a = r;
        double ra = res[r];
        // A component whose arcs carry all its mass up to the rounding is
        // hung by one of its sources with no flow, like the balanced ones,
        // instead of a costly deficit arc on its last target: the full
        // passes then see it at the potential of that source.
        if (r >= _n1 && ra <= ftol && start[r] < start[r + 1]) {
          a = edges[adj[start[r]]].i;
          ra = 0;
        }
        _nd[a].parent = _root;
        _nd[a].forward = a < _n1;
        _nd[a].pcost = a < _n1 ? 0 : _art_cost;
        _nd[a].nflow = ra;
        stack.push_back(a);
        it[a] = start[a];
        _seq.push_back(2 * a);
        _nd[a].succ_num = 1;
        while (!stack.empty()) {
          const int u = stack.back();
          if (it[u] == start[u + 1]) {
            stack.pop_back();
            _seq.push_back(2 * u + 1);
            if (!stack.empty()) _nd[stack.back()].succ_num += _nd[u].succ_num;
            continue;
          }
          const GEdge &e = edges[adj[it[u]++]];
          const int w = e.i == u ? e.j : e.i;
          if (w == _nd[u].parent) continue;
          _nd[w].parent = u;
          _nd[w].forward = w < _n1;  // the arc goes from the source to the target
          _nd[w].pcost = e.c;
          _nd[w].nflow = e.f;
          _nd[w].succ_num = 1;
          it[w] = start[w];
          stack.push_back(w);
          _seq.push_back(2 * w);
        }
      }
      }
      layout();
      rebuildPotentials();
    }

    // ---- blocks of the Euler tour

    int newBlock() {
      if (_bfree.empty()) {
        const int nb = (int)_bsize.size(), add = nb / 2 + 16;
        if (nb + add > 65535) {
          fprintf(stderr, "ColGenSimplex: too many Euler tour blocks, increase block_size\n");
          abort();
        }
        _bel.resize((size_t)(nb + add) * _C);
        _bstart.resize(nb + add);
        _bsize.resize(nb + add);
        _bnext.resize(nb + add);
        _bprev.resize(nb + add);
        _bklazy.resize(nb + add);
        _blazy.resize(nb + add);
        for (int b = nb + add - 1; b >= nb; --b) _bfree.push_back(b);
      }
      const int b = _bfree.back();
      _bfree.pop_back();
      _bsize[b] = 0;
      _bstart[b] = 0;
      _bnext[b] = _bprev[b] = -1;
      _blazy[b] = 0;
      _bklazy[b] = 0;
      return b;
    }

    // Writes the sequence _seq into fresh blocks (offsets reset to zero: the
    // caller sets the values)
    template <bool DY = false>
    void layout() {
      _bfree.clear();
      for (int b = (int)_bsize.size() - 1; b >= 0; --b) _bfree.push_back(b);
      const size_t fill = std::max(1, 3 * _S / 4);
      int prev = -1;
      for (size_t a = 0; a < _seq.size(); a += fill) {
        const int cnt = (int)std::min(fill, _seq.size() - a);
        const int b = newBlock();
        const int st = (_C - cnt) / 2;
        int *d = &_bel[(size_t)b * _C];
        for (int q = 0; q < cnt; ++q) {
          const int h = _seq[a + q];
          d[st + q] = h;
          gblk<DY>(h) = (unsigned short)b;
          gpos<DY>(h) = (unsigned short)(st + q);
        }
        _bstart[b] = st;
        _bsize[b] = cnt;
        _bprev[b] = prev;
        if (prev >= 0) _bnext[prev] = b;
        prev = b;
      }
    }

    // Moves cnt elements of block src (from array index from) to block dst (at array index to)
    template <bool DY = false>
    inline void moveElems(int src, int from, int dst, int to, int cnt) {
      // (the potential of a node follows its down element)
      const double dv[2] = {_blazy[src] - _blazy[dst], 0};
      const int dk[2] = {_bklazy[src] - _bklazy[dst], 0};
      const int *s = &_bel[(size_t)src * _C + from];
      int *d = &_bel[(size_t)dst * _C + to];
      if (DY) {
        for (int q = 0; q < cnt; ++q) {
          const int h = s[q];
          d[q] = h;
          DElem &e = _de[h];
          e.blk = (unsigned short)dst;
          e.pos = (unsigned short)(to + q);
          if (e.own >= 0) {
            Node &n = _nd[e.own];
            n.blk[0] = (unsigned short)dst;
            n.val += dv[0];
            n.k += dk[0];
          }
        }
        _stats.moved_elems += cnt;
        return;
      }
      for (int q = 0; q < cnt; ++q) {
        const int h = s[q], up = h & 1;
        d[q] = h;
        Node &e = _nd[h >> 1];
        e.blk[up] = (unsigned short)dst;
        e.pos[up] = (unsigned short)(to + q);
        e.val += dv[up];
        e.k += dk[up];
      }
      _stats.moved_elems += cnt;
    }

    // Puts element h at the place p (block << 16 | index) of the tour
    inline void placeElem(int h, unsigned p) {
      eblk(h) = (unsigned short)(p >> 16);
      epos(h) = (unsigned short)(p & 0xffff);
      _bel[(size_t)(p >> 16) * _C + (p & 0xffff)] = h;
    }

    // Makes element h the first of its block (the smaller side moves to a new block)
    template <bool DY = false>
    void splitBefore(int h) {
      const int b = gblk<DY>(h);
      const int p = gpos<DY>(h) - _bstart[b];
      if (p == 0) return;
      const int sz = _bsize[b];
      const int nb = newBlock();
      _blazy[nb] = _blazy[b];
      _bklazy[nb] = _bklazy[b];
      if (p <= sz - p) {
        const int st = (_C - p) / 2;
        moveElems<DY>(b, _bstart[b], nb, st, p);
        _bstart[nb] = st;
        _bsize[nb] = p;
        _bstart[b] += p;
        _bsize[b] -= p;
        const int pv = _bprev[b];
        _bprev[nb] = pv;
        _bnext[nb] = b;
        _bprev[b] = nb;
        if (pv >= 0) _bnext[pv] = nb;
      } else {
        const int cnt = sz - p, st = (_C - cnt) / 2;
        moveElems<DY>(b, _bstart[b] + p, nb, st, cnt);
        _bstart[nb] = st;
        _bsize[nb] = cnt;
        _bsize[b] = p;
        const int nx = _bnext[b];
        _bnext[nb] = nx;
        _bprev[nb] = b;
        _bnext[b] = nb;
        if (nx >= 0) _bprev[nx] = nb;
      }
    }

    // Makes element h the last of its block
    template <bool DY = false>
    void splitAfter(int h) {
      const int b = gblk<DY>(h);
      const int p = gpos<DY>(h) - _bstart[b];
      if (p == _bsize[b] - 1) return;
      splitBefore<DY>(_bel[(size_t)b * _C + gpos<DY>(h) + 1]);
    }

    inline int firstOf(int b) const { return b < 0 ? -1 : _bel[(size_t)b * _C + _bstart[b]]; }

    // Merges the block that starts with element e with the previous one when
    // both are small
    template <bool DY = false>
    void mergeBefore(int e) {
      if (e < 0) return;
      const int b = gblk<DY>(e);
      if (gpos<DY>(e) != _bstart[b]) return;
      const int a = _bprev[b];
      if (a < 0) return;
      const int sa = _bsize[a], sb = _bsize[b];
      if (sa + sb > _S) return;
      const bool can_append = _bstart[a] + sa + sb <= _C, can_prepend = _bstart[b] >= sa;
      if (can_prepend && (sa < sb || !can_append)) {
        moveElems<DY>(a, _bstart[a], b, _bstart[b] - sa, sa);
        _bstart[b] -= sa;
        _bsize[b] += sa;
        const int pv = _bprev[a];
        _bprev[b] = pv;
        if (pv >= 0) _bnext[pv] = b;
        _bfree.push_back(a);
        return;
      }
      if (!can_append) {
        // no room on either side: center a first
        const int st = (_C - sa - sb) / 2;
        int *d = &_bel[(size_t)a * _C];
        std::copy(d + _bstart[a], d + _bstart[a] + sa, d + st);  // st < _bstart[a]
        for (int q = 0; q < sa; ++q) gpos<DY>(d[st + q]) = (unsigned short)(st + q);
        _bstart[a] = st;
        _stats.moved_elems += sa;
      }
      moveElems<DY>(b, _bstart[b], a, _bstart[a] + sa, sb);
      _bsize[a] += sb;
      const int nx = _bnext[b];
      _bnext[a] = nx;
      if (nx >= 0) _bprev[nx] = a;
      _bfree.push_back(b);
    }

    // Rebuild pi = k*ART_COST + lo from the tree, following the Euler tour (a
    // parent is entered before its children), and write the tour into fresh
    // blocks. Returns max |lo|.
    enum { WALK_PAR_MIN = 200000, WALK_CHUNK = 16384 };
    // Potential, component and hint of node u entered below the stack `path`
    inline void walkNode(int u, const std::vector<int> &path, double &mx, int &kmin) {
      Node &e = _nd[u];
      // ancestor HINT_DIST levels up, only used to prefetch the tree walks
      e.hint = path.size() >= (size_t)HINT_DIST ? path[path.size() - HINT_DIST] : _root;
      if (u == _root) {
        e.val = 0;
        e.k = 0;
        return;
      }
      const int p = e.parent;
      if (p == _root) {
        e.k = e.forward ? 0 : 1;
        e.val = u < _n1 && e.forward && !_root_val.empty() ? _root_val[u] : 0;
      } else {
        const Node &pe = _nd[p];
        e.k = pe.k;
        e.val = e.forward ? pe.val - e.pcost : pe.val + e.pcost;
      }
      const double av = std::abs(e.val);
      mx = av > mx ? av : mx;
      kmin = e.k < kmin ? e.k : kmin;
    }
    double rebuildPotentials() {
      if (_dyn) return dynRebuild();
      _seq.clear();
      for (int b = _nd[_root].blk[0]; b >= 0; b = _bnext[b]) {
        const int *d = &_bel[(size_t)b * _C + _bstart[b]];
        _seq.insert(_seq.end(), d, d + _bsize[b]);
      }
      layout();
      double mx = 0;
      int kmin = 1;
      const size_t L = _seq.size();
      const int *sq = _seq.data();
      if (L < (size_t)WALK_PAR_MIN) {
        _path.clear();
        for (size_t a = 0; a < L; ++a) {
          const int h = sq[a];
          const int u = h >> 1;
          if (h & 1) {
            _path.pop_back();
            continue;
          }
          walkNode(u, _path, mx, kmin);
          _path.push_back(u);
        }
      } else {
        // The same walk by chunks of the tour. A chunk only needs the top of
        // the stack of ancestors at its start: the entries left open by the
        // previous chunks are walked first, in order, then the chunks run in
        // parallel. Every node gets the value of the sequential walk.
        const int NC = (int)std::min<size_t>(1024, L / WALK_CHUNK);
        std::vector<std::vector<int> > open(NC);
        std::vector<int> closed(NC, 0);
#pragma omp parallel for schedule(dynamic, 1)
        for (int q = 0; q < NC; ++q) {
          std::vector<int> &st = open[q];
          int x = 0;
          for (size_t a = L * q / NC, a1 = L * (q + 1) / NC; a < a1; ++a) {
            const int h = sq[a];
            if (!(h & 1)) st.push_back(h >> 1);
            else if (st.empty()) ++x;
            else st.pop_back();
          }
          closed[q] = x;
        }
        std::vector<int> g, tail;
        std::vector<size_t> toff(NC + 1);
        for (int q = 0; q < NC; ++q) {
          const size_t t = std::min(g.size(), (size_t)closed[q] + HINT_DIST + 1);
          toff[q] = tail.size();
          tail.insert(tail.end(), g.end() - t, g.end());
          g.resize(g.size() - closed[q]);
          for (size_t z = 0; z < open[q].size(); ++z) {
            walkNode(open[q][z], g, mx, kmin);
            g.push_back(open[q][z]);
          }
        }
        toff[NC] = tail.size();
#pragma omp parallel for schedule(dynamic, 1) reduction(max : mx) reduction(min : kmin)
        for (int q = 0; q < NC; ++q) {
          std::vector<int> path(tail.begin() + toff[q], tail.begin() + toff[q + 1]);
          const std::vector<int> &op = open[q];
          size_t z = 0;
          for (size_t a = L * q / NC, a1 = L * (q + 1) / NC; a < a1; ++a) {
            const int h = sq[a];
            const int u = h >> 1;
            if (h & 1) {
              path.pop_back();
              continue;
            }
            if (z < op.size() && op[z] == u) ++z;
            else walkNode(u, path, mx, kmin);
            path.push_back(u);
          }
        }
      }
      _kmin = kmin;
      // what a full pass needs: source potentials, and the target potentials
      // as seen from a row of component k = 0 / k = 1
#pragma omp parallel for schedule(static) if (_n >= WALK_PAR_MIN)
      for (int i = 0; i < _n1; ++i) {
        _pu[i] = _nd[i].val;
        _pk[i] = (signed char)_nd[i].k;
      }
#pragma omp parallel for schedule(static) if (_n >= WALK_PAR_MIN)
      for (int j = 0; j < _n2; ++j) {
        const Node &e = _nd[_n1 + j];
        _v0[j] = e.k == 0 ? e.val : e.val + _art_cost;
        _v1[j] = e.k == 1 ? e.val : e.val - _art_cost;
      }
      return mx;
    }

    // Copies the first arcs of the rows of the pool into their heads
    void syncRowHeads() {
      const size_t CAP = (size_t)_pool_cap;
#pragma omp parallel for schedule(static)
      for (int i = 0; i < _n1; ++i) {
        RowHead &h = _rh[i];
        h.cnt = _pool_cnt[i];
        for (int k = 0; k < ROW_INLINE && k < h.cnt; ++k) {
          h.j[k] = _pool_j[i * CAP + k];
          h.c[k] = _pool_c[i * CAP + k];
        }
      }
    }

    inline double poolReducedCost(int i, size_t e) const {
      const int t = _n1 + _pool_j[e];
      return (_pool_c[e] + (lo(i) - lo(t))) + (kk(i) - kk(t)) * _art_cost;
    }

    // Adds the arcs of a full pass to the pool. When a row is full, the arc
    // with the largest reduced cost leaves (the full passes guarantee
    // optimality whatever the pool contains).
    size_t insertInPool(const std::vector<Candidate> &cands, int CAP) {
      // The rows are independent: when the candidates come grouped by row
      // (all the pricers do it), the groups are inserted in parallel.
      std::vector<size_t> &gr = _ins_group;
      gr.clear();
      bool grouped = true;
      for (size_t c = 0; c < cands.size() && grouped; ++c)
        if (c == 0 || cands[c].i != cands[c - 1].i) {
          grouped = c == 0 || cands[c].i > cands[c - 1].i;
          gr.push_back(c);
        }
      if (!grouped) {
        gr.clear();
        gr.push_back(0);
      }
      gr.push_back(cands.size());
      const long ng = (long)gr.size() - 1;
      size_t added = 0, evicted = 0;
#pragma omp parallel for schedule(static) reduction(+ : added, evicted) if (ng >= 4096)
      for (long g = 0; g < ng; ++g)
        for (size_t c = gr[g]; c < gr[g + 1]; ++c) {
          const int i = cands[c].i, j = cands[c].j;
          const size_t base = (size_t)i * CAP;
          int cnt = _pool_cnt[i];
          bool dup = false;
          for (int k = 0; k < cnt; ++k) dup |= _pool_j[base + k] == j;
          if (dup) continue;
          int slot = cnt;
          if (cnt == CAP) {
            double worst = -MAX;
            for (int k = 0; k < cnt; ++k) {
              const double rc = poolReducedCost(i, base + k);
              if (rc > worst) {
                worst = rc;
                slot = k;
              }
            }
            ++evicted;
          } else {
            _pool_cnt[i] = cnt + 1;
          }
          _pool_j[base + slot] = j;
          _pool_c[base + slot] = _cost.cost(i, j);
          if (_dyn) {
            if (thHas(i, _n1 + j)) _rh[i].tmask |= (uint64_t)1 << slot;
            else _rh[i].tmask &= ~((uint64_t)1 << slot);
          }
          _keyv[_row_pos[i]] = -MAX;
          ++added;
        }
      _stats.evicted += evicted;
      return added;
    }

    // ---- link-cut tree (index 0 is the null node; vertex v is v + 1, the arc of slot s is _n + 2 + s)
    inline bool lcIsRoot(int x) const {
      const int p = _ln[x].p;
      return !p || (_ln[p].c[0] != x && _ln[p].c[1] != x);
    }
    inline void lcRev(int x) {
      LN &n = _ln[x];
      std::swap(n.c[0], n.c[1]);
      std::swap(n.mnU, n.mnD);
      n.up ^= 1;
      n.lz = -n.lz;
      n.rev ^= 1;
    }
    // adds d to the flow of the arcs directed to the root and removes it from the others
    inline void lcAdd(int x, double d) {
      LN &n = _ln[x];
      if (n.arc) n.f += n.up ? d : -d;
      n.mnU += d;
      n.mnD -= d;
      n.lz += d;
    }
    inline void lcPush(int x) {
      LN &n = _ln[x];
      if (n.rev) {
        if (n.c[0]) lcRev(n.c[0]);
        if (n.c[1]) lcRev(n.c[1]);
        n.rev = 0;
      }
      if (n.lz != 0) {
        if (n.c[0]) lcAdd(n.c[0], n.lz);
        if (n.c[1]) lcAdd(n.c[1], n.lz);
        n.lz = 0;
      }
    }
    inline void lcPull(int x) {
      LN &n = _ln[x];
      const LN &a = _ln[n.c[0]], &b = _ln[n.c[1]];
      double u = a.mnU < b.mnU ? a.mnU : b.mnU, d = a.mnD < b.mnD ? a.mnD : b.mnD;
      if (n.arc) {
        if (n.up) u = n.f < u ? n.f : u;
        else d = n.f < d ? n.f : d;
      }
      n.mnU = u;
      n.mnD = d;
      n.sz = a.sz + b.sz + n.vt + (n.arc ? 0 : 1);
    }
    inline void lcRotate(int x) {
      const int p = _ln[x].p, g = _ln[p].p;
      const int dx = _ln[p].c[1] == x;
      if (!lcIsRoot(p)) _ln[g].c[_ln[g].c[1] == p] = x;
      _ln[x].p = g;
      const int b = _ln[x].c[!dx];
      _ln[p].c[dx] = b;
      if (b) _ln[b].p = p;
      _ln[x].c[!dx] = p;
      _ln[p].p = x;
      lcPull(p);
    }
    void lcSplay(int x) {
      int *st = _lstk.data(), top = 0;
      int y = x;
      st[top++] = y;
      while (!lcIsRoot(y)) {
        y = _ln[y].p;
        st[top++] = y;
      }
      while (top) lcPush(st[--top]);
      while (!lcIsRoot(x)) {
        const int p = _ln[x].p;
        if (!lcIsRoot(p)) {
          const int g = _ln[p].p;
          lcRotate(((_ln[g].c[0] == p) == (_ln[p].c[0] == x)) ? p : x);
        }
        lcRotate(x);
      }
      lcPull(x);
    }
    // exposes the path from the root to x; returns the last node where the path changed
    int lcAccess(int x) {
      int last = 0;
      for (int y = x; y; y = _ln[y].p) {
        lcSplay(y);
        _ln[y].vt += _ln[_ln[y].c[1]].sz - _ln[last].sz;
        _ln[y].c[1] = last;
        lcPull(y);
        last = y;
      }
      lcSplay(x);
      return last;
    }
    // In the subtree x of a path: the arc directed away from the root with
    // the least flow that is the closest to the root / the arc directed to
    // the root with the least flow that is the farthest from the root
    inline int lcFindShallowDown(int x) {
      for (;;) {
        lcPush(x);
        const LN &n = _ln[x];
        const double l = _ln[n.c[0]].mnD, s = (n.arc && !n.up) ? n.f : MAX, r = _ln[n.c[1]].mnD;
        if (n.c[0] && l <= s && l <= r) x = n.c[0];
        else if (s <= r || !n.c[1]) return x;
        else x = n.c[1];
      }
    }
    inline int lcFindDeepUp(int x) {
      for (;;) {
        lcPush(x);
        const LN &n = _ln[x];
        const double l = _ln[n.c[0]].mnU, s = (n.arc && n.up) ? n.f : MAX, r = _ln[n.c[1]].mnU;
        if (n.c[1] && r <= s && r <= l) x = n.c[1];
        else if (s <= l || !n.c[0]) return x;
        else x = n.c[0];
      }
    }

    void dynEnter() {
      const int N = 2 * _n + 1;
      _de.resize(N);
      _ds.resize(_n + 1);
      _anc.resize(_n + 1);
      _ln.resize(2 * _n + 2);
      _lstk.resize(2 * _n + 4);
      LN z;
      z.c[0] = z.c[1] = z.p = 0;
      z.rev = z.up = z.arc = z.pad = 0;
      z.f = 0;
      z.mnU = z.mnD = MAX;
      z.lz = 0;
      z.sz = z.vt = 0;
      _ln[0] = z;
      _ln[_root + 1] = z;
      const DElem dr = {_nd[_root].blk[0], _nd[_root].pos[0], _root};
      _de[_sent] = dr;
      // subtree sizes from the ranks of the elements in the tour
      std::vector<long> brank(_bsize.size(), 0);
      {
        long r = 0;
        for (int b = _nd[_root].blk[0]; b >= 0; b = _bnext[b]) {
          brank[b] = r - _bstart[b];
          r += _bsize[b];
        }
      }
      _ln[_root + 1].vt = _n;
      _ln[_root + 1].sz = _n + 1;
      _anc[_root] = _sent;
#pragma omp parallel for schedule(static) if (_n >= 200000)
      for (int u = 0; u < _n; ++u) {
        const Node &e = _nd[u];
        const DElem d0 = {e.blk[0], e.pos[0], u}, d1 = {e.blk[1], e.pos[1], -1};
        _de[2 * u] = d0;
        _de[2 * u + 1] = d1;
        _anc[u] = 2 * u;
        const DSlot sl = {e.pcost, u, e.parent, e.forward ? u : e.parent, 0};
        _ds[u] = sl;
        const int ssz = (int)((brank[e.blk[1]] + e.pos[1] - brank[e.blk[0]] - e.pos[0] + 1) / 2);
        LN v = z;
        v.p = _n + 2 + u;
        v.sz = ssz;
        v.vt = ssz - 1;
        _ln[u + 1] = v;
        LN a = z;
        a.sz = a.vt = ssz;
        a.p = e.parent + 1;
        a.arc = 1;
        a.up = e.forward ? 1 : 0;
        a.f = e.nflow;
        if (a.up) a.mnU = a.f;
        else a.mnD = a.f;
        _ln[_n + 2 + u] = a;
      }
      {
        uint64_t cap = 64;
        while (cap < (uint64_t)4 * _n) cap *= 2;
        _th.reset((uint64_t *)calloc(cap, sizeof(uint64_t)));
        _th_mask = cap - 1;
        uint64_t *const th = _th.get();
        // insertions only: a free slot is claimed atomically
#pragma omp parallel for schedule(static) if (_n >= 200000)
        for (int u = 0; u < _n; ++u) {
          const int p = _nd[u].parent;
          if (p == _root) continue;
          const uint64_t k = u < _n1 ? thKey(u, p) : thKey(p, u);
          uint64_t q = thHome(k);
          while (!__sync_bool_compare_and_swap(&th[q], (uint64_t)0, k)) q = (q + 1) & _th_mask;
        }
      }
      const size_t CAP = (size_t)_pool_cap;
#pragma omp parallel for schedule(static) if (_n >= 200000)
      for (int i = 0; i < _n1; ++i) {
        uint64_t m = 0;
        for (int k = 0; k < _pool_cnt[i]; ++k)
          if (isTreeArc(i, _pool_j[i * CAP + k])) m |= (uint64_t)1 << k;
        _rh[i].tmask = m;
      }
      _dyn = true;
    }

    // rebuildPotentials() of the dynamic mode
    // Potential and component of the node entered by element h below p
    inline int dynWalkNode(int h, int p, double &mx, int &kmin) {
      const DSlot &sl = _ds[h >> 1];
      const int u = (h & 1) ? sl.a1 : sl.a0;
      const bool fw = sl.tl == u;
      Node &e = _nd[u];
      if (p == _root) {
        e.k = fw ? 0 : 1;
        e.val = u < _n1 && fw && !_root_val.empty() ? _root_val[u] : 0;
      } else {
        const Node &pe = _nd[p];
        e.k = pe.k;
        e.val = fw ? pe.val - sl.c : pe.val + sl.c;
      }
      const double av = std::abs(e.val);
      mx = av > mx ? av : mx;
      kmin = e.k < kmin ? e.k : kmin;
      return u;
    }
    double dynRebuild() {
      _seq.clear();
      for (int b = _nd[_root].blk[0]; b >= 0; b = _bnext[b]) {
        const int *d = &_bel[(size_t)b * _C + _bstart[b]];
        _seq.insert(_seq.end(), d, d + _bsize[b]);
      }
      layout<true>();
      double mx = 0;
      int kmin = 1;
      _nd[_root].val = 0;
      _nd[_root].k = 0;
      // Same walk by chunks as rebuildPotentials(). An element enters its arc
      // when its twin comes later in the tour.
      const size_t L = _seq.size();
      const int *sq = _seq.data();
      _gpos.resize(_de.size());
      int *gp = _gpos.data();
#pragma omp parallel for schedule(static)
      for (size_t a = 0; a < L; ++a)
        if (sq[a] != _sent) gp[sq[a]] = (int)a;
      const int NC = (int)std::max<size_t>(1, std::min<size_t>(1024, L / WALK_CHUNK));
      std::vector<std::vector<int> > open(NC);
      std::vector<int> closed(NC, 0);
#pragma omp parallel for schedule(dynamic, 1)
      for (int q = 0; q < NC; ++q) {
        const size_t a0 = L * q / NC, a1 = L * (q + 1) / NC;
        int x = 0;
        for (size_t a = a0; a < a1; ++a) {
          const int h = sq[a];
          if (h == _sent) continue;
          const size_t t = (size_t)gp[h ^ 1];
          if (t < a0) ++x;
          else if (t >= a1) open[q].push_back(h);
        }
        closed[q] = x;
      }
      std::vector<int> g(1, _root), tail;
      std::vector<size_t> toff(NC + 1);
      for (int q = 0; q < NC; ++q) {
        const size_t t = std::min(g.size(), (size_t)closed[q] + 1);
        toff[q] = tail.size();
        tail.insert(tail.end(), g.end() - t, g.end());
        g.resize(g.size() - closed[q]);
        for (size_t z = 0; z < open[q].size(); ++z) g.push_back(dynWalkNode(open[q][z], g.back(), mx, kmin));
      }
      toff[NC] = tail.size();
#pragma omp parallel for schedule(dynamic, 1) reduction(max : mx) reduction(min : kmin)
      for (int q = 0; q < NC; ++q) {
        std::vector<int> path(tail.begin() + toff[q], tail.begin() + toff[q + 1]);
        const size_t a0 = L * q / NC, a1 = L * (q + 1) / NC;
        for (size_t a = a0; a < a1; ++a) {
          const int h = sq[a];
          if (h == _sent) continue;
          const size_t t = (size_t)gp[h ^ 1];
          if (t < a) {
            path.pop_back();
            continue;
          }
          if (t >= a1) {
            const DSlot &sl = _ds[h >> 1];
            path.push_back((h & 1) ? sl.a1 : sl.a0);
          } else
            path.push_back(dynWalkNode(h, path.back(), mx, kmin));
        }
      }
      _kmin = kmin;
#pragma omp parallel for schedule(static)
      for (int u = 0; u <= _n; ++u) _nd[u].blk[0] = _de[_anc[u]].blk;
#pragma omp parallel for schedule(static)
      for (int i = 0; i < _n1; ++i) {
        _pu[i] = _nd[i].val;
        _pk[i] = (signed char)_nd[i].k;
      }
#pragma omp parallel for schedule(static)
      for (int j = 0; j < _n2; ++j) {
        const Node &e = _nd[_n1 + j];
        _v0[j] = e.k == 0 ? e.val : e.val + _art_cost;
        _v1[j] = e.k == 1 ? e.val : e.val - _art_cost;
      }
      return mx;
    }

    // Back to the tree by parents and to the Euler tour by nodes
    void dynExit() {
      // pending updates of the flows: the splay trees are disjoint
      const int NL = 2 * _n + 2;
      const bool par = _n >= WALK_PAR_MIN;
      _lstk.resize(NL + 2);
      int nroots = 0;
      for (int x = 1; x < NL; ++x)
        if (lcIsRoot(x)) _lstk[nroots++] = x;
#pragma omp parallel if (par)
      {
        std::vector<int> st;
#pragma omp for schedule(dynamic, 1024)
        for (int z = 0; z < nroots; ++z) {
          st.clear();
          st.push_back(_lstk[z]);
          while (!st.empty()) {
            const int y = st.back();
            st.pop_back();
            lcPush(y);
            if (_ln[y].c[0]) st.push_back(_ln[y].c[0]);
            if (_ln[y].c[1]) st.push_back(_ln[y].c[1]);
          }
        }
      }
      _stem_lo.resize(_n + 1);
      _stem_k.resize(_n + 1);
#pragma omp parallel for schedule(static) if (par)
      for (int u = 0; u <= _n; ++u) {
        _stem_lo[u] = lo(u);
        _stem_k[u] = kk(u);
      }
      // rank of every element in the tour; an element enters its arc when
      // its twin comes later, and the subtree lies between the two
      std::vector<int> bl;
      for (int b = _nd[_root].blk[0]; b >= 0; b = _bnext[b]) bl.push_back(b);
      const int NB = (int)bl.size();
      std::vector<int> boff(NB + 1, 0);
#pragma omp parallel for schedule(static) if (par)
      for (int q = 0; q < NB; ++q) {
        const int b = bl[q];
        const int *d = &_bel[(size_t)b * _C + _bstart[b]];
        int m = 0;
        for (int z = 0; z < _bsize[b]; ++z) m += d[z] != _sent;
        boff[q + 1] = m;
      }
      for (int q = 0; q < NB; ++q) boff[q + 1] += boff[q];
      _gpos.resize(_de.size());
      int *gp = _gpos.data();
#pragma omp parallel for schedule(static) if (par)
      for (int q = 0; q < NB; ++q) {
        const int b = bl[q];
        const int *d = &_bel[(size_t)b * _C + _bstart[b]];
        int r = boff[q];
        for (int z = 0; z < _bsize[b]; ++z)
          if (d[z] != _sent) gp[d[z]] = r++;
      }
      const int M = boff[NB];
      _seq.resize((size_t)M + 1);
      _seq[0] = _sent;
      _nd[_root].succ_num = 1 + M / 2;
#pragma omp parallel for schedule(static) if (par)
      for (int q = 0; q < NB; ++q) {
        const int b = bl[q];
        const int *d = &_bel[(size_t)b * _C + _bstart[b]];
        for (int z = 0; z < _bsize[b]; ++z) {
          const int h = d[z];
          if (h == _sent) continue;
          const int s = h >> 1, r = gp[h], t = gp[h ^ 1];
          const DSlot &sl = _ds[s];
          const int w = (h & 1) ? sl.a1 : sl.a0, o = (h & 1) ? sl.a0 : sl.a1;
          if (t < r) {
            _seq[1 + r] = 2 * o + 1;
            continue;
          }
          Node &e = _nd[w];
          e.parent = o;
          e.forward = sl.tl == w;
          e.pcost = sl.c;
          const double f = _ln[_n + 2 + s].f;
          e.nflow = f > 0 ? f : 0;
          e.succ_num = (t - r + 1) / 2;
          e.hint = o;  // rebuildPotentials() sets the real ones
          _seq[1 + r] = 2 * w;
        }
      }
      layout();
#pragma omp parallel for schedule(static) if (par)
      for (int u = 0; u <= _n; ++u) {
        _nd[u].val = _stem_lo[u];
        _nd[u].k = _stem_k[u];
      }
      _dyn = false;
    }

    inline int dynNext(int e) const {
      const int b = _de[e].blk, p = _de[e].pos;
      return p + 1 < _bstart[b] + _bsize[b] ? _bel[(size_t)b * _C + p + 1] : firstOf(_bnext[b]);
    }
    // the potential of node w now follows element e (an element arriving at w)
    inline void dynAnchor(int w, int e) {
      Node &n = _nd[w];
      const int nb = _de[e].blk;
      n.val = (n.val + _blazy[n.blk[0]]) - _blazy[nb];
      n.k = (n.k + _bklazy[n.blk[0]]) - _bklazy[nb];
      n.blk[0] = (unsigned short)nb;
      _de[e].own = w;
      _anc[w] = e;
    }

    // One pivot of the dynamic mode: same rules as findCycle(), changeFlow()
    // and updateTree(). Returns false when no arc of the cycle blocks.
    bool dynPivot() {
      const int ls = in_s + 1, lt = in_t + 1;
      lcAccess(ls);
      const int lj = lcAccess(lt);
      lcSplay(lj);
      int o1 = 0, o2 = 0;
      double d1 = MAX, d2 = MAX;
      {
        const int R = _ln[lj].c[1];
        if (R && _ln[R].mnD < MAX) {
          const int o = lcFindShallowDown(R);
          if (_ln[o].arc && !_ln[o].up) {
            o2 = o;
            d2 = _ln[o].f;
          }
          lcSplay(o);
        }
      }
      lcAccess(ls);
      lcSplay(lj);
      {
        const int R = _ln[lj].c[1];
        if (R && _ln[R].mnU < MAX) {
          const int o = lcFindDeepUp(R);
          if (_ln[o].arc && _ln[o].up) {
            o1 = o;
            d1 = _ln[o].f;
          }
          lcSplay(o);
        }
      }
      if (!o1 && !o2) return false;
      const bool tleave = d2 <= d1;
      const int out = tleave ? o2 : o1;
      delta = tleave ? d2 : d1;
      if (delta < 0) delta = 0;
      in_flow = delta;
      u_in = tleave ? in_t : in_s;
      v_in = tleave ? in_s : in_t;
      const bool fwd = u_in == in_s;
      if (delta > 0) {
        lcSplay(lj);  // the path of in_s is exposed
        if (_ln[lj].c[1]) lcAdd(_ln[lj].c[1], -delta);
        lcPull(lj);
        lcAccess(lt);
        lcSplay(lj);
        if (_ln[lj].c[1]) lcAdd(_ln[lj].c[1], delta);
        lcPull(lj);
      }
      const int so = out - (_n + 2);
      DSlot &sl = _ds[so];
      lcAccess(out);
      const int hd_node = sl.a0 == sl.tl ? sl.a1 : sl.a0;
      u_out = _ln[out].up ? sl.tl : hd_node;
      v_out = _ln[out].up ? hd_node : sl.tl;
      // element that enters u_in in the old tree
      int g = -1;
      if (u_in != u_out) {
        lcAccess(u_in + 1);
        int x = _ln[u_in + 1].c[0];
        for (;;) {
          lcPush(x);
          if (!_ln[x].c[1]) break;
          x = _ln[x].c[1];
        }
        lcSplay(x);
        const int sp = x - (_n + 2);
        g = 2 * sp + (_ds[sp].a0 == u_in ? 0 : 1);
        lcAccess(out);
      }
      // the leaving arc is cut on both sides, the subtree is rerooted at u_in
      // and hung under v_in by the same node, which becomes the entering arc
      const int sub_v = _ln[out].vt;  // vertices of the subtree (out is exposed: no right child)
      {
        const int l = _ln[out].c[0];
        if (l) _ln[l].p = 0;
        _ln[out].c[0] = 0;
      }
      lcAccess(u_out + 1);
      {
        const int l = _ln[u_out + 1].c[0];
        if (l) _ln[l].p = 0;
        _ln[u_out + 1].c[0] = 0;
        lcPull(u_out + 1);
      }
      lcAccess(u_in + 1);
      lcRev(u_in + 1);
      lcAccess(v_in + 1);  // root of the represented tree: its size takes the subtree
      {
        LN &a = _ln[out];
        a.vt = a.sz = _ln[u_in + 1].sz;
        _ln[v_in + 1].vt += a.sz;
        _ln[v_in + 1].sz += a.sz;
        a.c[0] = a.c[1] = 0;
        a.p = v_in + 1;
        a.rev = 0;
        a.lz = 0;
        a.up = fwd ? 1 : 0;
        a.f = delta;
        a.mnU = fwd ? delta : MAX;
        a.mnD = fwd ? MAX : delta;
        _ln[u_in + 1].p = out;
      }

      // ---- Euler tour: [D X Y U] (X ends with g) leaves its place and
      // becomes [D Y X U] right after an element arriving at v_in
      const int D = 2 * so + (sl.a0 == u_out ? 0 : 1), U = D ^ 1;
      helpOdd();  // the tree changes from here on
      if (_de[D].own == u_out && u_in != u_out) {
        dynAnchor(u_out, dynNext(D) ^ 1);
        _de[D].own = -1;
      }
      if (_de[U].own == v_out) {
        dynAnchor(v_out, dynNext(U) ^ 1);
        _de[U].own = -1;
      }
      const double sigma = (lo(v_in) - lo(u_in)) - (fwd ? in_c : -in_c);
      const int dk = kk(v_in) - kk(u_in);
      _shift_total += std::abs(sigma) + std::abs(dk) * _art_cost;
      if (dk == 0) {
        _viol_sum += std::abs(sigma);
        ++_viol_cnt;
      }
      _keyv[_row_pos[sl.tl < _n1 ? sl.tl : 0]] = -MAX;
      helpKill(_row_pos[sl.tl < _n1 ? sl.tl : 0]);
      if (sl.tl < _n1 && hd_node != _root) {
        thErase(sl.tl, hd_node);
        const size_t base = (size_t)sl.tl * _pool_cap;
        const int cnt = _pool_cnt[sl.tl], j = hd_node - _n1;
        for (int k = 0; k < cnt; ++k)
          if (_pool_j[base + k] == j) _rh[sl.tl].tmask &= ~((uint64_t)1 << k);
      }
      _rh[in_s].tmask |= (uint64_t)1 << _bk;
      thInsert(in_s, in_t);
      sl.c = in_c;
      sl.tl = in_s;
      if (D & 1) {
        sl.a1 = u_in;
        sl.a0 = v_in;
      } else {
        sl.a0 = u_in;
        sl.a1 = v_in;
      }

      splitBefore<true>(D);
      splitAfter<true>(U);
      splitBefore<true>(U);
      int ex = -1, ey = -1;
      if (g >= 0) {
        splitAfter<true>(D);
        splitAfter<true>(g);
      }
      const int bf = _de[D].blk, bl = _de[U].blk;
#ifdef TS_CHECK
      {
        long cnt = 1;
        for (int b = bf; b != bl; b = _bnext[b]) cnt += _bsize[b];
        if (cnt != 2 * (long)sub_v) {
          fprintf(stderr, "subtree size mismatch: tour %ld lct %d\n", cnt / 2, sub_v);
          abort();
        }
      }
#endif
      {
        const int pv = _bprev[bf], nx = _bnext[bl];
        _bnext[pv] = nx;
        if (nx >= 0) _bprev[nx] = pv;
        if (g >= 0) {
          const int xf = _bnext[bf], xl = _de[g].blk;
          const int yf = _bnext[xl], yl = _bprev[bl];
          ex = firstOf(xf);
          ey = firstOf(yf);
          _bnext[bf] = yf;
          _bprev[yf] = bf;
          _bnext[yl] = xf;
          _bprev[xf] = yl;
          _bnext[xl] = bl;
          _bprev[bl] = xl;
        }
        const int e_old = firstOf(nx);
        const int ha = _anc[v_in];
        splitAfter<true>(ha);
        const int ab = _de[ha].blk, an = _bnext[ab];
        const int e_after = firstOf(an);
        _bnext[ab] = bf;
        _bprev[bf] = ab;
        _bnext[bl] = an;
        if (an >= 0) _bprev[an] = bl;
        // shift the potentials of the subtree (U arrives at v_in: not shifted)
        // (only the differences of the potentials matter: the complement
        // moves the other way when it is the smaller side)
        if (2 * (long)sub_v <= (long)_n + 1) {
          for (int b = bf; b != bl; b = _bnext[b]) {
            _blazy[b] += sigma;
            _bklazy[b] += dk;
            ++_stats.chain_blocks;
          }
        } else {
          for (int b = _de[_sent].blk; b != bf; b = _bnext[b]) {
            _blazy[b] -= sigma;
            _bklazy[b] -= dk;
            ++_stats.chain_blocks;
          }
          for (int b = bl; b >= 0; b = _bnext[b]) {
            _blazy[b] -= sigma;
            _bklazy[b] -= dk;
            ++_stats.chain_blocks;
          }
        }
        mergeBefore<true>(e_old);
        mergeBefore<true>(e_after);
        mergeBefore<true>(U);
        mergeBefore<true>(ex);
        mergeBefore<true>(ey);
        mergeBefore<true>(D);
      }
      return true;
    }

    bool isTreeArc(int i, int j) const {
      return _nd[i].parent == _n1 + j || _nd[_n1 + j].parent == i;
    }

    // Join node and leaving arc of the cycle in a single walk (the entering
    // arc is at its lower bound). On the path of in_s the first arc that
    // reaches the minimum is kept, on the path of in_t the last one, and the
    // path of in_t wins the ties: this keeps the tree strongly feasible.
    void findCycle() {
      int u = in_s, v = in_t, o1 = -1, o2 = -1, c1n = 0, c2n = 0;
      int *const c1 = _cyc1.data(), *const c2 = _cyc2.data();
      double d1 = MAX, d2 = MAX;
      while (u != v) {
        const Node &a = _nd[u], &b = _nd[v];
        if (a.succ_num < b.succ_num) {
          const double d = a.forward ? a.nflow : MAX;
          if (d < d1) {
            d1 = d;
            o1 = c1n;
          }
          c1[c1n++] = u;
          u = a.parent;
          __builtin_prefetch(&_nd[a.hint]);
        } else {
          const double d = b.forward ? MAX : b.nflow;
          if (d <= d2) {
            d2 = d;
            o2 = c2n;
          }
          c2[c2n++] = v;
          v = b.parent;
          __builtin_prefetch(&_nd[b.hint]);
        }
      }
      _stats.cycle_nodes += c1n + c2n;
      _cyc1_n = c1n;
      _cyc2_n = c2n;
      join = u;
      if (d2 <= d1) {
        delta = d2;
        u_out = o2 < 0 ? -1 : c2[o2];
        _out_idx = o2;
        u_in = in_t;
        v_in = in_s;
      } else {
        delta = d1;
        u_out = o1 < 0 ? -1 : c1[o1];
        _out_idx = o1;
        u_in = in_s;
        v_in = in_t;
      }
    }

    void changeFlow() {
      in_flow = delta;
      if (delta > 0) {
        const double val = delta;
        const int *const c1 = _cyc1.data(), *const c2 = _cyc2.data();
        for (int i = 0; i < _cyc1_n; ++i) {
          Node &a = _nd[c1[i]];
          a.nflow += a.forward ? -val : val;
        }
        for (int i = 0; i < _cyc2_n; ++i) {
          Node &a = _nd[c2[i]];
          a.nflow += a.forward ? val : -val;
        }
      }
    }

    // The subtree of u_out leaves its parent, is rerooted at u_in and hangs
    // under v_in by the entering arc. Its potentials are shifted so that the
    // reduced cost of the entering arc is zero.
    void updateTree() {
      // stem: u_in = s_0, s_1 = parent(s_0), ..., s_k = u_out
      // (a prefix of the nodes of the cycle on the side of u_in)
      const bool fwd = (u_in == in_s);
      const int *const stem = fwd ? _cyc1.data() : _cyc2.data(), *const oth = fwd ? _cyc2.data() : _cyc1.data();
      const int stem_n = fwd ? _cyc1_n : _cyc2_n, oth_n = fwd ? _cyc2_n : _cyc1_n;
      const int k = _out_idx;
      _stem_lo.resize(k + 1);
      _stem_k.resize(k + 1);
      _stem_pos.resize(2 * (k + 1));
      for (int i = 0; i <= k; ++i) {
        const Node &e = _nd[stem[i]];
        _stem_lo[i] = e.val + _blazy[e.blk[0]];
        _stem_k[i] = e.k + _bklazy[e.blk[0]];
        _stem_pos[2 * i] = (unsigned)e.blk[0] << 16 | e.pos[0];
        _stem_pos[2 * i + 1] = (unsigned)e.blk[1] << 16 | e.pos[1];
      }
      _stats.stem_nodes += k + 1;
      TS_TICK(6)
      v_out = _nd[u_out].parent;
      const int old_succ = _nd[u_out].succ_num;
      const double sigma = (lo(v_in) - _stem_lo[0]) - (fwd ? in_c : -in_c);
      const int dk = kk(v_in) - _stem_k[0];
      _shift_total += std::abs(sigma) + std::abs(dk) * _art_cost;
      if (dk == 0) {  // violation of the entering arc (the pivots on artificial arcs are not counted)
        _viol_sum += std::abs(sigma);
        ++_viol_cnt;
      }
      // the arc of u_out leaves the tree: its row has to be scanned again
      _keyv[_row_pos[u_out < _n1 ? u_out : _nd[u_out].parent < _n1 ? _nd[u_out].parent : 0]] = -MAX;
      helpKill(_row_pos[u_out < _n1 ? u_out : _nd[u_out].parent < _n1 ? _nd[u_out].parent : 0]);

      // ---- Euler tour. The elements keep their place and the stem nodes
      // exchange them: the arc between s_i and s_(i+1) now enters s_(i+1),
      // and the elements of u_out become those of u_in.
      for (int i = 0; i < k; ++i) {
        placeElem(2 * stem[i + 1], _stem_pos[2 * i + 1]);
        placeElem(2 * stem[i + 1] + 1, _stem_pos[2 * i]);
      }
      placeElem(2 * u_in, _stem_pos[2 * k]);
      placeElem(2 * u_in + 1, _stem_pos[2 * k + 1]);
      // [hd X Y hu] (X ends with the former down element of u_in) leaves its
      // place and becomes [hd Y X hu] right after the down element of v_in
      const int hd = 2 * u_in, hu = 2 * u_in + 1;
      const int g = k > 0 ? 2 * stem[1] + 1 : -1;
      splitBefore(hd);
      splitAfter(hu);
      int ex = -1, ey = -1;
      if (k > 0) {
        splitAfter(hd);
        splitAfter(g);
        splitBefore(hu);
      }
      const int bf = eblk(hd), bl = eblk(hu);
      {
        const int pv = _bprev[bf], nx = _bnext[bl];
        _bnext[pv] = nx;  // pv exists: the element of the root is first
        if (nx >= 0) _bprev[nx] = pv;
        if (k > 0) {
          const int xf = _bnext[bf], xl = eblk(g);
          const int yf = _bnext[xl], yl = _bprev[bl];
          ex = firstOf(xf);
          ey = firstOf(yf);
          _bnext[bf] = yf;
          _bprev[yf] = bf;
          _bnext[yl] = xf;
          _bprev[xf] = yl;
          _bnext[xl] = bl;
          _bprev[bl] = xl;
        }
        const int e_old = firstOf(nx);
        const int ha = 2 * v_in;
        splitAfter(ha);
        const int ab = eblk(ha), an = _bnext[ab];
        const int e_after = firstOf(an);
        _bnext[ab] = bf;
        _bprev[bf] = ab;
        _bnext[bl] = an;
        if (an >= 0) _bprev[an] = bl;

        // shift the potentials of the subtree
        for (int b = bf;; b = _bnext[b]) {
          _blazy[b] += sigma;
          _bklazy[b] += dk;
          ++_stats.chain_blocks;
          if (b == bl) break;
        }
        for (int i = 0; i <= k; ++i) {
          Node &e = _nd[stem[i]];
          e.val = (_stem_lo[i] + sigma) - _blazy[e.blk[0]];
          e.k = (_stem_k[i] + dk) - _bklazy[e.blk[0]];
        }

        // keep the blocks from crumbling
        mergeBefore(e_old);
        mergeBefore(e_after);
        mergeBefore(hu);
        mergeBefore(ex);
        mergeBefore(ey);
        mergeBefore(hd);
      }

      TS_TICK(5)
      // ---- parent pointers, arcs and subtree sizes along the stem
      int acc = 0;
      for (int i = k; i >= 1; --i) {
        const int u = stem[i], c = stem[i - 1];
        acc += _nd[u].succ_num - _nd[c].succ_num;
        _nd[u].succ_num = acc;
        _nd[u].nflow = _nd[c].nflow;
        _nd[u].pcost = _nd[c].pcost;
        _nd[u].forward = !_nd[c].forward;
        _nd[u].parent = c;
      }
      // prefetch hints of the stem, now walked the other way
      for (int i = 0; i <= k; ++i) _nd[stem[i]].hint = i >= HINT_DIST ? stem[i - HINT_DIST] : v_in;
      _nd[u_in].parent = v_in;
      _nd[u_in].nflow = in_flow;
      _nd[u_in].pcost = in_c;
      _nd[u_in].forward = fwd;
      _nd[u_in].succ_num = old_succ;
      for (int i = 0; i < oth_n; ++i) _nd[oth[i]].succ_num += old_succ;     // v_in ... join
      for (int i = k + 1; i < stem_n; ++i) _nd[stem[i]].succ_num -= old_succ;  // v_out ... join
    }

#ifdef TS_CHECK
    // Debug: the Euler tour, the blocks and the potentials match the tree
    void checkTree() const {
#define TS_REQUIRE(cond)                                                    \
  if (!(cond)) {                                                            \
    fprintf(stderr, "checkTree failed line %d: %s\n", __LINE__, #cond);     \
    abort();                                                                \
  }
      std::vector<int> stack;
      int count = 0, prev = -1;
      for (int b = _nd[_root].blk[0]; b >= 0; prev = b, b = _bnext[b]) {
        TS_REQUIRE(_bprev[b] == prev);
        TS_REQUIRE(_bsize[b] > 0 && _bstart[b] >= 0 && _bstart[b] + _bsize[b] <= _C);
        for (int q = 0; q < _bsize[b]; ++q) {
          const int h = _bel[(size_t)b * _C + _bstart[b] + q];
          TS_REQUIRE(eblk(h) == b && epos(h) == _bstart[b] + q);
          ++count;
          const int u = (h & 1) ? -1 : h >> 1;
          if (u >= 0) {
            if (u == _root) {
              TS_REQUIRE(stack.empty());
            } else {
              TS_REQUIRE(!stack.empty() && stack.back() == _nd[u].parent);
              const double c = _nd[u].pcost;
              const int p = _nd[u].parent;
              if (p == _root) {
                TS_REQUIRE(kk(u) - kk(p) == (_nd[u].forward ? 0 : 1));
                const double off = u < _n1 && _nd[u].forward && !_root_val.empty() ? _root_val[u] : 0;  // rootOffsets()
                TS_REQUIRE(std::abs(lo(u) - lo(p) - off) <= 1e-7 * (1 + _max_cost + std::abs(off)));
              } else {
                TS_REQUIRE(kk(u) == kk(p));
                TS_REQUIRE(std::abs(lo(u) - (_nd[u].forward ? lo(p) - c : lo(p) + c)) <= 1e-7 * (1 + _max_cost));
              }
            }
            stack.push_back(u);
          } else {
            TS_REQUIRE(!stack.empty() && 2 * stack.back() + 1 == h);
            stack.pop_back();
          }
        }
      }
      TS_REQUIRE(count == 2 * _n + 1);
      TS_REQUIRE(stack.size() == 1 && stack[0] == _root);
    }
    // Debug: flows are non negative and conserved at every node
    void checkFlows() const {
      std::vector<double> bal(_n + 1, 0);
      double total = 0;
      for (int u = 0; u < _n; ++u) {
        bal[u] += _supply[u];
        total += std::abs(_supply[u]);
        const double f = _nd[u].forward ? _nd[u].nflow : -_nd[u].nflow;
        TS_REQUIRE(_nd[u].nflow >= 0);
        bal[u] -= f;
        bal[_nd[u].parent] += f;
      }
      for (int u = 0; u < _n; ++u) TS_REQUIRE(std::abs(bal[u]) <= 1e-9 * total);
#undef TS_REQUIRE
    }
#endif
  };

}  // namespace ts

#endif  // COLGEN_SIMPLEX_H
