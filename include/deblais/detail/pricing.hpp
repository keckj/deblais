// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Full pricing passes of the column generation: for fixed potentials, the best
// arcs of every row among all the n1 * n2 arcs.
#ifndef DEBLAIS_DETAIL_PRICING_HPP
#define DEBLAIS_DETAIL_PRICING_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <vector>
#include "parallel.hpp"

#include "cost.hpp"

namespace deblais::detail {

struct Candidate {
  double rc;
  int i, j;
};

/// What a pricing pass receives. The reduced cost of arc (i, j) is
///   cost(i, j) + u[i] - (ku[i] == 0 ? v0[j] : v1[j])
/// (two versions of the target potentials, one per value of k of the row,
/// so that the artificial cost only shows up between different components).
struct PricingInput {
  const double* u;        ///< n1 source potentials (lo part)
  const signed char* ku;  ///< n1 values of k (0 or 1)
  const double *v0, *v1;  ///< n2 target potentials seen from a row with k = 0 / 1
  double tol;             ///< keep an arc only if rc < -tol
  double max_abs;         ///< bound on |u|, |v| within a component (for float filters)
  int per_row;            ///< number of arcs wanted per row
  double strict_tol = 0;  ///< an arc violates the optimality when rc < -strict_tol (tol can be looser)
  const std::atomic<bool>* stop = nullptr;  ///< a cancelled pass is discarded by the simplex
};

/// A pricer appends the best arcs of every row (rc < -tol) to the list
using Pricer = std::function<void(const PricingInput&, std::vector<Candidate>&)>;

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
inline void priceBlock(const CostPolicy& cost, int i, int j0, int j1, double ui, const double* v, double* cb,
                       double* rb, TopK& top) {
  const double* c = cost.rowCostsRange(i, j0, j1, cb);
  const double* vv = v + j0;
  const int len = j1 - j0;
  double m = std::numeric_limits<double>::infinity();
  DEBLAIS_OMP(simd reduction(min : m))
  for (int j = 0; j < len; ++j) {
    const double r = (c[j] + ui) - vv[j];
    rb[j] = r;
    m = r < m ? r : m;
  }
  if (m < top.thr)
    for (int j = 0; j < len; ++j)
      if (rb[j] < top.thr) top.push(rb[j], j0 + j);
}

inline void appendCandidates(const std::vector<Candidate>& best, const std::vector<int>& count, int K,
                             std::vector<Candidate>& out) {
  for (size_t i = 0; i < count.size(); ++i)
    for (int k = 0; k < count[i]; ++k) out.push_back(best[i * K + k]);
}

/// OpenMP pricer built on a cost policy of cost.hpp. Each row is
/// scanned by blocks of 256 columns (costs, reduced costs and minimum in
/// one go), so the working set of a thread is 4 KB.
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

template <typename CostPolicy>
Pricer makeCpuPricer(const CostPolicy& cost) {
  return [&cost](const PricingInput& in, std::vector<Candidate>& out) {
    const int n1 = cost.n1, n2 = cost.n2, K = std::min<int>(in.per_row, TopK::MAXK);
    std::vector<Candidate> best((size_t)n1 * K);
    std::vector<int> count(n1);
    DEBLAIS_OMP(parallel num_threads(passThreads(n1)))
    {
      double cb[PRICE_BLOCK], rb[PRICE_BLOCK];
      DEBLAIS_OMP(for schedule(dynamic, 16))
      for (int i = 0; i < n1; ++i) {
        if (stopRequested(in.stop)) continue;
        const double ui = in.u[i];
        const double* v = in.ku[i] ? in.v1 : in.v0;
        TopK top(K, -in.tol);
        for (int j0 = 0; j0 < n2; j0 += PRICE_BLOCK)
          priceBlock(cost, i, j0, std::min<int>(n2, j0 + PRICE_BLOCK), ui, v, cb, rb, top);
        count[i] = top.cnt;
        for (int k = 0; k < top.cnt; ++k) {
          Candidate c = {top.rc[k], i, top.j[k]};
          best[(size_t)i * K + k] = c;
        }
      }
    }
    appendCandidates(best, count, K, out);
  };
}

#ifndef DEBLAIS_CPU_FLOAT_FILTER
#define DEBLAIS_CPU_FLOAT_FILTER true
#endif
#ifndef DEBLAIS_CPU_BLOCK_PRUNE
#define DEBLAIS_CPU_BLOCK_PRUNE true
#endif
#ifndef DEBLAIS_CPU_FILTER_BLOCK
#define DEBLAIS_CPU_FILTER_BLOCK 128  // columns priced in float between two tests (<= 256)
#endif
#ifndef DEBLAIS_CPU_SUPER_BLOCK
#define DEBLAIS_CPU_SUPER_BLOCK 32  // blocks per group of the two-level bound (<= 64)
#endif
#ifndef DEBLAIS_CPU_TOP_BLOCK
#define DEBLAIS_CPU_TOP_BLOCK 32  // groups per set of the third level of the bound (<= 64)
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
/// The same bound is first applied to groups of DEBLAIS_CPU_SUPER_BLOCK blocks,
/// so that a row only looks at the blocks of the groups it cannot discard,
/// and before that to sets of DEBLAIS_CPU_TOP_BLOCK groups: a row of a large
/// problem would otherwise spend its time on the bounds of the groups.
///
/// For the other powers of the distance, h(dist(x_i, B)^2) bounds the cost
/// the same way (h is increasing) and the float32 filter is left out: its
/// error bound is written for p = 2.
template <int D, typename H>
Pricer makeCpuPricer(const RadialCost<D, H>& cost, bool float_filter = DEBLAIS_CPU_FLOAT_FILTER) {
  if (!float_filter) return makeCpuPricer<RadialCost<D, H>>(cost);
  return [&cost](const PricingInput& in, std::vector<Candidate>& out) {
    enum { FB = DEBLAIS_CPU_FILTER_BLOCK };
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
    const double float_limit = (double)std::numeric_limits<float>::max() / 4.;
    bool float_range = M <= std::sqrt(float_limit / (4. * D));
    for (int j = 0; j < n2; ++j) {
      v0f[j] = (float)in.v0[j];
      v1f[j] = (float)in.v1[j];
      float_range = float_range && std::abs(in.v0[j]) <= float_limit && std::abs(in.v1[j]) <= float_limit;
    }
    // bounding box and largest potentials of every block of targets
    const bool prune = DEBLAIS_CPU_BLOCK_PRUNE;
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
    enum { SB = DEBLAIS_CPU_SUPER_BLOCK };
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
    // and for the sets of TB consecutive groups
    enum { TB = DEBLAIS_CPU_TOP_BLOCK };
    const int nt = (ns + TB - 1) / TB;
    std::vector<double> tlo[D], thi[D], tv0(nt), tv1(nt);
    for (int d = 0; d < D; ++d) {
      tlo[d].resize(nt);
      thi[d].resize(nt);
    }
    for (int t = 0; t < nt; ++t) {
      const int g0 = t * TB, g1 = std::min<int>(ns, g0 + TB);
      tv0[t] = *std::max_element(sv0.begin() + g0, sv0.begin() + g1);
      tv1[t] = *std::max_element(sv1.begin() + g0, sv1.begin() + g1);
      for (int d = 0; d < D; ++d) {
        tlo[d][t] = *std::min_element(slo[d].begin() + g0, slo[d].begin() + g1);
        thi[d][t] = *std::max_element(shi[d].begin() + g0, shi[d].begin() + g1);
      }
    }
#ifdef DEBLAIS_PRICER_STATS
    long long st_bound = 0, st_float = 0, st_exact = 0;
#endif
    // Error of the float32 reduced cost, with e = 2^-24 and M = max |coordinate|:
    //   inputs rounded to float: relative error e each
    //   t = x - y:  |dt| <= e (|x| + |y|) + e |t| <= 4 e M       (|t| <= 2 M)
    //   t * t:      <= 2 |t| |dt| + e t^2 (+ second order) <= 21 e M^2
    //   s = sum:    <= D (21 + 4) e M^2
    //   (s + u) - v: <= e (|u| + |v|) + e |s + u| + e |rc| <= 3 e (|u| + |v|) + 2 e s
    // total <= e (33 D M^2 + 3 |u| + 3 |v|). Twice that is used, rounded up:
    //   2^-23 * 40 D M^2 + 2^-21 (|u| + |v|)
    // Near float underflow the error has an absolute component. In
    // particular a negative double reduced cost can screen as zero.
    const float margin_coord =
        std::max(std::numeric_limits<float>::min(), (float)(1.0000001 * 40.0 * D * M * M / 8388608.0));
    const float c21 = 4.76837158203125e-07f;
#ifdef DEBLAIS_PRICER_STATS
    DEBLAIS_OMP(parallel reduction(+ : st_bound, st_float, st_exact))
#else
    DEBLAIS_OMP(parallel num_threads(passThreads(n1)))
#endif
    {
      double cb[PRICE_BLOCK], rb[PRICE_BLOCK];
      std::vector<double> tlbv(prune ? nt : 0);
      double* tlb = tlbv.data();
      double slb[TB], lb[SB];
      DEBLAIS_OMP(for schedule(dynamic, 16))
      for (int i = 0; i < n1; ++i) {
        if (stopRequested(in.stop)) continue;
        const double ui = in.u[i];
        const double* v = in.ku[i] ? in.v1 : in.v0;
        const float* vf = in.ku[i] ? v1f.data() : v0f.data();
        const double* bv = in.ku[i] ? bv1.data() : bv0.data();
        const double aui = std::abs(ui);
        double xd[D];
        const double *lo[D], *hi[D];
        for (int d = 0; d < D; ++d) {
          xd[d] = cost.xs[d][i];
          lo[d] = blo[d].data();
          hi[d] = bhi[d].data();
        }
        const double* sv = in.ku[i] ? sv1.data() : sv0.data();
        const double *glo[D], *ghi[D];
        for (int d = 0; d < D; ++d) {
          glo[d] = slo[d].data();
          ghi[d] = shi[d].data();
        }
        if (prune) {
          // lower bound of the reduced costs of every set of groups, minus
          // a few ulps (the bound and the arcs are not rounded the same way)
          const double* tv = in.ku[i] ? tv1.data() : tv0.data();
          const double *wlo[D], *whi[D];
          for (int d = 0; d < D; ++d) {
            wlo[d] = tlo[d].data();
            whi[d] = thi[d].data();
          }
          DEBLAIS_OMP(simd)
          for (int t = 0; t < nt; ++t) {
            const double sq = radialValue<D>(
                cost.h, [&](int d) { return std::max(0.0, std::max(wlo[d][t] - xd[d], xd[d] - whi[d][t])); });
            tlb[t] = ((sq + ui) - tv[t]) - 1e-15 * (sq + aui + std::abs(tv[t]));
          }
        }
        float xf[D];
        const float* yf[D];
        for (int d = 0; d < D; ++d) {
          xf[d] = (float)cost.xs[d][i];
          yf[d] = ysf[d].data();
        }
        const float uf = (float)ui;
        const float margin_row = margin_coord + c21 * std::abs(uf);
        TopK top(K, -in.tol);
        float thr_f = floatUp(top.thr);
        for (int set = 0; set < nt; ++set) {
          const int g0 = set * TB, g1 = std::min<int>(ns, g0 + TB);
          if (prune) {
            if (tlb[set] >= top.thr) {
#ifdef DEBLAIS_PRICER_STATS
              st_bound += std::min<int>(nb, g1 * SB) - g0 * SB;
#endif
              continue;
            }
            // the same bound for the groups of the set
            DEBLAIS_OMP(simd)
            for (int g = g0; g < g1; ++g) {
              const double sq = radialValue<D>(
                  cost.h, [&](int d) { return std::max(0.0, std::max(glo[d][g] - xd[d], xd[d] - ghi[d][g])); });
              slb[g - g0] = ((sq + ui) - sv[g]) - 1e-15 * (sq + aui + std::abs(sv[g]));
            }
          }
          for (int g = g0; g < g1; ++g) {
            const int b0 = g * SB, b1 = std::min<int>(nb, b0 + SB);
            if (prune) {
              if (slb[g - g0] >= top.thr) {
#ifdef DEBLAIS_PRICER_STATS
                st_bound += b1 - b0;
#endif
                continue;
              }
              // the same bound for the blocks of the group
              DEBLAIS_OMP(simd)
              for (int b = b0; b < b1; ++b) {
                const double sq = radialValue<D>(
                    cost.h, [&](int d) { return std::max(0.0, std::max(lo[d][b] - xd[d], xd[d] - hi[d][b])); });
                lb[b - b0] = ((sq + ui) - bv[b]) - 1e-15 * (sq + aui + std::abs(bv[b]));
              }
            }
            for (int b = b0; b < b1; ++b) {
              const int j0 = b * FB;
              if (prune && lb[b - b0] >= top.thr) {
#ifdef DEBLAIS_PRICER_STATS
                ++st_bound;
#endif
                continue;
              }
              const int j1 = std::min<int>(n2, j0 + FB);
              // An overflowing float intermediate can hide a negative
              // double reduced cost. Keep box pruning and price in double.
              if (!H::squared || !float_range || aui > float_limit) {
                priceBlock(cost, i, j0, j1, ui, v, cb, rb, top);
                continue;
              }
              // min over the block of rc_float - 2^-21 |v_j|
              float mf = std::numeric_limits<float>::infinity();
              if constexpr (D >= wide_dimension) {
                // one axis at a time over the block (see wide_dimension)
                float acc[FB];
                const int len = j1 - j0;
                for (int j = 0; j < len; ++j) acc[j] = 0;
                for (int d = 0; d < D; ++d) {
                  const float x = xf[d];
                  const float* y = yf[d] + j0;
                  DEBLAIS_OMP(simd)
                  for (int j = 0; j < len; ++j) {
                    const float t = x - y[j];
                    acc[j] += t * t;
                  }
                }
                const float* vb = vf + j0;
                DEBLAIS_OMP(simd reduction(min : mf))
                for (int j = 0; j < len; ++j) {
                  const float vj = vb[j];
                  const float q = ((acc[j] + uf) - vj) - c21 * std::abs(vj);
                  mf = q < mf ? q : mf;
                }
              } else {
                DEBLAIS_OMP(simd reduction(min : mf))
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
              }
              if (mf - margin_row < thr_f) {
                priceBlock(cost, i, j0, j1, ui, v, cb, rb, top);
                thr_f = floatUp(top.thr);
#ifdef DEBLAIS_PRICER_STATS
                ++st_exact;
#endif
              }
#ifdef DEBLAIS_PRICER_STATS
              else
                ++st_float;
#endif
            }
          }
        }
        count[i] = top.cnt;
        for (int k = 0; k < top.cnt; ++k) {
          Candidate c = {top.rc[k], i, top.j[k]};
          best[(size_t)i * K + k] = c;
        }
      }
    }
#ifdef DEBLAIS_PRICER_STATS
    {
      const double tot = (double)n1 * nb;
      fprintf(stderr,
              "  pricer %dx%d: blocks skipped by the bound %.2f%%, by the float filter %.2f%%, priced exactly %.2f%%\n",
              n1, n2, 100 * st_bound / tot, 100 * st_float / tot, 100 * st_exact / tot);
    }
#endif
    appendCandidates(best, count, K, out);
  };
}

}  // namespace deblais::detail

#endif
