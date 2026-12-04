// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Auction with epsilon scaling for the assignment problem
// (n sources, n targets, unit masses, squared distance), used by
// multiscale.hpp to warm start the simplex: the result is an assignment
// within n eps of the optimum and its potentials, not a certified optimum.
//
// Reduced cost of (i, j): c(i, j) + u[i] - v[j]. A source bids on the target
// that minimizes c - v; a bid lowers v of the target.
// eps-CS: the arc of every source is within eps of its best arc.
// Every source keeps a small pool of its best arcs and a lower bound L of
// c - v over the others; the pool is rebuilt by a scan of the targets, by
// blocks of consecutive targets (close in space when the points are sorted
// along a space filling curve) pruned by their bounding boxes.
#ifndef DEBLAIS_DETAIL_AUCTION_HPP
#define DEBLAIS_DETAIL_AUCTION_HPP

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>
#include "parallel.hpp"

#include "cost.hpp"

namespace deblais::detail {

  struct AuctionOptions {
    const std::atomic<bool>* stop = nullptr;
    double eps0, eps1, theta;  // first and last eps, division factor between two phases
    double pool_thr;           // first pool: arcs within this of the arc of the source
    int cap;                   // arcs per pool (at most 64)
    int serial_below;          // bidders below which the bidding runs on one thread
    long budget, per_thread;   // bids per thread and round, bidders per thread
    // Bids allowed to an eps phase, per source of the problem (plus a constant):
    // beyond, the auction gives up (aborted). On uniform random clouds a phase
    // takes at most about 110 bids per source (small local problems), 40 on a
    // whole level; clouds with empty regions between clusters (letters, the
    // tails of a Gaussian) start price wars of hundreds to thousands of bids
    // per source, which the simplex settles faster. 0: no limit.
    double phase_bids;
    // Forward / reverse auction (Bertsekas and Castanon, 1992): a phase that
    // made fr_first bids per source without ending alternates with stages of
    // reverse bids (the targets bid for the sources) and forward bids, fr_stage
    // bids per source each. The reverse bids break the price wars of a cloud
    // concentrated against a spread out one (a Gaussian against uniform in
    // the plane: 300 s to 20 s at a million points), but they make the price
    // wars of clusters last longer before the auction gives up (2 to 3x).
    // 0: forward bids only.
    double fr_first, fr_stage;
    AuctionOptions()
        : eps0(0), eps1(0), theta(4), pool_thr(0), cap(24), serial_below(4096), budget(4096), per_thread(16),
          phase_bids(128), fr_first(48), fr_stage(0) {}
  };

  template <typename CostPolicy>
  struct Auction {
    const CostPolicy &cost;
    const int n;
    const AuctionOptions o;
    std::vector<int> asg, owner, pj, cnt;
    std::vector<double> pc, u, v;
    std::vector<int> alt;  // best other target of a source when it is below its own, or -1
    size_t bids = 0, rounds = 0, scans = 0;
    bool aborted = false;  // the bid budget of a phase ran out: asg, u and alt are not usable

    Auction(const CostPolicy &c, int n_, const AuctionOptions &opt) : cost(c), n(n_), o(opt) {}

#ifdef _OPENMP
    static int threads() { return omp_get_max_threads(); }
    static int thread() { return omp_get_thread_num(); }
    static int team_size() { return omp_get_num_threads(); }
#else
    static int threads() { return 1; }
    static int thread() { return 0; }
    static int team_size() { return 1; }
#endif

    // Price of target j. During the parallel bidding a thread lowers v[j]
    // while it holds win[j], and the other threads read it without the
    // lock: these accesses are relaxed atomic ones (plain loads and stores
    // on x86-64 and AArch64), and a bid computed on a stale price is checked
    // under the lock.
    inline double vload(int j) const {
      double r;
      __atomic_load(&v[j], &r, __ATOMIC_RELAXED);
      return r;
    }
    inline void vstore(int j, double x) { __atomic_store(&v[j], &x, __ATOMIC_RELAXED); }

    // best and second best value of the pool of i; returns the slot of the best
    inline int best2(int i, double &w1, double &w2) const {
      const size_t base = (size_t)i * o.cap;
      int kb = -1;
      w1 = w2 = std::numeric_limits<double>::infinity();
      for (int k = 0; k < cnt[i]; ++k) {
        const double w = pc[base + k] - vload(pj[base + k]);
        if (w < w1) {
          w2 = w1;
          w1 = w;
          kb = k;
        } else if (w < w2) {
          w2 = w;
        }
      }
      return kb;
    }

    // L[i]: lower bound of c - v over the arcs of i that are not in its pool
    // (v only decreases, so the bound stays valid)
    std::vector<double> L, thr;
    // blocks of consecutive targets: bounding box and upper bound of v
    enum { FB = 64, SB = 32 };
    int nb = 0, ns = 0;
    enum { DIM = sizeof(((CostPolicy *)0)->xs) / sizeof(std::vector<double>) };
    std::vector<double> blo[DIM], bhi[DIM], bv, slo[DIM], shi[DIM], sv;

    void buildBlocks() {
      nb = (n + FB - 1) / FB;
      ns = (nb + SB - 1) / SB;
      for (int d = 0; d < DIM; ++d) blo[d].resize(nb), bhi[d].resize(nb), slo[d].resize(ns), shi[d].resize(ns);
      bv.resize(nb);
      sv.resize(ns);
      DEBLAIS_OMP(parallel for schedule(static))
      for (int g = 0; g < ns; ++g) {
        const int b0 = g * SB, b1 = std::min(nb, b0 + SB);
        for (int b = b0; b < b1; ++b) {
          const int j0 = b * FB, j1 = std::min(n, j0 + FB);
          bv[b] = *std::max_element(v.begin() + j0, v.begin() + j1);
          for (int d = 0; d < DIM; ++d) {
            blo[d][b] = *std::min_element(cost.ys[d].begin() + j0, cost.ys[d].begin() + j1);
            bhi[d][b] = *std::max_element(cost.ys[d].begin() + j0, cost.ys[d].begin() + j1);
          }
        }
        sv[g] = *std::max_element(bv.begin() + b0, bv.begin() + b1);
        for (int d = 0; d < DIM; ++d) {
          slo[d][g] = *std::min_element(blo[d].begin() + b0, blo[d].begin() + b1);
          shi[d][g] = *std::max_element(bhi[d].begin() + b0, bhi[d].begin() + b1);
        }
      }
    }
    // only v goes down: refresh of the bounds
    void refreshBlocks() {
      DEBLAIS_OMP(parallel for schedule(static))
      for (int g = 0; g < ns; ++g) {
        const int b0 = g * SB, b1 = std::min(nb, b0 + SB);
        for (int b = b0; b < b1; ++b) bv[b] = *std::max_element(v.begin() + b * FB, v.begin() + std::min(n, (b + 1) * FB));
        sv[g] = *std::max_element(bv.begin() + b0, bv.begin() + b1);
      }
      affineBlocks();
    }

    // Squared cost: c(x, y) - v(y) = |x|^2 - 2 x.y + w(y) with w = |y|^2 - v.
    // On every block, an affine minorant w(y_j) >= g.y_j + c (g: twice the
    // mean of the sources that own the block), so that c - v >= |x|^2 +
    // (g - 2x).y + c, bounded on the box. It is much tighter than the
    // distance to the box minus the largest price when the prices of a block
    // differ a lot, as they do after a price war. v only goes down: the
    // minorants stay valid until the next refresh.
    std::vector<double> bg[DIM], bc, sg[DIM], sc;
    void affineBlocks() {
      if constexpr (!decltype(cost.h)::squared) return;
      for (int d = 0; d < DIM; ++d) bg[d].resize(nb), sg[d].resize(ns);
      bc.resize(nb), sc.resize(ns);
      DEBLAIS_OMP(parallel for schedule(static))
      for (int g = 0; g < ns; ++g) {
        const int b0 = g * SB, b1 = std::min(nb, b0 + SB);
        double sm[DIM] = {};
        int sk = 0;
        for (int b = b0; b < b1; ++b) {
          const int j0 = b * FB, j1 = std::min(n, j0 + FB);
          double m[DIM] = {};
          int k = 0;
          for (int j = j0; j < j1; ++j) {
            const int i = owner[j];
            if (i < 0) continue;
            for (int d = 0; d < DIM; ++d) m[d] += cost.xs[d][i];
            ++k;
          }
          for (int d = 0; d < DIM; ++d) sm[d] += m[d], bg[d][b] = k ? 2 * m[d] / k : 0;
          sk += k;
          double c = std::numeric_limits<double>::infinity();
          for (int j = j0; j < j1; ++j) {
            double w = -v[j];
            for (int d = 0; d < DIM; ++d) w += cost.ys[d][j] * (cost.ys[d][j] - bg[d][b]);
            c = std::min(c, w);
          }
          bc[b] = c;
        }
        for (int d = 0; d < DIM; ++d) sg[d][g] = sk ? 2 * sm[d] / sk : 0;
        double c = std::numeric_limits<double>::infinity();
        for (int j = b0 * FB; j < std::min(n, b1 * FB); ++j) {
          double w = -v[j];
          for (int d = 0; d < DIM; ++d) w += cost.ys[d][j] * (cost.ys[d][j] - sg[d][g]);
          c = std::min(c, w);
        }
        sc[g] = c;
      }
    }

    // lower bound of c - v from x (|x|^2 = x2) over the box b of the family
    // lo / hi: distance to the box minus the largest price, and the affine
    // bound for the squared cost
    inline double boxBound(const double *x, double x2, const std::vector<double> *lo, const std::vector<double> *hi,
                           const std::vector<double> &vmax, const std::vector<double> *gg,
                           const std::vector<double> &cc, int b) {
      double r = radialValue<DIM>(cost.h, [&](int d) {
        return std::max(0.0, std::max(lo[d][b] - x[d], x[d] - hi[d][b]));
      }) - vmax[b];
      if constexpr (decltype(cost.h)::squared) {
        double a = x2 + cc[b];
        for (int d = 0; d < DIM; ++d) {
          const double sl = gg[d][b] - 2 * x[d];
          a += sl > 0 ? sl * lo[d][b] : sl * hi[d][b];
        }
        r = std::max(r, a);
      }
      return r;
    }

    // Pool of i := its (at most cap) best arcs with c - v < B; L[i] := bound of the others
    void rowScan(int i, double B) {
      const size_t base = (size_t)i * o.cap;
      const int K = o.cap;
      double xi[DIM];
      const double *yp[DIM];
      for (int d = 0; d < DIM; ++d) xi[d] = cost.xs[d][i], yp[d] = cost.ys[d].data();
      double x2 = 0;
      for (int d = 0; d < DIM; ++d) x2 += xi[d] * xi[d];
      double wk[64];
      int jk[64], c = 0;
      double lim = B;   // nothing at or above lim is wanted
      double out = B;   // bound of what is left out
      // groups of blocks around the current target of i first (targets in
      // Hilbert order: g0, g0 + 1, g0 - 1, g0 + 2, ...): tight limit early
      int g0 = 0;
      if (const int hint = asg[i] >= 0 ? asg[i] : cnt[i] > 0 ? pj[base] : -1; hint >= 0) g0 = hint / (FB * SB);
      const int below = g0, above = ns - 1 - g0, both = std::min(below, above);
      for (int step = 0; step < ns; ++step) {
        if (stopRequested(o.stop)) {
          cnt[i] = 0;
          return;
        }
        const int half = (step + 1) / 2;
        const int g = step == 0       ? g0
                      : half <= both  ? (step & 1 ? g0 + half : g0 - half)
                      : below > above ? g0 - (step - both)
                                      : g0 + (step - both);
        if (boxBound(xi, x2, slo, shi, sv, sg, sc, g) >= lim) continue;
        const int b1 = std::min(nb, (g + 1) * SB);
        for (int b = g * SB; b < b1; ++b) {
          if (boxBound(xi, x2, blo, bhi, bv, bg, bc, b) >= lim) continue;
          const int j1 = std::min(n, (b + 1) * FB);
          for (int j = b * FB; j < j1; ++j) {
            const double w = radialValue<DIM>(cost.h, [&](int d) { return xi[d] - yp[d][j]; }) - vload(j);
            if (w >= lim) continue;
            int k = c < K ? c++ : K - 1;
            for (; k > 0 && wk[k - 1] > w; --k) wk[k] = wk[k - 1], jk[k] = jk[k - 1];
            wk[k] = w;
            jk[k] = j;
            if (c == K) lim = wk[K - 1], out = lim;
          }
        }
      }
      // when full, the K-th is kept and everything else is at or above it
      cnt[i] = c;
      for (int k = 0; k < c; ++k) {
        pj[base + k] = jk[k];
        pc[base + k] = cost.cost(i, jk[k]);
      }
      L[i] = out;
    }

    inline bool violates(int i, double eps) const {
      const int j = asg[i];
      if (j < 0) return true;
      double w1, w2;
      best2(i, w1, w2);
      return cost.cost(i, j) - v[j] > std::min(w1, L[i]) + eps;
    }

    // A rounded-away increment cannot expand a strict price threshold.
    // In that case scan the whole row. A failed full scan ends the auction.
    int bestSlot(int i, double& w1, double& w2, size_t& nscan) {
      int kb = best2(i, w1, w2);
      while (kb < 0 || w1 > L[i]) {
        if (stopRequested(o.stop)) return -1;
        double bound = L[i] + thr[i];
        if (!(bound > L[i])) bound = std::numeric_limits<double>::infinity();
        rowScan(i, bound);
        thr[i] *= 2;
        ++nscan;
        kb = best2(i, w1, w2);
        if (!std::isfinite(bound) && kb < 0) return -1;
      }
      return kb;
    }

    // the bid of i: target and price, after rescans of its row if needed
    inline int prepare(int i, double eps, double &price, size_t &nscan) {
      double w1, w2;
      const int kb = bestSlot(i, w1, w2, nscan);
      if (kb < 0) return -1;
      w2 = std::min(w2, L[i]);
      const int j = pj[(size_t)i * o.cap + kb];
      const double old_price = vload(j);
      price = old_price - (w2 - w1) - eps;
      return std::isfinite(price) && price < old_price ? j : -1;
    }

    // The pools rebuilt for an assignment, owners and prices given from outside
    // (the other direction of the forward / reverse auction)
    bool blocks_built = false;
    void reload(const std::vector<int> &a, const std::vector<int> &ow, std::vector<double> &&vv) {
      asg = a;
      owner = ow;
      v = std::move(vv);
      if ((int)L.size() != n) {
        L.assign(n, 0);
        pj.assign((size_t)n * o.cap, 0);
        pc.assign((size_t)n * o.cap, 0);
        cnt.assign(n, 0);
      }
      thr.assign(n, o.pool_thr);
      if (!blocks_built) buildBlocks(), blocks_built = true;
      refreshBlocks();
      DEBLAIS_OMP(parallel for schedule(dynamic, 256))
      for (int i = 0; i < n; ++i)
        rowScan(i, asg[i] >= 0 ? cost.cost(i, asg[i]) - v[asg[i]] + o.pool_thr : std::numeric_limits<double>::infinity());
    }
    // min over j of c(i, j) - v[j]
    double bestValue(int i) {
      double w1, w2;
      size_t nscan = 0;
      return bestSlot(i, w1, w2, nscan) < 0 ? std::numeric_limits<double>::infinity() : w1;
    }

    // Asynchronous auction: every thread runs the chains of its share of the
    // bidders on prices that other threads lower meanwhile. A bid computed on
    // stale prices is valid when it still lowers the price of its target (the
    // other targets only got less attractive); otherwise the source bids again.
    // Returns false when the phase exceeds its bid budget (``limit`` bids in all).
    bool bidding(std::vector<int> &U, double eps, std::vector<std::atomic<int>> &win, size_t limit) {
      const int T = threads();
      std::vector<std::vector<int>> next(T);
      while (!U.empty()) {
        if (bids > limit || stopRequested(o.stop)) return false;
        const long m = (long)U.size();
        if (m < o.serial_below || T == 1) {
          while (!U.empty()) {
            if (bids > limit || stopRequested(o.stop)) return false;
            const int i = U.back();
            U.pop_back();
            double price;
            const int j = prepare(i, eps, price, scans);
            if (j < 0) {
              aborted = true;
              return false;
            }
            v[j] = price;
            const int old = owner[j];
            owner[j] = i;
            asg[i] = j;
            if (old >= 0) {
              asg[old] = -1;
              U.push_back(old);
            }
            ++bids;
          }
          break;
        }
        ++rounds;
        const int nt = (int)std::max(1L, std::min((long)T, m / o.per_thread));
        size_t nscan = 0, nbid = 0;
        bool failed = false;
        DEBLAIS_OMP(parallel num_threads(nt) reduction(+ : nscan, nbid) reduction(|| : failed))
        {
          const int t = thread(), team = team_size();
          std::vector<int> &nx = next[t];
          nx.assign(U.begin() + m * t / team, U.begin() + m * (t + 1) / team);
          for (long budget = o.budget; !nx.empty() && budget > 0; --budget) {
            const int i = nx.back();
            nx.pop_back();
            double price;
            const int j = prepare(i, eps, price, nscan);
            if (j < 0 || stopRequested(o.stop)) {
              failed = true;
              break;
            }
            ++nbid;
            int free = -1;
            while (!win[j].compare_exchange_weak(free, i)) free = -1;
            if (price < vload(j)) {
              vstore(j, price);
              const int old = owner[j];
              owner[j] = i;
              asg[i] = j;
              if (old >= 0) asg[old] = -1;
              win[j].store(-1);
              if (old >= 0) nx.push_back(old);
            } else {
              win[j].store(-1);
              nx.push_back(i);  // stale bid: retry within the round's budget
            }
          }
        }
        scans += nscan;
        bids += nbid;
        if (failed) {
          aborted = true;
          return false;
        }
        U.clear();
        for (int t = 0; t < nt; ++t) U.insert(U.end(), next[t].begin(), next[t].end()), next[t].clear();
      }
      return true;
    }

    // Forward / reverse auction (AuctionOptions::fr_first, fr_stage). The
    // reverse auction is the forward auction of the transposed problem, with
    // the potentials u' = -v and v' = -u: both keep the same eps-CS,
    // c + u - v >= -eps on every arc and = 0 on the assigned ones, so the
    // bids of one direction stay valid in the other. Every switch rebuilds
    // the pools of the direction that resumes.
    std::unique_ptr<CostPolicy> tcost;  // before rev: destroyed after it
    std::unique_ptr<Auction> rev;
    std::unique_ptr<std::vector<std::atomic<int>>> rwin;
    bool frBidding(std::vector<int> &U, double eps, std::vector<std::atomic<int>> &win, size_t limit) {
      bool fwd = true, used = false;
      std::vector<double> uu(n);
      for (;;) {
        const size_t lim = std::min(limit, bids + (size_t)((used ? o.fr_stage : o.fr_first) * n) + 1024);
        bool done;
        if (fwd) done = bidding(U, eps, win, lim);
        else {
          rev->bids = bids;
          const size_t s0 = rev->scans;
          done = rev->bidding(U, eps, *rwin, lim);
          scans += rev->scans - s0;
          bids = rev->bids;
        }
        if (!done && (aborted || (rev && rev->aborted) || bids > limit || stopRequested(o.stop))) return false;
        if (done && fwd) return true;
        used = true;
        if (fwd) {
          // potentials of the sources: v - c when assigned, the best value otherwise
          DEBLAIS_OMP(parallel for schedule(dynamic, 256))
          for (int i = 0; i < n; ++i) uu[i] = asg[i] >= 0 ? v[asg[i]] - cost.cost(i, asg[i]) : -bestValue(i);
          if (stopRequested(o.stop) || !std::all_of(uu.begin(), uu.end(), [](double x) { return std::isfinite(x); }))
            return false;
          if (!rev) {
            tcost = std::make_unique<CostPolicy>(cost);
            for (int d = 0; d < DIM; ++d) std::swap(tcost->xs[d], tcost->ys[d]);
            std::swap(tcost->n1, tcost->n2);
            rev = std::make_unique<Auction>(*tcost, n, o);
            rwin = std::make_unique<std::vector<std::atomic<int>>>(n);
          }
          for (int j = 0; j < n; ++j) (*rwin)[j].store(-1);
          std::vector<double> mu(n);
          for (int i = 0; i < n; ++i) mu[i] = -uu[i];
          rev->reload(owner, asg, std::move(mu));
          U.clear();
          for (int j = 0; j < n; ++j)
            if (owner[j] < 0) U.push_back(j);
        } else {
          // back to the forward bids: u = -v', v of the assigned targets from their arc
          for (int i = 0; i < n; ++i) uu[i] = -rev->v[i];
          std::vector<double> vv = v;
          for (int j = 0; j < n; ++j)
            if (rev->asg[j] >= 0) vv[j] = cost.cost(rev->asg[j], j) + uu[rev->asg[j]];
          reload(rev->owner, rev->asg, std::move(vv));
          U.clear();
          for (int i = 0; i < n; ++i)
            if (asg[i] < 0) U.push_back(i);
          if (done) return true;
        }
        fwd = !fwd;
      }
    }

    // asg_in: starting assignment (a permutation), u_in: source potentials (any values)
    void run(const std::vector<int> &asg_in, const std::vector<double> &u_in) {
      if (stopRequested(o.stop) || !(o.eps1 > 0 && o.eps0 >= o.eps1 && o.pool_thr > 0) ||
          !std::isfinite(o.eps0) || !std::isfinite(o.pool_thr)) {
        aborted = true;
        return;
      }
      asg = asg_in;
      owner.assign(n, -1);
      u = u_in;
      v.assign(n, 0);
      L.assign(n, 0);
      thr.assign(n, o.pool_thr);
      for (int i = 0; i < n; ++i) owner[asg[i]] = i;
      DEBLAIS_OMP(parallel for schedule(static))
      for (int i = 0; i < n; ++i) v[asg[i]] = cost.cost(i, asg[i]) + u[i];
      pj.assign((size_t)n * o.cap, 0);
      pc.assign((size_t)n * o.cap, 0);
      cnt.assign(n, 0);
      std::vector<std::atomic<int>> win(n);
      DEBLAIS_OMP(parallel for schedule(static))
      for (int j = 0; j < n; ++j) win[j].store(-1);
      std::vector<int> U;
      const int T = threads();
      std::vector<std::vector<int>> loc(T);

      buildBlocks();
      affineBlocks();
      blocks_built = true;
      DEBLAIS_OMP(parallel for schedule(dynamic, 256))
      for (int i = 0; i < n; ++i)
        if (!stopRequested(o.stop)) rowScan(i, cost.cost(i, asg[i]) - v[asg[i]] + o.pool_thr);

      for (double eps = o.eps0;; eps = std::max(o.eps1, eps / o.theta)) {
        if (stopRequested(o.stop)) {
          aborted = true;
          return;
        }
        refreshBlocks();
        for (int t = 0; t < T; ++t) loc[t].clear();
        DEBLAIS_OMP(parallel)
        {
          std::vector<int> &l = loc[thread()];
          DEBLAIS_OMP(for schedule(static))
          for (int i = 0; i < n; ++i)
            if (violates(i, eps)) l.push_back(i);
        }
        U.clear();
        for (int t = 0; t < T; ++t) U.insert(U.end(), loc[t].begin(), loc[t].end());
        for (size_t q = 0; q < U.size(); ++q) {
          const int i = U[q];
          owner[asg[i]] = -1;
          asg[i] = -1;
        }
        const size_t limit = o.phase_bids > 0 ? bids + (size_t)(o.phase_bids * (double)n) + 4096
                                              : std::numeric_limits<size_t>::max();
        if (!(o.fr_stage > 0 ? frBidding(U, eps, win, limit) : bidding(U, eps, win, limit))) {
          aborted = true;
          return;
        }
        if (eps <= o.eps1) break;
      }
      DEBLAIS_OMP(parallel for schedule(static))
      for (int i = 0; i < n; ++i) u[i] = v[asg[i]] - cost.cost(i, asg[i]);
      // best other arc of every source when it is below its own (reduced cost in [-eps, 0))
      alt.assign(n, -1);
      DEBLAIS_OMP(parallel for schedule(static))
      for (int i = 0; i < n; ++i) {
        const size_t base = (size_t)i * o.cap;
        const double wa = cost.cost(i, asg[i]) - v[asg[i]];
        double wb = std::min(wa, L[i]);
        for (int k = 0; k < cnt[i]; ++k) {
          const int j = pj[base + k];
          if (j == asg[i]) continue;
          const double w = pc[base + k] - v[j];
          if (w < wb) wb = w, alt[i] = j;
        }
      }
    }
  };


}  // namespace deblais::detail

#endif
