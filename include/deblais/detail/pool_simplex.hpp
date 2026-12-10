// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Column generation network simplex for the dense bipartite transport problem.
//
// The simplex itself is the textbook primal network simplex: a spanning tree
// basis, potentials that make the reduced costs of the tree arcs zero, and the
// ratio test of Cunningham, "A network simplex method", Mathematical
// Programming 11 (1976), which keeps the tree strongly feasible (see also
// Ahuja, Magnanti and Orlin, "Network Flows", 1993, chapter 11). It is written
// from these descriptions: the data structures and the code are our own.
//
// Design:
//  - column generation: a full pricing pass (all n1*n2 arcs, in parallel)
//    returns the best arcs of every row for a fixed set of potentials. They
//    feed a small pool of arcs (a few per row). The simplex works on the pool
//    only, and a new full pass is done when the pool is optimal. The solution
//    is optimal when a full pass finds nothing: it is a certificate on all arcs.
//  - between two full passes the pool is solved by a sequential simplex
//    (pricing a row of the pool costs a few tens of ns). Doing the pivots by
//    batches with frozen potentials was tried and does not work: after a few
//    pivots 97% of the candidates of a batch are stale.
//  - the tree is stored as parent pointers plus its Euler tour, kept as a list
//    of blocks of about sqrt(n) elements. Moving a subtree is a few splits and
//    links of that list, and shifting its potentials adds a constant to the
//    blocks of the subtree: O(sqrt(n)) per pivot instead of a walk of the
//    whole subtree (80% of the tree time of the classic thread index).
//  - the potentials are kept as (k, lo) with pi = k*BIG + lo, so that
//    the artificial cost never pollutes the precision of the reduced costs.
//    They are rebuilt exactly from the tree before each full pass.
//
#ifndef DEBLAIS_DETAIL_POOL_SIMPLEX_HPP
#define DEBLAIS_DETAIL_POOL_SIMPLEX_HPP

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif
#include "expansion.hpp"
#include "parallel.hpp"
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define DEBLAIS_PAUSE() _mm_pause()
#else
#define DEBLAIS_PAUSE()
#endif
#ifdef DEBLAIS_PROFILE
#include <x86intrin.h>
#define DEBLAIS_TICK(k) { const unsigned long long t_ = __rdtsc(); _prof[k] += t_ - _prof_last; _prof_last = t_; }
#else
#define DEBLAIS_TICK(k)
#endif

#include "cost.hpp"
#include "pricing.hpp"

// Debug builds: define to k > 0 to check the dynamic tree against a rebuild
// from scratch every k pivots.
#ifndef DEBLAIS_DYN_CHECK
#define DEBLAIS_DYN_CHECK 0
#endif

namespace deblais::detail {
  struct SimplexOptions {
    const std::atomic<bool>* stop = nullptr;
    bool keep_greedy_residuals = false;  ///< preserve small deficits for a restricted matrix support
    bool check_objective_scale = false;  ///< tighten final pricing for nonnegative geometric costs
    /// Scale the pricing tolerance by the potentials instead of the largest
    /// cost. An arc that can enter costs at most twice the largest potential,
    /// so this is the scale of the rounding of its reduced cost: with a
    /// largest cost far above the potentials (partial transport, whose
    /// potentials stay below the price of the mass), the default tolerance
    /// hides arcs that the exact certificate then refuses.
    bool potential_tolerance = false;
    /// With check_objective_scale: a lower bound, per unit of shipped mass, of
    /// the cost that the caller's problem adds to the internal one on every
    /// feasible plan (clouds centered separately, see centeringOffset()).
    double objective_offset = 0;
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
    SimplexOptions()
        : per_row(0), pool_cap(48), block_rows(0), block_size(0), greedy_start(false), row_group(1), dynamic_tree_min(400000), slack(-1),
          pricing_helpers(6), pricing_helpers_min(100000), reenter_leaving(true), parallel_tour_min(1000000) {}
  };
  struct SimplexPass {
    size_t found, added, pivots;
    double t_full, t_inner;
  };
  struct SimplexStats {
    size_t passes = 0, pivots = 0, rows_scanned = 0, rows_skipped = 0;
    size_t found = 0, added = 0, evicted = 0, pool_arcs = 0;
    size_t cycle_nodes = 0, stem_nodes = 0, moved_elems = 0, chain_blocks = 0;
    int block_size = 0, blocks = 0;
    double t_full = 0, t_inner = 0, t_potentials = 0, t_insert = 0;
    double max_artificial_flow = 0;
    double mean_transport_cost = 0;  ///< nonnegative geometric objective per unit shipped
    bool tightened_pricing = false;  ///< final threshold set on the transported cost scale
    bool stalled = false;  ///< stopped on arcs that the pool pricing refuses
    double max_violation = 0;  ///< when stalled: largest violation of the reduced costs
    bool warm = false;           ///< rerun(): started from the previous basis
    bool warm_repaired = false;  ///< rerun(): the previous basis was not feasible for the new supplies
    size_t warm_bad_arcs = 0;    ///< rerun(): arcs of the previous basis with a negative flow
    std::vector<SimplexPass> log;
  };

  /// Flow: type of the flows and of the supplies, double or a signed integer
  /// type. With an integer type (integer supplies, for instance unit masses:
  /// the assignment problem) the flows are exact, without rounding
  /// tolerances, and the dynamic trees are smaller.
  template <typename CostPolicy, typename Flow = double>
  class PoolSimplex {
  public:
    /// STALLED: the plan is feasible, but the last full pass still returned
    /// arcs with a reduced cost below -tol that the simplex could not use
    /// (rounding noise): the optimality is only certified up to
    /// stats().max_violation on the reduced costs.
    enum Status { INFEASIBLE, OPTIMAL, UNBOUNDED, STALLED, CANCELLED };

    using Options = SimplexOptions;
    using Pass = SimplexPass;
    using Stats = SimplexStats;

    PoolSimplex(const CostPolicy &cost, int n1, int n2)
      : _cost_fn(cost), _n1(n1), _n2(n2), _n(n1 + n2), _tree_root(n1 + n2), _m((int64_t)n1 * n2),
        MAX(std::numeric_limits<double>::max()), FMAX(std::numeric_limits<Flow>::is_specialized
                  ? std::numeric_limits<Flow>::max() : Flow(std::numeric_limits<double>::max())) {
      const int all = _n + 1;
      _mass.assign(all, 0);
      // 64-byte nodes aligned on the cache lines
      _nd_store.resize(all);
      _nd = _nd_store.data();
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
    /// With an integer Flow, the supplies must be integers.
    void supply(const double *s1, const double *s2) {
      for (int i = 0; i < _n1; ++i) _mass[i] = toFlow(s1[i]);
      for (int j = 0; j < _n2; ++j) _mass[_n1 + j] = toFlow(s2[j]);
      _supply_dirty = true;
    }

    // Supply values already expressed exactly in the solver's flow type.
    template <class Mass>
    void supplyInFlowUnits(Mass mass) {
      for (int u = 0; u < _n; ++u) _mass[u] = mass(u);
      _supply_dirty = true;
    }

    /// Arcs of a starting basis, replacing the artificial star: they are taken
    /// in the given order and each one ships as much as it can (see
    /// greedyTree). Any list is valid, a good one gives a start close to the
    /// optimum (see multiscale.hpp).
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
      if (stopRequested(opt.stop)) return CANCELLED;
      _stats = Stats();
      _ptour_min = opt.parallel_tour_min;
      init(opt, _init_i.empty());
      if (!_init_i.empty()) {
        std::vector<GArc> arcs(_init_i.size());
        DEBLAIS_OMP(parallel for schedule(static) if (arcs.size() >= 200000))
        for (size_t a = 0; a < arcs.size(); ++a) {
          GArc g = {_cost_fn.cost(_init_i[a], _init_j[a]), _init_i[a], _init_j[a]};
          arcs[a] = g;
        }
        greedyTree(arcs, opt.keep_greedy_residuals);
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
      _max_cost = _cost_fn.maxCost();
      // larger than the cost of any path of real arcs (fewer than _n of them)
      _big = _max_cost > 0 ? 2.0 * _n * _max_cost : 1.0;
      _seq.clear();
      for (int b = _nd[_tree_root].blk[0]; b >= 0; b = _bnext[b]) {
        const int *d = &_bel[(size_t)b * _C + _bstart[b]];
        _seq.insert(_seq.end(), d, d + _bsize[b]);
      }
      // Post order walk (children before parents): costs of the tree arcs,
      // and flows = net supply of the subtrees
      Flow total = 0;
      std::vector<Flow> net(_n + 1, 0);
      for (int u = 0; u < _n; ++u) {
        net[u] = _mass[u];
        total += (_mass[u] < 0 ? -_mass[u] : _mass[u]);
      }
      const Flow ftol = flowTol(total);
      std::vector<int> stack;
      std::vector<GArc> arcs;
      size_t bad = 0;
      for (size_t a = 0; a < _seq.size(); ++a) {
        int u = (_seq[a] & 1) ? -1 : _seq[a] >> 1;
        if (u >= 0) {
          if (u != _tree_root) stack.push_back(u);
          continue;
        }
        u = stack.back();
        stack.pop_back();
        TreeNode &nd = _nd[u];
        Flow f = net[u];
        net[nd.parent] += f;
        if (std::abs(f) <= ftol) f = 0;
        if (nd.parent == _tree_root) {
          // artificial arc: free towards the root (excess), costly from the root (deficit)
          if (_supply_dirty) {
            nd.points_up = f >= 0;
            nd.nflow = std::abs(f);
          }
          nd.pcost = nd.points_up ? 0 : _big;
        } else {
          GArc g = {0, u < _n1 ? u : nd.parent, (u < _n1 ? nd.parent : u) - _n1};
          g.c = nd.pcost = _cost_fn.cost(g.i, g.j);
          arcs.push_back(g);
          if (_supply_dirty) {
            nd.nflow = nd.points_up ? f : -f;
            // (a zero flow arc must point to its parent: strongly feasible tree)
            if (nd.nflow < 0 || (nd.nflow == 0 && !nd.points_up)) ++bad;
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
      DEBLAIS_OMP(parallel for schedule(static))
      for (int i = 0; i < _n1; ++i)
        for (int k = 0; k < _pool_cnt[i]; ++k) _pool_c[i * CAPs + k] = _cost_fn.cost(i, _pool_j[i * CAPs + k]);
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
    // do, so a helper must not use what it read of the tree while a pivot
    // changed it. The pivoting thread makes _hseq odd before it changes the
    // tree (the link-cut part of the dynamic pivot only reads it) and even
    // after; a helper drops what it priced if the sequence moved meanwhile
    // (a sequence lock). A pivot also resets the key of the row whose arc
    // leaves the tree, and the minimum of its chunk: a helper that wrote one
    // of them reads the sequence again after a full fence and resets it if a
    // pivot started.
    //
    // The data that a helper and the pivoting thread can access at the same
    // time (nodes, block offsets, row heads, pool, keys, chunk minima, sum of
    // the shifts) are only accessed through relaxed atomic loads and stores
    // while the helpers run, so that the reads of a helper that the sequence
    // later rejects are not data races. The helpers go through aget() and
    // aset(). The pivoting thread goes through sget<A>() and sset<A>(),
    // atomic only in the pivots made while the helpers run (A): the atomic
    // accesses restrain the compiler, and cost 5 % of a solve on one core
    // when the pivots without helpers use them too.
    enum { HELP_CHUNK = 128, HELP_LEAD = 1, HELP_WINDOW = 32 };  // in chunks
    template <typename T>
    static inline T aget(const T &x) {
      T r;
      __atomic_load(&x, &r, __ATOMIC_RELAXED);
      return r;
    }
    template <typename T, typename U>
    static inline void aset(T &x, U v) {
      T t = static_cast<T>(v);
      __atomic_store(&x, &t, __ATOMIC_RELAXED);
    }
    template <bool A, typename T>
    static inline T sget(const T &x) {
      if (A) return aget(x);
      return x;
    }
    template <bool A, typename T, typename U>
    static inline void sset(T &x, U v) {
      if (A)
        aset(x, v);
      else
        x = static_cast<T>(v);
    }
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
      if (!_hon) return;
      __atomic_store_n(&_hseq, _hseq + 1, __ATOMIC_RELAXED);
      // The writes of the pivot come after this fence. A helper that reads
      // one of them sees the odd sequence after its acquire fence, and a key
      // that a helper wrote before its own full fence is either reset by
      // the helper, which then sees the odd sequence, or overwritten by the
      // reset of the pivot.
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
    }
    void helpEven() {
      if (_hseq & 1) __atomic_store_n(&_hseq, _hseq + 1, __ATOMIC_SEQ_CST);
    }
    void helpKill(int pos) {
      if (_hon) aset(_cmin[pos / HELP_CHUNK], -MAX);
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
          DEBLAIS_PAUSE();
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
          DEBLAIS_PAUSE();
          continue;
        }
        const size_t c = v % nch;
        const int p0 = (int)(c * HELP_CHUNK), p1 = (int)std::min((size_t)n1, (c + 1) * HELP_CHUNK);
        double st;
        __atomic_load(&_shift_total, &st, __ATOMIC_RELAXED);
        double cm = MAX;
        bool moved = false;
        for (int p = p0; p < p1; ++p) {
          const double kp = aget(keyv[p]);
          if (kp - st > 8 * eps * st) {
            cm = std::min(cm, kp);
            continue;
          }
          const int i = row_at[p];
          const RowHead &rh = _rh[i];
          const size_t base = (size_t)i * CAP;
          // (a count or a target read during a pivot may be stale, but it is
          // a count of at most CAP and a target of the pool: no read leaves
          // the arrays, and the sequence drops the result)
          const int cnt = std::min(aget(rh.cnt), (int)CAP);
          const TreeNode &ei = _nd[i];
          const int bi = aget(ei.blk[0]);
          const double lo_i = aget(ei.val) + aget(_blazy[bi]);
          const int k_i = aget(ei.k) + aget(_bklazy[bi]);
          const int pi = dyn ? -1 : aget(ei.parent);
          const uint64_t tm = aget(rh.tmask);
          double row_min = MAX;
          for (int k = 0; k < cnt; ++k) {
            const int j = k < ROW_INLINE ? aget(rh.j[k]) : aget(_pool_j[base + k]);
            const double cc = k < ROW_INLINE ? aget(rh.c[k]) : aget(_pool_c[base + k]);
            const int t = n1 + j;
            const TreeNode &et = _nd[t];
            const int bt = aget(et.blk[0]);
            const double rc = (cc + (lo_i - (aget(et.val) + aget(_blazy[bt])))) + (k_i - (aget(et.k) + aget(_bklazy[bt]))) * _big;
            if (rc < row_min && (dyn ? !((tm >> k) & 1) : (pi != t && aget(et.parent) != i))) row_min = rc;
          }
          __atomic_thread_fence(__ATOMIC_ACQUIRE);
          if (__atomic_load_n(&_hseq, __ATOMIC_RELAXED) != sq) {
            moved = true;
            break;
          }
          const double key = row_min >= MAX ? MAX : st + row_min;
          aset(keyv[p], key);
          cm = std::min(cm, key);
          __atomic_thread_fence(__ATOMIC_SEQ_CST);
          if (__atomic_load_n(&_hseq, __ATOMIC_RELAXED) != sq) {
            aset(keyv[p], -MAX);
            moved = true;
            break;
          }
        }
        if (moved) continue;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(&_hseq, __ATOMIC_RELAXED) != sq) continue;
        aset(cmin[c], cm);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (__atomic_load_n(&_hseq, __ATOMIC_RELAXED) != sq) {
          aset(cmin[c], -MAX);
          continue;
        }
        v += H;
      }
    }

    // Runs the helpers during one pool simplex (scope of a pass)
    struct HelpGuard {
      PoolSimplex &s;
      std::vector<std::thread> th;
      bool on;
      HelpGuard(PoolSimplex &s_, int H, bool dyn, size_t seq) : s(s_), on(H > 0) {
        if (!on) return;
        // the helpers read the block offsets: all the entries exist before
        // they start, and newBlock() neither moves nor constructs any while
        // they run
        if (s._blazy.size() < (size_t)MAX_BLOCKS) {
          s._blazy.resize(MAX_BLOCKS);
          s._bklazy.resize(MAX_BLOCKS);
        }
        s._cmin.assign((s._n1 + HELP_CHUNK - 1) / HELP_CHUNK, -s.MAX);
        s._hstop = 0;
        s._hmain = seq;
        s._hon = true;
#if defined(__linux__) && defined(_OPENMP) && _OPENMP >= 201511
        // std::thread inherits the pivoting thread's affinity. Put helpers on
        // neighbouring OpenMP places in this team's partition, including when
        // the process was assigned a noncontiguous set of CPUs.
        std::vector<int> places(omp_get_partition_num_places());
        if (!places.empty()) omp_get_partition_place_nums(places.data());
        const auto current = std::find(places.begin(), places.end(), omp_get_place_num());
#endif
        for (int h = 0; h < H; ++h) {
          th.push_back(std::thread(&PoolSimplex::helpRun, &s, h, H, dyn));
#if defined(__linux__) && defined(_OPENMP) && _OPENMP >= 201511
          if (current != places.end()) {
            const int place = places[(current - places.begin() + h + 1) % places.size()];
            std::vector<int> cpus(omp_get_place_num_procs(place));
            omp_get_place_proc_ids(place, cpus.data());
            cpu_set_t mask;
            CPU_ZERO(&mask);
            for (int cpu : cpus)
              if (cpu >= 0 && cpu < CPU_SETSIZE) CPU_SET(cpu, &mask);
            if (CPU_COUNT(&mask)) pthread_setaffinity_np(th.back().native_handle(), sizeof(mask), &mask);
          }
#endif
        }
      }
      // joins the helpers (the tree may then change outside the pivots)
      void stop() {
        if (!on) return;
        on = false;
        __atomic_store_n(&s._hstop, 1, __ATOMIC_RELAXED);
        for (size_t q = 0; q < th.size(); ++q) th[q].join();
        s._hon = false;
        if (s._hseq & 1) ++s._hseq;
      }
      ~HelpGuard() { stop(); }
    };

    Status solve(const Pricer &pricer, const Options &opt) {
      using clk = std::chrono::steady_clock;
      const int CAP = opt.pool_cap;
      std::vector<Candidate> cands;
      _next_row = 0;
      _shift_total = 0;
      _viol_sum = 0;
      _viol_cnt = 0;
#ifdef DEBLAIS_PROFILE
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
#define DEBLAIS_NEXT_POS(p) (p + 1 == _n1 ? 0 : p + 1)
      // Lookahead: the order of the rows is known in advance and far from
      // sequential, so a second cursor runs ahead of the scan and loads what
      // the rows it will not skip are going to read (in three stages: row,
      // nodes of the targets, their elements), and a third one loads the
      // keys ahead of the second. Hints only: the scan decides by itself.
      enum { LA_Q = 64, LA_DEPTH = 12, LA_STAGE = 4, LA_KEYS = 48 };
      const int la_max = _n1 >= 4096 ? 512 : 0;  // rows between the scan and the lookahead cursor
      size_t la_seq[LA_Q];
      unsigned la_head = 0, la_tail = 0;
      size_t seq = 0, seq_la = 0;
      if (la_max)
        for (int q = 0; q < LA_KEYS; ++q) {
          __builtin_prefetch(&_rh[row_at[p_key]]);
          p_key = DEBLAIS_NEXT_POS(p_key);
        }
      enum { MAX_BLOCK_ROWS = 64 };
      const int BR = std::max(1, std::min<int>(opt.block_rows > 0 ? opt.block_rows : (_n1 >= 1000000 ? 8 : 4), MAX_BLOCK_ROWS));
      const double eps = std::numeric_limits<double>::epsilon();
      double final_tolerance = MAX;
      while (true) {
        if (stopRequested(opt.stop)) return CANCELLED;
        // ---- full pass: every arc, potentials rebuilt from the tree
        clk::time_point t0 = clk::now();
        const double max_lo = rebuildPotentials();
        clk::time_point t1 = clk::now();
        _stats.t_potentials += sec(t0, t1);
        PricingInput in;
        in.stop = opt.stop;
        in.u = _pu.data();
        in.ku = _pk.data();
        in.v0 = _v0.data();
        in.v1 = _v1.data();
        const double cost_scale = opt.potential_tolerance ? std::min(_max_cost, 2 * max_lo) : _max_cost;
        _tol = std::min(final_tolerance, 16 * eps * (cost_scale + max_lo));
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
        in.strict_tol = _tol;
        in.per_row = opt.per_row > 0 ? opt.per_row : (large ? 8 : 32);
        cands.clear();
        pricer(in, cands);
        if (stopRequested(opt.stop)) return CANCELLED;
        clk::time_point t2 = clk::now();
        _stats.t_full += sec(t1, t2);
        ++_stats.passes;
        size_t violated = 0;
        for (size_t c = 0; c < cands.size(); ++c) violated += cands[c].rc < -_tol;
        _stats.found += violated;
        if (violated == 0) {
          // A distant unused arc can make the absolute pricing tolerance
          // larger than the objective of the whole plan. With nonnegative
          // costs, the objective error of a feasible basis is at most
          // mass * tol, and at most the objective itself (no plan costs less
          // than zero): the threshold is tightened until mass * tol <= 1e-9
          // times the objective of the caller (internal objective plus mass
          // * objective_offset), and a zero internal objective needs none
          // (the plan is optimal).
          if (opt.check_objective_scale) {
            if (_dyn) dynExit();
            long double objective = 0, shipped = 0;
            for (int u = 0; u < _n; ++u) {
              if (_nd[u].parent == _tree_root || _nd[u].nflow <= 0) continue;
              shipped += (long double)_nd[u].nflow;
              objective += (long double)_nd[u].nflow * _nd[u].pcost;
            }
            if (shipped > 0) _stats.mean_transport_cost = (double)(objective / shipped);
            const long double caller = objective + shipped * (long double)opt.objective_offset;
            if (objective > 0 && shipped * _tol > 1e-9L * caller) {
              _stats.tightened_pricing = true;
              final_tolerance = (double)(1e-10L * caller / shipped);
              // Discard cached row bounds from the pass at the looser threshold.
              std::fill(_keyv.begin(), _keyv.end(), -MAX);
              continue;
            }
          }
          break;
        }
        const size_t added = insertInPool(cands, CAP);
        clk::time_point t3 = clk::now();
        _stats.t_insert += sec(t2, t3);
        _stats.added += added;
        if (opt.greedy_start && _stats.passes == 1) greedyStart(CAP, opt.keep_greedy_residuals);

        syncRowHeads();
#ifdef DEBLAIS_CHECK
        const int dyn_check = DEBLAIS_DYN_CHECK;
#endif
        // dynamic trees: the row masks hold one bit per pool slot
        // The objective-scaled pass checks a pivot against the signed
        // costs on its tree path. The preceding full pass materialized
        // that tree before tightening the tolerance.
        const bool dyn = !_stats.tightened_pricing && opt.dynamic_tree_min > 0 && _n1 >= opt.dynamic_tree_min && CAP <= 64;
        if (dyn && !_dyn) {
          dynEnter();
        }
        DEBLAIS_TICK(7)
        const bool reenter = opt.reenter_leaving;
        // With potential_tolerance, the tolerance of a pass comes from the
        // potentials at its start: zero for a first pass from artificial
        // arcs. Two arcs that tie exactly (aligned points and distances)
        // would then replace each other forever on the rounding of one
        // shift. An arc enters only below the rounding of its own terms.
        const bool own_rounding = opt.potential_tolerance;
        // ---- sequential simplex on the pool
        size_t pass_pivots = 0;
        int idle = 0;  // rows scanned since the last pivot
        int helpers = 0;
        if (opt.pricing_helpers > 0 && _n1 >= opt.pricing_helpers_min) {
#ifdef _OPENMP
          helpers = std::min(opt.pricing_helpers, omp_get_max_threads() - 1);
#endif
#ifdef DEBLAIS_CHECK
          if (dyn_check > 0) helpers = 0;  // the checks leave the dynamic mode
#endif
        }
        HelpGuard hg(*this, helpers, dyn, seq);
        const bool hon = hg.on;
        // The splits fragment the Euler tour, which the next full pass lays
        // out again: the pass ends early before the tour runs out of block
        // ids (16 bits, newBlock()).
        // The pivots made while the helpers run reach the data that they
        // share with them through atomic accesses, the others through plain
        // ones: the loop is compiled for both.
        Status early = OPTIMAL;
        const auto pivots = [&](auto shared) __attribute__((always_inline)) {
          constexpr bool A = decltype(shared)::value;
          while (idle < _n1 && (pass_pivots == 0 || _bsize.size() - _bfree.size() + 1024 < (size_t)MAX_BLOCKS)) {
            if (stopRequested(opt.stop)) {
              early = CANCELLED;
              return false;
            }
            DEBLAIS_TICK(4)
            if (A) __atomic_store_n(&_hmain, seq, __ATOMIC_RELAXED);
            double best = -_tol;
            int bi = -1, bj = -1;
            // Rows of the block (the rows that cannot have an eligible arc are
            // skipped), then three stages so that the cache misses of the
            // block overlap: nodes of the targets, their elements, reduced costs.
            int rows[MAX_BLOCK_ROWS], rpos[MAX_BLOCK_ROWS], nr = 0;
            while (nr < BR && idle < _n1) {
              while (!A && la_tail - la_head < LA_DEPTH && seq_la < seq + la_max) {
                if (!(keyv[p_key] - _shift_total > 8 * eps * _shift_total)) __builtin_prefetch(&_rh[row_at[p_key]]);
                p_key = DEBLAIS_NEXT_POS(p_key);
                const int pl = p_la;
                p_la = DEBLAIS_NEXT_POS(p_la);
                ++seq_la;
                if (keyv[pl] - _shift_total > 8 * eps * _shift_total) continue;
                const int i = row_at[pl];
                const RowHead &h = _rh[i];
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
              if (A && p_scan % HELP_CHUNK == 0) {
                const double cm = aget(_cmin[p_scan / HELP_CHUNK]);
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
              p_scan = DEBLAIS_NEXT_POS(p_scan);
              ++seq;
              while (la_head != la_tail && la_seq[la_head % LA_Q] <= seq) ++la_head;
              ++idle;
              ++_stats.rows_scanned;
  #ifndef DEBLAIS_NO_ROW_SKIP
              // A pivot changes a reduced cost by at most the shift of the
              // potentials of its subtree: the row cannot have an eligible arc
              // before the sum of the shifts exceeds the margin it had when it
              // was last scanned.
              if (sget<A>(keyv[ps]) - _shift_total > 8 * eps * _shift_total) {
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
              const TreeNode &ei = _nd[i];
              const double lo_i = ei.val + _blazy[ei.blk[0]];
              // The rounding of a potential comes from its two parts, which
              // can be much larger than their sum after many shifts.
              const double round_i = std::abs(ei.val) + std::abs(_blazy[ei.blk[0]]);
              const int k_i = ei.k + _bklazy[ei.blk[0]];
              double row_min = MAX;
              const uint64_t tm = h.tmask;
              for (int k = 0; k < cnt; ++k) {
                const int j = k < ROW_INLINE ? h.j[k] : _pool_j[base + k];
                const double c = k < ROW_INLINE ? h.c[k] : _pool_c[base + k];
                const int t = _n1 + j;
                const TreeNode &et = _nd[t];
                const double lo_t = et.val + _blazy[et.blk[0]];
                const double rc = (c + (lo_i - lo_t)) + (k_i - (et.k + _bklazy[et.blk[0]])) * _big;
                if (rc < row_min && (dyn ? !((tm >> k) & 1) : (ei.parent != t && et.parent != i))) {
                  if (rc < best) {
                    if (own_rounding &&
                        rc >= -8 * eps * (std::abs(c) + round_i + std::abs(et.val) + std::abs(_blazy[et.blk[0]]))) {
                      // The next full pass prices this arc again, from rebuilt potentials.
                      row_min = std::min(row_min, 0.);
                      continue;
                    }
                    if (_stats.tightened_pricing && !improvingCycle(i, t, c)) {
                      // Revisit this row after a basis change. A different
                      // eligible arc in the same row can still enter now.
                      row_min = std::min(row_min, 0.);
                      continue;
                    }
                    best = rc;
                    _bk = k;
                    bi = i;
                    bj = j;
                    in_c = c;
                  }
                  row_min = rc;
                }
              }
              sset<A>(_keyv[rpos[r]], row_min >= MAX ? MAX : _shift_total + row_min);
            }
            if (bi < 0) continue;
            in_s = bi;
            in_t = _n1 + bj;
            DEBLAIS_TICK(0)
            if (dyn) {
              if (!dynPivot<A>()) {
                hg.stop();
                dynExit();
                early = UNBOUNDED;
                return false;
              }
              DEBLAIS_TICK(1)
  #ifdef DEBLAIS_CHECK
              if (dyn_check > 0 && (pass_pivots + 1) % dyn_check == 0) {
                dynExit();
                checkTree();
                checkFlows();
                dynEnter();
              }
  #endif
            } else {
              ratioTest();
              if (push >= FMAX) {
                early = UNBOUNDED;
                return false;
              }
              DEBLAIS_TICK(1)
              helpOdd();
              pushFlow();
              DEBLAIS_TICK(2)
              updateTree<A>();
              DEBLAIS_TICK(3)
            }
            // a leaving arc of the old basis may become attractive again: it
            // goes back to the pool of its row if there is room
            if (reenter && dropped != _tree_root && dropped_parent != _tree_root) {
              const int i = std::min(dropped, dropped_parent), j = std::max(dropped, dropped_parent) - _n1;
              const size_t base = (size_t)i * CAP;
              const int cnt = _pool_cnt[i];
              bool has = false;
              for (int k = 0; k < cnt; ++k)
                if (_pool_j[base + k] == j) has = true;
              if (!has && cnt < (int)CAP) {
                const double c = _cost_fn.cost(i, j);
                sset<A>(_pool_j[base + cnt], j);
                sset<A>(_pool_c[base + cnt], c);
                if (cnt < ROW_INLINE) {
                  sset<A>(_rh[i].j[cnt], j);
                  sset<A>(_rh[i].c[cnt], c);
                }
                _pool_cnt[i] = cnt + 1;
                sset<A>(_rh[i].cnt, cnt + 1);
                if (dyn) sset<A>(_rh[i].tmask, _rh[i].tmask & ~((uint64_t)1 << cnt));
                sset<A>(_keyv[_row_pos[i]], -MAX);
                helpKill(_row_pos[i]);
              }
            }
            helpEven();
            ++pass_pivots;
            idle = 0;
  #ifdef DEBLAIS_CHECK
            if (!dyn) checkTree();
  #endif
          }
          return true;
        };
        if (!(hon ? pivots(std::true_type()) : pivots(std::false_type()))) return early;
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
#ifdef DEBLAIS_PROFILE
      if (_n1 >= 50000) {
        const double tot = (double)(_prof[0] + _prof[1] + _prof[2] + _prof[3] + _prof[4] + _prof[5] + _prof[6]);
        fprintf(stderr, "  profile n1=%d pivots=%zu: scan %.1f%% ratioTest %.1f%% pushFlow %.1f%% tour %.1f%% stem/succ %.1f%% other %.1f%% (%.2f Gcycles)\n",
                _n1, _stats.pivots, 100 * _prof[0] / tot, 100 * _prof[1] / tot, 100 * _prof[2] / tot, 100 * _prof[5] / tot,
                100 * (_prof[3] + _prof[6]) / tot, 100 * _prof[4] / tot, tot / 1e9);
      }
#endif
      for (int i = 0; i < _n1; ++i) _stats.pool_arcs += _pool_cnt[i];
      if (_dyn) {
        dynExit();
      }
      _stats.block_size = _S;
      for (int b = _nd[_tree_root].blk[0]; b >= 0; b = _bnext[b]) ++_stats.blocks;

      // Feasibility: no flow may remain on the costly artificial arcs
      Flow total = 0, residual = 0;
      for (int u = 0; u < _n; ++u) {
        total += (_mass[u] < 0 ? -_mass[u] : _mass[u]);
        if (_nd[u].parent == _tree_root && !_nd[u].points_up && _nd[u].nflow > residual) residual = _nd[u].nflow;
      }
      _stats.max_artificial_flow = (double)residual;
#ifdef DEBLAIS_CHECK
      checkTree();
      checkFlows();
#endif
      if (residual > 1e-9 * (double)total) return INFEASIBLE;
      return _stats.stalled ? STALLED : OPTIMAL;
    }

  public:

    double planCost() const {
      double c = 0;
      for (int u = 0; u < _n; ++u)
        if (_nd[u].parent != _tree_root) c += (double)_nd[u].nflow * _nd[u].pcost;
      return c;
    }

    template <typename F>
    void forEachFlow(F f, bool include_zero_basis = false) const {
      for (int u = 0; u < _n; ++u)
        if (_nd[u].parent != _tree_root && (_nd[u].nflow != 0 || include_zero_basis)) {
          if (u < _n1) f(u, _nd[u].parent - _n1, _nd[u].nflow);
          else f(_nd[u].parent, u - _n1, _nd[u].nflow);
        }
    }

    /// Dual values (valid after run(): the potentials are rebuilt before the last pass)
    double potentialSource(int i) const { return lo(i) + (kk(i) - _kmin) * _big; }
    double potentialTarget(int j) const { return lo(_n1 + j) + (kk(_n1 + j) - _kmin) * _big; }
    // The same potential in two parts: adding the artificial cost of
    // its level rounds away the low part, exact within a level.
    double potentialTargetLow(int j) const { return lo(_n1 + j); }
    int potentialTargetLevel(int j) const { return kk(_n1 + j); }
    double potentialSourceLow(int i) const { return lo(i); }
    int potentialSourceLevel(int i) const { return kk(i); }
    double artificialCost() const { return _big; }

    // After pricing, a real arc entering the expensive artificial side
    // would improve the basis. A net shortage there proves infeasibility
    // when the original supplies are exactly balanced.
    bool hasDeficientCut() const {
      Flow balance = 0;
      for (int u = 0; u < _n; ++u)
        if (kk(u) == 1) balance += _mass[u];
      return balance < 0;
    }

    const Stats &stats() const { return _stats; }
    double priceBound() const { return _max_cost; }

  private:
    const CostPolicy &_cost_fn;
    const int _n1, _n2, _n, _tree_root;
    int _ptour_min = 1000000;
    const int64_t _m;
    const double MAX;
    const Flow FMAX;  // no flow: empty minimum, unbounded cycle
    static constexpr bool IFLOW = std::numeric_limits<Flow>::is_integer;
    static Flow toFlow(double v) {
      if constexpr (!IFLOW) return (Flow)v;
      const double r = std::floor(v + 0.5);
      if (r != v || std::abs(r) >= (double)std::numeric_limits<Flow>::max() / 4) {
        throw std::invalid_argument("deblais: a mass is not an integer of the flow type");
      }
      return (Flow)r;
    }
    // flows within the rounding of the total supply count as zero (exact with integers)
    static Flow flowTol(Flow total) {
      if constexpr (IFLOW) return 0;
      else return (Flow)(8 * std::numeric_limits<double>::epsilon() * (double)total);
    }

    // ---- spanning tree: arc of u = arc between u and its parent
    // (the arc is artificial when the parent is the root)
    // One cache line per node: the tree walks, the pool pricing and the
    // Euler tour all read the same line.
    struct alignas(64) TreeNode {
      Flow nflow;
      double pcost;         // flow and cost of the arc
      double val;           // potential: lo = val + _blazy[blk[0]]
      int parent, sub_size; // parent, size of the subtree
      int k;                // potential: k = k + _bklazy[blk[0]]
      int hint;             // an ancestor of the node (may be stale: prefetch only)
      int points_up;          // arc directed from the node to its parent
      unsigned short blk[2], pos[2];  // Euler tour: block and index in the block of the down and up elements
      int pad[3];
    };
    std::vector<TreeNode> _nd_store;
    TreeNode *_nd;
    std::vector<Flow> _mass;
    std::vector<double> _pu, _v0, _v1;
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
    struct LN { int c[2], p; unsigned char rev, up, arc, pad; int sz, vt; Flow f, mnU, mnD, lz; };  // sz, vt: vertices of the splay subtree / of the virtual children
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
    // the apex node (excluded): the walk that finds the cycle is the only one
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
    double _big, _max_cost, _tol;
    int _kmin, _next_row;
    std::vector<double> _keyv;           // key of the row visited at each position
    std::vector<int> _row_at, _row_pos;  // row of a position of the visiting order, and back
    int _pool_cap = 0;
    bool _has_basis = false, _supply_dirty = false;

    // Current pivot
    int in_s, in_t;
    double in_c;
    Flow in_flow, push;
    int apex, graft, host, dropped, dropped_parent;

    Stats _stats;
#ifdef DEBLAIS_PROFILE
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
      const TreeNode &e = _nd[u];
      return e.val + _blazy[e.blk[0]];
    }
    inline int kk(int u) const {
      const TreeNode &e = _nd[u];
      return e.k + _bklazy[e.blk[0]];
    }

    // Artificial star: sources are linked to the root by a free arc
    // (u -> root, cost 0), targets by a costly one (root -> u, cost BIG).
    void init(const Options &opt, bool tree = true) {
      _max_cost = _cost_fn.maxCost();
      // larger than the cost of any path of real arcs (fewer than _n of them)
      _big = _max_cost > 0 ? 2.0 * _n * _max_cost : 1.0;
      _nd[_tree_root].parent = -1;
      _nd[_tree_root].sub_size = _n + 1;
      _nd[_tree_root].nflow = 0;
      _nd[_tree_root].pcost = 0;
      _nd[_tree_root].points_up = false;
      // (sequential on purpose: the nodes stay in the memory of the thread
      // that runs the pivots)
      for (int u = 0; u < _n; ++u) {
        _nd[u].parent = _tree_root;
        _nd[u].sub_size = 1;
        if (u < _n1) {
          _nd[u].points_up = true;
          _nd[u].pcost = 0;
          _nd[u].nflow = _mass[u];
        } else {
          _nd[u].points_up = false;
          _nd[u].pcost = _big;
          _nd[u].nflow = -_mass[u];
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
      // at most 65535 blocks (newBlock): keep room for the blocks that splits add
      if (opt.block_size <= 0)
        while (S < 16384 && N / std::max(1, 3 * S / 4) + 2 * (N / S) + 64 > MAX_BLOCKS - 5535) S *= 2;
      _S = std::max(4, std::min(S, 16384));
      _C = 2 * _S;
      const int nb = std::min(N / std::max(1, 3 * _S / 4) + 2 * (N / _S) + 64, (int)MAX_BLOCKS);
      if ((long)N > (long)nb * 3 * _S / 4)  // the tour does not fit in MAX_BLOCKS blocks
        throw std::length_error("deblais: too many Euler tour blocks, increase SimplexOptions::block_size");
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
    void greedyStart(int CAP, bool keep_residuals) {
      std::vector<GArc> arcs;
      for (int i = 0; i < _n1; ++i)
        for (int k = 0; k < _pool_cnt[i]; ++k) {
          GArc a = {_pool_c[(size_t)i * CAP + k], i, _pool_j[(size_t)i * CAP + k]};
          arcs.push_back(a);
        }
      std::sort(arcs.begin(), arcs.end(), [](const GArc &a, const GArc &b) {
        return a.c < b.c || (a.c == b.c && (a.i < b.i || (a.i == b.i && a.j < b.j)));
      });
      greedyTree(arcs, keep_residuals);
    }

    // Euler tour of the greedy forest by list ranking (same tree as the depth
    // first search; the children of a node are visited from the slot after
    // its parent arc). The nodes are written by a sequential loop: the pages
    // of _nd stay on the NUMA node of the thread that pivots.
    template <class GE>
    void parallelTour(const std::vector<GE> &edges, const std::vector<int> &start, const std::vector<int> &adj,
                      const std::vector<Flow> &res, const std::vector<char> &active, Flow ftol) {
      const long H = 2 * (long)edges.size();
      std::vector<int> slot(H);
      std::vector<char> croot(_n, 0);
      DEBLAIS_OMP(parallel for schedule(static))
      for (int u = 0; u < _n; ++u)
        for (int s = start[u]; s < start[u + 1]; ++s) {
          const int e = adj[s];
          slot[2 * (long)e + (edges[e].i == u ? 0 : 1)] = s;
        }
      // roots: the unsaturated node of every component (or one of its sources)
      DEBLAIS_OMP(parallel for schedule(static))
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
      DEBLAIS_OMP(parallel for schedule(static))
      for (long q = 0; q < Q; ++q) sub[L[q]] = (int)q;
      DEBLAIS_OMP(parallel for schedule(dynamic, 64))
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
      DEBLAIS_OMP(parallel for schedule(static))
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
        throw std::logic_error("deblais: inconsistent Euler tour of the starting basis");
      }
      for (size_t c = 0; c < roots.size(); ++c) dsz[roots[c]] = csize[c];
      for (int w = 0; w < _n; ++w) {
        TreeNode &nd = _nd[w];
        nd.sub_size = dsz[w];
        nd.points_up = w < _n1;
        if (croot[w]) {
          nd.parent = _tree_root;
          nd.pcost = w < _n1 ? 0 : _big;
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
    void greedyTree(const std::vector<GArc> &arcs, bool keep_residuals = false) {
      std::vector<Flow> res(_n);
      std::vector<char> active(_n, 1);
      for (int u = 0; u < _n; ++u) res[u] = u < _n1 ? _mass[u] : -_mass[u];
      struct GEdge {
        int i, j;
        Flow f;
        double c;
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
      Flow total = 0;
      for (int u = 0; u < _n1; ++u) total += (_mass[u] < 0 ? -_mass[u] : _mass[u]);
      const Flow ftol = keep_residuals ? Flow(0) : flowTol(total);
      if (_ptour_min > 0 && _n >= _ptour_min) {
        parallelTour(edges, start, adj, res, active, ftol);
      } else {
      _seq.clear();
      _seq.push_back(_sent);
      std::vector<int> stack, it(_n);
      for (int r = 0; r < _n; ++r) {
        if (!active[r]) continue;
        int a = r;
        Flow ra = res[r];
        // A component whose arcs carry all its mass up to the rounding is
        // hung by one of its sources with no flow, like the balanced ones,
        // instead of a costly deficit arc on its last target: the full
        // passes then see it at the potential of that source.
        if (r >= _n1 && ra <= ftol && start[r] < start[r + 1]) {
          a = edges[adj[start[r]]].i;
          ra = 0;
        }
        _nd[a].parent = _tree_root;
        _nd[a].points_up = a < _n1;
        _nd[a].pcost = a < _n1 ? 0 : _big;
        _nd[a].nflow = ra;
        stack.push_back(a);
        it[a] = start[a];
        _seq.push_back(2 * a);
        _nd[a].sub_size = 1;
        while (!stack.empty()) {
          const int u = stack.back();
          if (it[u] == start[u + 1]) {
            stack.pop_back();
            _seq.push_back(2 * u + 1);
            if (!stack.empty()) _nd[stack.back()].sub_size += _nd[u].sub_size;
            continue;
          }
          const GEdge &e = edges[adj[it[u]++]];
          const int w = e.i == u ? e.j : e.i;
          if (w == _nd[u].parent) continue;
          _nd[w].parent = u;
          _nd[w].points_up = w < _n1;  // the arc goes from the source to the target
          _nd[w].pcost = e.c;
          _nd[w].nflow = e.f;
          _nd[w].sub_size = 1;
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

    // block ids are 16 bits (an element stores its block and its index as
    // two unsigned shorts); smaller for the tests only
#ifndef DEBLAIS_MAX_BLOCKS
#define DEBLAIS_MAX_BLOCKS 65535
#endif
    enum { MAX_BLOCKS = DEBLAIS_MAX_BLOCKS };

    template <bool A>
    int newBlock() {
      if (_bfree.empty()) {
        const int nb = (int)_bsize.size(), add = std::min(nb / 2 + 16, MAX_BLOCKS - nb);
        if (add <= 0) {
          throw std::length_error("deblais: too many Euler tour blocks, increase SimplexOptions::block_size");
        }
        _bel.resize((size_t)(nb + add) * _C);
        _bstart.resize(nb + add);
        _bsize.resize(nb + add);
        _bnext.resize(nb + add);
        _bprev.resize(nb + add);
        if (_blazy.size() < (size_t)(nb + add)) {  // (see HelpGuard)
          _bklazy.resize(nb + add);
          _blazy.resize(nb + add);
        }
        for (int b = nb + add - 1; b >= nb; --b) _bfree.push_back(b);
      }
      const int b = _bfree.back();
      _bfree.pop_back();
      _bsize[b] = 0;
      _bstart[b] = 0;
      _bnext[b] = _bprev[b] = -1;
      sset<A>(_blazy[b], 0.0);
      sset<A>(_bklazy[b], 0);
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
        const int b = newBlock<false>();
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
    template <bool DY, bool A>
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
            TreeNode &n = _nd[e.own];
            sset<A>(n.blk[0], dst);
            sset<A>(n.val, n.val + dv[0]);
            sset<A>(n.k, n.k + dk[0]);
          }
        }
        _stats.moved_elems += cnt;
        return;
      }
      for (int q = 0; q < cnt; ++q) {
        const int h = s[q], up = h & 1;
        d[q] = h;
        TreeNode &e = _nd[h >> 1];
        sset<A>(e.blk[up], dst);
        e.pos[up] = (unsigned short)(to + q);
        sset<A>(e.val, e.val + dv[up]);
        sset<A>(e.k, e.k + dk[up]);
      }
      _stats.moved_elems += cnt;
    }

    // Puts element h at the place p (block << 16 | index) of the tour
    template <bool A>
    inline void placeElem(int h, unsigned p) {
      sset<A>(eblk(h), p >> 16);
      epos(h) = (unsigned short)(p & 0xffff);
      _bel[(size_t)(p >> 16) * _C + (p & 0xffff)] = h;
    }

    // Makes element h the first of its block (the smaller side moves to a new block)
    template <bool DY, bool A>
    void splitBefore(int h) {
      const int b = gblk<DY>(h);
      const int p = gpos<DY>(h) - _bstart[b];
      if (p == 0) return;
      const int sz = _bsize[b];
      const int nb = newBlock<A>();
      sset<A>(_blazy[nb], _blazy[b]);
      sset<A>(_bklazy[nb], _bklazy[b]);
      if (p <= sz - p) {
        const int st = (_C - p) / 2;
        moveElems<DY, A>(b, _bstart[b], nb, st, p);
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
        moveElems<DY, A>(b, _bstart[b] + p, nb, st, cnt);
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
    template <bool DY, bool A>
    void splitAfter(int h) {
      const int b = gblk<DY>(h);
      const int p = gpos<DY>(h) - _bstart[b];
      if (p == _bsize[b] - 1) return;
      splitBefore<DY, A>(_bel[(size_t)b * _C + gpos<DY>(h) + 1]);
    }

    inline int firstOf(int b) const { return b < 0 ? -1 : _bel[(size_t)b * _C + _bstart[b]]; }

    // Merges the block that starts with element e with the previous one when
    // both are small
    template <bool DY, bool A>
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
        moveElems<DY, A>(a, _bstart[a], b, _bstart[b] - sa, sa);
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
      moveElems<DY, A>(b, _bstart[b], a, _bstart[a] + sa, sb);
      _bsize[a] += sb;
      const int nx = _bnext[b];
      _bnext[a] = nx;
      if (nx >= 0) _bprev[nx] = a;
      _bfree.push_back(b);
    }

    // Rebuild pi = k*BIG + lo from the tree, following the Euler tour (a
    // parent is entered before its children), and write the tour into fresh
    // blocks. Returns max |lo|.
    enum { WALK_PAR_MIN = 200000, WALK_CHUNK = 16384 };
    // Potential, component and hint of node u entered below the stack `path`
    inline void walkNode(int u, const std::vector<int> &path, double &mx, int &kmin) {
      TreeNode &e = _nd[u];
      // ancestor HINT_DIST levels up, only used to prefetch the tree walks
      e.hint = path.size() >= (size_t)HINT_DIST ? path[path.size() - HINT_DIST] : _tree_root;
      if (u == _tree_root) {
        e.val = 0;
        e.k = 0;
        return;
      }
      const int p = e.parent;
      if (p == _tree_root) {
        e.k = e.points_up ? 0 : 1;
        e.val = u < _n1 && e.points_up && !_root_val.empty() ? _root_val[u] : 0;
      } else {
        const TreeNode &pe = _nd[p];
        e.k = pe.k;
        e.val = e.points_up ? pe.val - e.pcost : pe.val + e.pcost;
      }
      const double av = std::abs(e.val);
      mx = av > mx ? av : mx;
      kmin = e.k < kmin ? e.k : kmin;
    }
    double rebuildPotentials() {
      if (_dyn) return dynRebuild();
      _seq.clear();
      for (int b = _nd[_tree_root].blk[0]; b >= 0; b = _bnext[b]) {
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
        std::vector<std::vector<int>> open(NC);
        std::vector<int> closed(NC, 0);
        DEBLAIS_OMP(parallel for schedule(dynamic, 1))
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
        DEBLAIS_OMP(parallel for schedule(dynamic, 1) reduction(max : mx) reduction(min : kmin))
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
      DEBLAIS_OMP(parallel for schedule(static) if (_n >= WALK_PAR_MIN))
      for (int i = 0; i < _n1; ++i) {
        _pu[i] = _nd[i].val;
        _pk[i] = (signed char)_nd[i].k;
      }
      DEBLAIS_OMP(parallel for schedule(static) if (_n >= WALK_PAR_MIN))
      for (int j = 0; j < _n2; ++j) {
        const TreeNode &e = _nd[_n1 + j];
        _v0[j] = e.k == 0 ? e.val : e.val + _big;
        _v1[j] = e.k == 1 ? e.val : e.val - _big;
      }
      return mx;
    }

    // Copies the first arcs of the rows of the pool into their heads
    void syncRowHeads() {
      const size_t CAP = (size_t)_pool_cap;
      DEBLAIS_OMP(parallel for schedule(static))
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
      return (_pool_c[e] + (lo(i) - lo(t))) + (kk(i) - kk(t)) * _big;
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
      DEBLAIS_OMP(parallel for schedule(static) reduction(+ : added, evicted) if (ng >= 4096))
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
          _pool_c[base + slot] = _cost_fn.cost(i, j);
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
    inline void lcAdd(int x, Flow d) {
      LN &n = _ln[x];
      if (n.arc) n.f += n.up ? d : -d;
      // (an empty minimum stays FMAX: DBL_MAX absorbs d, an integer must not overflow)
      if constexpr (IFLOW) {
        if (n.mnU != FMAX) n.mnU += d;
        if (n.mnD != FMAX) n.mnD -= d;
      } else {
        n.mnU += d;
        n.mnD -= d;
      }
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
      Flow u = a.mnU < b.mnU ? a.mnU : b.mnU, d = a.mnD < b.mnD ? a.mnD : b.mnD;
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
        const Flow l = _ln[n.c[0]].mnD, s = (n.arc && !n.up) ? n.f : FMAX, r = _ln[n.c[1]].mnD;
        if (n.c[0] && l <= s && l <= r) x = n.c[0];
        else if (s <= r || !n.c[1]) return x;
        else x = n.c[1];
      }
    }
    inline int lcFindDeepUp(int x) {
      for (;;) {
        lcPush(x);
        const LN &n = _ln[x];
        const Flow l = _ln[n.c[0]].mnU, s = (n.arc && n.up) ? n.f : FMAX, r = _ln[n.c[1]].mnU;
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
      z.mnU = z.mnD = FMAX;
      z.lz = 0;
      z.sz = z.vt = 0;
      _ln[0] = z;
      _ln[_tree_root + 1] = z;
      const DElem dr = {_nd[_tree_root].blk[0], _nd[_tree_root].pos[0], _tree_root};
      _de[_sent] = dr;
      // subtree sizes from the ranks of the elements in the tour
      std::vector<long> brank(_bsize.size(), 0);
      {
        long r = 0;
        for (int b = _nd[_tree_root].blk[0]; b >= 0; b = _bnext[b]) {
          brank[b] = r - _bstart[b];
          r += _bsize[b];
        }
      }
      _ln[_tree_root + 1].vt = _n;
      _ln[_tree_root + 1].sz = _n + 1;
      _anc[_tree_root] = _sent;
      DEBLAIS_OMP(parallel for schedule(static) if (_n >= 200000))
      for (int u = 0; u < _n; ++u) {
        const TreeNode &e = _nd[u];
        const DElem d0 = {e.blk[0], e.pos[0], u}, d1 = {e.blk[1], e.pos[1], -1};
        _de[2 * u] = d0;
        _de[2 * u + 1] = d1;
        _anc[u] = 2 * u;
        const DSlot sl = {e.pcost, u, e.parent, e.points_up ? u : e.parent, 0};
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
        a.up = e.points_up ? 1 : 0;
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
        DEBLAIS_OMP(parallel for schedule(static) if (_n >= 200000))
        for (int u = 0; u < _n; ++u) {
          const int p = _nd[u].parent;
          if (p == _tree_root) continue;
          const uint64_t k = u < _n1 ? thKey(u, p) : thKey(p, u);
          uint64_t q = thHome(k);
          while (!__sync_bool_compare_and_swap(&th[q], (uint64_t)0, k)) q = (q + 1) & _th_mask;
        }
      }
      const size_t CAP = (size_t)_pool_cap;
      DEBLAIS_OMP(parallel for schedule(static) if (_n >= 200000))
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
      TreeNode &e = _nd[u];
      if (p == _tree_root) {
        e.k = fw ? 0 : 1;
        e.val = u < _n1 && fw && !_root_val.empty() ? _root_val[u] : 0;
      } else {
        const TreeNode &pe = _nd[p];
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
      for (int b = _nd[_tree_root].blk[0]; b >= 0; b = _bnext[b]) {
        const int *d = &_bel[(size_t)b * _C + _bstart[b]];
        _seq.insert(_seq.end(), d, d + _bsize[b]);
      }
      layout<true>();
      double mx = 0;
      int kmin = 1;
      _nd[_tree_root].val = 0;
      _nd[_tree_root].k = 0;
      // Same walk by chunks as rebuildPotentials(). An element enters its arc
      // when its twin comes later in the tour.
      const size_t L = _seq.size();
      const int *sq = _seq.data();
      _gpos.resize(_de.size());
      int *gp = _gpos.data();
      DEBLAIS_OMP(parallel for schedule(static))
      for (size_t a = 0; a < L; ++a)
        if (sq[a] != _sent) gp[sq[a]] = (int)a;
      const int NC = (int)std::max<size_t>(1, std::min<size_t>(1024, L / WALK_CHUNK));
      std::vector<std::vector<int>> open(NC);
      std::vector<int> closed(NC, 0);
      DEBLAIS_OMP(parallel for schedule(dynamic, 1))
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
      std::vector<int> g(1, _tree_root), tail;
      std::vector<size_t> toff(NC + 1);
      for (int q = 0; q < NC; ++q) {
        const size_t t = std::min(g.size(), (size_t)closed[q] + 1);
        toff[q] = tail.size();
        tail.insert(tail.end(), g.end() - t, g.end());
        g.resize(g.size() - closed[q]);
        for (size_t z = 0; z < open[q].size(); ++z) g.push_back(dynWalkNode(open[q][z], g.back(), mx, kmin));
      }
      toff[NC] = tail.size();
      DEBLAIS_OMP(parallel for schedule(dynamic, 1) reduction(max : mx) reduction(min : kmin))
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
      DEBLAIS_OMP(parallel for schedule(static))
      for (int u = 0; u <= _n; ++u) _nd[u].blk[0] = _de[_anc[u]].blk;
      DEBLAIS_OMP(parallel for schedule(static))
      for (int i = 0; i < _n1; ++i) {
        _pu[i] = _nd[i].val;
        _pk[i] = (signed char)_nd[i].k;
      }
      DEBLAIS_OMP(parallel for schedule(static))
      for (int j = 0; j < _n2; ++j) {
        const TreeNode &e = _nd[_n1 + j];
        _v0[j] = e.k == 0 ? e.val : e.val + _big;
        _v1[j] = e.k == 1 ? e.val : e.val - _big;
      }
      return mx;
    }

    // Back to the tree by parents and to the Euler tour by nodes
    void dynExit() {
      // pending updates of the flows: the splay trees are disjoint
      const int NL = 2 * _n + 2;
      [[maybe_unused]] const bool par = _n >= WALK_PAR_MIN;  // read by the OpenMP clauses only
      _lstk.resize(NL + 2);
      int nroots = 0;
      for (int x = 1; x < NL; ++x)
        if (lcIsRoot(x)) _lstk[nroots++] = x;
      DEBLAIS_OMP(parallel if (par))
      {
        std::vector<int> st;
        DEBLAIS_OMP(for schedule(dynamic, 1024))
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
      DEBLAIS_OMP(parallel for schedule(static) if (par))
      for (int u = 0; u <= _n; ++u) {
        _stem_lo[u] = lo(u);
        _stem_k[u] = kk(u);
      }
      // rank of every element in the tour; an element enters its arc when
      // its twin comes later, and the subtree lies between the two
      std::vector<int> bl;
      for (int b = _nd[_tree_root].blk[0]; b >= 0; b = _bnext[b]) bl.push_back(b);
      const int NB = (int)bl.size();
      std::vector<int> boff(NB + 1, 0);
      DEBLAIS_OMP(parallel for schedule(static) if (par))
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
      DEBLAIS_OMP(parallel for schedule(static) if (par))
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
      _nd[_tree_root].sub_size = 1 + M / 2;
      DEBLAIS_OMP(parallel for schedule(static) if (par))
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
          TreeNode &e = _nd[w];
          e.parent = o;
          e.points_up = sl.tl == w;
          e.pcost = sl.c;
          const Flow f = _ln[_n + 2 + s].f;
          e.nflow = f > 0 ? f : 0;
          e.sub_size = (t - r + 1) / 2;
          e.hint = o;  // rebuildPotentials() sets the real ones
          _seq[1 + r] = 2 * w;
        }
      }
      layout();
      DEBLAIS_OMP(parallel for schedule(static) if (par))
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
    template <bool A>
    inline void dynAnchor(int w, int e) {
      TreeNode &n = _nd[w];
      const int nb = _de[e].blk;
      sset<A>(n.val, (n.val + _blazy[n.blk[0]]) - _blazy[nb]);
      sset<A>(n.k, (n.k + _bklazy[n.blk[0]]) - _bklazy[nb]);
      sset<A>(n.blk[0], nb);
      _de[e].own = w;
      _anc[w] = e;
    }

    // One pivot of the dynamic mode: same rules as ratioTest(), pushFlow()
    // and updateTree(). Returns false when no arc of the cycle blocks.
    template <bool A>
    bool dynPivot() {
      const int ls = in_s + 1, lt = in_t + 1;
      lcAccess(ls);
      const int lj = lcAccess(lt);
      lcSplay(lj);
      int o1 = 0, o2 = 0;
      Flow d1 = FMAX, d2 = FMAX;
      {
        const int R = _ln[lj].c[1];
        if (R && _ln[R].mnD < FMAX) {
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
        if (R && _ln[R].mnU < FMAX) {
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
      push = tleave ? d2 : d1;
      if (push < 0) push = 0;
      in_flow = push;
      graft = tleave ? in_t : in_s;
      host = tleave ? in_s : in_t;
      const bool fwd = graft == in_s;
      if (push > 0) {
        lcSplay(lj);  // the path of in_s is exposed
        if (_ln[lj].c[1]) lcAdd(_ln[lj].c[1], -push);
        lcPull(lj);
        lcAccess(lt);
        lcSplay(lj);
        if (_ln[lj].c[1]) lcAdd(_ln[lj].c[1], push);
        lcPull(lj);
      }
      const int so = out - (_n + 2);
      DSlot &sl = _ds[so];
      lcAccess(out);
      const int hd_node = sl.a0 == sl.tl ? sl.a1 : sl.a0;
      dropped = _ln[out].up ? sl.tl : hd_node;
      dropped_parent = _ln[out].up ? hd_node : sl.tl;
      // element that enters graft in the old tree
      int g = -1;
      if (graft != dropped) {
        lcAccess(graft + 1);
        int x = _ln[graft + 1].c[0];
        for (;;) {
          lcPush(x);
          if (!_ln[x].c[1]) break;
          x = _ln[x].c[1];
        }
        lcSplay(x);
        const int sp = x - (_n + 2);
        g = 2 * sp + (_ds[sp].a0 == graft ? 0 : 1);
        lcAccess(out);
      }
      // the leaving arc is cut on both sides, the subtree is rerooted at graft
      // and hung under host by the same node, which becomes the entering arc
      const int sub_v = _ln[out].vt;  // vertices of the subtree (out is exposed: no right child)
      {
        const int l = _ln[out].c[0];
        if (l) _ln[l].p = 0;
        _ln[out].c[0] = 0;
      }
      lcAccess(dropped + 1);
      {
        const int l = _ln[dropped + 1].c[0];
        if (l) _ln[l].p = 0;
        _ln[dropped + 1].c[0] = 0;
        lcPull(dropped + 1);
      }
      lcAccess(graft + 1);
      lcRev(graft + 1);
      lcAccess(host + 1);  // root of the represented tree: its size takes the subtree
      {
        LN &a = _ln[out];
        a.vt = a.sz = _ln[graft + 1].sz;
        _ln[host + 1].vt += a.sz;
        _ln[host + 1].sz += a.sz;
        a.c[0] = a.c[1] = 0;
        a.p = host + 1;
        a.rev = 0;
        a.lz = 0;
        a.up = fwd ? 1 : 0;
        a.f = push;
        a.mnU = fwd ? push : FMAX;
        a.mnD = fwd ? FMAX : push;
        _ln[graft + 1].p = out;
      }

      // ---- Euler tour: [D X Y U] (X ends with g) leaves its place and
      // becomes [D Y X U] right after an element arriving at host
      const int D = 2 * so + (sl.a0 == dropped ? 0 : 1), U = D ^ 1;
      helpOdd();  // the tree changes from here on
      if (_de[D].own == dropped && graft != dropped) {
        dynAnchor<A>(dropped, dynNext(D) ^ 1);
        _de[D].own = -1;
      }
      if (_de[U].own == dropped_parent) {
        dynAnchor<A>(dropped_parent, dynNext(U) ^ 1);
        _de[U].own = -1;
      }
      const double sigma = (lo(host) - lo(graft)) - (fwd ? in_c : -in_c);
      const int dk = kk(host) - kk(graft);
      sset<A>(_shift_total, _shift_total + (std::abs(sigma) + std::abs(dk) * _big));
      if (dk == 0) {
        _viol_sum += std::abs(sigma);
        ++_viol_cnt;
      }
      sset<A>(_keyv[_row_pos[sl.tl < _n1 ? sl.tl : 0]], -MAX);
      helpKill(_row_pos[sl.tl < _n1 ? sl.tl : 0]);
      if (sl.tl < _n1 && hd_node != _tree_root) {
        thErase(sl.tl, hd_node);
        const size_t base = (size_t)sl.tl * _pool_cap;
        const int cnt = _pool_cnt[sl.tl], j = hd_node - _n1;
        for (int k = 0; k < cnt; ++k)
          if (_pool_j[base + k] == j) sset<A>(_rh[sl.tl].tmask, _rh[sl.tl].tmask & ~((uint64_t)1 << k));
      }
      sset<A>(_rh[in_s].tmask, _rh[in_s].tmask | (uint64_t)1 << _bk);
      thInsert(in_s, in_t);
      sl.c = in_c;
      sl.tl = in_s;
      if (D & 1) {
        sl.a1 = graft;
        sl.a0 = host;
      } else {
        sl.a0 = graft;
        sl.a1 = host;
      }

      splitBefore<true, A>(D);
      splitAfter<true, A>(U);
      splitBefore<true, A>(U);
      int ex = -1, ey = -1;
      if (g >= 0) {
        splitAfter<true, A>(D);
        splitAfter<true, A>(g);
      }
      const int bf = _de[D].blk, bl = _de[U].blk;
#ifdef DEBLAIS_CHECK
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
        const int ha = _anc[host];
        splitAfter<true, A>(ha);
        const int ab = _de[ha].blk, an = _bnext[ab];
        const int e_after = firstOf(an);
        _bnext[ab] = bf;
        _bprev[bf] = ab;
        _bnext[bl] = an;
        if (an >= 0) _bprev[an] = bl;
        // shift the potentials of the subtree (U arrives at host: not shifted)
        // (only the differences of the potentials matter: the complement
        // moves the other way when it is the smaller side)
        if (2 * (long)sub_v <= (long)_n + 1) {
          for (int b = bf; b != bl; b = _bnext[b]) {
            sset<A>(_blazy[b], _blazy[b] + sigma);
            sset<A>(_bklazy[b], _bklazy[b] + dk);
            ++_stats.chain_blocks;
          }
        } else {
          for (int b = _de[_sent].blk; b != bf; b = _bnext[b]) {
            sset<A>(_blazy[b], _blazy[b] - sigma);
            sset<A>(_bklazy[b], _bklazy[b] - dk);
            ++_stats.chain_blocks;
          }
          for (int b = bl; b >= 0; b = _bnext[b]) {
            sset<A>(_blazy[b], _blazy[b] - sigma);
            sset<A>(_bklazy[b], _bklazy[b] - dk);
            ++_stats.chain_blocks;
          }
        }
        mergeBefore<true, A>(e_old);
        mergeBefore<true, A>(e_after);
        mergeBefore<true, A>(U);
        mergeBefore<true, A>(ex);
        mergeBefore<true, A>(ey);
        mergeBefore<true, A>(D);
      }
      return true;
    }

    bool isTreeArc(int i, int j) const {
      return _nd[i].parent == _n1 + j || _nd[_n1 + j].parent == i;
    }

    // Below the rounding error of the stored potentials, an arc and the
    // reverse exchange can both appear improving. Their fundamental cycle
    // has opposite costs in the two bases. Sum the actual basis prices
    // through the common ancestor before allowing such a pivot.
    bool improvingCycle(int s, int t, double entering_cost) const {
      Expansion<long double> reduced(entering_cost);
      const auto climb = [&](int u, int sign) {
        const TreeNode& node = _nd[u];
        if (node.parent == _tree_root && u < _n1 && node.points_up && !_root_val.empty())
          reduced.add(sign * _root_val[u]);
        else
          reduced.add((node.points_up ? -sign : sign) * node.pcost);
        return node.parent;
      };
      while (s != t) {
        if (_nd[s].sub_size < _nd[t].sub_size) s = climb(s, 1);
        else t = climb(t, -1);
      }
      reduced.add(_tol);
      const long double margin = reduced.value();
      return std::isfinite(margin) && margin < 0;
    }

    // Ratio test of the pivot. The entering arc (in_s -> in_t, empty) closes a
    // cycle with the two tree paths that climb from its ends to their first
    // common ancestor, the apex. Pushing flow around the cycle, in the
    // direction of the entering arc, empties the arcs that oppose it: on the
    // source side those that point to their parent, on the target side those
    // that point to their child. The push is the smallest flow of these arcs.
    //
    // Among the arcs that reach this minimum, the one that is dropped is the
    // last one met when the cycle is followed from the apex in the direction
    // of the push (apex, down to in_s, entering arc, up from in_t): this is
    // the rule of Cunningham (1976), under which an empty tree arc always
    // points to its parent and the simplex cannot cycle. Climbing from both
    // ends at once, this reads: the lowest minimum of the source side, the
    // highest one of the target side, and the target side on a tie.
    //
    // The two climbs are merged, the smaller subtree first, so that they meet
    // at the apex without knowing depths. The nodes they visit are recorded:
    // pushFlow() and updateTree() read them back instead of chasing the
    // parent pointers again.
    void ratioTest() {
      int s = in_s, t = in_t, ns = 0, nt = 0, at_s = -1, at_t = -1;
      int *const side_s = _cyc1.data(), *const side_t = _cyc2.data();
      Flow room_s = FMAX, room_t = FMAX;
      while (s != t) {
        const TreeNode &a = _nd[s], &b = _nd[t];
        if (a.sub_size < b.sub_size) {
          if (a.points_up && a.nflow < room_s) {
            room_s = a.nflow;
            at_s = ns;
          }
          side_s[ns++] = s;
          s = a.parent;
          __builtin_prefetch(&_nd[a.hint]);
        } else {
          if (!b.points_up && b.nflow <= room_t) {
            room_t = b.nflow;
            at_t = nt;
          }
          side_t[nt++] = t;
          t = b.parent;
          __builtin_prefetch(&_nd[b.hint]);
        }
      }
      _stats.cycle_nodes += ns + nt;
      _cyc1_n = ns;
      _cyc2_n = nt;
      apex = s;
      // the side that loses its arc is rerooted at its end of the entering arc
      const bool drop_t = room_t <= room_s;
      push = drop_t ? room_t : room_s;
      _out_idx = drop_t ? at_t : at_s;
      dropped = _out_idx < 0 ? -1 : (drop_t ? side_t : side_s)[_out_idx];
      graft = drop_t ? in_t : in_s;
      host = drop_t ? in_s : in_t;
    }

    // Pushes the flow of the ratio test around the cycle: an arc gains it when
    // it goes along the push (pointing down on the source side, up on the
    // target side) and loses it otherwise.
    void pushFlow() {
      in_flow = push;
      if (!(push > 0)) return;  // degenerate pivot: only the tree changes
      const Flow gain[2] = {push, (Flow)(-push)};
      const int *const side_s = _cyc1.data(), *const side_t = _cyc2.data();
      for (int i = 0; i < _cyc1_n; ++i) {
        TreeNode &a = _nd[side_s[i]];
        a.nflow += gain[a.points_up != 0];
      }
      for (int i = 0; i < _cyc2_n; ++i) {
        TreeNode &a = _nd[side_t[i]];
        a.nflow += gain[a.points_up == 0];
      }
    }

    // The subtree of dropped leaves its parent, is rerooted at graft and hangs
    // under host by the entering arc. Its potentials are shifted so that the
    // reduced cost of the entering arc is zero.
    template <bool A>
    void updateTree() {
      // stem: graft = s_0, s_1 = parent(s_0), ..., s_k = dropped
      // (a prefix of the nodes of the cycle on the side of graft)
      const bool fwd = (graft == in_s);
      const int *const stem = fwd ? _cyc1.data() : _cyc2.data(), *const oth = fwd ? _cyc2.data() : _cyc1.data();
      const int stem_n = fwd ? _cyc1_n : _cyc2_n, oth_n = fwd ? _cyc2_n : _cyc1_n;
      const int k = _out_idx;
      _stem_lo.resize(k + 1);
      _stem_k.resize(k + 1);
      _stem_pos.resize(2 * (k + 1));
      for (int i = 0; i <= k; ++i) {
        const TreeNode &e = _nd[stem[i]];
        _stem_lo[i] = e.val + _blazy[e.blk[0]];
        _stem_k[i] = e.k + _bklazy[e.blk[0]];
        _stem_pos[2 * i] = (unsigned)e.blk[0] << 16 | e.pos[0];
        _stem_pos[2 * i + 1] = (unsigned)e.blk[1] << 16 | e.pos[1];
      }
      _stats.stem_nodes += k + 1;
      DEBLAIS_TICK(6)
      dropped_parent = _nd[dropped].parent;
      const int moved_size = _nd[dropped].sub_size;
      const double sigma = (lo(host) - _stem_lo[0]) - (fwd ? in_c : -in_c);
      const int dk = kk(host) - _stem_k[0];
      sset<A>(_shift_total, _shift_total + (std::abs(sigma) + std::abs(dk) * _big));
      if (dk == 0) {  // violation of the entering arc (the pivots on artificial arcs are not counted)
        _viol_sum += std::abs(sigma);
        ++_viol_cnt;
      }
      // the arc of dropped leaves the tree: its row has to be scanned again
      sset<A>(_keyv[_row_pos[dropped < _n1 ? dropped : _nd[dropped].parent < _n1 ? _nd[dropped].parent : 0]], -MAX);
      helpKill(_row_pos[dropped < _n1 ? dropped : _nd[dropped].parent < _n1 ? _nd[dropped].parent : 0]);

      // ---- Euler tour. The elements keep their place and the stem nodes
      // exchange them: the arc between s_i and s_(i+1) now enters s_(i+1),
      // and the elements of dropped become those of graft.
      for (int i = 0; i < k; ++i) {
        placeElem<A>(2 * stem[i + 1], _stem_pos[2 * i + 1]);
        placeElem<A>(2 * stem[i + 1] + 1, _stem_pos[2 * i]);
      }
      placeElem<A>(2 * graft, _stem_pos[2 * k]);
      placeElem<A>(2 * graft + 1, _stem_pos[2 * k + 1]);
      // [hd X Y hu] (X ends with the former down element of graft) leaves its
      // place and becomes [hd Y X hu] right after the down element of host
      const int hd = 2 * graft, hu = 2 * graft + 1;
      const int g = k > 0 ? 2 * stem[1] + 1 : -1;
      splitBefore<false, A>(hd);
      splitAfter<false, A>(hu);
      int ex = -1, ey = -1;
      if (k > 0) {
        splitAfter<false, A>(hd);
        splitAfter<false, A>(g);
        splitBefore<false, A>(hu);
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
        const int ha = 2 * host;
        splitAfter<false, A>(ha);
        const int ab = eblk(ha), an = _bnext[ab];
        const int e_after = firstOf(an);
        _bnext[ab] = bf;
        _bprev[bf] = ab;
        _bnext[bl] = an;
        if (an >= 0) _bprev[an] = bl;

        // shift the potentials of the subtree
        for (int b = bf;; b = _bnext[b]) {
          sset<A>(_blazy[b], _blazy[b] + sigma);
          sset<A>(_bklazy[b], _bklazy[b] + dk);
          ++_stats.chain_blocks;
          if (b == bl) break;
        }
        for (int i = 0; i <= k; ++i) {
          TreeNode &e = _nd[stem[i]];
          sset<A>(e.val, (_stem_lo[i] + sigma) - _blazy[e.blk[0]]);
          sset<A>(e.k, (_stem_k[i] + dk) - _bklazy[e.blk[0]]);
        }

        // keep the blocks from crumbling
        mergeBefore<false, A>(e_old);
        mergeBefore<false, A>(e_after);
        mergeBefore<false, A>(hu);
        mergeBefore<false, A>(ex);
        mergeBefore<false, A>(ey);
        mergeBefore<false, A>(hd);
      }

      DEBLAIS_TICK(5)
      // ---- parent pointers, arcs and subtree sizes along the stem
      int acc = 0;
      for (int i = k; i >= 1; --i) {
        const int u = stem[i], c = stem[i - 1];
        acc += _nd[u].sub_size - _nd[c].sub_size;
        _nd[u].sub_size = acc;
        _nd[u].nflow = _nd[c].nflow;
        _nd[u].pcost = _nd[c].pcost;
        _nd[u].points_up = !_nd[c].points_up;
        sset<A>(_nd[u].parent, c);
      }
      // prefetch hints of the stem, now walked the other way
      for (int i = 0; i <= k; ++i) _nd[stem[i]].hint = i >= HINT_DIST ? stem[i - HINT_DIST] : host;
      sset<A>(_nd[graft].parent, host);
      _nd[graft].nflow = in_flow;
      _nd[graft].pcost = in_c;
      _nd[graft].points_up = fwd;
      _nd[graft].sub_size = moved_size;
      for (int i = 0; i < oth_n; ++i) _nd[oth[i]].sub_size += moved_size;     // host ... apex
      for (int i = k + 1; i < stem_n; ++i) _nd[stem[i]].sub_size -= moved_size;  // dropped_parent ... apex
    }

#ifdef DEBLAIS_CHECK
    // Debug: the Euler tour, the blocks and the potentials match the tree
    void checkTree() const {
#define DEBLAIS_REQUIRE(cond)                                                    \
  if (!(cond)) {                                                            \
    fprintf(stderr, "checkTree failed line %d: %s\n", __LINE__, #cond);     \
    abort();                                                                \
  }
      std::vector<int> stack;
      int count = 0, prev = -1;
      for (int b = _nd[_tree_root].blk[0]; b >= 0; prev = b, b = _bnext[b]) {
        DEBLAIS_REQUIRE(_bprev[b] == prev);
        DEBLAIS_REQUIRE(_bsize[b] > 0 && _bstart[b] >= 0 && _bstart[b] + _bsize[b] <= _C);
        for (int q = 0; q < _bsize[b]; ++q) {
          const int h = _bel[(size_t)b * _C + _bstart[b] + q];
          DEBLAIS_REQUIRE(eblk(h) == b && epos(h) == _bstart[b] + q);
          ++count;
          const int u = (h & 1) ? -1 : h >> 1;
          if (u >= 0) {
            if (u == _tree_root) {
              DEBLAIS_REQUIRE(stack.empty());
            } else {
              DEBLAIS_REQUIRE(!stack.empty() && stack.back() == _nd[u].parent);
              const double c = _nd[u].pcost;
              const int p = _nd[u].parent;
              if (p == _tree_root) {
                DEBLAIS_REQUIRE(kk(u) - kk(p) == (_nd[u].points_up ? 0 : 1));
                const double off = u < _n1 && _nd[u].points_up && !_root_val.empty() ? _root_val[u] : 0;  // rootOffsets()
                DEBLAIS_REQUIRE(std::abs(lo(u) - lo(p) - off) <= 1e-7 * (1 + _max_cost + std::abs(off)));
              } else {
                DEBLAIS_REQUIRE(kk(u) == kk(p));
                DEBLAIS_REQUIRE(std::abs(lo(u) - (_nd[u].points_up ? lo(p) - c : lo(p) + c)) <= 1e-7 * (1 + _max_cost));
              }
            }
            stack.push_back(u);
          } else {
            DEBLAIS_REQUIRE(!stack.empty() && 2 * stack.back() + 1 == h);
            stack.pop_back();
          }
        }
      }
      DEBLAIS_REQUIRE(count == 2 * _n + 1);
      DEBLAIS_REQUIRE(stack.size() == 1 && stack[0] == _tree_root);
    }
    // Debug: flows are non negative and conserved at every node
    void checkFlows() const {
      std::vector<double> bal(_n + 1, 0);
      double total = 0;
      for (int u = 0; u < _n; ++u) {
        bal[u] += (double)_mass[u];
        total += std::abs((double)_mass[u]);
        const double f = (double)(_nd[u].points_up ? _nd[u].nflow : -_nd[u].nflow);
        DEBLAIS_REQUIRE(_nd[u].nflow >= 0);
        bal[u] -= f;
        bal[_nd[u].parent] += f;
      }
      for (int u = 0; u < _n; ++u) DEBLAIS_REQUIRE(std::abs(bal[u]) <= 1e-9 * total);
#undef DEBLAIS_REQUIRE
    }
#endif
  };


}  // namespace deblais::detail

#endif
