// Benchmark + validation of transport_simplex.h against network_simplex_simple.h
//
// usage: bench n1 [n2] [options]
//   --variants=rRdfe   r: reference (arc mixing on, as shipped)   R: reference, arc mixing off
//                      d: dense double (8 B/arc)   f: float32 filter (4 B/arc)
//                      e: squared Euclidean on the fly (0 B/arc)
//   --seed=S           random seed (default 0)
//   --distinct         sources and targets are two different point clouds
//                      (default: same cloud, as in main.cpp ; needs n1 == n2)
//   --uniform          uniform masses (degenerate, assignment-like problem)
//   --reps=K           repetitions, the best time is kept (default 1)
//   b: column generation (colgen_simplex.h) with the OpenMP pricer
//   g / G: same with the GPU pricer in double / with the float32 filter (-DWITH_CUDA)
//   w / W: warm restart (ColGenSimplex::rerun) after a perturbation of the instance, CPU / GPU
//          pricing, compared to a cold solve: --warm=translate|jitter|mass --warm-amp=A
//   --coarse-cpu       M: keep the coarse levels on the CPU pricer
//   m / M: column generation with the multiscale warm start (colgen_multiscale.h),
//          CPU / GPU pricing; needs --hilbert to be useful. --group= --min-size= : its options
//   x / X: same as m / M with domain decomposition sweeps before the simplex of each level
//          --sweeps=K (default 2) --cell=B (sources per basic cell, default 512)
//          --cell-growth=F (4) --cell-growth-large=F (2) --grid-min=G (5) --inner-rows=R (8000) --cell-max=B (automatic): cascade of grids
//          with cells F times larger, up to B sources per cell
//          --local-gpu=P (default 3e6) X: the local problems of the sweeps with at least P
//          pairs are priced on the GPU (0: never)
//   --per-row= --cap= --block= --tour-block=   options of the column generation
//   --reenter=0|1 --ptour-min=   leaving arcs back to the pool, parallel Euler tour from this many nodes
//   --slack=S (default: automatic) widened threshold of the full passes, --row-group=R (default 1)
//          consecutive rows visited together by the pool pricing
//   --hilbert          sort the points along the Hilbert curve first (memory locality)
//   --greedy           column generation: greedy starting basis
//   --check-pricer     compare every GPU pass to the CPU pricer
//   --no-validate      skip the checks (they cost a full CPU pass)
//
// Every solution is checked: marginals, sign of the flow, dual feasibility
// (reduced cost of all the arcs), duality gap, and distance to the reference.

#include <algorithm>
#include <functional>
#include <memory>
#include <random>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "network_simplex_simple.h"
#include "transport_simplex.h"
#include "colgen_simplex.h"
#include "colgen_multiscale.h"
#ifdef WITH_CUDA
#include "gpu_pricer.h"

// Statistics of the GPU pricer over a run
struct GpuStats {
  double t_device = 0;
  unsigned long long double_evals = 0, arcs = 0;
  size_t checked = 0, count_mismatch = 0, set_mismatch = 0;
  double max_rc_diff = 0;
};

// GPU pricer as a ts::Pricer. With check != 0 every pass is compared to the CPU pricer.
static ts::Pricer makeGpuPricer(GpuPricer *gp, int n1, int n2, bool filter, GpuStats *gs, const ts::Pricer *check) {
  return [=](const ts::PricingInput &in, std::vector<ts::Candidate> &out) {
    const int K = std::min<int>(in.per_row, ts::TopK::MAXK);
    static thread_local std::vector<int> cnt, js;
    static thread_local std::vector<double> rcs;
    cnt.resize(n1);
    js.resize((size_t)n1 * K);
    rcs.resize((size_t)n1 * K);
    const double td = gpu_pricer_price(gp, in.u, in.ku, in.v0, in.v1, in.tol, K, filter, cnt.data(), js.data(), rcs.data());
    const unsigned long long de = gpu_pricer_last_double_evals(gp);
#pragma omp critical(bench_gpu_stats)
    {
      gs->t_device += td;
      gs->double_evals += de;
      gs->arcs += (unsigned long long)n1 * n2;
    }
    const size_t first = out.size();
    for (int i = 0; i < n1; ++i)
      for (int k = 0; k < cnt[i]; ++k) {
        ts::Candidate c = {rcs[(size_t)i * K + k], i, js[(size_t)i * K + k]};
        out.push_back(c);
      }
    if (check) {
      // same arcs, up to the ones whose reduced cost is within the rounding noise of a threshold
      std::vector<ts::Candidate> ref;
      (*check)(in, ref);
      // (with a widened threshold, tol < 0, the arcs of the tree are returned too: exact ties at 0)
      const double noise = in.tol > 0 ? 4 * in.tol : 64 * 2.3e-16 * (1 + in.max_abs);
      size_t a = first, b = 0;
      for (int i = 0; i < n1; ++i) {
        size_t a1 = a, b1 = b;
        while (a1 < out.size() && out[a1].i == i) ++a1;
        while (b1 < ref.size() && ref[b1].i == i) ++b1;
        const size_t na = a1 - a, nb = b1 - b, nc = std::min(na, nb);
        ++gs->checked;
        for (size_t k = 0; k < nc; ++k) {
          const double d = std::abs(out[a + k].rc - ref[b + k].rc);
          if (d > gs->max_rc_diff) gs->max_rc_diff = d;
          if (out[a + k].j != ref[b + k].j && d > noise) ++gs->set_mismatch;
        }
        // extra arcs on one side are only allowed right at the threshold -tol
        for (size_t k = nc; k < na; ++k)
          if (out[a + k].rc < -in.tol - noise) ++gs->count_mismatch;
        for (size_t k = nc; k < nb; ++k)
          if (ref[b + k].rc < -in.tol - noise) ++gs->count_mismatch;
        a = a1;
        b = b1;
      }
    }
  };
}
#endif

struct Instance {
  int n1, n2;
  std::vector<double> x, y;  // interleaved 2D points
  std::vector<double> a, b;  // supplies (>0) and demands (<0)
};

struct Solution {
  bool has_plan = false;
  double cost = 0, time = 0;
  int status = 0;
  std::vector<int> pi_i, pj;
  std::vector<double> pf;
  std::vector<double> us, vt;  // potentials
};

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static Instance makeInstance(int n1, int n2, unsigned seed, bool distinct, bool uniform) {
  Instance I;
  I.n1 = n1;
  I.n2 = n2;
  srand(seed);
  I.x.resize((size_t)n1 * 2);
  for (size_t k = 0; k < I.x.size(); ++k) I.x[k] = rand() * 100. / (double)RAND_MAX;
  if (distinct) {
    I.y.resize((size_t)n2 * 2);
    for (size_t k = 0; k < I.y.size(); ++k) I.y[k] = rand() * 100. / (double)RAND_MAX;
  } else {
    I.y = I.x;
  }
  I.a.resize(n1);
  I.b.resize(n2);
  double s = 0;
  for (int i = 0; i < n1; ++i) {
    I.a[i] = uniform ? 1. : rand() / (double)RAND_MAX;
    s += I.a[i];
  }
  for (int i = 0; i < n1; ++i) I.a[i] /= s;
  s = 0;
  for (int j = 0; j < n2; ++j) {
    I.b[j] = uniform ? -1. : -(rand() / (double)RAND_MAX);
    s += std::abs(I.b[j]);
  }
  for (int j = 0; j < n2; ++j) I.b[j] /= s;
  return I;
}

// Index of a point of [0, 1)^2 along the Hilbert curve (16 bits per axis)
static uint32_t hilbertIndex(double fx, double fy) {
  uint32_t x = (uint32_t)std::min(65535., std::max(0., fx * 65536.));
  uint32_t y = (uint32_t)std::min(65535., std::max(0., fy * 65536.));
  uint32_t d = 0;
  for (uint32_t s = 32768; s > 0; s >>= 1) {
    const uint32_t rx = (x & s) ? 1 : 0, ry = (y & s) ? 1 : 0;
    d += s * s * ((3 * rx) ^ ry);
    if (!ry) {
      if (rx) {
        x = s - 1 - x;
        y = s - 1 - y;
      }
      std::swap(x, y);
    }
  }
  return d;
}

// Reorders the points (and their masses) along the Hilbert curve: the problem
// is the same, but the neighbours in space become neighbours in memory.
static void hilbertSort(std::vector<double> &pts, std::vector<double> &mass, double lo, double hi) {
  const int n = (int)mass.size();
  std::vector<std::pair<uint32_t, int> > key(n);
  for (int i = 0; i < n; ++i)
    key[i] = std::make_pair(hilbertIndex((pts[2 * i] - lo) / (hi - lo), (pts[2 * i + 1] - lo) / (hi - lo)), i);
  std::sort(key.begin(), key.end());
  std::vector<double> p(pts.size()), m(n);
  for (int i = 0; i < n; ++i) {
    p[2 * i] = pts[2 * key[i].second];
    p[2 * i + 1] = pts[2 * key[i].second + 1];
    m[i] = mass[key[i].second];
  }
  pts.swap(p);
  mass.swap(m);
}

// Optimality certificate. Returns true if every check passes.
static bool validate(const char *name, const Instance &I, const ts::SqEuclideanCost<2> &cost, const Solution &S,
                     double ref_cost, bool have_ref, bool is_ref) {
  const int n1 = I.n1, n2 = I.n2;
  const double eps = std::numeric_limits<double>::epsilon();
  bool ok = true;

  // dual feasibility: min reduced cost over all the arcs
  double min_rc = 0, scale = cost.maxCost();
  for (int i = 0; i < n1; ++i) scale = std::max(scale, std::abs(S.us[i]));
  for (int j = 0; j < n2; ++j) scale = std::max(scale, std::abs(S.vt[j]));
#pragma omp parallel reduction(min : min_rc)
  {
    double buf[256];
#pragma omp for schedule(dynamic, 16)
    for (int i = 0; i < n1; ++i) {
      const double ui = S.us[i];
      double m = 0;
      for (int j0 = 0; j0 < n2; j0 += 256) {
        const int len = std::min(n2, j0 + 256) - j0;
        const double *row = cost.rowCostsRange(i, j0, j0 + len, buf);
        const double *vt = S.vt.data() + j0;
#pragma omp simd reduction(min : m)
        for (int j = 0; j < len; ++j) {
          const double r = (row[j] + ui) - vt[j];
          m = r < m ? r : m;
        }
      }
      min_rc = m < min_rc ? m : min_rc;
    }
  }
  const double rc_tol = 64 * eps * scale;
  const bool rc_ok = min_rc >= -rc_tol;
  if (!is_ref) ok &= rc_ok;  // the reference keeps the rounding drift of its potentials: reported, not failed

  // dual objective
  long double dual = 0;
  for (int i = 0; i < n1; ++i) dual -= (long double)S.us[i] * I.a[i];
  for (int j = 0; j < n2; ++j) dual -= (long double)S.vt[j] * I.b[j];
  // The masses are normalized in floating point, so the instance is balanced
  // only up to rounding: this residual times the potentials (which stay at
  // the artificial cost scale in that case) is the resolution of the dual.
  long double imb = 0;
  for (int i = 0; i < n1; ++i) imb += I.a[i];
  for (int j = 0; j < n2; ++j) imb += I.b[j];
  const double rel_tol = 1e-9 + 2 * (double)fabsl(imb) * scale / S.cost;
  const double gap = (double)(((long double)S.cost - dual) / (long double)S.cost);
  const bool gap_ok = std::abs(gap) < rel_tol;
  ok &= gap_ok;

  printf("  [%s] %-22s status=%d cost=%.15g\n", ok ? "PASS" : "FAIL", name, S.status, S.cost);
  printf("         dual: min reduced cost=%.3e (tol %.1e) %s | relative duality gap=%.3e (tol %.1e) %s\n", min_rc, rc_tol,
         rc_ok ? "ok" : (is_ref ? "DRIFT" : "FAIL"), gap, rel_tol, gap_ok ? "ok" : "FAIL");

  if (S.has_plan) {
    std::vector<long double> ra(n1, 0), rb(n2, 0);
    long double recomputed = 0;
    double min_flow = 0;
    for (size_t k = 0; k < S.pf.size(); ++k) {
      ra[S.pi_i[k]] += S.pf[k];
      rb[S.pj[k]] += S.pf[k];
      recomputed += (long double)S.pf[k] * cost.cost(S.pi_i[k], S.pj[k]);
      min_flow = std::min(min_flow, S.pf[k]);
    }
    double err = 0;
    for (int i = 0; i < n1; ++i) err = std::max(err, (double)fabsl(ra[i] - I.a[i]));
    for (int j = 0; j < n2; ++j) err = std::max(err, (double)fabsl(rb[j] + I.b[j]));
    const double cost_err = std::abs((double)recomputed - S.cost) / S.cost;
    // (the reference counts the residual flow of its artificial arcs in totalCost())
    const bool p_ok = err < 1e-12 && min_flow >= 0 && cost_err < (is_ref ? rel_tol : 1e-12);
    ok &= p_ok;
    printf("         primal: %zu arcs, max marginal error=%.3e, min flow=%.3e, cost recomputed rel err=%.1e %s\n",
           S.pf.size(), err, min_flow, cost_err, p_ok ? "ok" : "FAIL");
  }
  if (have_ref) {
    const double d = (S.cost - ref_cost) / ref_cost;
    const bool r_ok = std::abs(d) < rel_tol;
    ok &= r_ok;
    printf("         vs reference: relative difference=%.3e (tol %.1e) %s\n", d, rel_tol, r_ok ? "ok" : "FAIL");
  }
  return ok;
}

static Solution runReference(const Instance &I, const std::vector<double> &C, bool mixing, int reps) {
  using namespace lemon;
  typedef FullBipartiteDigraph Digraph;
  const int n1 = I.n1, n2 = I.n2;
  Solution S;
  S.time = 1e300;
  for (int r = 0; r < reps; ++r) {
    Digraph di(n1, n2);
    NetworkSimplexSimple<Digraph, double, double, int64_t> net(di, mixing, n1 + n2, (int64_t)n1 * n2);
    for (int64_t k = 0; k < (int64_t)n1 * n2; ++k) net.setCost(di.arcFromId(k), C[k]);
    net.supplyMap(&I.a[0], n1, &I.b[0], n2);
    const double t0 = now();
    S.status = net.run();
    S.time = std::min(S.time, now() - t0);
    S.cost = net.totalCost();
    S.us.resize(n1);
    S.vt.resize(n2);
    for (int i = 0; i < n1; ++i) S.us[i] = net.potential(di.nodeFromId(i));
    for (int j = 0; j < n2; ++j) S.vt[j] = net.potential(di.nodeFromId(n1 + j));
    if ((int64_t)n1 * n2 <= 16000000) {
      S.has_plan = true;
      S.pi_i.clear(); S.pj.clear(); S.pf.clear();
      for (int i = 0; i < n1; ++i)
        for (int j = 0; j < n2; ++j) {
          const double f = net.flow(di.arcFromId((int64_t)i * n2 + j));
          if (f != 0) { S.pi_i.push_back(i); S.pj.push_back(j); S.pf.push_back(f); }
        }
    }
  }
  printf("  time=%.3fs\n", S.time);
  return S;
}

template <typename Policy>
static Solution runNew(const Instance &I, const Policy &policy, int reps, double bytes_per_arc) {
  const int n1 = I.n1, n2 = I.n2;
  Solution S;
  S.time = 1e300;
  typename ts::TransportSimplex<Policy>::Stats st;
  for (int r = 0; r < reps; ++r) {
    ts::TransportSimplex<Policy> solver(policy, n1, n2);
    solver.supply(&I.a[0], &I.b[0]);
    const double t0 = now();
    S.status = solver.run();
    const double t = now() - t0;
    if (t < S.time) {
      S.time = t;
      st = solver.stats();
    }
    S.cost = solver.totalCost();
    S.has_plan = true;
    S.pi_i.clear();
    S.pj.clear();
    S.pf.clear();
    solver.forEachFlow([&](int i, int j, double f) {
      S.pi_i.push_back(i);
      S.pj.push_back(j);
      S.pf.push_back(f);
    });
    S.us.resize(n1);
    S.vt.resize(n2);
    for (int i = 0; i < n1; ++i) S.us[i] = solver.potentialSource(i);
    for (int j = 0; j < n2; ++j) S.vt[j] = solver.potentialTarget(j);
  }
  const double arcs = (double)(st.rows_scanned + st.rescans) * n2;
  printf("  time=%.3fs  init=%.3f initial_pivots=%.3f price=%.3f tree=%.3f\n", S.time, st.t_init, st.t_initial_pivots,
         st.t_price, st.t_tree);
  printf("  pivots=%zu (+%zu initial, %zu in exact phase) rows_scanned=%zu rescans=%zu fallback_scans=%zu filter_rejects=%zu\n",
         st.pivots, st.initial_pivots, st.exact_phase_pivots, st.rows_scanned, st.rescans, st.fallback_scans, st.filter_rejects);
  printf("  potential rebuilds=%zu, pivots found after a rebuild=%zu\n", st.refinements, st.refinement_pivots);
  printf("  pricing: %.3f ns/arc, %.2f GB/s streamed, max artificial flow=%.1e\n", 1e9 * st.t_price / arcs,
         bytes_per_arc * arcs / st.t_price / 1e9, st.max_artificial_flow);
  return S;
}

template <typename Policy>
static Solution runBatch(const Instance &I, const Policy &policy, const ts::Pricer &pricer, int reps,
                         const typename ts::ColGenSimplex<Policy>::Options &opt, bool verbose,
                         const ts::MultiscaleOptions *mo = 0) {
  const int n1 = I.n1, n2 = I.n2;
  Solution S;
  S.time = 1e300;
  typename ts::ColGenSimplex<Policy>::Stats st;
  for (int r = 0; r < reps; ++r) {
    ts::ColGenSimplex<Policy> solver(policy, n1, n2);
    solver.supply(&I.a[0], &I.b[0]);
    const double t0 = now();
    if (mo) {
      ts::MultiscaleStats ms;
      std::vector<int> ai, aj;
      ts::multiscaleStart<2>(I.x.data(), I.a.data(), n1, I.y.data(), I.b.data(), n2, *mo, opt, ms, ai, aj);
      solver.initialArcs(ai, aj);
      if (r == 0) {
        printf("  multiscale start: %.3fs, %zu arcs;", now() - t0, ai.size());
        for (size_t l = 0; l < ms.n1.size(); ++l)
          printf(" [%dx%d: %zu pivots %.3fs]", ms.n1[l], ms.n2[l], ms.pivots[l], ms.time[l]);
        printf("\n");
        if (mo->sweeps > 0)
          printf("  domain decomposition: %.3fs, %zu local problems (largest %zu nodes), %zu local pivots, %zu cycles cancelled\n",
                 ms.dd_time, ms.dd_problems, ms.dd_max_nodes, ms.dd_pivots, ms.dd_cycles);
      }
    }
    S.status = solver.run(pricer, opt);
    const double t = now() - t0;
    if (t < S.time) {
      S.time = t;
      st = solver.stats();
    }
    S.cost = solver.totalCost();
    S.has_plan = true;
    S.pi_i.clear();
    S.pj.clear();
    S.pf.clear();
    solver.forEachFlow([&](int i, int j, double f) {
      S.pi_i.push_back(i);
      S.pj.push_back(j);
      S.pf.push_back(f);
    });
    S.us.resize(n1);
    S.vt.resize(n2);
    for (int i = 0; i < n1; ++i) S.us[i] = solver.potentialSource(i);
    for (int j = 0; j < n2; ++j) S.vt[j] = solver.potentialTarget(j);
  }
  printf("  time=%.3fs  full passes=%.3f pool simplex=%.3f potential rebuilds=%.3f insert=%.3f\n", S.time, st.t_full,
         st.t_inner, st.t_potentials, st.t_insert);
  printf("  full passes=%zu (%.2e arcs/s, %.4f s/pass) arcs found=%zu added=%zu evicted=%zu pool=%.1f arcs/row\n",
         st.passes, (double)st.passes * n1 * n2 / st.t_full, st.t_full / st.passes, st.found, st.added, st.evicted,
         (double)st.pool_arcs / n1);
  const double np = (double)std::max<size_t>(1, st.pivots);
  printf("  pivots=%zu (%.2f us/pivot) rows/pivot=%.1f (%.0f%% skipped) cycle nodes/pivot=%.1f stem=%.1f max artificial flow=%.1e%s\n",
         st.pivots, 1e6 * st.t_inner / np, st.rows_scanned / np, 100.0 * st.rows_skipped / std::max<size_t>(1, st.rows_scanned), st.cycle_nodes / np, st.stem_nodes / np,
         st.max_artificial_flow, st.stalled ? " STALLED" : "");
  printf("  Euler tour: block size=%d blocks=%d, per pivot: %.0f elements moved, %.1f blocks shifted\n", st.block_size,
         st.blocks, st.moved_elems / np, st.chain_blocks / np);
  if (verbose) {
    for (size_t k = 0; k < st.log.size(); ++k)
      printf("    pass %3zu: found=%8zu added=%8zu pivots=%8zu full=%.4f inner=%.4f\n", k,
             st.log[k].found, st.log[k].added, st.log[k].pivots, st.log[k].t_full,
             st.log[k].t_inner);
  }
  return S;
}

template <typename Solver>
static void extract(const Solver &solver, int n1, int n2, Solution &S) {
  S.cost = solver.totalCost();
  S.has_plan = true;
  S.pi_i.clear();
  S.pj.clear();
  S.pf.clear();
  solver.forEachFlow([&](int i, int j, double f) {
    S.pi_i.push_back(i);
    S.pj.push_back(j);
    S.pf.push_back(f);
  });
  S.us.resize(n1);
  S.vt.resize(n2);
  for (int i = 0; i < n1; ++i) S.us[i] = solver.potentialSource(i);
  for (int j = 0; j < n2; ++j) S.vt[j] = solver.potentialTarget(j);
}

// Warm restart: solve I, perturb it, solve again from the previous basis
// (rerun) and compare with a cold solve of the perturbed instance.
//   translate: every target moves by the same vector (the basis stays optimal)
//   jitter:    every target moves by its own random vector of size <= amp
//   mass:      every mass is multiplied by 1 + amp * random, then normalized
// make_pricer(instance) returns the pricer of an instance.
typedef std::function<ts::Pricer(const Instance &, const ts::SqEuclideanCost<2> &)> PricerMaker;
static bool runWarm(const Instance &I, const PricerMaker &make_pricer, const std::string &mode, double amp,
                    const ts::ColGenSimplex<ts::SqEuclideanCost<2> >::Options &opt, bool no_validate, double &t_out) {
  typedef ts::ColGenSimplex<ts::SqEuclideanCost<2> > Solver;
  const int n1 = I.n1, n2 = I.n2;
  Instance J = I;
  srand(12345);
  if (mode == "translate") {
    for (int j = 0; j < n2; ++j) {
      J.y[2 * j] += amp;
      J.y[2 * j + 1] -= 0.5 * amp;
    }
  } else if (mode == "jitter") {
    for (size_t k = 0; k < J.y.size(); ++k) J.y[k] += amp * (2. * rand() / RAND_MAX - 1);
  } else if (mode == "mass") {
    double sa = 0, sb = 0;
    for (int i = 0; i < n1; ++i) sa += (J.a[i] *= 1 + amp * rand() / RAND_MAX);
    for (int j = 0; j < n2; ++j) sb += std::abs(J.b[j] *= 1 + amp * rand() / RAND_MAX);
    for (int i = 0; i < n1; ++i) J.a[i] /= sa;
    for (int j = 0; j < n2; ++j) J.b[j] /= sb;
  } else {
    fprintf(stderr, "unknown warm mode %s\n", mode.c_str());
    exit(2);
  }
  ts::SqEuclideanCost<2> cost(I.x.data(), n1, I.y.data(), n2);
  Solver solver(cost, n1, n2);
  solver.supply(I.a.data(), I.b.data());
  double t0 = now();
  int st = solver.run(make_pricer(I, cost), opt);
  printf("  first solve:  %.3fs status=%d pivots=%zu passes=%zu\n", now() - t0, st, solver.stats().pivots,
         solver.stats().passes);

  // warm: same solver, new costs and / or supplies
  cost.setPoints(J.x.data(), J.y.data());
  if (mode == "mass") solver.supply(J.a.data(), J.b.data());
  const ts::Pricer pj = make_pricer(J, cost);
  Solution W, C;
  t0 = now();
  W.status = solver.rerun(pj, opt);
  W.time = now() - t0;
  extract(solver, n1, n2, W);
  const Solver::Stats ws = solver.stats();
  printf("  warm (%s %g): %.3fs status=%d pivots=%zu passes=%zu bad arcs=%zu%s  (full passes=%.3f pool simplex=%.3f)\n",
         mode.c_str(), amp, W.time, W.status, ws.pivots, ws.passes, ws.warm_bad_arcs, ws.warm_repaired ? " REPAIRED" : "",
         ws.t_full, ws.t_inner);

  // cold solve of the perturbed instance
  Solver cold(cost, n1, n2);
  cold.supply(J.a.data(), J.b.data());
  t0 = now();
  C.status = cold.run(pj, opt);
  C.time = now() - t0;
  extract(cold, n1, n2, C);
  printf("  cold:         %.3fs status=%d pivots=%zu passes=%zu   -> warm is x%.1f faster, %.1f%% of the pivots\n", C.time,
         C.status, cold.stats().pivots, cold.stats().passes, C.time / W.time,
         100. * ws.pivots / std::max<size_t>(1, cold.stats().pivots));
  t_out = W.time;
  bool ok = W.status == C.status;
  if (no_validate) {
    const double d = std::abs(W.cost - C.cost) / C.cost;
    printf("  (not validated) warm cost=%.15g cold cost=%.15g rel diff=%.1e\n", W.cost, C.cost, d);
    return ok && d < 1e-9;
  }
  ok &= validate("cold", J, cost, C, 0, false, false);
  ok &= validate("warm restart", J, cost, W, C.cost, true, false);
  return ok;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s n1 [n2] [--variants=rRdfe] [--seed=S] [--distinct] [--uniform] [--reps=K]\n", argv[0]);
    return 2;
  }
  int n1 = atoi(argv[1]), n2 = n1, reps = 1;
  unsigned seed = 0;
  bool distinct = false, uniform = false, verbose = false, check_pricer = false, no_validate = false, hilbert = false;
  ts::ColGenSimplex<ts::SqEuclideanCost<2> >::Options opt;
  ts::MultiscaleOptions mo;
  std::string variants = "rRdfe", warm_mode = "jitter";
  std::string dump_instance, start_plan;  // experiment: external starting plan (variant x)
  double warm_amp = 0.01;
  bool coarse_cpu = false;
  double local_gpu = 3e6;  // local problems of the sweeps priced on the GPU from this number of pairs (0: never)
  int sweeps = 2;
  int dual_r = 2;          // variant d: r x r sub-points per source
  double dual_h = 1, dual_noise = 0;  // side of the smoothing box / noise on the potentials, in units of the mean spacing (squared for the noise)
  for (int k = 2; k < argc; ++k) {
    const char *s = argv[k];
    if (!strncmp(s, "--variants=", 11)) variants = s + 11;
    else if (!strncmp(s, "--seed=", 7)) seed = (unsigned)atoi(s + 7);
    else if (!strncmp(s, "--reps=", 7)) reps = atoi(s + 7);
    else if (!strcmp(s, "--verbose")) verbose = true;
    else if (!strncmp(s, "--per-row=", 10)) opt.per_row = atoi(s + 10);
    else if (!strncmp(s, "--cap=", 6)) opt.pool_cap = atoi(s + 6);
    else if (!strncmp(s, "--block=", 8)) opt.block_rows = atoi(s + 8);
    else if (!strncmp(s, "--dyn=", 6)) opt.dynamic_tree_min = atoi(s + 6);
    else if (!strncmp(s, "--helpers=", 10)) opt.pricing_helpers = atoi(s + 10);
    else if (!strncmp(s, "--helpers-min=", 14)) opt.pricing_helpers_min = atoi(s + 14);
    else if (!strncmp(s, "--slack=", 8)) opt.slack = atof(s + 8);
    else if (!strncmp(s, "--row-group=", 12)) opt.row_group = atoi(s + 12);
    else if (!strncmp(s, "--local-gpu=", 12)) local_gpu = atof(s + 12);
    else if (!strncmp(s, "--tour-block=", 13)) opt.block_size = atoi(s + 13);
    else if (!strncmp(s, "--reenter=", 10)) opt.reenter_leaving = atoi(s + 10) != 0;
    else if (!strncmp(s, "--ptour-min=", 12)) opt.parallel_tour_min = atoi(s + 12);
    else if (!strcmp(s, "--check-pricer")) check_pricer = true;
    else if (!strcmp(s, "--greedy")) opt.greedy_start = true;
    else if (!strcmp(s, "--hilbert")) hilbert = true;
    else if (!strncmp(s, "--group=", 8)) mo.group = atoi(s + 8);
    else if (!strncmp(s, "--group-coarse=", 15)) mo.group_coarse = atoi(s + 15);
    else if (!strncmp(s, "--group-switch=", 15)) mo.group_switch = atoi(s + 15);
    else if (!strncmp(s, "--min-size=", 11)) mo.min_size = atoi(s + 11);
    else if (!strncmp(s, "--sweeps=", 9)) sweeps = atoi(s + 9);
    else if (!strncmp(s, "--dump-instance=", 16)) dump_instance = s + 16;
    else if (!strncmp(s, "--start-plan=", 13)) start_plan = s + 13;
    else if (!strncmp(s, "--dual-r=", 9)) dual_r = atoi(s + 9);
    else if (!strncmp(s, "--dual-h=", 9)) dual_h = atof(s + 9);
    else if (!strncmp(s, "--dual-noise=", 13)) dual_noise = atof(s + 13);
    else if (!strncmp(s, "--cell=", 7)) mo.cell = atoi(s + 7);
    else if (!strncmp(s, "--cell-growth=", 14)) mo.cell_growth = atoi(s + 14);
    else if (!strncmp(s, "--cell-max=", 11)) mo.cell_max = atoi(s + 11);
    else if (!strncmp(s, "--grid-min=", 11)) mo.grid_min = atoi(s + 11);
    else if (!strncmp(s, "--inner-rows=", 13)) mo.inner_rows = atoi(s + 13);
    else if (!strncmp(s, "--cell-growth-large=", 20)) mo.cell_growth_large = atoi(s + 20);
    else if (!strcmp(s, "--no-validate")) no_validate = true;
    else if (!strncmp(s, "--warm=", 7)) warm_mode = s + 7;
    else if (!strncmp(s, "--warm-amp=", 11)) warm_amp = atof(s + 11);
    else if (!strcmp(s, "--coarse-cpu")) coarse_cpu = true;
    else if (!strcmp(s, "--distinct")) distinct = true;
    else if (!strcmp(s, "--uniform")) uniform = true;
    else if (k == 2 && s[0] != '-') n2 = atoi(s);
    else {
      fprintf(stderr, "unknown option %s\n", s);
      return 2;
    }
  }
  if (n1 != n2 || uniform) distinct = true;  // same cloud + same masses is trivial (cost 0)

  Instance I = makeInstance(n1, n2, seed, distinct, uniform);
  if (hilbert) {
    const double th = now();
    hilbertSort(I.x, I.a, 0, 100.0001);
    hilbertSort(I.y, I.b, 0, 100.0001);
    printf("Hilbert sort: %.3fs\n", now() - th);
  }
  if (!dump_instance.empty()) {
    // int32 n1, n2, then x (2 n1 doubles), a, y (2 n2 doubles), b
    FILE *fd = fopen(dump_instance.c_str(), "wb");
    if (!fd) return fprintf(stderr, "cannot write %s\n", dump_instance.c_str()), 1;
    fwrite(&I.n1, 4, 1, fd), fwrite(&I.n2, 4, 1, fd);
    fwrite(I.x.data(), 8, I.x.size(), fd), fwrite(I.a.data(), 8, I.a.size(), fd);
    fwrite(I.y.data(), 8, I.y.size(), fd), fwrite(I.b.data(), 8, I.b.size(), fd);
    fclose(fd);
    printf("instance written to %s\n", dump_instance.c_str());
    if (variants.empty()) return 0;
  }
  std::vector<int> sp_i, sp_j;
  std::vector<double> sp_f;
  if (!start_plan.empty()) {
    // int64 count, then i (int32), j (int32), flow (double)
    FILE *fd = fopen(start_plan.c_str(), "rb");
    long long cnt = 0;
    if (!fd || fread(&cnt, 8, 1, fd) != 1) return fprintf(stderr, "cannot read %s\n", start_plan.c_str()), 1;
    sp_i.resize(cnt), sp_j.resize(cnt), sp_f.resize(cnt);
    if (fread(sp_i.data(), 4, cnt, fd) != (size_t)cnt || fread(sp_j.data(), 4, cnt, fd) != (size_t)cnt ||
        fread(sp_f.data(), 8, cnt, fd) != (size_t)cnt)
      return fprintf(stderr, "truncated %s\n", start_plan.c_str()), 1;
    fclose(fd);
    double c0 = 0;
    for (long long e = 0; e < cnt; ++e) {
      const double dx = I.x[2 * sp_i[e]] - I.y[2 * sp_j[e]], dy = I.x[2 * sp_i[e] + 1] - I.y[2 * sp_j[e] + 1];
      c0 += sp_f[e] * (dx * dx + dy * dy);
    }
    printf("starting plan %s: %lld arcs, cost=%.15g\n", start_plan.c_str(), cnt, c0);
  }
  const ts::SqEuclideanCost<2> euclid(I.x.data(), n1, I.y.data(), n2);
  printf("n1=%d n2=%d seed=%u %s %s threads=%d\n", n1, n2, seed, distinct ? "distinct clouds" : "same cloud",
         uniform ? "uniform masses" : "random masses", omp_get_max_threads());

  // dense cost matrix, shared by the reference and the dense variants
  std::vector<double> C;
  if (variants.find_first_of("rRdf") != std::string::npos) {
    C.resize((size_t)n1 * n2);
    for (int i = 0; i < n1; ++i) euclid.rowCosts(i, C.data() + (size_t)i * n2);
  }

  bool all_ok = true, have_ref = false;
  double ref_cost = 0;
  std::vector<std::pair<std::string, double> > summary;

  for (size_t k = 0; k < variants.size(); ++k) {
    const char v = variants[k];
    Solution S;
    const char *name = "";
    if (v == 'r' || v == 'R') {
      name = v == 'r' ? "reference (mixing on)" : "reference (mixing off)";
      printf("\n== %s, 17 B/arc\n", name);
      S = runReference(I, C, v == 'r', reps);
    } else if (v == 'd') {
      name = "dense double";
      printf("\n== %s, 8 B/arc\n", name);
      const ts::DenseCost dense(C.data(), n1, n2);
      S = runNew(I, dense, reps, 8);
    } else if (v == 'f') {
      name = "float32 filter";
      printf("\n== %s, 4 B/arc\n", name);
      const ts::DenseCost dense(C.data(), n1, n2);
      const ts::FloatFilterCost<ts::DenseCost> filt(dense);
      S = runNew(I, filt, reps, 4);
    } else if (v == 'e') {
      name = "sq. Euclidean on the fly";
      printf("\n== %s, 0 B/arc\n", name);
      S = runNew(I, euclid, reps, 0);
    } else if (v == 'b') {
      name = "column generation, CPU pricing";
      printf("\n== %s, 0 B/arc\n", name);
      S = runBatch(I, euclid, ts::makeCpuPricer(euclid), reps, opt, verbose);
    } else if (v == 'w') {
      name = "warm restart, CPU pricing";
      printf("\n== %s\n", name);
      double t = 0;
      all_ok &= runWarm(I, [](const Instance &, const ts::SqEuclideanCost<2> &c) { return ts::makeCpuPricer(c); },
                        warm_mode, warm_amp, opt, no_validate, t);
      summary.push_back(std::make_pair(std::string(name), t));
      continue;
#ifdef WITH_CUDA
    } else if (v == 'W') {
      name = "warm restart, GPU float filter";
      printf("\n== %s\n", name);
      double t = 0;
      GpuStats gs;
      std::vector<std::shared_ptr<GpuPricer> > keep;
      all_ok &= runWarm(I, [&](const Instance &J, const ts::SqEuclideanCost<2> &) {
        keep.push_back(std::shared_ptr<GpuPricer>(gpu_pricer_create(J.x.data(), J.n1, J.y.data(), J.n2, 2), gpu_pricer_destroy));
        return makeGpuPricer(keep.back().get(), J.n1, J.n2, true, &gs, 0);
      }, warm_mode, warm_amp, opt, no_validate, t);
      summary.push_back(std::make_pair(std::string(name), t));
      continue;
#endif
    } else if (v == 'S') {
      // Experiment: potentials of the targets from the transport of smoothed
      // sources (every source spread over r x r sub-points in a box), then a
      // starting plan from these potentials (c-transform, greedy repair)
      // handed to the sweeps instead of the refined coarse plan.
      name = "dual start experiment, CPU pricing";
      printf("\n== %s\n", name);
      ts::MultiscaleOptions mox = mo;
      mox.sweeps = sweeps;
      const int r = std::max(1, dual_r), m = r * r;
      const double h = 100.0 / std::sqrt((double)n1), t_dual0 = now();
      std::vector<double> vt, pf;
      std::vector<int> pi, pj;
      {
        Instance J;
        J.n1 = n1 * m;
        J.n2 = n2;
        J.y = I.y;
        J.b = I.b;
        J.x.resize((size_t)2 * J.n1);
        J.a.resize(J.n1);
        for (int i = 0; i < n1; ++i)
          for (int q = 0; q < m; ++q) {
            J.x[2 * ((size_t)i * m + q)] = I.x[2 * i] + (r > 1 ? dual_h * h * ((q % r + 0.5) / r - 0.5) : 0);
            J.x[2 * ((size_t)i * m + q) + 1] = I.x[2 * i + 1] + (r > 1 ? dual_h * h * ((q / r + 0.5) / r - 0.5) : 0);
            J.a[(size_t)i * m + q] = I.a[i] / m;
          }
        // exact balance of the masses
        double sa = 0, sb = 0;
        for (size_t i = 0; i < J.a.size(); ++i) sa += J.a[i];
        for (int j = 0; j < n2; ++j) sb += J.b[j];
        J.a[0] -= sa + sb;
        const ts::SqEuclideanCost<2> ec(J.x.data(), J.n1, J.y.data(), J.n2);
        const Solution SJ = runBatch(J, ec, ts::makeCpuPricer(ec), 1, opt, false, &mox);
        vt = SJ.vt;
        // primal start: the flows of the sub-points of a source are merged
        std::vector<std::pair<std::pair<int, int>, double> > fl(SJ.pf.size());
        for (size_t e = 0; e < fl.size(); ++e) fl[e] = std::make_pair(std::make_pair(SJ.pi_i[e] / m, SJ.pj[e]), SJ.pf[e]);
        std::sort(fl.begin(), fl.end());
        for (size_t e = 0; e < fl.size(); ++e) {
          if (!pi.empty() && pi.back() == fl[e].first.first && pj.back() == fl[e].first.second) pf.back() += fl[e].second;
          else pi.push_back(fl[e].first.first), pj.push_back(fl[e].first.second), pf.push_back(fl[e].second);
        }
        printf("  smoothed problem: %d x %d, cost=%.15g\n", J.n1, J.n2, SJ.cost);
      }
      const double t_dual = now() - t_dual0;
      const double t_plan = 0;
      double c0 = 0, tot = 0;
      for (size_t e = 0; e < pi.size(); ++e) {
        const double dx = I.x[2 * pi[e]] - I.y[2 * pj[e]], dy = I.x[2 * pi[e] + 1] - I.y[2 * pj[e] + 1];
        c0 += pf[e] * (dx * dx + dy * dy);
        tot += pf[e];
      }
      printf("  dual solve=%.3fs, plan from the potentials=%.3fs (brute force), %zu arcs, mass=%.6f, cost of the starting plan=%.15g\n",
             t_dual, t_plan, pi.size(), tot, c0);
      mox.start_i = &pi;
      mox.start_j = &pj;
      mox.start_f = &pf;
      mox.start_n1 = n1;
      mox.start_n2 = n2;
      S = runBatch(I, euclid, ts::makeCpuPricer(euclid), reps, opt, verbose, &mox);
      printf("  starting plan: relative gap to the optimum=%.3e\n", (c0 - S.cost) / S.cost);
    } else if (v == 'm' || v == 'x') {
      name = v == 'm' ? "multiscale colgen, CPU pricing" : "multiscale + domain decomposition, CPU pricing";
      printf("\n== %s, 0 B/arc\n", name);
      ts::MultiscaleOptions mox = mo;
      mox.sweeps = v == 'x' ? sweeps : 0;
      if (v == 'x' && !sp_i.empty())
        mox.start_i = &sp_i, mox.start_j = &sp_j, mox.start_f = &sp_f, mox.start_n1 = n1, mox.start_n2 = n2;
      S = runBatch(I, euclid, ts::makeCpuPricer(euclid), reps, opt, verbose, &mox);
#ifdef WITH_CUDA
    } else if (v == 'g' || v == 'G' || v == 'M' || v == 'X') {
      name = v == 'g' ? "column generation, GPU double" : v == 'G' ? "column generation, GPU float filter"
             : v == 'M' ? "multiscale colgen, GPU float filter" : "multiscale + domain decomposition, GPU float filter";
      printf("\n== %s, 0 B/arc\n", name);
      const double tc = now();
      GpuPricer *gp = gpu_pricer_create(I.x.data(), n1, I.y.data(), n2, 2);
      const double t_create = now() - tc;
      GpuStats gs;
      const ts::Pricer cpu = ts::makeCpuPricer(euclid);
      // coarse levels of the multiscale start: on the GPU too when they are large enough
      GpuStats cgs;
      ts::MultiscaleOptions mog = mo;
      mog.sweeps = v == 'X' ? sweeps : 0;
      if (!coarse_cpu)
        mog.coarse_pricer = [&cgs](const double *x, int c1, const double *y, int c2, int D) -> ts::Pricer {
          if ((double)c1 * c2 < 2.5e7) return ts::Pricer();
          std::shared_ptr<GpuPricer> cp(gpu_pricer_create(x, c1, y, c2, D), gpu_pricer_destroy);
          const ts::Pricer pr = makeGpuPricer(cp.get(), c1, c2, true, &cgs, 0);
          return [cp, pr](const ts::PricingInput &in, std::vector<ts::Candidate> &out) { pr(in, out); };
        };
      if (!coarse_cpu && local_gpu > 0)
        mog.local_pricer = [&cgs, local_gpu](const double *x, int c1, const double *y, int c2, int D) -> ts::Pricer {
          if ((double)c1 * c2 < local_gpu) return ts::Pricer();
          std::shared_ptr<GpuPricer> cp(gpu_pricer_create(x, c1, y, c2, D), gpu_pricer_destroy);
          const ts::Pricer pr = makeGpuPricer(cp.get(), c1, c2, true, &cgs, 0);
          return [cp, pr](const ts::PricingInput &in, std::vector<ts::Candidate> &out) { pr(in, out); };
        };
      S = runBatch(I, euclid, makeGpuPricer(gp, n1, n2, v != 'g', &gs, check_pricer ? &cpu : 0), reps, opt, verbose,
                   v == 'M' || v == 'X' ? &mog : 0);
      printf("  GPU: create=%.3fs, device time=%.3fs over %d run(s), %.2e arcs/s, recomputed in double: %.3g%%\n", t_create,
             gs.t_device, reps, gs.arcs / gs.t_device, 100.0 * gs.double_evals / (double)gs.arcs);
      if (check_pricer) {
        const bool ok = gs.count_mismatch == 0 && gs.set_mismatch == 0;
        printf("  [%s] GPU pricer vs CPU pricer: %zu rows compared, count mismatches=%zu arc mismatches=%zu max |rc diff|=%.2e\n",
               ok ? "PASS" : "FAIL", gs.checked, gs.count_mismatch, gs.set_mismatch, gs.max_rc_diff);
        all_ok &= ok;
      }
      gpu_pricer_destroy(gp);
#endif
    } else {
      fprintf(stderr, "unknown variant %c\n", v);
      return 2;
    }
    if (no_validate) printf("  (not validated) status=%d cost=%.15g\n", S.status, S.cost);
    else all_ok &= validate(name, I, euclid, S, ref_cost, have_ref, v == 'r' || v == 'R');
    if (!have_ref && (v == 'r' || v == 'R')) {
      have_ref = true;
      ref_cost = S.cost;
    }
    summary.push_back(std::make_pair(std::string(name), S.time));
  }

  printf("\nsummary n1=%d n2=%d:\n", n1, n2);
  for (size_t k = 0; k < summary.size(); ++k)
    printf("  %-26s %9.3f s   x%.2f\n", summary[k].first.c_str(), summary[k].second,
           summary[0].second / summary[k].second);
  printf("%s\n", all_ok ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED");
  return all_ok ? 0 : 1;
}
