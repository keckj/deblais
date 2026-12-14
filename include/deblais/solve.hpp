// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file solve.hpp
 * @brief deblais::solve(): exact optimal transport between two weighted point
 *        clouds for the cost @f$|x - y|^p@f$ (squared Euclidean by default).
 *
 * @f[
 *   \min_{P \ge 0} \ \sum_{ij} P_{ij}\,|x_i - y_j|^p
 *   \quad \text{subject to} \quad
 *   \sum_j P_{ij} = a_i, \qquad \sum_i P_{ij} = b_j .
 * @f]
 *
 * The cost matrix is never stored: the memory of a solve is linear in the
 * number of points, and the result is a sparse plan with its dual potentials.
 */
#ifndef DEBLAIS_SOLVE_HPP
#define DEBLAIS_SOLVE_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "detail/cost.hpp"
#include "detail/input.hpp"
#include "detail/partial_geometric.hpp"
#include "detail/curve.hpp"
#include "detail/forest_simplex.hpp"
#include "detail/geometric_dual.hpp"
#include "detail/geometric_objective.hpp"
#include "detail/quadratic_objective.hpp"
#include "detail/range_transport.hpp"
#include "detail/grid.hpp"
#include "detail/line.hpp"
#include "detail/mass.hpp"
#include "detail/multiscale.hpp"
#include "detail/parallel.hpp"
#include "detail/pool_simplex.hpp"
#include "detail/pricing.hpp"
#include "options.hpp"
#include "plan.hpp"

/**
 * @brief Largest dimension accepted by the solve() overloads that take the
 *        dimension at run time.
 *
 * Define it before including the library to raise it: every dimension up to
 * this one is instantiated. The overloads whose dimension is a template
 * argument have no such limit.
 */
#ifndef DEBLAIS_MAX_DIM
#define DEBLAIS_MAX_DIM 4
#endif

/**
 * @brief Whether the final simplex uses the c-transform of grids in its
 *        pricing (1, the default) or not (0).
 *
 * When both clouds fill a grid and the cost is the squared distance, a
 * pricing pass is skipped when the separable c-transform proves that no arc
 * is violated. The plan is the same either way.
 */
#ifndef DEBLAIS_GRID_PRICER
#define DEBLAIS_GRID_PRICER 1
#endif

namespace deblais {

/** @brief What the automatic mode decides for a problem, as returned by recipe(). */
struct Recipe {
  /** @brief Method that will run, never Method::automatic. */
  Method method = Method::simplex;
  /** @brief Sweeps of the domain decomposition per level. */
  int sweeps = 0;
  /** @brief Sources per basic cell of the domain decomposition. */
  int cell = 512;
  /** @brief Size of the coarsest level of the multiscale start. */
  int min_size = 3000;
};

/**
 * @brief Sizes at which the automatic mode changes method.
 *
 * Measured in dimension 2 and 3, on 1 to 192 threads: see the "Automatic
 * mode" page of the documentation.
 */
struct AutoThresholds {
  /**
   * @brief Number of points of the larger cloud from which
   *        Method::decomposition replaces Method::simplex, in dimension 3
   *        and above.
   *
   * Below, the multiscale start does not pay for itself.
   */
  static constexpr std::size_t decomposition = 2000;
  /** @brief The same threshold in dimension 2, where the start pays off sooner. */
  static constexpr std::size_t decomposition_plane = 500;
  /**
   * @brief Intrinsic dimension from which the simplex alone replaces
   *        Method::decomposition, up to AutoThresholds::spread_simplex
   *        points.
   *
   * solve() estimates the dimension of each cloud from the distances to
   * the 24 nearest neighbours in a sample of 2048 of its points (Levina
   * and Bickel). Points that fill dimension 8 read 6.4, points that fill
   * dimension 6 read 5.0, points near a surface read 2 to 4 even in
   * dimension 16. Spread out points leave the multiscale start little to
   * coarsen: the simplex alone is 1.4 to 2.8 times faster from dimension
   * 8 to 32, between 10 000 and 80 000 points. A Gaussian in dimension 6
   * reads 5.6: 1.6 to 1.9 times faster at 20 000 and 40 000 points, 1.15
   * at 80 000. A cube in dimension 6 reads 5.0 and keeps the decomposition,
   * 1.3 times faster than the simplex alone at 80 000 points.
   */
  static constexpr double spread_dimension = 5.5;
  /** @brief Points of the larger cloud up to which spread out clouds (see AutoThresholds::spread_dimension) use the
   * simplex alone. */
  static constexpr std::size_t spread_simplex = 100000;
  /** @brief The same bound for an assignment problem (equal masses, as many sources as targets), whose start is an
   * auction. */
  static constexpr std::size_t spread_assignment = 16000;
  /**
   * @brief Points of the larger cloud per point of the coarsest level.
   *
   * The automatic Options::min_size is the largest of 100, 300, 1000 and
   * 3000 that leaves at least this ratio, 100 at least.
   */
  static constexpr std::size_t coarsening = 6;
  /**
   * @brief Points of the larger cloud below which the domain decomposition
   *        uses cells of 384 sources instead of 512, and the pricing helper
   *        threads start at 20 000 sources instead of 100 000.
   *
   * Both save 7 to 25 % from 10 000 to 100 000 points on 16 threads, and
   * cost 1 to 2 % from a million points on.
   */
  static constexpr std::size_t medium = 300000;
  /**
   * @brief Points per cloud from which Orientation::automatic may swap the
   *        clouds of an assignment problem.
   *
   * Below, the sample that compares the clouds costs more than it saves.
   */
  static constexpr std::size_t orientation = 50000;
  /**
   * @brief Ratio of the neighbour distances (sources over targets) below
   *        which Orientation::automatic swaps the clouds.
   */
  static constexpr double orientation_ratio = 0.8;
  /**
   * @brief Points of the larger cloud below which a partial or unbalanced
   *        plan (Options::transported_mass, Options::unbalanced) uses the
   *        multiscale start without the domain decomposition.
   *
   * Measured in dimension 2 and 3 on 4 threads: the multiscale start alone
   * is up to 3 times faster at 500 points, the decomposition 1.2 to 3 times
   * at 8000. A simplex without a start takes 10 to 30 times longer at 2000
   * points when the mass has to travel, and never wins by more than a
   * factor of 2. In dimension 1 the multiscale start alone wins at every
   * size, 4 times at 100 000 points.
   */
  static constexpr std::size_t partial = 4000;
  /**
   * @brief The automatic Options::min_size of a partial or unbalanced plan.
   *
   * The coarsest level starts without a plan. Between clouds apart the
   * simplex then takes many more pivots, 10 times at 2000 points for a
   * gap of 16 widths: a small level keeps this cold solve short, and
   * each finer level starts from the coarser one.
   */
  static constexpr int partial_min_size = 100;

  /**
   * @brief Threshold of Method::decomposition in a given dimension.
   * @param dim Dimension of the points.
   * @return AutoThresholds::decomposition_plane in dimension 2, AutoThresholds::decomposition otherwise.
   */
  static constexpr std::size_t decompositionFrom(int dim) { return dim == 2 ? decomposition_plane : decomposition; }
  /**
   * @brief Automatic size of the coarsest level of the multiscale start.
   * @param n Number of points of the larger cloud.
   * @return 100, 300, 1000 or 3000: the largest that leaves AutoThresholds::coarsening points per point of the level.
   */
  static constexpr int minSize(std::size_t n) {
    int m = 100;
    for (int v : {300, 1000, 3000})
      if ((std::size_t)v * coarsening <= n) m = v;
    return m;
  }
};

/**
 * @brief The automatic mode: method and main parameters chosen for a problem.
 *
 * - dimension 1: closed form on the line, whatever the size, for
 *   @f$p \ge 1@f$ (below, the cost is not convex: the rule of dimension 2);
 * - fewer than AutoThresholds::decompositionFrom(dim) points in both clouds
 *   (500 in dimension 2, 2000 above): plain simplex;
 * - otherwise: multiscale start and domain decomposition, 2 sweeps per
 *   level, with a coarsest level of AutoThresholds::minSize() points
 *   (from 100 to 3000, a sixth of the points at most).
 *
 * recipe() sees only the sizes. From the points, solve() also keeps the
 * plain simplex for clouds spread out in dimension 6 and above, up to
 * AutoThresholds::spread_simplex points (see
 * AutoThresholds::spread_dimension).
 *
 * A partial or unbalanced plan (Options::transported_mass,
 * Options::unbalanced) has no closed form on the line, and its simplex
 * has no plan to start from:
 * - dimension 1, or fewer than AutoThresholds::partial points in both
 *   clouds: multiscale start, then the simplex;
 * - otherwise: multiscale start and domain decomposition, 2 sweeps per
 *   level;
 * - in both cases a coarsest level of AutoThresholds::partial_min_size
 *   points.
 *
 * The rule was measured for the squared Euclidean cost (Options::p = 2).
 * For other exponents tune() is the better guide. Explicit choices made in
 * @p options are kept. Two more decisions are
 * taken inside solve() from the masses: integer flows when they are uniform
 * with as many sources as targets, or integers (Options::flows), and
 * auctions on the levels of the
 * multiscale start for assignment problems (Options::auction).
 *
 * @param dim     Dimension of the points.
 * @param n1      Number of source points.
 * @param n2      Number of target points.
 * @param options Options of the solve.
 * @return The method and the parameters that solve() will use.
 */
inline Recipe recipe(int dim, std::size_t n1, std::size_t n2, const Options& options = Options()) {
  Recipe r;
  r.method = options.method;
  if (r.method == Method::automatic) {
    if (options.transported_mass || options.unbalanced)
      // No plan to start from: the levels of the multiscale start find where the mass goes.
      r.method = dim == 1 || std::max(n1, n2) < AutoThresholds::partial ? Method::multiscale : Method::decomposition;
    else if (dim == 1 && options.p >= 1)
      r.method = Method::line;
    else if (std::max(n1, n2) < AutoThresholds::decompositionFrom(dim == 1 ? 2 : dim))
      r.method = Method::simplex;
    else
      r.method = Method::decomposition;
  }
  if (r.method == Method::decomposition) r.sweeps = options.sweeps >= 0 ? options.sweeps : 2;
  if (r.method == Method::decomposition && r.sweeps == 0) r.method = Method::multiscale;
  r.cell = options.cell > 0 ? options.cell : std::max(n1, n2) < AutoThresholds::medium ? 384 : 512;
  r.min_size = options.min_size > 0                             ? options.min_size
               : options.transported_mass || options.unbalanced ? AutoThresholds::partial_min_size
                                                                : AutoThresholds::minSize(std::max(n1, n2));
  return r;
}

namespace detail {

/// Points of a side in solver order, interleaved, translated by -shift
/// (D values) when shift is given.
template <int D>
std::vector<double> gather(const Cloud& c, const std::vector<int>& index, const double* shift = nullptr) {
  const int n = (int)index.size();
  double o[D] = {};
  if (shift)
    for (int d = 0; d < D; ++d) o[d] = shift[d];
  std::vector<double> p((std::size_t)n * D);
  DEBLAIS_OMP(parallel for schedule(static) if (n >= 100000))
  for (int i = 0; i < n; ++i)
    for (int d = 0; d < D; ++d) p[(std::size_t)i * D + d] = c.points[(std::size_t)index[i] * D + d] - o[d];
  return p;
}

/// Centre of mass of a side, in the coordinates of the caller.
template <int D>
std::vector<double> centreOfMass(const Cloud& c, const Side& sd) {
  long double m = 0, g[D] = {};
  for (std::size_t k = 0; k < sd.index.size(); ++k) {
    m += sd.mass[k];
    for (int d = 0; d < D; ++d) g[d] += (long double)sd.mass[k] * c.points[(std::size_t)sd.index[k] * D + d];
  }
  std::vector<double> r(D);
  for (int d = 0; d < D; ++d) r[d] = (double)(g[d] / m);
  return r;
}

// Largest rounding tail when translating an axis. TwoDiff recovers the
// residual even when a small coordinate disappears in a large shift.
template <int D>
double shiftError(const Cloud& cloud, const Side& side, int d, double shift) {
  if (shift == 0) return 0;
  double worst = 0;
  for (int i : side.index) {
    const double x = cloud.points[(std::size_t)i * D + d], e = x - shift;
    const double v = x - e;
    worst = std::max(worst, std::abs((x - (e + v)) + (v - shift)));
  }
  return worst;
}

template <typename T>
std::vector<T> permuted(const std::vector<T>& v, const std::vector<int>& order) {
  std::vector<T> r(v.size());
  for (std::size_t k = 0; k < v.size(); ++k) r[k] = v[order[k]];
  return r;
}

template <int D>
struct SimplexScale {
  int exponent = 0;
  long double divisor = 1;
  std::array<double, D> origin{};
};

// Order ordinary clouds along the Hilbert curve. When the radial
// simplex cannot represent its working prices, choose coordinate units
// for the solve and leave both clouds in their original index order.
template <int D>
SimplexScale<D> prepareSimplexGeometry(const Cloud& S, const Cloud& T, Side& s, Side& t, const double* shift_s,
                                       const double* shift_t, double p) {
  SimplexScale<D> scale;
  const std::vector<double> ps = gather<D>(S, s.index, shift_s), pt = gather<D>(T, t.index, shift_t);
  double low[2][D], high[2][D];
  for (int k = 0; k < 2; ++k) {
    const auto& points = k ? pt : ps;
    std::copy_n(points.data(), D, low[k]);
    std::copy_n(points.data(), D, high[k]);
    for (std::size_t i = D; i < points.size(); i += D)
      for (int d = 0; d < D; ++d) {
        low[k][d] = std::min(low[k][d], points[i + d]);
        high[k][d] = std::max(high[k][d], points[i + d]);
      }
  }
  double lo[D], width = 0, extent[D], zero[D]{};
  for (int d = 0; d < D; ++d) {
    lo[d] = std::min(low[0][d], low[1][d]);
    const double hi = std::max(high[0][d], high[1][d]);
    width = std::max(width, hi - lo[d]);
    extent[d] = std::max(std::abs(high[0][d] - low[1][d]), std::abs(high[1][d] - low[0][d]));
    scale.origin[d] = std::clamp(0., lo[d], hi);
  }
  // The unscaled simplex uses an artificial price of 2*(n+m)*maxCost().
  // Its box bound uses these same cross-cloud extents. A subnormal bound
  // also loses pricing increments. Change units before entering auctions
  // or pricing when this arithmetic cannot resolve the supplied prices.
  const double bound = geometricCost<D>(extent, zero, p);
  const bool too_large = !std::isfinite(2. * (double)(s.index.size() + t.index.size()) * bound);
  const bool too_small = width > 0 && bound < std::numeric_limits<double>::min();
  if (too_large || too_small) {
    long double radius = 0;
    for (double e : extent) radius = std::hypot(radius, (long double)e);
    const long double log_radius =
        std::isfinite(radius) ? std::log2(radius) : std::numeric_limits<double>::max_exponent + 1 + 0.5L * std::log2(D);
    // Leave headroom for squared intermediates and the artificial price.
    scale.exponent = too_small ? std::min(-1, (int)std::ceil(log_radius))
                               : std::max(1, (int)std::ceil(log_radius - std::min(128.L, 32.L / p)));
    // One coordinate bit can span the whole price range for a steep
    // power. In that case also divide by the normalized box radius.
    if (std::abs((log_radius - scale.exponent) * p) > 512 && std::isfinite(radius))
      scale.divisor = std::ldexp(radius, -scale.exponent) * (1 + 8.L * D * std::numeric_limits<double>::epsilon());
    return scale;
  }
  if (!std::isfinite(width) || (width != 0 && !std::isfinite(1. / width))) return scale;
  for (auto [points, sd] : {std::pair<const std::vector<double>*, Side*>{&ps, &s}, {&pt, &t}}) {
    std::vector<int> order;
    hilbertOrder<D>(points->data(), (int)sd->index.size(), lo, width, order);
    sd->index = permuted(sd->index, order);
    sd->mass = permuted(sd->mass, order);
  }
  return scale;
}

template <int D>
std::vector<double> scaledCoordinates(const Cloud& cloud, const Side& side, const double* shift,
                                      const SimplexScale<D>& scale) {
  if (!scale.exponent) return gather<D>(cloud, side.index, shift);
  std::vector<double> points(side.index.size() * D);
  for (std::size_t k = 0; k < side.index.size(); ++k)
    for (int d = 0; d < D; ++d) {
      const double x = cloud.points[(std::size_t)side.index[k] * D + d];
      if (scale.exponent > 0)
        points[k * D + d] = (double)((std::ldexp((long double)x, -scale.exponent) -
                                      std::ldexp((long double)shift[d], -scale.exponent)) /
                                     scale.divisor);
      else {
        // Remove a common origin before scaling up. A large constant
        // coordinate has no effect on a tiny displacement on another axis.
        const long double delta = ((long double)x - shift[d]) - scale.origin[d];
        points[k * D + d] = (double)(std::ldexp(delta, -scale.exponent) / scale.divisor);
      }
    }
  return points;
}

// Clouds centered separately (p = 2): on every plan with marginals a and
// b, |x - y + delta|^2 - |x - y|^2 sums to the same constant
// 2 delta.(sum a x - sum b y) + mass |delta|^2, where delta is the
// difference of the shifts in solver units. Returns a lower bound of this
// constant per unit mass, zero when the shifts coincide: the final
// pricing is then tightened relative to the cost of the caller's plan.
template <int D>
double centeringOffset(const std::vector<double>& x, const std::vector<double>& a, const std::vector<double>& y,
                       const std::vector<double>& b, const double* shift_s, const double* shift_t,
                       const SimplexScale<D>& scale) {
  long double delta[D], norm2 = 0;
  for (int d = 0; d < D; ++d) {
    delta[d] = std::ldexp((long double)shift_s[d] - shift_t[d], -scale.exponent) / scale.divisor;
    norm2 += delta[d] * delta[d];
  }
  if (!(norm2 > 0) || !std::isfinite(norm2)) return 0;
  // |mean x - mean y|, and a bound of its rounding error
  long double gap2 = 0, spread = 0, total[2] = {0, 0};
  long double mean[2][D] = {}, size[2][D] = {};
  for (int k = 0; k < 2; ++k) {
    const auto& p = k ? y : x;
    const auto& m = k ? b : a;
    for (std::size_t i = 0; i < m.size(); ++i) {
      total[k] += m[i];
      for (int d = 0; d < D; ++d) {
        mean[k][d] += (long double)m[i] * p[i * D + d];
        size[k][d] += (long double)m[i] * std::abs(p[i * D + d]);
      }
    }
  }
  if (!(total[0] > 0) || !(total[1] > 0)) return 0;
  for (int d = 0; d < D; ++d) {
    const long double g = mean[0][d] / total[0] - mean[1][d] / total[1];
    gap2 += g * g;
    spread += size[0][d] / total[0] + size[1][d] / total[1];
  }
  const long double n = (long double)(x.size() + y.size()) / D;
  const long double gap = std::sqrt(gap2) + 4 * (n + 2) * std::numeric_limits<long double>::epsilon() * spread;
  const long double offset = (norm2 - 2 * std::sqrt(norm2) * gap) * (1 - 1e-9L);
  return offset > 0 && std::isfinite(offset) ? (double)offset : 0.;
}

/// Raw result of a solver, in solver order and flow units, with the
/// conventions of PoolSimplex: reduced cost c + u - v >= 0.
struct Raw {
  std::vector<int> i, j;
  std::vector<double> flow, u, v;
  std::vector<std::pair<int, int>> zero_basis;
  bool tightened_pricing = false;
  double mean_transport_cost = 0, price_bound = 0;
  bool recovered_marginals = false;
};

// A common offset of u and v does not affect the transport dual. Center
// both sides together to use all available range in the public units.
inline void unscaleGeometricDual(Raw& raw, Stats& stats, int exponent, long double divisor, double p) {
  double lo = std::numeric_limits<double>::infinity(), hi = -lo;
  for (const auto* side : {&raw.u, &raw.v})
    for (double v : *side) {
      lo = std::min(lo, v);
      hi = std::max(hi, v);
    }
  const long double center = 0.5L * lo + 0.5L * hi;
  const long double power = (exponent + std::log2(divisor)) * p;
  // Beyond this shift every nonzero binary64 price rounds to infinity
  // or to zero. Clip before converting the exponent to an integer.
  constexpr int limit = 2 * std::numeric_limits<double>::max_exponent + std::numeric_limits<double>::digits + 2;
  const int whole = (int)std::clamp(power, -(long double)limit, (long double)limit);
  const long double fraction = std::abs(power) <= limit ? std::exp2(power - whole) : 1;
  const auto restore = [&](long double value) { return (double)std::ldexp(value * fraction, whole); };
  for (auto* side : {&raw.u, &raw.v})
    for (double& v : *side) v = restore((long double)v - center);
  stats.max_violation = restore(stats.max_violation);
}

template <int D, typename Fl, typename H>
bool runSimplex(const std::vector<double>& x, const std::vector<double>& supply, const std::vector<double>& y,
                const std::vector<double>& target_mass, const Recipe& r, const Options& o, Raw& raw, Plan& plan,
                const std::atomic<bool>* stop = nullptr, const Raw* start = nullptr, double objective_offset = 0) {
  const int n1 = (int)supply.size(), n2 = (int)target_mass.size();
  std::vector<double> demand(target_mass.size());
  for (int j = 0; j < n2; ++j) demand[j] = -target_mass[j];

  SimplexOptions so;
  so.stop = stop;
  if (o.pool > 0) so.pool_cap = o.pool;
  if (o.helpers >= 0) so.pricing_helpers = o.helpers;
  if ((std::size_t)std::max(n1, n2) < AutoThresholds::medium) so.pricing_helpers_min = 20000;

  using Solver = PoolSimplex<RadialCost<D, H>, Fl>;
  const RadialCost<D, H> cost(x.data(), n1, y.data(), n2, H::of(o.p));
  Solver solver(cost, n1, n2);
  solver.supply(supply.data(), demand.data());

  const auto t0 = Clock::now();
  if (start) {
    solver.initialArcs(start->i, start->j);
  } else if (r.method != Method::simplex) {
    MultiscaleOptions mo;
    mo.sweeps = r.sweeps;
    mo.cell = r.cell;
    mo.min_size = r.min_size;
    mo.auction = o.auction;
    mo.auc_fr_stage = o.reverse_bids ? 4 : 0;
    mo.p = o.p;
    MultiscaleStats ms;
    std::vector<int> ai, aj;
    std::vector<double> offsets;
    // Only a running race supplies a stop flag. Its other branch covers a costly final auction.
    const bool try_finest_auction = o.race_auction && o.auction && stop;
    multiscaleStart<D, Fl, H>(x.data(), supply.data(), n1, y.data(), demand.data(), n2, mo, so, ms, ai, aj, &offsets,
                              try_finest_auction);
    if (stopRequested(stop)) return false;
    if ((int)offsets.size() == n1) solver.rootOffsets(offsets.data());
    solver.initialArcs(ai, aj);
    plan.stats.levels = (int)ms.n1.size();
    plan.stats.local_problems = ms.dd_problems;
    plan.stats.auction_bids = ms.auc_bids;
#ifdef DEBLAIS_LEVEL_STATS
    for (std::size_t l = 0; l < ms.n1.size(); ++l)
      std::fprintf(stderr, "  level %dx%d: simplex %.3fs, %zu pivots\n", ms.n1[l], ms.n2[l], ms.time[l], ms.pivots[l]);
    std::fprintf(stderr, "  cascades %.3fs (%zu problems), auctions %.3fs (%d tries, %d aborts)\n", ms.dd_time,
                 ms.dd_problems, ms.auc_time, ms.auc_tries, ms.auc_aborts);
#endif
  }
  plan.stats.seconds_start += seconds(t0);
#ifdef DEBLAIS_LEVEL_STATS
  std::fprintf(stderr, "  start %.3fs\n", seconds(t0));
  const auto tf = Clock::now();
#endif
  // Clouds on grids (images, volumes): the c-transform clears the passes
  // of the final simplex that find no violated arc (DEBLAIS_GRID_PRICER).
  Pricer pricer = makeCpuPricer(cost);
  std::shared_ptr<GridPricer<D, RadialCost<D, H>>> grid;
  if constexpr (H::squared)
    if (DEBLAIS_GRID_PRICER) grid = makeGridPricer<D>(cost, pricer);
  if (grid) pricer = [grid](const PricingInput& in, std::vector<Candidate>& out) { (*grid)(in, out); };
  so.check_objective_scale = true;
  so.objective_offset = objective_offset;
  const auto status = solver.run(pricer, so);
#ifdef DEBLAIS_LEVEL_STATS
  std::fprintf(stderr,
               "  final %dx%d: %.3fs (pricing %.3f, potentials %.3f, insert %.3f, pool %.3f), %zu pivots, %zu passes, "
               "grid skipped %lld, rows scanned %.3gM skipped %.3gM\n",
               n1, n2, seconds(tf), solver.stats().t_full, solver.stats().t_potentials, solver.stats().t_insert,
               solver.stats().t_inner, solver.stats().pivots, solver.stats().passes, grid ? grid->skipped() : -1LL,
               solver.stats().rows_scanned / 1e6, solver.stats().rows_skipped / 1e6);
#endif
  if (status == Solver::INFEASIBLE || status == Solver::UNBOUNDED || status == Solver::CANCELLED) return false;
  plan.status = status == Solver::STALLED ? Status::stalled : Status::optimal;
  plan.stats.pivots = solver.stats().pivots;
  plan.stats.passes = solver.stats().passes;
  plan.stats.max_violation = solver.stats().max_violation;
  raw.tightened_pricing = solver.stats().tightened_pricing;
  raw.mean_transport_cost = solver.stats().mean_transport_cost;
  raw.price_bound = solver.priceBound();

  solver.forEachFlow(
      [&](int i, int j, double f) {
        if (f == 0) {
          raw.zero_basis.emplace_back(i, j);
          return;
        }
        raw.i.push_back(i);
        raw.j.push_back(j);
        raw.flow.push_back(f);
      },
      true);  // the degenerate arcs of the tree, to restore the flows of light atoms
  raw.u.resize(n1);
  raw.v.resize(n2);
  for (int i = 0; i < n1; ++i) raw.u[i] = solver.potentialSource(i);
  for (int j = 0; j < n2; ++j) raw.v[j] = solver.potentialTarget(j);
  return true;
}

/// runSimplex() with the fast cost transform of Options::p (see cost.hpp)
template <int D, typename Fl>
bool runSimplexFor(const std::vector<double>& x, const std::vector<double>& supply, const std::vector<double>& y,
                   const std::vector<double>& target_mass, const Recipe& r, const Options& o, Raw& raw, Plan& plan,
                   const std::atomic<bool>* stop = nullptr, const Raw* start = nullptr, double objective_offset = 0) {
  if (o.p == 2)
    return runSimplex<D, Fl, Squared>(x, supply, y, target_mass, r, o, raw, plan, stop, start, objective_offset);
  else if (o.p == 1)
    return runSimplex<D, Fl, Distance>(x, supply, y, target_mass, r, o, raw, plan, stop, start, objective_offset);
  else
    return runSimplex<D, Fl, Power>(x, supply, y, target_mass, r, o, raw, plan, stop, start, objective_offset);
}

/// Recompute the flows on the simplex forest for the original integer masses.
/// Remove each leaf and subtract its flow from the mass left at its neighbour.
/// The caller discards raw if any component cannot be balanced.
inline bool integerFlowsOnForest(const Side& s, const Side& t, Raw& raw) {
  const int n1 = (int)s.mass.size(), n = n1 + (int)t.mass.size();
  std::vector<int> degree(n), incident(n);
  for (int e = 0; e < (int)raw.i.size(); ++e) {
    for (int u : {raw.i[e], n1 + raw.j[e]}) {
      ++degree[u];
      incident[u] ^= e;  // XOR of remaining edge indices identifies the sole edge of a leaf.
    }
  }
  std::vector<std::int64_t> remaining(n);
  std::vector<int> leaves;
  for (int u = 0; u < n; ++u) {
    remaining[u] = (std::int64_t)(u < n1 ? s.mass[u] : t.mass[u - n1]);
    if (degree[u] == 1) leaves.push_back(u);
  }
  while (!leaves.empty()) {
    const int u = leaves.back();
    leaves.pop_back();
    if (degree[u] == 0) continue;  // both endpoints were queued
    const int e = incident[u], v = u < n1 ? n1 + raw.j[e] : raw.i[e];
    if (remaining[u] > remaining[v]) return false;
    raw.flow[e] = (double)remaining[u];
    remaining[v] -= remaining[u];
    remaining[u] = 0;
    degree[u] = 0;
    incident[v] ^= e;
    if (--degree[v] == 1) leaves.push_back(v);
  }
  for (int u = 0; u < n; ++u)
    if (degree[u] || remaining[u]) return false;

  std::size_t kept = 0;
  for (std::size_t e = 0; e < raw.flow.size(); ++e) {
    if (raw.flow[e] == 0) continue;
    raw.i[kept] = raw.i[e];
    raw.j[kept] = raw.j[e];
    raw.flow[kept++] = raw.flow[e];
  }
  raw.i.resize(kept);
  raw.j.resize(kept);
  raw.flow.resize(kept);
  return true;
}

/// Raise the masses on each side by a total of 0.4 to break ties. A tree
/// edge carries the net supply on one side of its cut, so the change in
/// its flow is at most 0.4 in exact arithmetic. The recovered integer
/// flows are feasible on tight arcs of the same dual solution.
template <int D>
bool runPerturbed(const std::vector<double>& x, const Side& s, const std::vector<double>& y, const Side& t,
                  const Recipe& r, const Options& o, Raw& raw, Plan& plan, double objective_offset = 0) {
  std::uint64_t state = 0x9e3779b97f4a7c15ULL;
  const auto perturb = [&state](const std::vector<double>& mass) {
    std::vector<double> perturbed(mass.size());
    double total = 0;
    for (double& delta : perturbed) {
      // SplitMix64 with a fixed seed for reproducible tie breaking.
      std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
      delta = (double)(((z ^ (z >> 31)) >> 11) + 1) * 0x1.0p-53;
      total += delta;
    }
    const double scale = 0.4 / total;
    for (std::size_t i = 0; i < mass.size(); ++i) perturbed[i] = mass[i] + scale * perturbed[i];
    return perturbed;
  };
  const auto supply = perturb(s.mass);
  const auto demand = perturb(t.mass);
  return runSimplexFor<D, double>(x, supply, y, demand, r, o, raw, plan, nullptr, nullptr, objective_offset) &&
         plan.status == Status::optimal && integerFlowsOnForest(s, t, raw);
}

/// |x - y|^p on the line
struct PowDist1D {
  double p;
  template <typename T>
  T operator()(T x, T y) const {
    const T d = std::abs(x - y);
    return p == 2 ? d * d : p == 1 ? d : std::pow(d, (T)p);
  }
};

template <typename Fl>
void runLine(const std::vector<double>& x, const Side& s, const std::vector<double>& y, const Side& t, const Options& o,
             Raw& raw, Plan& plan, const Cloud& original_target, bool transposed) {
  const int n1 = (int)s.mass.size(), n2 = (int)t.mass.size();
  std::vector<double> demand(t.mass.size());
  for (int j = 0; j < n2; ++j) demand[j] = -t.mass[j];
  LineTransport<Fl> solver(x.data(), n1, y.data(), n2);
  solver.supply(s.mass.data(), demand.data());
  std::vector<double> original;
  if constexpr (!std::is_integral_v<Fl>) {
    const Side& adjusted = transposed ? s : t;
    auto weight = [&](std::size_t k) {
      return original_target.masses ? original_target.masses[adjusted.index[k]] : 1. / (double)original_target.size;
    };
    for (std::size_t k = 0; k < adjusted.mass.size(); ++k) {
      if (weight(k) == adjusted.mass[k]) continue;
      original.resize(adjusted.mass.size());
      for (std::size_t h = 0; h < original.size(); ++h) original[h] = weight(h);
      break;
    }
    solver.normalizedSide(original.empty() ? nullptr : original.data(), transposed);
  }
  if (o.p == 2)
    solver.run(SqDist1D(), o.potentials);
  else
    solver.run(PowDist1D{o.p}, o.potentials);
  solver.forEachFlow([&](int i, int j, Fl f) {
    raw.i.push_back(i);
    raw.j.push_back(j);
    raw.flow.push_back((double)f);
  });
  if (o.potentials) {
    solver.sourcePotentials(raw.u);
    solver.targetPotentials(raw.v);
    plan.stats.max_violation = solver.residualBound();
    if (!solver.dualValid()) plan.status = Status::stalled;
  }
}

// strict: every site within 1e-9 of its own mass, as the certificate asks.
inline bool rawMarginalsAgree(const Raw& raw, const Side& s, const Side& t, long double* relative_error = nullptr,
                              bool strict = false) {
  if (std::any_of(raw.flow.begin(), raw.flow.end(), [](double f) { return !(f >= 0) || !std::isfinite(f); }))
    return false;
  const auto agrees = [&](const std::vector<int>& index, const std::vector<double>& mass) {
    std::vector<long double> sums(mass.size());
    for (std::size_t k = 0; k < index.size(); ++k) sums[index[k]] += raw.flow[k];
    long double error = 0, total = 0;
    for (double w : mass) total += w;
    // Pivots leave a few ulp of the total mass on the flows of the tree.
    // Accept that rounding on a site it cannot erase (below 1e-6 of its
    // mass), never on an atom lost below the rounding of the total.
    const long double rounding = 64 * std::numeric_limits<double>::epsilon() * total;
    for (std::size_t i = 0; i < mass.size(); ++i) {
      const long double diff = std::abs(sums[i] - mass[i]);
      if (diff > (strict ? 1e-9L * mass[i] : std::max(1e-9L * mass[i], std::min(rounding, 1e-6L * mass[i]))))
        return false;
      error += diff;
    }
    if (relative_error) *relative_error += error / total;
    return true;
  };
  return agrees(raw.i, s.mass) && agrees(raw.j, t.mass);
}

// On platforms with binary64 long double, the product of two finite
// masses may exceed the exponent range in either direction. Keep these
// forest residuals and the normalization divisor as signed dyadic sums.
template <class SourceMass, class TargetMass>
bool restoreDyadicForest(const std::vector<int>& rows, const std::vector<int>& cols, std::size_t n, std::size_t m,
                         SourceMass a, TargetMass b, bool transposed, std::vector<double>& flows) {
  bool representable = true;
  const bool feasible =
      normalizedDyadicForestFlows(n, m, rows, cols, a, b, transposed,
                                  [&](std::size_t k, const DyadicObjective& numerator, const DyadicObjective& divisor) {
                                    const double flow = roundedDyadicRatio(numerator, divisor);
                                    flows[k] = flow;
                                    if (!std::isfinite(flow)) representable = false;
                                    if (!(flow < std::numeric_limits<double>::min() && numerator.sign())) return;
                                    auto error = numerator;
                                    error.addProduct(DyadicObjective(flow), divisor, -1);
                                    DyadicObjective magnitude, tolerance;
                                    magnitude.add(error, error.sign());
                                    tolerance.addProduct(numerator, DyadicObjective(1e-9));
                                    if (magnitude.compare(tolerance) > 0) representable = false;
                                  });
  return feasible && representable;
}

// A small residual on a large atom can require a shipment at a price
// many orders above the mean. Check whether the candidate support can
// carry the original marginals before accepting it in that regime.
// cost, when given, is the unit cost of the simplex that left raw, in the units of raw.u and
// raw.v (reduced cost c(i, j) + u_i - v_j).
inline bool restoreGeometricFlows(Raw& raw, const Side& s, const Side& t, const Cloud& original_target, bool transposed,
                                  bool require_forest = false, const std::function<double(int, int)>& cost = nullptr) {
  long double error = 0;
  const bool local = rawMarginalsAgree(raw, s, t, &error);
  const long double roundoff = 4 * std::numeric_limits<double>::epsilon();
  // The flows are kept as they are when every site holds its mass to 1e-9 of it; a light site
  // left with a few ulp of the total mass gets flows solved again on the forest, and keeps
  // them only if that fails.
  const bool fast =
      !require_forest && local && ((error + roundoff) * raw.price_bound <= 1e-9L * raw.mean_transport_cost);
  if (fast && rawMarginalsAgree(raw, s, t, nullptr, true)) return true;
  const auto targetMass = [&](int index) {
    return original_target.masses ? original_target.masses[index] : 1.0 / (double)original_target.size;
  };
  const auto a = [&](std::size_t i) { return transposed ? targetMass(s.index[i]) : s.mass[i]; };
  const auto b = [&](std::size_t j) { return transposed ? t.mass[j] : targetMass(t.index[j]); };
  bool dyadic = false;
  if constexpr (std::numeric_limits<long double>::max_exponent == std::numeric_limits<double>::max_exponent) {
    // With at most INT_MAX atoms and 53 bits per weight, all product
    // terms and their rounding tails fit if each weight is in this band.
    const auto extreme = [](double w) { return w < 0x1p-400 || w > 0x1p400; };
    for (std::size_t i = 0; !dyadic && i < s.mass.size(); ++i) dyadic = extreme(a(i));
    for (std::size_t j = 0; !dyadic && j < t.mass.size(); ++j) dyadic = extreme(b(j));
  }
  bool representable = true;
  long double clipped = 0;
  // Only a shipment that the rounding of the totals pushes below zero is read as none: one the
  // simplex gave already below zero needs a support that cannot hold the masses.
  const long double slack = std::any_of(raw.flow.begin(), raw.flow.end(), [](double f) { return f < 0; }) ? 0 : 1e-9L;
  const auto solveForest = [&](const std::vector<int>& rows, const std::vector<int>& cols, std::vector<double>& flows) {
    flows.assign(rows.size(), 0.);
    representable = true;
    clipped = 0;
    if (dyadic) return restoreDyadicForest(rows, cols, s.mass.size(), t.mass.size(), a, b, transposed, flows);
    const bool solved = normalizedForestFlows(
        s.mass.size(), t.mass.size(), rows, cols, a, b, transposed,
        [&](std::size_t k, const Expansion<long double>& numerator, const Expansion<long double>& denominator) {
          // A rounded normalizer can move a representable shipment across
          // a midpoint, including a small flow between expensive clusters.
          flows[k] = roundedQuotient(numerator, denominator);
          if (!std::isfinite(flows[k])) representable = false;
          if (flows[k] < std::numeric_limits<double>::min() && numerator.value() > 0) {
            auto residual = numerator;
            residual.addScaled(denominator, -flows[k]);
            if (flows[k] == 0 || std::abs(residual.value()) / numerator.value() > 1e-9L) representable = false;
          }
        },
        slack, &clipped);
    // Shipments below zero read as none leave their ends off by that much: a forest stands if
    // that mass, moved at the largest price, costs no more than the simplex allows its plans,
    // as the repair below asks; else it fails as it would have (a degenerate arc of -3e-16
    // between two points at a distance of one, in a plan of cost zero, is not read as zero).
    return solved && (clipped == 0 || clipped * raw.price_bound <= 1e-9L * raw.mean_transport_cost);
  };
  std::vector<double> flows;
  bool feasible = solveForest(raw.i, raw.j, flows);
  const std::size_t n1 = s.mass.size(), n2 = t.mass.size();
  // Extreme masses or powers have their own recovery, from exact prices: the
  // working prices of such a simplex round to zero or overflow, and neither
  // its degenerate arcs nor the partner of least reduced cost they give can
  // be trusted.
  if ((!feasible || !representable) && cost && !dyadic) {
    // The simplex accepts a plan that leaves up to 1e-9 of the total mass
    // on its artificial arcs: an atom that light may hang from the root of
    // its tree by no arc at all, or by arcs whose flows round to zero
    // (113,197 lognormal masses in the fuzz, seed 31000088). The whole tree
    // is the same basis: its degenerate arcs are added, and each atom left
    // without an arc is joined to the partner of least reduced cost, its
    // potential set to make that cost zero. The exact flows decide.
    std::vector<int> rows = raw.i, cols = raw.j;
    for (const auto& [i, j] : raw.zero_basis) {
      rows.push_back(i);
      cols.push_back(j);
    }
    if (raw.u.size() == n1 && raw.v.size() == n2) {
      std::vector<char> joined(n1 + n2, 0);
      for (std::size_t k = 0; k < rows.size(); ++k) joined[rows[k]] = joined[n1 + cols[k]] = 1;
      const auto mass = [&](std::size_t node) { return node < n1 ? a(node) : b(node - n1); };
      for (std::size_t node = 0; node < n1 + n2; ++node) {
        if (joined[node] || !(mass(node) > 0)) continue;
        const bool source = node < n1;
        double best = std::numeric_limits<double>::infinity();
        std::size_t partner = 0;
        for (std::size_t other = 0; other < (source ? n2 : n1); ++other) {
          // The part of c(i, j) + u_i - v_j that depends on the partner.
          const double value =
              source ? cost((int)node, (int)other) - raw.v[other] : cost((int)other, (int)(node - n1)) + raw.u[other];
          if (value < best) best = value, partner = other;
        }
        if (!std::isfinite(best)) continue;
        if (source) {
          raw.u[node] = -best;
          rows.push_back((int)node);
          cols.push_back((int)partner);
        } else {
          raw.v[node - n1] = best;
          rows.push_back((int)partner);
          cols.push_back((int)(node - n1));
        }
      }
    }
    std::vector<double> tree_flows;
    if (rows.size() > raw.i.size() && solveForest(rows, cols, tree_flows) && representable) {
      raw.i = std::move(rows);
      raw.j = std::move(cols);
      raw.flow.resize(raw.i.size());
      flows = std::move(tree_flows);
      feasible = true;
    } else {
      feasible = false;  // the failure of the positive forest stands
    }
  }
  if (!feasible || !representable) {
    if (fast) return true;
    if (require_forest || dyadic || !local) return false;
    const long double missing =
        marginalRepairFraction(s.mass.size(), t.mass.size(), raw.i, raw.j, raw.flow, a, b, transposed);
    return missing * raw.price_bound <= 1e-9L * raw.mean_transport_cost;
  }
  std::size_t kept = 0;
  for (std::size_t k = 0; k < flows.size(); ++k) {
    if (flows[k] == 0) continue;
    raw.i[kept] = raw.i[k];
    raw.j[kept] = raw.j[k];
    raw.flow[kept++] = flows[k];
  }
  raw.i.resize(kept);
  raw.j.resize(kept);
  raw.flow.resize(kept);
  return true;
}

// Rebuild a feasible coupling before retrying an ill-conditioned real
// problem. A one-dimensional projection supplies a sparse starting plan
// for the original cost and preserves tiny atoms during mass allocation.
template <int D>
void recoverGeometricMasses(const std::vector<double>& x, const Side& s, const std::vector<double>& y, const Side& t,
                            const Recipe& r, const Options& o, Raw& raw, Plan& plan, const std::atomic<bool>* stop,
                            const Cloud& original_target, bool transposed, double objective_offset = 0) {
  int axis = 0;
  if constexpr (D > 1) {
    long double largest = -1;
    for (int d = 0; d < D; ++d) {
      double lo = x[d], hi = x[d];
      for (const auto* points : {&x, &y})
        for (std::size_t k = d; k < points->size(); k += D) {
          lo = std::min(lo, (*points)[k]);
          hi = std::max(hi, (*points)[k]);
        }
      const long double width = (long double)hi - lo;
      if (width > largest) {
        largest = width;
        axis = d;
      }
    }
  }
  std::vector<double> sx(s.mass.size()), ty(t.mass.size());
  for (std::size_t i = 0; i < sx.size(); ++i) sx[i] = x[i * D + axis];
  for (std::size_t j = 0; j < ty.size(); ++j) ty[j] = y[j * D + axis];
  Options project;
  project.potentials = false;
  Raw seed, retry;
  runLine<double>(sx, s, ty, t, project, seed, plan, original_target, transposed);
  // The retry consumes only the projected arc indices. Accept its
  // resulting forest only if it can carry the original marginals,
  // including a positive shipment rounded away during the pivot.
  if (runSimplexFor<D, double>(x, s.mass, y, t.mass, r, o, retry, plan, stop, &seed, objective_offset) &&
      restoreGeometricFlows(retry, s, t, original_target, transposed, true)) {
    raw = std::move(retry);
  } else {
    // Pricing can drop a tiny positive arc from an otherwise valid
    // projection. Reconstruct that forest in the original mass units.
    if (!restoreGeometricFlows(seed, s, t, original_target, transposed, true))
      throw std::runtime_error("deblais: could not restore the normalized geometric shipments");
    raw = std::move(seed);
    raw.u.assign(s.mass.size(), 0);
    raw.v.assign(t.mass.size(), 0);
  }
  raw.recovered_marginals = true;
}

inline Raw priceRelativeSupport(const RelativePowerCost& cost, const Side& s, const Side& t, const Raw& seed,
                                Stats& stats, const std::atomic<bool>* stop) {
  using Solver = PoolSimplex<RelativePowerCost, double>;
  Solver solver(cost, cost.n1, cost.n2);
  std::vector<double> demand(cost.n2);
  for (int j = 0; j < cost.n2; ++j) demand[j] = -t.mass[j];
  solver.supply(s.mass.data(), demand.data());
  solver.initialArcs(seed.i, seed.j);
  SimplexOptions options;
  options.stop = stop;
  const auto status = solver.run(makeCpuPricer(cost), options);
  stats.pivots += solver.stats().pivots;
  stats.passes += solver.stats().passes;
  Raw candidate;
  if (status == Solver::OPTIMAL || status == Solver::STALLED)
    solver.forEachFlow([&](int i, int j, double v) {
      candidate.i.push_back(i);
      candidate.j.push_back(j);
      candidate.flow.push_back(v);
    });
  return candidate;
}

template <int D>
void rangePotentials(const Cloud& X, const Cloud& Y, double p, Raw& raw) {
  // Original-unit prices on the selected routes provide row potentials
  // for the final independent check, including a zero dual for identity.
  raw.v.assign(Y.size, 0);
  raw.u.assign(X.size, -std::numeric_limits<double>::infinity());
  Plan arc;
  arc.p = p;
  arc.mass = {1};
  arc.source.resize(1);
  arc.target.resize(1);
  for (std::size_t k = 0; k < raw.flow.size(); ++k) {
    const int i = raw.i[k];
    arc.source[0] = i;
    arc.target[0] = raw.j[k];
    const double price = roundedGeometricCost<D>(X, Y, arc, false);
    raw.u[i] = std::max(raw.u[i], -price);
  }
}

template <int D>
bool recoverRangeForest(const Cloud& source, const Side& s, const Cloud& target, const Side& t, double p, bool integer,
                        bool transposed, Raw& raw, Stats& stats, const std::atomic<bool>* stop,
                        bool* resolved = nullptr) {
  const auto x = gather<D>(source, s.index), y = gather<D>(target, t.index);
  const Cloud& adjusted = transposed ? source : target;
  const auto unscaled = [&](int k) { return adjusted.masses ? adjusted.masses[k] : 1. / (double)adjusted.size; };
  Raw candidate;
  SmallPowerDual dual;
  auto rows = raw.i, cols = raw.j;
  // Preserve the warm simplex tree, including its degenerate basic
  // arcs. An optimal assignment can need many zero-flow basis edges.
  for (const auto& [i, j] : raw.zero_basis) {
    rows.push_back(i);
    cols.push_back(j);
  }
  if (!rangeTransportForest(
          x, (int)s.index.size(), y, (int)t.index.size(), D, p,
          [&](int i) { return !integer && transposed ? unscaled(s.index[i]) : s.mass[i]; },
          [&](int j) { return !integer && !transposed ? unscaled(t.index[j]) : t.mass[j]; }, rows, cols, stats, stop,
          [&](int i, int j) {
            candidate.i.push_back(i);
            candidate.j.push_back(j);
            candidate.flow.push_back(1);  // the forest uniquely determines the shipments below
          },
          resolved ? &dual : nullptr))
    return false;
  const bool feasible = integer ? integerFlowsOnForest(s, t, candidate)
                                : restoreGeometricFlows(candidate, s, t, adjusted, transposed, true);
  if (!feasible) return false;
  if (resolved) {
    *resolved = dual.resolved;
    candidate.u = std::move(dual.source);
    candidate.v = std::move(dual.target);
  } else {
    rangePotentials<D>({x.data(), s.index.size()}, {y.data(), t.index.size()}, p, candidate);
  }
  raw = std::move(candidate);
  return true;
}

// Ill-scaled working costs can make a representable physical coupling
// indistinguishable from routes whose powered prices overflow. Check
// feasible forests in original coordinates before replacing the result.
template <int D>
bool refineRangeSupport(const Cloud& source, const Side& s, const Cloud& target, const Side& t, double p, double unit,
                        bool integer, bool transposed, Raw& raw, Plan& plan, const std::atomic<bool>* stop) {
  const int n = (int)s.index.size(), m = (int)t.index.size();
  if (n == 1 || m == 1) return false;  // the marginal masses fix all shipments
  const auto x = gather<D>(source, s.index), y = gather<D>(target, t.index);
  const Cloud X{x.data(), (std::size_t)n}, Y{y.data(), (std::size_t)m};
  const Cloud& adjusted = transposed ? source : target;
  const auto score = [&](const Raw& candidate) {
    Plan q;
    q.p = p;
    for (std::size_t k = 0; k < candidate.flow.size(); ++k) {
      q.source.push_back(candidate.i[k]);
      q.target.push_back(candidate.j[k]);
      q.mass.push_back(unit * candidate.flow[k]);
    }
    if (p == 2) return roundedDyadicRatio(squaredObjective<D>(X, Y, q), DyadicObjective(1));
    double value = roundedGeometricCost<D>(X, Y, q, false);
    if (value <= std::numeric_limits<double>::min()) value = roundedGeometricCost<D>(X, Y, q, true);
    return value;
  };
  const auto physicalZero = [&](const Raw& candidate) {
    for (std::size_t k = 0; k < candidate.flow.size(); ++k) {
      const double* a = &x[(std::size_t)candidate.i[k] * D];
      if (!std::equal(a, a + D, &y[(std::size_t)candidate.j[k] * D])) return false;
    }
    return true;
  };
  if (physicalZero(raw)) return false;
  double best = score(raw);
  // A plan that the simplex has certified is not left for one that is cheaper within the
  // rounding of the two costs only: the other has no certificate, and above the size of
  // the full check it would stay without one.
  const bool certified = plan.status == Status::optimal;
  const double given = best;
  Raw replacement;
  bool zero = false;
  const auto accept = [&](Raw& candidate) {
    if (candidate.flow.empty()) return false;
    const bool feasible = integer ? integerFlowsOnForest(s, t, candidate)
                                  : restoreGeometricFlows(candidate, s, t, adjusted, transposed, true);
    if (!feasible) return false;
    const double value = score(candidate);
    if (value < best || (std::isfinite(value) && !std::isfinite(best)) || (value == 0 && physicalZero(candidate))) {
      best = value;
      zero = value == 0 && physicalZero(candidate);
      replacement = std::move(candidate);
    }
    return true;
  };
  const auto support = [&]() -> const Raw& { return replacement.flow.empty() ? raw : replacement; };
  Options projection;
  projection.potentials = false;
  for (int d = 0; d < D && !zero; ++d) {
    if (stopRequested(stop)) return false;
    std::vector<double> sx(n), ty(m);
    for (int i = 0; i < n; ++i) sx[i] = x[(std::size_t)i * D + d];
    for (int j = 0; j < m; ++j) ty[j] = y[(std::size_t)j * D + d];
    Raw candidate;
    try {
      if (integer)
        runLine<std::int64_t>(sx, s, ty, t, projection, candidate, plan, adjusted, transposed);
      else
        runLine<double>(sx, s, ty, t, projection, candidate, plan, adjusted, transposed);
    } catch (const std::runtime_error&) {
      // A projection may require an unrepresentable positive overlap.
      // Keep the existing coupling and try the other supports.
      continue;
    }
    accept(candidate);
  }

  // For a large problem with a finite result, keep the linear-memory
  // projected candidates. A lost finite objective merits a fresh pricing
  // pass at any size. Rows are streamed without storing a cost matrix.
  if (!zero && !stopRequested(stop) && (n <= 1000000 / m || !std::isfinite(best))) {
    struct Arc {
      int i = -1, j = -1;
      long double distance = 0;
    };
    const auto less = [&](const Arc& a, const Arc& b) {
      if (a.i == b.i && a.j == b.j) return false;
      const long double error =
          32 * std::numeric_limits<long double>::epsilon() * (D + std::abs(a.distance) + std::abs(b.distance));
      if (!std::isfinite(error) || std::abs(a.distance - b.distance) > error) return a.distance < b.distance;
      const auto ca = dyadicSquaredCost<D>(&x[(std::size_t)a.i * D], &y[(std::size_t)a.j * D]);
      return ca.compare(dyadicSquaredCost<D>(&x[(std::size_t)b.i * D], &y[(std::size_t)b.j * D])) < 0;
    };
    // A coupling using only these routes must have a representable
    // physical objective, even if none of its rows can choose just its
    // nearest target. Keep the highest available price below that bound.
    const long double total = transposed ? t.total : s.total;
    const long double safe_radius =
        (std::log2((long double)std::numeric_limits<double>::max()) - std::log2(total) - 1) / p;
    Arc affordable;
    std::vector<Arc> left(n), right(m);
    for (int i = 0; i < n; ++i) {
      if (stopRequested(stop)) return false;
      for (int j = 0; j < m; ++j) {
        const Arc arc{i, j, transportLogRadius(&x[(std::size_t)i * D], &y[(std::size_t)j * D], D)};
        if (arc.distance <= safe_radius && (affordable.i < 0 || less(affordable, arc))) affordable = arc;
        if (left[i].i < 0 || less(arc, left[i])) left[i] = arc;
        if (right[j].i < 0 || less(arc, right[j])) right[j] = arc;
      }
    }
    // A feasible plan entirely on row minima (or on column minima)
    // attains the corresponding lower bound without a simplex pass.
    const auto nearest = [&](const auto& arcs, const Side& side) {
      Raw candidate;
      for (const Arc& edge : arcs) {
        candidate.i.push_back(edge.i);
        candidate.j.push_back(edge.j);
      }
      candidate.flow = side.mass;
      return accept(candidate);
    };
    if (!nearest(left, s) && !nearest(right, t)) {
      // The largest nearest distance is a lower bound on the largest
      // distance of any feasible coupling, even if a projection forced
      // a costly crossing. Start with that lower scale.
      const Arc lower = std::max(*std::max_element(left.begin(), left.end(), less),
                                 *std::max_element(right.begin(), right.end(), less), less);
      const auto refine = [&](const Arc& reference) {
        RelativePowerCost cost(x, y, D, p, reference.i, reference.j);
        Raw candidate = priceRelativeSupport(cost, s, t, support(), plan.stats, stop);
        accept(candidate);
      };
      refine(lower);
      if (!std::isfinite(best) && affordable.i >= 0 && less(lower, affordable) && !stopRequested(stop))
        refine(affordable);
      // A cheaper forest can lower the active price scale again. Reprice
      // only on a strict decrease, with a bounded number of extra passes.
      Arc previous;
      for (int pass = 0; pass < 3 && !zero && !stopRequested(stop); ++pass) {
        Arc highest = lower;
        const auto& seed = support();
        for (std::size_t k = 0; k < seed.flow.size(); ++k) {
          const int i = seed.i[k], j = seed.j[k];
          Arc arc{i, j, transportLogRadius(&x[(std::size_t)i * D], &y[(std::size_t)j * D], D)};
          if (less(highest, arc)) highest = arc;
        }
        if (!less(lower, highest) || (previous.i >= 0 && !less(highest, previous))) break;
        previous = highest;
        refine(highest);
      }
    }
  }
  if (replacement.flow.empty()) return false;
  if (certified && !zero && std::isfinite(given) && best >= given - 1e-12 * given) return false;
  raw = std::move(replacement);
  rangePotentials<D>(X, Y, p, raw);
  plan.status = Status::stalled;
  return true;
}

/// completePotentials() on two clouds that fill grids (p = 2): each
/// value is recomputed exactly on the pair the transform picked.
template <int D>
bool gridPotentials(const Cloud& S, const Cloud& T, const Lattice<D>& A, const Lattice<D>& B, const Side& s,
                    const Side& t, Plan& plan) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  const auto cost = [&](std::int64_t i, std::int64_t j) {
    double c = 0;
    for (int d = 0; d < D; ++d) {
      const double e = S.points[(std::size_t)i * D + d] - T.points[(std::size_t)j * D + d];
      c += e * e;
    }
    return c;
  };
  std::vector<double> h, out;
  std::vector<std::int64_t> arg;
  // Sources of zero mass, against the targets that carry mass
  if (s.index.size() < S.size) {
    std::vector<char> live(T.size, 0);
    for (int j : t.index) live[j] = 1;
    h.assign(B.volume(), inf);
    for (std::size_t b = 0; b < B.volume(); ++b)
      if (live[B.point[b]]) h[b] = -plan.potential_target[B.point[b]];
    separableTransform<D>(B, h, A, out, arg);
    if (std::find(arg.begin(), arg.end(), -1) != arg.end()) return false;
    std::vector<char> seen(S.size, 0);
    for (int i : s.index) seen[i] = 1;
    DEBLAIS_OMP(parallel for schedule(static) if (A.volume() >= 100000))
    for (long long a = 0; a < (long long)A.volume(); ++a) {
      const std::int64_t i = A.point[a];
      if (seen[i]) continue;
      const std::int64_t j = B.point[arg[a]];
      plan.potential_source[i] = cost(i, j) - plan.potential_target[j];
    }
  }
  // Targets of zero mass, against all the sources
  if (t.index.size() < T.size) {
    h.assign(A.volume(), 0.0);
    for (std::size_t a = 0; a < A.volume(); ++a) h[a] = -plan.potential_source[A.point[a]];
    separableTransform<D>(A, h, B, out, arg);
    if (std::find(arg.begin(), arg.end(), -1) != arg.end()) return false;
    std::vector<char> seen(T.size, 0);
    for (int j : t.index) seen[j] = 1;
    DEBLAIS_OMP(parallel for schedule(static) if (B.volume() >= 100000))
    for (long long b = 0; b < (long long)B.volume(); ++b) {
      const std::int64_t j = B.point[b];
      if (seen[j]) continue;
      const std::int64_t i = A.point[arg[b]];
      plan.potential_target[j] = cost(i, j) - plan.potential_source[i];
    }
  }
  return true;
}

/// The pairs of points from which completePotentials() prices the points of zero mass by boxes
/// (forest::transform), whose bounds skip the far ones, instead of one by one. The values are the
/// same. MEASURE: 30 000 points a side in the unit cube, four threads, a solve whose points are
/// half, 90% and 99% without mass: 1.10, 0.84 and 0.73 s down to 0.39, 0.10 and 0.036 s in the
/// plane, 3.0, 1.7 and 1.4 s down to 1.7, 0.38 and 0.26 s in dimension 5.
inline double transform_pairs = 1e6;

/// Potentials of the points of zero mass, which the solvers do not see:
/// the largest values that keep the dual feasible (c-transforms). The
/// sources come first, against the targets that carry mass; the targets
/// are then completed against all the sources, so that the pairs of two
/// points of zero mass are feasible too.
template <int D>
void completePotentials(const Cloud& S, const Cloud& T, const Side& s, const Side& t, Plan& plan) {
  const double p = plan.p;
  if (s.index.size() == S.size && t.index.size() == T.size) return;
  // On two grids the squared cost is separable: the same c-transforms in
  // O(D (N1 + N2)) (detail/grid.hpp), when that beats the direct loops.
  const double direct =
      (double)(S.size - s.index.size()) * (double)t.index.size() + (double)(T.size - t.index.size()) * (double)S.size;
  if (p == 2 && direct > 64.0 * D * (double)(S.size + T.size))
    if (const auto A = findLattice<D>(S)) {
      if (const auto B = findLattice<D>(T)) {
        if (gridPotentials<D>(S, T, *A, *B, s, t, plan)) return;
      }
    }
  const auto fill = [p](const Cloud& A, const Side& a, std::vector<double>& fa, const Cloud& B,
                        const std::vector<int>& others, const std::vector<double>& fb) {
    if (a.index.size() == A.size) return;
    std::vector<char> seen(A.size, 0);
    for (int i : a.index) seen[i] = 1;
    const int n = (int)A.size, m = (int)others.size();
    if ((double)(n - (int)a.index.size()) * m > transform_pairs) {
      // Many pairs: the c-transform by boxes of the other side skips the far ones.
      std::vector<int> zero;
      for (int i = 0; i < n; ++i)
        if (!seen[i]) zero.push_back(i);
      std::vector<double> x(zero.size() * D), y((std::size_t)m * D), g(m), out(zero.size());
      for (std::size_t k = 0; k < zero.size(); ++k)
        std::copy_n(A.points + (std::size_t)zero[k] * D, D, x.data() + k * D);
      for (int k = 0; k < m; ++k) {
        std::copy_n(B.points + (std::size_t)others[k] * D, D, y.data() + (std::size_t)k * D);
        g[k] = fb[others[k]];
      }
      forest::transform((int)zero.size(), x.data(), m, y.data(), g.data(), D, p, out.data());
      for (std::size_t k = 0; k < zero.size(); ++k) fa[zero[k]] = out[k];
      return;
    }
    DEBLAIS_OMP(parallel for schedule(dynamic, 16))
    for (int i = 0; i < n; ++i) {
      if (seen[i]) continue;
      double best = std::numeric_limits<double>::infinity();
      for (int k = 0; k < m; ++k) {
        const int j = others[k];
        const double c = geometricCost<D>(A.points + (std::size_t)i * D, B.points + (std::size_t)j * D, p);
        best = std::min(best, c - fb[j]);
      }
      fa[i] = best;
    }
  };
  fill(S, s, plan.potential_source, T, t.index, plan.potential_target);
  std::vector<int> all(S.size);
  std::iota(all.begin(), all.end(), 0);
  fill(T, t, plan.potential_target, S, all, plan.potential_source);
}

/// All the masses of the cloud are equal (no masses: uniform).
inline bool uniformMasses(const Cloud& c) {
  if (!c.masses) return true;
  for (std::size_t i = 1; i < c.size; ++i)
    if (c.masses[i] != c.masses[0]) return false;
  return true;
}

/// The dimension of a cloud at the scale of the 24 nearest neighbours in a strided sample of
/// 2048 of its points: the estimate of Levina and Bickel, averaged over the sample as MacKay and
/// Ghahramani do. D for a smaller cloud.
template <int D>
double intrinsicDimension(const Cloud& c) {
  constexpr std::size_t sample = 2048;
  constexpr int K = 24;
  const std::size_t k = std::min(sample, c.size);
  if (k <= (std::size_t)K) return D;
  std::vector<double> p(k * D);
  for (std::size_t a = 0; a < k; ++a)
    for (int d = 0; d < D; ++d) p[a * D + d] = c.points[(a * c.size / k) * D + d];
  double sum = 0;
  DEBLAIS_OMP(parallel reduction(+ : sum))
  {
    std::vector<double> e2(k);
    DEBLAIS_OMP(for schedule(static))
    for (long long a = 0; a < (long long)k; ++a) {
      for (std::size_t b = 0; b < k; ++b) {
        double v = 0;
        for (int d = 0; d < D; ++d) {
          const double e = p[a * D + d] - p[b * D + d];
          v += e * e;
        }
        e2[b] = std::max(v, 1e-300);
      }
      e2[a] = std::numeric_limits<double>::infinity();
      std::nth_element(e2.begin(), e2.begin() + (K - 1), e2.end());
      const double far = std::log(e2[K - 1]);
      double logs = 0;
      for (int j = 0; j < K - 1; ++j) logs += far - std::log(e2[j]);
      sum += 0.5 * logs / (K - 1);
    }
  }
  return sum > 0 ? (double)(K - 2) / (K - 1) * (double)k / sum : D;
}

/// Whether the automatic mode solves with the simplex alone two clouds spread out in a
/// dimension higher than the multiscale start coarsens well, see AutoThresholds::spread_dimension.
template <int D>
bool spreadSimplex(const Cloud& source, const Cloud& target, const Options& options) {
  if constexpr (D < 6) {
    return false;
  } else {
    if (options.method != Method::automatic || options.transported_mass || options.unbalanced || options.p != 2 ||
        !source.points || !target.points)
      return false;
    if (recipe(D, source.size, target.size, options).method != Method::decomposition) return false;
    const bool assignment = source.size == target.size && uniformMasses(source) && uniformMasses(target);
    if (std::max(source.size, target.size) >
        (assignment ? AutoThresholds::spread_assignment : AutoThresholds::spread_simplex))
      return false;
    return intrinsicDimension<D>(source) >= AutoThresholds::spread_dimension &&
           intrinsicDimension<D>(target) >= AutoThresholds::spread_dimension;
  }
}

/// Geometric mean of the distance to the nearest neighbour inside a
/// strided sample of k points of the cloud: small for a concentrated
/// cloud. The same k for both clouds makes them comparable.
template <int D>
double sampleSpacing(const Cloud& c, std::size_t k) {
  k = std::min(k, c.size);
  std::vector<double> p(k * D);
  for (std::size_t a = 0; a < k; ++a)
    for (int d = 0; d < D; ++d) p[a * D + d] = c.points[(a * c.size / k) * D + d];
  double sum = 0;
  DEBLAIS_OMP(parallel for schedule(static) reduction(+ : sum))
  for (long long a = 0; a < (long long)k; ++a) {
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t b = 0; b < k; ++b) {
      if (b == (std::size_t)a) continue;
      double e2 = 0;
      for (int d = 0; d < D; ++d) {
        const double e = p[a * D + d] - p[b * D + d];
        e2 += e * e;
      }
      best = std::min(best, e2);
    }
    sum += 0.5 * std::log(std::max(best, 1e-300));
  }
  return std::exp(sum / (double)k);
}

/// Whether solve() runs on the swapped problem (see Orientation).
template <int D>
bool swapClouds(const Cloud& source, const Cloud& target, const Options& options) {
  if (source.size >= (std::size_t{1} << 29) || target.size >= (std::size_t{1} << 29)) return false;
  if (options.orientation != Orientation::automatic) return options.orientation == Orientation::swapped;
  if (D < 2 || !options.auction || source.size != target.size || source.size < AutoThresholds::orientation ||
      !source.points || !target.points || !uniformMasses(source) || !uniformMasses(target))
    return false;
  const Method m = recipe(D, source.size, target.size, options).method;
  if (m != Method::multiscale && m != Method::decomposition) return false;
  return sampleSpacing<D>(source, 2048) < AutoThresholds::orientation_ratio * sampleSpacing<D>(target, 2048);
}

/// solve() on the problem as given, whatever Options::orientation.
template <int D>
Plan solveAsGiven(const Cloud& source, const Cloud& target, const Options& options, const std::atomic<bool>* stop,
                  bool lossless_shifts = false, bool transposed = false);

template <int D>
Plan solveOriented(const Cloud& source, const Cloud& target, const Options& options, const std::atomic<bool>* stop) {
  if (!swapClouds<D>(source, target, options)) return solveAsGiven<D>(source, target, options, stop);
  // Balance in the caller's source units before solving the transpose.
  Options transposed = options;
  std::swap(transposed.unbalanced, transposed.unbalanced_target);
  if (!transposed.unbalanced) std::swap(transposed.unbalanced, transposed.unbalanced_target);
  Plan plan = solveAsGiven<D>(target, source, transposed, stop, false, true);
  std::swap(plan.source, plan.target);
  std::swap(plan.potential_source, plan.potential_target);
  const std::size_t m = plan.mass.size();
  std::vector<std::size_t> order(m);
  std::iota(order.begin(), order.end(), (std::size_t)0);
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return plan.source[a] != plan.source[b] ? plan.source[a] < plan.source[b] : plan.target[a] < plan.target[b];
  });
  std::vector<std::int32_t> si(m), ti(m);
  std::vector<double> mass(m);
  for (std::size_t k = 0; k < m; ++k)
    si[k] = plan.source[order[k]], ti[k] = plan.target[order[k]], mass[k] = plan.mass[order[k]];
  plan.source = std::move(si);
  plan.target = std::move(ti);
  plan.mass = std::move(mass);
  plan.stats.swapped = true;
  return plan;
}

#ifdef _OPENMP
// Count the active atoms, as readSide does. Invalid inputs are handled by the ordinary solve.
inline std::size_t uniformSupport(const Cloud& c) {
  if (!c.points || c.size >= (std::size_t{1} << 29)) return 0;
  if (!c.masses) return c.size;
  double mass = 0;
  std::size_t count = 0;
  for (std::size_t i = 0; i < c.size; ++i) {
    const double m = c.masses[i];
    if (m == 0) continue;
    if (!(m > 0) || !std::isfinite(m) || (count && m != mass)) return 0;
    mass = m;
    ++count;
  }
  return count;
}

template <int D>
bool auctionRaceApplies(const Cloud& s, const Cloud& t, const Options& o) {
  // A partial plan chooses its atoms: it has no assignment to auction.
  if (o.transported_mass || o.unbalanced) return false;
  const auto n = uniformSupport(s);
  const MultiscaleOptions mo;
  if (n < static_cast<std::size_t>(mo.auc_local) || n != uniformSupport(t)) return false;
  const Recipe r = recipe(D, n, n, o);
  return r.method == Method::decomposition && n > static_cast<std::size_t>(r.min_size);
}

template <class Run>
Plan raceAuction(const Run& run, const Options& options, int budget) {
  std::atomic<bool> stop{false};
  std::optional<Plan> plans[2];
  std::exception_ptr errors[2];
  int winner = -1;
  // OpenMP partitions its places between the two teams when binding is enabled.
#pragma omp parallel num_threads(2) proc_bind(spread)
  {
    if (omp_get_num_threads() == 2) {
      const int branch = omp_get_thread_num();
      const ThreadScope threads((budget + branch) / 2);
      omp_set_max_active_levels(std::max(omp_get_max_active_levels(), omp_get_active_level() + 1));
      Options o = options;
      o.auction = branch == 1;
      o.threads = maxThreads();
      try {
        plans[branch] = run(o, &stop);
        if (plans[branch]->status == Status::optimal && !stop.exchange(true)) winner = branch;
      } catch (...) {
        errors[branch] = std::current_exception();
      }
    }
  }
  if (winner < 0) {
    // A stalled plan is usable after both attempts have finished.
    if (plans[1])
      winner = 1;
    else if (plans[0])
      winner = 0;
    else if (errors[1])
      std::rethrow_exception(errors[1]);
    else
      return run(options, nullptr);  // runtime serialized the outer region
  }
  Plan plan = std::move(*plans[winner]);
  plan.stats.auction_won = winner == 1;
  plan.stats.threads = budget;
  return plan;
}
#endif

}  // namespace detail

namespace detail {
// Unbalanced transport with a Kullback-Leibler or quadratic penalty: detail/smooth_penalty.hpp.
template <int D>
Plan solveSmoothPenalty(const Cloud& source, const Cloud& target, const Options& options);
}  // namespace detail

/**
 * @brief Solves the optimal transport problem between two weighted point
 *        clouds for the cost @f$|x - y|^p@f$ (Options::p, 2 by default).
 *
 * Without Options::transported_mass, masses must have equal totals up to
 * Options::mass_tolerance. With it, masses are nonnegative capacities and
 * the prescribed amount is transported without normalizing either side.
 * Partial mode uses the matrix-free simplex and requires finite unit costs
 * within the matrix solver's range. With Options::unbalanced, the masses are
 * not normalized either, and the plan pays a total variation penalty for
 * the mass it leaves. A cloud without masses carries the uniform
 * probability measure. Points of zero mass are accepted: they take no part
 * in the plan and still receive a potential.
 *
 * @tparam D      Dimension of the points, at least 1.
 * @param source  Source cloud (points @f$x_i@f$, masses @f$a_i@f$).
 * @param target  Target cloud (points @f$y_j@f$, masses @f$b_j@f$).
 * @param options Options of the solve. The default is the automatic mode.
 * @return The optimal plan, its cost and its potentials.
 * @throws std::invalid_argument if a cloud is empty, a coordinate or a mass
 *         is not finite, a mass is negative, the total masses differ,
 *         Options::p is not positive, or the options do not apply to the
 *         problem.
 * @throws std::overflow_error if the transport objective exceeds the double range.
 * @throws std::underflow_error if a positive objective rounds to zero.
 *
 * @par Example
 * @code{.cpp}
 * std::vector<double> x = ..., y = ...;  // interleaved coordinates, dimension 3
 * deblais::Plan plan = deblais::solve<3>({x.data(), x.size() / 3}, {y.data(), y.size() / 3});
 * @endcode
 */
template <int D>
Plan solve(const Cloud& source, const Cloud& target, const Options& options = Options()) {
  static_assert(D >= 1, "the dimension must be positive");
  const auto t0 = detail::Clock::now();
  const detail::ThreadScope scope(options.threads);
  if (options.unbalanced_target && !options.unbalanced)
    throw std::invalid_argument("deblais: unbalanced_target needs unbalanced, the penalty of the sources");
  if (options.unbalanced && options.penalty != Penalty::total_variation)
    return detail::solveSmoothPenalty<D>(source, target, options);
  detail::refuseStart(options);
  auto run = [&](const Options& o, const std::atomic<bool>* stop) {
    return detail::solveOriented<D>(source, target, o, stop);
  };
  Options chosen = options;
  if (detail::spreadSimplex<D>(source, target, options)) chosen.method = Method::simplex;
  Plan plan;
#ifdef _OPENMP
  const int budget = std::min(detail::maxThreads(), omp_get_thread_limit());
  if (chosen.race_auction && chosen.auction && budget >= 2 && !omp_in_parallel() &&
      detail::auctionRaceApplies<D>(source, target, chosen)) {
    plan = detail::raceAuction(run, chosen, budget);
  } else
#endif
    plan = run(chosen, nullptr);
  plan.stats.seconds = detail::seconds(t0);
  return plan;
}

template <int D>
Plan detail::solveAsGiven(const Cloud& source, const Cloud& target, const Options& options,
                          const std::atomic<bool>* stop, bool lossless_shifts, bool transposed) {
  const auto t0 = detail::Clock::now();
  if (!(options.p > 0) || !std::isfinite(options.p))
    throw std::invalid_argument("deblais: the exponent p of the cost must be positive and finite");

  if (options.transported_mass || options.unbalanced) {
    // The sizes of the problem that is solved: atoms without capacity leave it.
    const std::size_t atoms = detail::partialAtoms(source), others = detail::partialAtoms(target);
    const bool kept = atoms && others;
    const auto r = recipe(D, kept ? atoms : source.size, kept ? others : target.size, options);
    Options partial = options;
    partial.method = r.method;
    partial.min_size = r.min_size;
    partial.cell = r.cell;
    partial.sweeps = r.sweeps;
    return detail::solvePartialGeometric<D>(source, target, partial, stop);
  }

  detail::Side s = detail::readSide<D>(source, "source");
  detail::Side t = detail::readSide<D>(target, "target");
  const Recipe r = recipe(D, s.mass.size(), t.mass.size(), options);
  if (r.method == Method::line && D != 1)
    throw std::invalid_argument("deblais: Method::line needs points of dimension 1");
  if (r.method == Method::line && options.p < 1)
    throw std::invalid_argument("deblais: Method::line needs p >= 1 (a convex cost)");

  Plan plan;
  plan.method = r.method;
  plan.p = options.p;
  plan.stats.threads = detail::maxThreads();

  // Flows: 64 bit integers on the line (sums only), 32 bit in the simplex
  // (a quarter of the range is kept for the pivots).
  const bool line = r.method == Method::line;
  const double limit = line ? 9007199254740992.0 : (double)(std::numeric_limits<std::int32_t>::max() / 4);
  bool integer = false;
  const double unit =
      detail::balance(transposed ? t : s, transposed ? s : t, options.flows, options.mass_tolerance, limit, integer);
  plan.stats.integer_flows = integer;

  detail::Raw raw;
  int coordinate_exponent = 0;
  bool range_refined = false;
  std::vector<double> shift_s, shift_t;  // centres of mass, see below
  const bool small_power = detail::smallPower(options.p);
  bool attempted_range_forest = false, small_basis_resolved = true;
  const auto recover_range = [&]() {
    if (line || attempted_range_forest || detail::stopRequested(stop)) return false;
    attempted_range_forest = true;
    if (!detail::recoverRangeForest<D>(source, s, target, t, options.p, integer, transposed, raw, plan.stats, stop,
                                       small_power ? &small_basis_resolved : nullptr))
      return false;
    shift_s.clear();
    shift_t.clear();
    range_refined = true;
    plan.status = Status::stalled;
    return true;
  };
  if (line) {
    const std::vector<double> x = detail::gather<D>(source, s.index), y = detail::gather<D>(target, t.index);
    if (integer)
      detail::runLine<std::int64_t>(x, s, y, t, options, raw, plan, transposed ? source : target, transposed);
    else
      detail::runLine<double>(x, s, y, t, options, raw, plan, transposed ? source : target, transposed);
  } else {
    const auto t1 = detail::Clock::now();
    // Each cloud is translated to its centre of mass. For the squared
    // Euclidean cost a translation does not change the optimal plan, only
    // the cost (by a constant) and the potentials (by affine terms), but
    // the multiscale start and the decomposition work on the common
    // bounding box: two clouds far apart would share none of its cells.
    // Other costs only allow the same translation of both clouds.
    shift_s = detail::centreOfMass<D>(source, s);
    shift_t = options.p == 2 ? detail::centreOfMass<D>(target, t) : shift_s;
    // A common shift has no effect on any distance. Subtracting a distant
    // centroid from both sides can merge distinct coordinates near zero.
    for (int d = 0; d < D; ++d)
      if (shift_s[d] == shift_t[d]) shift_s[d] = shift_t[d] = 0;
    if (lossless_shifts) {
      for (int d = 0; d < D; ++d) {
        if (!detail::shiftError<D>(source, s, d, shift_s[d]) && !detail::shiftError<D>(target, t, d, shift_t[d]))
          continue;
        const double delta = shift_t[d] - shift_s[d];
        shift_s[d] = shift_t[d] = 0;
        if (!detail::shiftError<D>(target, t, d, delta))
          shift_t[d] = delta;
        else if (!detail::shiftError<D>(source, s, d, -delta))
          shift_s[d] = -delta;
      }
    }
    const auto scale =
        detail::prepareSimplexGeometry<D>(source, target, s, t, shift_s.data(), shift_t.data(), options.p);
    coordinate_exponent = scale.exponent;
    const auto x = detail::scaledCoordinates<D>(source, s, shift_s.data(), scale);
    const auto y = detail::scaledCoordinates<D>(target, t, shift_t.data(), scale);
    const double offset =
        options.p == 2 ? detail::centeringOffset<D>(x, s.mass, y, t.mass, shift_s.data(), shift_t.data(), scale) : 0.;
    plan.stats.seconds_start = detail::seconds(t1);
    bool feasible;
    if (!integer) {
      feasible = detail::runSimplexFor<D, double>(x, s.mass, y, t.mass, r, options, raw, plan, stop, nullptr, offset);
    } else {
      const bool perturb = options.flows == Flows::automatic && !(s.uniform && t.uniform);
      feasible = perturb && detail::runPerturbed<D>(x, s, y, t, r, options, raw, plan, offset);
      if (!feasible) {
        raw = detail::Raw();
        feasible =
            detail::runSimplexFor<D, std::int32_t>(x, s.mass, y, t.mass, r, options, raw, plan, stop, nullptr, offset);
      }
    }
    if (!feasible && !recover_range())
      throw std::runtime_error("deblais: the simplex did not reach a feasible plan, please report this problem");
    const Cloud& original_target = transposed ? source : target;
    const auto unit_cost = [&](int i, int j) {
      double d2 = 0;
      for (int d = 0; d < D; ++d) {
        const double gap = x[(std::size_t)i * D + d] - y[(std::size_t)j * D + d];
        d2 += gap * gap;
      }
      return detail::forest::power(d2, options.p);
    };
    if (!range_refined && !integer &&
        !detail::restoreGeometricFlows(raw, s, t, original_target, transposed, false,
                                       detail::sensitivePower(options.p)
                                           ? std::function<double(int, int)>()
                                           : std::function<double(int, int)>(unit_cost))) {
      try {
        detail::recoverGeometricMasses<D>(x, s, y, t, r, options, raw, plan, stop, original_target, transposed, offset);
      } catch (const std::underflow_error&) {
        throw;  // preserve a diagnosed unrepresentable physical shipment
      } catch (const std::runtime_error&) {
        if (!recover_range()) throw;
      }
    }
    if (!range_refined && small_power && !detail::stopRequested(stop)) {
      // The ordinary simplex can lose every price difference near one.
      // Price its feasible forest in the original coordinates and units.
      if (!recover_range()) {
        // A working dual for the centered prices has no physical units.
        raw.u.assign(s.mass.size(), 0);
        raw.v.assign(t.mass.size(), 0);
        range_refined = true;
        small_basis_resolved = false;
      }
    }
    if (!range_refined && coordinate_exponent)
      detail::unscaleGeometricDual(raw, plan.stats, coordinate_exponent, scale.divisor, options.p);
    if (!range_refined && !lossless_shifts && options.p == 2 &&
        (raw.tightened_pricing || raw.mean_transport_cost == 0 || plan.status == Status::stalled)) {
      long double displacement = 0;
      for (int d = 0; d < D; ++d)
        displacement +=
            detail::shiftError<D>(source, s, d, shift_s[d]) + detail::shiftError<D>(target, t, d, shift_t[d]);
      // An error e in displacement changes a mean squared distance m by
      // at most 2 e sqrt(m) + e^2. Retry once when it affects the solve.
      if (displacement >
          1e-10L * scale.divisor * std::ldexp((long double)std::sqrt(raw.mean_transport_cost), coordinate_exponent))
        return detail::solveAsGiven<D>(source, target, options, stop, true, transposed);
    }
    // On a line under a convex power the sorted coupling is optimal, and its dual is checked:
    // a simplex the user asked for that stopped takes it with its dual (115,134 points under
    // p = 3 stopped at the optimal cost, on violations of 3.8e-17 that no pivot could take).
    if constexpr (D == 1) {
      if (!range_refined && !coordinate_exponent && plan.status == Status::stalled && options.p >= 1 &&
          !detail::sensitivePower(options.p) && !detail::stopRequested(stop)) {
        Options verify = options;
        verify.potentials = true;
        detail::Raw ordered;
        Plan checked;
        const auto sx = detail::gather<1>(source, s.index), ty = detail::gather<1>(target, t.index);
        try {
          if (integer)
            detail::runLine<std::int64_t>(sx, s, ty, t, verify, ordered, checked, original_target, transposed);
          else
            detail::runLine<double>(sx, s, ty, t, verify, ordered, checked, original_target, transposed);
        } catch (const std::runtime_error&) {
          checked.status = Status::stalled;  // a shipment that a double cannot hold: the simplex stands
        }
        if (checked.status == Status::optimal && !detail::stopRequested(stop)) {
          raw = std::move(ordered);
          shift_s.clear();
          shift_t.clear();
          plan.status = Status::optimal;
          plan.stats.max_violation = checked.stats.max_violation;
        }
      }
    }
    if (!range_refined &&
        (coordinate_exponent || detail::sensitivePower(options.p) || raw.tightened_pricing ||
         plan.status == Status::stalled) &&
        detail::refineRangeSupport<D>(source, s, target, t, options.p, unit, integer, transposed, raw, plan, stop)) {
      shift_s.clear();
      shift_t.clear();
      range_refined = true;
    }
  }

  // Back to the indices and to the mass units of the caller, sorted by source then target
  const auto publish = [&](const auto& account) {
    const std::size_t m = raw.flow.size();
    std::vector<std::size_t> order(m);
    std::iota(order.begin(), order.end(), (std::size_t)0);
    std::sort(order.begin(), order.end(), [&](std::size_t p, std::size_t q) {
      const int ip = s.index[raw.i[p]], iq = s.index[raw.i[q]];
      return ip != iq ? ip < iq : t.index[raw.j[p]] < t.index[raw.j[q]];
    });
    plan.source.resize(m);
    plan.target.resize(m);
    plan.mass.resize(m);
    for (std::size_t k = 0; k < m; ++k) {
      const int i = s.index[raw.i[order[k]]], j = t.index[raw.j[order[k]]];
      plan.source[k] = i;
      plan.target[k] = j;
      plan.mass[k] = raw.flow[order[k]] * unit;
      if (plan.mass[k] != 0) account(i, j, plan.mass[k]);
    }
  };
  long double cost = 0;
  detail::QuadraticSum quadratic;
  // A large power can magnify a lost distance bit on an unused route
  // as well. Verify the original prices before accepting the basis.
  const bool sensitive_power = detail::sensitivePower(options.p);
  bool check_price_range = sensitive_power || coordinate_exponent != 0 || range_refined;
  bool positive_underflow = false, scaled_objective = false;
  publish([&](int i, int j, double weight) {
    const double* x = source.points + (std::size_t)i * D;
    const double* y = target.points + (std::size_t)j * D;
    if (options.p == 2) {
      const long double price = detail::addQuadraticShipment<D>(quadratic, x, y, weight);
      if (price > std::numeric_limits<double>::max() ||
          (price < std::numeric_limits<double>::min() && !std::equal(x, x + D, y)) ||
          (price > 0 && price * weight == 0))
        check_price_range = true;
      return;
    }
    if (sensitive_power) {
      // Accumulate the change from unit cost separately on near-unit
      // routes before rounding the total of all weighted shipments.
      if (!std::equal(x, x + D, y)) scaled_objective = true;
      return;
    }
    long double shipment;
    const double c = detail::geometricCost<D>(x, y, options.p);
    if (c == 0 && std::equal(x, x + D, y)) return;
    if (!(c >= std::numeric_limits<double>::min() && std::isfinite(c))) {
      // A rounded unit price can be zero or infinite even when the
      // shipment makes a representable contribution to the objective.
      if constexpr (std::numeric_limits<long double>::max_exponent == std::numeric_limits<double>::max_exponent)
        scaled_objective = true;
      shipment = weight * detail::certificateCost<D>(x, y, options.p);
      check_price_range = true;
    } else {
      shipment = (long double)weight * c;
    }
    if (shipment == 0 && !std::equal(x, x + D, y)) {
      positive_underflow = true;
      check_price_range = true;
    }
    cost += shipment;
  });
  // A unit price can overflow the working type before a small mass
  // brings its shipment back into range. Combine their binary exponents
  // before deciding whether the total objective is representable.
  const bool recover_objective = scaled_objective || !std::isfinite(cost);
  const bool exact_square = options.p == 2;
  const bool physical_power = options.p != 2 && !sensitive_power;
  if (exact_square) {
    cost = detail::roundedQuadraticCost<D>(source, target, plan, quadratic);
    if (cost == 0 && (quadratic.high > 0 || quadratic.unsafe)) {
      for (std::size_t k = 0; k < plan.size(); ++k) {
        const auto* x = source.points + std::size_t(plan.source[k]) * D;
        if (plan.mass[k] > 0 && !std::equal(x, x + D, target.points + std::size_t(plan.target[k]) * D)) {
          positive_underflow = true;
          break;
        }
      }
    }
  } else if (physical_power) {
    const double physical = detail::roundedGeometricCost<D>(source, target, plan, false);
    if (physical == 0 && cost > 0) positive_underflow = true;
    cost = physical;
  } else if (recover_objective) {
    cost = detail::roundedGeometricCost<D>(source, target, plan, false);
    if (cost == 0) positive_underflow = true;
  }
  if ((!std::isfinite(cost) || cost > std::numeric_limits<double>::max()) && recover_range()) {
    // The total can overflow even with individually representable prices.
    // Retry from the original marginal cuts before rejecting that total.
    publish([](int, int, double) {});
    check_price_range = true;
    cost = options.p == 2 ? detail::roundedDyadicRatio(detail::squaredObjective<D>(source, target, plan),
                                                       detail::DyadicObjective(1))
                          : detail::roundedGeometricCost<D>(source, target, plan, false);
    positive_underflow = false;
    for (std::size_t k = 0; cost == 0 && k < plan.size(); ++k) {
      const auto* x = source.points + (std::size_t)plan.source[k] * D;
      if (!std::equal(x, x + D, target.points + (std::size_t)plan.target[k] * D)) {
        positive_underflow = true;
        break;
      }
    }
  }
  if (!std::isfinite(cost) || cost > std::numeric_limits<double>::max())
    throw std::overflow_error("deblais: geometric transport cost exceeds the double range");
  plan.cost = (double)cost;
  const bool subnormal_total = cost <= std::numeric_limits<double>::min();
  if (!physical_power && !exact_square && (positive_underflow || (subnormal_total && cost > 0)))
    plan.cost = detail::roundedGeometricCost<D>(source, target, plan, subnormal_total);
  if ((cost > 0 || positive_underflow) && plan.cost == 0)
    throw std::underflow_error("deblais: positive geometric transport cost rounds to zero in double");
  if (check_price_range) {
    plan.status = Status::stalled;
    // The internal prices may have hidden a residual. Leave it unbounded
    // unless the original prices and the final dual are checked below.
    plan.stats.max_violation = std::numeric_limits<double>::infinity();
  }

  // A singleton has one forced route. Its measured price gives its
  // dual even if the internal distance initially rounded to one.
  if (sensitive_power && source.size == 1 && target.size == 1 && plan.size() == 1) {
    const double price = (double)(cost / plan.mass[0]);
    if (std::isfinite(price)) {
      raw.u.assign(1, 0);
      raw.v.assign(1, price);
    }
  }
  if (!raw.u.empty()) {
    plan.potential_source.assign(source.size, 0.0);
    plan.potential_target.assign(target.size, 0.0);
    for (std::size_t k = 0; k < s.index.size(); ++k) plan.potential_source[s.index[k]] = -raw.u[k];
    for (std::size_t k = 0; k < t.index.size(); ++k) plan.potential_target[t.index[k]] = raw.v[k];
    if (!shift_s.empty()) {
      // Back from the translated clouds: with x' = x - gs, y' = y - gt and
      // delta = gs - gt, |x - y|^2 = |x' - y'|^2 + 2 <x', delta> - 2 <y', delta> + |delta|^2
      // (delta = 0 when p != 2)
      double delta[D], dd = 0;
      for (int d = 0; d < D; ++d) delta[d] = shift_s[d] - shift_t[d], dd += delta[d] * delta[d];
      for (int i : s.index) {
        double e = dd;
        for (int d = 0; d < D; ++d)
          if (delta[d] != 0) e += 2 * (source.points[(std::size_t)i * D + d] - shift_s[d]) * delta[d];
        plan.potential_source[i] += e;
      }
      for (int j : t.index) {
        double e = 0;
        for (int d = 0; d < D; ++d)
          if (delta[d] != 0) e -= 2 * (target.points[(std::size_t)j * D + d] - shift_t[d]) * delta[d];
        plan.potential_target[j] += e;
      }
    }
    detail::completePotentials<D>(source, target, s, t, plan);
    const auto finite = [](const std::vector<double>& v) {
      return std::all_of(v.begin(), v.end(), [](double value) { return std::isfinite(value); });
    };
    const bool finite_potentials = finite(plan.potential_source) && finite(plan.potential_target);
    if (!finite_potentials || check_price_range || raw.recovered_marginals || raw.tightened_pricing) {
      if (!finite_potentials) {
        // Zero potentials are feasible for every geometric cost.
        std::fill(plan.potential_source.begin(), plan.potential_source.end(), 0);
        std::fill(plan.potential_target.begin(), plan.potential_target.end(), 0);
        plan.status =
            plan.cost == 0 && detail::originalCertificate<D>(source, target, plan, transposed, false).optimal()
                ? Status::optimal
                : Status::stalled;
        if (check_price_range && plan.status == Status::optimal) plan.stats.max_violation = 0;
        if (coordinate_exponent && plan.status == Status::stalled)
          plan.stats.max_violation = std::numeric_limits<double>::infinity();
      } else if (check_price_range) {
        // Rounded unit prices can hide improving arcs. Confirm against the
        // original coordinates when a full independent check fits.
        // Small-power pricing has already checked every physical cycle.
        // Verify its rounded published dual at the same size, too.
        if ((small_power && small_basis_resolved) || source.size <= 1000000 / target.size) {
          const auto certificate =
              detail::originalCertificate<D>(source, target, plan, transposed, true, &plan.stats.max_violation);
          if (certificate.optimal() && std::abs((long double)certificate.primal - plan.cost) <= 1e-12L * plan.cost)
            plan.status = Status::optimal;
        }
      } else {
        const bool valid = detail::repairGeometricDual<D>(source, target, plan, raw.recovered_marginals, transposed);
        if (!valid)
          plan.status = Status::stalled;
        else if (raw.recovered_marginals)
          plan.status = Status::optimal;
      }
    }
    if (!options.potentials) {
      plan.potential_source.clear();
      plan.potential_target.clear();
    }
  }
  if (!small_basis_resolved) plan.status = Status::stalled;
  plan.stats.seconds = detail::seconds(t0);
  return plan;
}

namespace detail {
/// Calls solve<dim>() for a dimension known at run time, from D to DEBLAIS_MAX_DIM.
template <int D>
Plan dispatch(int dim, const Cloud& source, const Cloud& target, const Options& options) {
  if (dim == D) return solve<D>(source, target, options);
  if constexpr (D < DEBLAIS_MAX_DIM) return dispatch<D + 1>(dim, source, target, options);
  throw std::invalid_argument("deblais: dimension " + std::to_string(dim) + " is outside 1.." +
                              std::to_string(DEBLAIS_MAX_DIM) + " (see DEBLAIS_MAX_DIM, or call solve<D>)");
}
}  // namespace detail

/**
 * @brief Solves a problem whose dimension is known at run time.
 *
 * @param dim     Dimension of the points, from 1 to #DEBLAIS_MAX_DIM.
 * @param source  Source cloud.
 * @param target  Target cloud.
 * @param options Options of the solve.
 * @return The optimal plan, its cost and its potentials.
 * @throws std::invalid_argument on invalid input, or if @p dim is out of range.
 */
inline Plan solve(int dim, const Cloud& source, const Cloud& target, const Options& options = Options()) {
  return detail::dispatch<1>(dim, source, target, options);
}

/**
 * @brief Solves between the uniform probability measures of two clouds
 *        stored point after point.
 *
 * @param dim     Dimension of the points, from 1 to #DEBLAIS_MAX_DIM.
 * @param x       Source points: `n1 * dim` coordinates.
 * @param y       Target points: `n2 * dim` coordinates.
 * @param options Options of the solve.
 * @return The optimal plan, its cost and its potentials.
 * @throws std::invalid_argument on invalid input, or if a size is not a multiple of @p dim.
 */
inline Plan solve(int dim, const std::vector<double>& x, const std::vector<double>& y,
                  const Options& options = Options()) {
  if (dim < 1 || x.size() % dim || y.size() % dim)
    throw std::invalid_argument("deblais: the sizes of the point vectors must be multiples of the dimension");
  return solve(dim, Cloud(x.data(), x.size() / dim), Cloud(y.data(), y.size() / dim), options);
}

/**
 * @brief Solves between two weighted clouds stored point after point.
 *
 * @param dim     Dimension of the points, from 1 to #DEBLAIS_MAX_DIM.
 * @param x       Source points: `n1 * dim` coordinates.
 * @param a       Masses of the `n1` source points.
 * @param y       Target points: `n2 * dim` coordinates.
 * @param b       Masses of the `n2` target points.
 * @param options Options of the solve.
 * @return The optimal plan, its cost and its potentials.
 * @throws std::invalid_argument on invalid input, or if the sizes do not match.
 */
inline Plan solve(int dim, const std::vector<double>& x, const std::vector<double>& a, const std::vector<double>& y,
                  const std::vector<double>& b, const Options& options = Options()) {
  if (dim < 1 || x.size() != a.size() * dim || y.size() != b.size() * dim)
    throw std::invalid_argument("deblais: the point vectors must hold dim coordinates per mass");
  return solve(dim, Cloud(x.data(), a.size(), a.data()), Cloud(y.data(), b.size(), b.data()), options);
}

/**
 * @brief Solves between the uniform probability measures of two vectors of points.
 *
 * @tparam D      Dimension of the points.
 * @param x       Source points.
 * @param y       Target points.
 * @param options Options of the solve.
 * @return The optimal plan, its cost and its potentials.
 * @throws std::invalid_argument on invalid input.
 */
template <std::size_t D>
Plan solve(const std::vector<std::array<double, D>>& x, const std::vector<std::array<double, D>>& y,
           const Options& options = Options()) {
  return solve<(int)D>(Cloud(x.empty() ? nullptr : x[0].data(), x.size()),
                       Cloud(y.empty() ? nullptr : y[0].data(), y.size()), options);
}

/**
 * @brief Solves between two weighted vectors of points.
 *
 * @tparam D      Dimension of the points.
 * @param x       Source points.
 * @param a       Masses of the source points, one per point.
 * @param y       Target points.
 * @param b       Masses of the target points, one per point.
 * @param options Options of the solve.
 * @return The optimal plan, its cost and its potentials.
 * @throws std::invalid_argument on invalid input, or if the sizes do not match.
 */
template <std::size_t D>
Plan solve(const std::vector<std::array<double, D>>& x, const std::vector<double>& a,
           const std::vector<std::array<double, D>>& y, const std::vector<double>& b,
           const Options& options = Options()) {
  if (x.size() != a.size() || y.size() != b.size())
    throw std::invalid_argument("deblais: one mass per point is expected");
  return solve<(int)D>(Cloud(x.empty() ? nullptr : x[0].data(), x.size(), a.data()),
                       Cloud(y.empty() ? nullptr : y[0].data(), y.size(), b.data()), options);
}

namespace detail {
inline double gridCoordinate(std::size_t k, double spacing, double origin) {
  return origin == 0 ? (double)k * spacing : std::fma((double)k, spacing, origin);
}

inline std::size_t gridCoordinateCount(std::size_t cells, std::size_t dim) {
  if (cells >= (std::size_t{1} << 29)) throw std::invalid_argument("deblais: a grid must have fewer than 2^29 cells");
  if (cells && dim > std::vector<double>().max_size() / cells)
    throw std::invalid_argument("deblais: the grid coordinate array is too large");
  return cells * dim;
}

template <int D>
std::array<double, D> filled(double v) {
  std::array<double, D> a;
  a.fill(v);
  return a;
}
}  // namespace detail

/**
 * @brief Masses on the cells of a regular grid: an image, a volume.
 *
 * The cell of index @f$(k_0, \dots, k_{D-1})@f$ is the point
 * @f$x_d = \mathrm{origin}_d + k_d \, \mathrm{spacing}_d@f$, and its mass is
 * `masses[k]` with `k` the row-major (C order, NumPy) flat index: the last
 * axis varies fastest.
 *
 * @tparam D Dimension of the grid.
 */
template <int D>
struct Grid {
  /** @brief One non negative mass per cell, row-major. Zero cells are allowed. */
  const double* masses = nullptr;
  /** @brief Number of cells along each axis. */
  std::array<std::size_t, D> shape{};
  /** @brief Distance between two cells along each axis. */
  std::array<double, D> spacing = detail::filled<D>(1.0);
  /** @brief Position of the cell of index zero. */
  std::array<double, D> origin = detail::filled<D>(0.0);

  /** @brief Number of cells.
   *  @return The product of the sizes of the axes.
   *  @throws std::invalid_argument if the product exceeds the size_t range. */
  std::size_t size() const {
    if (std::find(shape.begin(), shape.end(), std::size_t{0}) != shape.end()) return 0;
    std::size_t n = 1;
    for (const auto extent : shape) {
      if (extent > std::numeric_limits<std::size_t>::max() / n)
        throw std::invalid_argument("deblais: the grid cell count exceeds the size_t range");
      n *= extent;
    }
    return n;
  }

  /** @brief Coordinates of the cells.
   *  @return The `size() * D` coordinates, cell after cell in row-major order.
   *  @throws std::invalid_argument if the grid has 2^29 cells or more or the coordinate array is too large. */
  std::vector<double> points() const {
    const std::size_t n = size();
    std::vector<double> p(detail::gridCoordinateCount(n, D));
    for (std::size_t k = 0; k < n; ++k) {
      std::size_t r = k;
      for (int d = D - 1; d >= 0; --d) {
        p[k * D + d] = detail::gridCoordinate(r % shape[d], spacing[d], origin[d]);
        r /= shape[d];
      }
    }
    return p;
  }
};

/**
 * @brief Exact optimal transport between two grids of masses (images,
 *        volumes), cost @f$|x - y|^p@f$.
 *
 * Same as solve() on the points of the cells: the plan, its arcs and its
 * potentials index the cells by their row-major flat index. The two grids
 * can have different shapes, spacings and origins.
 *
 * The empty cells (zero mass) are left out of the solve, and their
 * potentials are completed afterwards. For the squared cost this
 * completion, and the check of all the pairs by certify(), use the
 * separable c-transform of the grids: linear in the number of cells
 * instead of quadratic.
 *
 * @tparam D      Dimension of the grids.
 * @param source  Source grid.
 * @param target  Target grid.
 * @param options Options of the solve.
 * @return The optimal plan, its cost and its potentials.
 * @throws std::invalid_argument on invalid input (no masses, a zero axis,
 *         a spacing that is not positive and finite).
 */
template <int D>
Plan solveGrid(const Grid<D>& source, const Grid<D>& target, const Options& options = Options()) {
  for (const Grid<D>* g : {&source, &target}) {
    if (!g->masses) throw std::invalid_argument("deblais: solveGrid() needs the masses of the cells");
    for (int d = 0; d < D; ++d) {
      if (g->shape[d] == 0) throw std::invalid_argument("deblais: solveGrid() needs at least one cell per axis");
      if (!(g->spacing[d] > 0) || !std::isfinite(g->spacing[d]) || !std::isfinite(g->origin[d]))
        throw std::invalid_argument("deblais: the spacings of a grid must be positive and finite");
    }
  }
  const auto n = source.size(), m = target.size();
  // Reject either unsupported shape before allocating either point array.
  detail::gridCoordinateCount(n, D);
  detail::gridCoordinateCount(m, D);
  const std::vector<double> x = source.points(), y = target.points();
  return solve<D>(Cloud(x.data(), n, source.masses), Cloud(y.data(), m, target.masses), options);
}

}  // namespace deblais

#include "detail/smooth_penalty.hpp"

#endif
