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
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "detail/cost.hpp"
#include "detail/curve.hpp"
#include "detail/line.hpp"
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
   * The rule was measured for the squared Euclidean cost (Options::p = 2).
   * For other exponents tune() is the better guide. Explicit choices made in
   * @p options are kept. Two more decisions are
   * taken inside solve() from the masses: integer flows when they are uniform
   * or integers (Options::flows), and auctions on the levels of the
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
      if (dim == 1 && options.p >= 1)
        r.method = Method::line;
      else if (std::max(n1, n2) < AutoThresholds::decompositionFrom(dim == 1 ? 2 : dim))
        r.method = Method::simplex;
      else
        r.method = Method::decomposition;
    }
    if (r.method == Method::decomposition) r.sweeps = options.sweeps >= 0 ? options.sweeps : 2;
    if (r.method == Method::decomposition && r.sweeps == 0) r.method = Method::multiscale;
    r.cell = options.cell > 0 ? options.cell : std::max(n1, n2) < AutoThresholds::medium ? 384 : 512;
    r.min_size = options.min_size > 0 ? options.min_size : AutoThresholds::minSize(std::max(n1, n2));
    return r;
  }

  namespace detail {

    using Clock = std::chrono::steady_clock;
    inline double seconds(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

    /// One side of a problem after validation: the points with a positive
    /// mass, in the order handed to the solver.
    struct Side {
      std::vector<int> index;    ///< position in the cloud of the caller
      std::vector<double> mass;  ///< masses in flow units (see Masses::unit)
      double total = 0;          ///< total mass, in the units of the caller
      bool uniform = true;       ///< all the positive masses are equal
      bool integral = true;      ///< all the masses are integers
    };

    template <int D>
    Side readSide(const Cloud& c, const char* name) {
      const std::string who(name);
      if (c.size == 0) throw std::invalid_argument("deblais: the " + who + " cloud is empty");
      if (c.size >= (std::size_t)1 << 29) throw std::invalid_argument("deblais: the " + who + " cloud has 2^29 points or more");
      if (!c.points) throw std::invalid_argument("deblais: the " + who + " points are null");
      const int n = (int)c.size;
      bool finite = true;
      DEBLAIS_OMP(parallel for schedule(static) reduction(&& : finite) if (n >= 100000))
      for (int i = 0; i < n; ++i)
        for (int d = 0; d < D; ++d) finite = finite && std::isfinite(c.points[(std::size_t)i * D + d]);
      if (!finite) throw std::invalid_argument("deblais: the " + who + " points contain a NaN or an infinite coordinate");

      Side s;
      if (!c.masses) {
        s.index.resize(c.size);
        std::iota(s.index.begin(), s.index.end(), 0);
        s.mass.assign(c.size, 1.0 / (double)c.size);
        s.total = 1;
        s.integral = false;
        return s;
      }
      long double total = 0;
      double first = 0;
      for (int i = 0; i < n; ++i) {
        const double m = c.masses[i];
        if (!(m >= 0) || !std::isfinite(m))
          throw std::invalid_argument("deblais: the " + who + " masses must be finite and non negative");
        if (m == 0) continue;
        if (s.index.empty()) first = m;
        s.uniform = s.uniform && m == first;
        s.integral = s.integral && m == std::floor(m);
        s.index.push_back(i);
        s.mass.push_back(m);
        total += m;
      }
      if (s.index.empty()) throw std::invalid_argument("deblais: the " + who + " masses are all zero");
      s.total = (double)total;
      return s;
    }

    /// Brings the masses of both sides to the flow units of the solver.
    /// Returns the mass of one flow unit, in the units of the caller.
    ///   - uniform masses on both sides: integers n2 / g and n1 / g (g: gcd);
    ///   - integer masses: kept;
    ///   - otherwise reals, the targets being rescaled to the total of the sources.
    /// integer: in, the flows may be integers below limit; out, they are.
    inline double balance(Side& s, Side& t, const Options& o, double limit, bool& integer) {
      const double gap = std::abs(s.total - t.total), scale = std::max(s.total, t.total);
      if (gap > o.mass_tolerance * scale)
        throw std::invalid_argument("deblais: the total masses differ (" + std::to_string(s.total) + " and " +
                                    std::to_string(t.total) + "): the problem must be balanced");
      const bool want = o.flows != Flows::real;
      if (want && s.uniform && t.uniform) {
        const std::size_t n1 = s.mass.size(), n2 = t.mass.size(), g = std::gcd(n1, n2);
        const double total = (double)(n1 / g) * (double)n2;
        if (total < limit) {
          std::fill(s.mass.begin(), s.mass.end(), (double)(n2 / g));
          std::fill(t.mass.begin(), t.mass.end(), (double)(n1 / g));
          integer = true;
          return s.total / total;
        }
      }
      if (want && s.integral && t.integral && s.total == t.total && s.total < limit) {
        integer = true;
        return 1;
      }
      if (o.flows == Flows::integer)
        throw std::invalid_argument("deblais: Flows::integer needs uniform or integer masses, of a total below " +
                                    std::to_string(limit));
      integer = false;
      const double ratio = s.total / t.total;
      if (ratio != 1)
        for (double& m : t.mass) m *= ratio;
      return 1;
    }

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

    template <typename T>
    std::vector<T> permuted(const std::vector<T>& v, const std::vector<int>& order) {
      std::vector<T> r(v.size());
      for (std::size_t k = 0; k < v.size(); ++k) r[k] = v[order[k]];
      return r;
    }

    /// Sorts both sides along the Hilbert curve of their common bounding box,
    /// each side translated by -shift (its centre of mass, see solve()).
    template <int D>
    void sortAlongCurve(const Cloud& S, const Cloud& T, Side& s, Side& t, const double* shift_s,
                        const double* shift_t) {
      const std::vector<double> ps = gather<D>(S, s.index, shift_s), pt = gather<D>(T, t.index, shift_t);
      double lo[D], hi[D];
      for (int d = 0; d < D; ++d) lo[d] = std::numeric_limits<double>::infinity(), hi[d] = -lo[d];
      for (const std::vector<double>* p : {&ps, &pt})
        for (std::size_t k = 0; k < p->size(); k += D)
          for (int d = 0; d < D; ++d) {
            lo[d] = std::min(lo[d], (*p)[k + d]);
            hi[d] = std::max(hi[d], (*p)[k + d]);
          }
      double side = 0;
      for (int d = 0; d < D; ++d) side = std::max(side, hi[d] - lo[d]);
      for (auto [p, sd] : {std::pair<const std::vector<double>*, Side*>{&ps, &s}, {&pt, &t}}) {
        const std::vector<double>& pts = *p;
        std::vector<int> order;
        hilbertOrder<D>(pts.data(), (int)sd->index.size(), lo, side, order);
        sd->index = permuted(sd->index, order);
        sd->mass = permuted(sd->mass, order);
      }
    }

    /// Raw result of a solver, in solver order and flow units, with the
    /// conventions of PoolSimplex: reduced cost c + u - v >= 0.
    struct Raw {
      std::vector<int> i, j;
      std::vector<double> flow, u, v;
    };

    template <int D, typename Fl, typename H>
    void runSimplex(const std::vector<double>& x, const Side& s, const std::vector<double>& y, const Side& t,
                    const Recipe& r, const Options& o, Raw& raw, Plan& plan) {
      const int n1 = (int)s.mass.size(), n2 = (int)t.mass.size();
      std::vector<double> demand(t.mass.size());
      for (int j = 0; j < n2; ++j) demand[j] = -t.mass[j];

      SimplexOptions so;
      if (o.pool > 0) so.pool_cap = o.pool;
      if (o.helpers >= 0) so.pricing_helpers = o.helpers;
      if ((std::size_t)std::max(n1, n2) < AutoThresholds::medium) so.pricing_helpers_min = 20000;

      using Solver = PoolSimplex<RadialCost<D, H>, Fl>;
      const RadialCost<D, H> cost(x.data(), n1, y.data(), n2, H::of(o.p));
      Solver solver(cost, n1, n2);
      solver.supply(s.mass.data(), demand.data());

      const auto t0 = Clock::now();
      if (r.method != Method::simplex) {
        MultiscaleOptions mo;
        mo.sweeps = r.sweeps;
        mo.cell = r.cell;
        mo.min_size = r.min_size;
        mo.auction = o.auction;
        mo.p = o.p;
        MultiscaleStats ms;
        std::vector<int> ai, aj;
        std::vector<double> offsets;
        multiscaleStart<D, Fl, H>(x.data(), s.mass.data(), n1, y.data(), demand.data(), n2, mo, so, ms, ai, aj, &offsets);
        if ((int)offsets.size() == n1) solver.rootOffsets(offsets.data());
        solver.initialArcs(ai, aj);
        plan.stats.levels = (int)ms.n1.size();
        plan.stats.local_problems = ms.dd_problems;
        plan.stats.auction_bids = ms.auc_bids;
      }
      plan.stats.seconds_start += seconds(t0);

      const auto status = solver.run(makeCpuPricer(cost), so);
      if (status == Solver::INFEASIBLE || status == Solver::UNBOUNDED)
        throw std::runtime_error("deblais: the simplex did not reach a feasible plan, please report this problem");
      plan.status = status == Solver::STALLED ? Status::stalled : Status::optimal;
      plan.stats.pivots = solver.stats().pivots;
      plan.stats.passes = solver.stats().passes;
      plan.stats.max_violation = solver.stats().max_violation;

      solver.forEachFlow([&](int i, int j, double f) {
        raw.i.push_back(i);
        raw.j.push_back(j);
        raw.flow.push_back(f);
      });
      raw.u.resize(n1);
      raw.v.resize(n2);
      for (int i = 0; i < n1; ++i) raw.u[i] = solver.potentialSource(i);
      for (int j = 0; j < n2; ++j) raw.v[j] = solver.potentialTarget(j);
    }

    /// runSimplex() with the fast cost transform of Options::p (see cost.hpp)
    template <int D, typename Fl>
    void runSimplexFor(const std::vector<double>& x, const Side& s, const std::vector<double>& y, const Side& t,
                       const Recipe& r, const Options& o, Raw& raw, Plan& plan) {
      if (o.p == 2)
        runSimplex<D, Fl, Squared>(x, s, y, t, r, o, raw, plan);
      else if (o.p == 1)
        runSimplex<D, Fl, Distance>(x, s, y, t, r, o, raw, plan);
      else
        runSimplex<D, Fl, Power>(x, s, y, t, r, o, raw, plan);
    }

    /// |x - y|^p on the line
    struct PowDist1D {
      double p;
      double operator()(double x, double y) const {
        const double d = std::abs(x - y);
        return p == 2 ? d * d : p == 1 ? d : std::pow(d, p);
      }
    };

    template <typename Fl>
    void runLine(const std::vector<double>& x, const Side& s, const std::vector<double>& y, const Side& t,
                 const Options& o, Raw& raw) {
      const int n1 = (int)s.mass.size(), n2 = (int)t.mass.size();
      std::vector<double> demand(t.mass.size());
      for (int j = 0; j < n2; ++j) demand[j] = -t.mass[j];
      LineTransport<Fl> solver(x.data(), n1, y.data(), n2);
      solver.supply(s.mass.data(), demand.data());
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
      }
    }

    /// Potentials of the points of zero mass, which the solvers do not see:
    /// the largest values that keep the dual feasible (c-transforms). The
    /// sources come first, against the targets that carry mass; the targets
    /// are then completed against all the sources, so that the pairs of two
    /// points of zero mass are feasible too.
    template <int D>
    void completePotentials(const Cloud& S, const Cloud& T, const Side& s, const Side& t, Plan& plan) {
      const double p = plan.p;
      const auto fill = [p](const Cloud& A, const Side& a, std::vector<double>& fa, const Cloud& B,
                           const std::vector<int>& others, const std::vector<double>& fb) {
        if (a.index.size() == A.size) return;
        std::vector<char> seen(A.size, 0);
        for (int i : a.index) seen[i] = 1;
        const int n = (int)A.size, m = (int)others.size();
        DEBLAIS_OMP(parallel for schedule(dynamic, 16))
        for (int i = 0; i < n; ++i) {
          if (seen[i]) continue;
          double best = std::numeric_limits<double>::infinity();
          for (int k = 0; k < m; ++k) {
            const int j = others[k];
            double c = 0;
            for (int d = 0; d < D; ++d) {
              const double e = A.points[(std::size_t)i * D + d] - B.points[(std::size_t)j * D + d];
              c += e * e;
            }
            best = std::min(best, powerOfSquared(c, p) - fb[j]);
          }
          fa[i] = best;
        }
      };
      fill(S, s, plan.potential_source, T, t.index, plan.potential_target);
      std::vector<int> all(S.size);
      std::iota(all.begin(), all.end(), 0);
      fill(T, t, plan.potential_target, S, all, plan.potential_source);
    }

  }  // namespace detail

  /**
   * @brief Solves the optimal transport problem between two weighted point
   *        clouds for the cost @f$|x - y|^p@f$ (Options::p, 2 by default).
   *
   * The masses must be non negative, with equal totals up to
   * Options::mass_tolerance. A cloud without masses carries the uniform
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
    if (!(options.p > 0) || !std::isfinite(options.p))
      throw std::invalid_argument("deblais: the exponent p of the cost must be positive and finite");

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
    const double unit = detail::balance(s, t, options, limit, integer);
    plan.stats.integer_flows = integer;

    detail::Raw raw;
    std::vector<double> shift_s, shift_t;  // centres of mass, see below
    if (line) {
      const std::vector<double> x = detail::gather<D>(source, s.index), y = detail::gather<D>(target, t.index);
      if (integer)
        detail::runLine<std::int64_t>(x, s, y, t, options, raw);
      else
        detail::runLine<double>(x, s, y, t, options, raw);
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
      detail::sortAlongCurve<D>(source, target, s, t, shift_s.data(), shift_t.data());
      const std::vector<double> x = detail::gather<D>(source, s.index, shift_s.data()),
                                y = detail::gather<D>(target, t.index, shift_t.data());
      plan.stats.seconds_start = detail::seconds(t1);
      if (integer)
        detail::runSimplexFor<D, std::int32_t>(x, s, y, t, r, options, raw, plan);
      else
        detail::runSimplexFor<D, double>(x, s, y, t, r, options, raw, plan);
    }

    // Back to the indices and to the mass units of the caller, sorted by source then target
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
    long double cost = 0;
    for (std::size_t k = 0; k < m; ++k) {
      const int i = s.index[raw.i[order[k]]], j = t.index[raw.j[order[k]]];
      plan.source[k] = i;
      plan.target[k] = j;
      plan.mass[k] = raw.flow[order[k]] * unit;
      double c = 0;
      for (int d = 0; d < D; ++d) {
        const double e = source.points[(std::size_t)i * D + d] - target.points[(std::size_t)j * D + d];
        c += e * e;
      }
      cost += (long double)plan.mass[k] * detail::powerOfSquared(c, options.p);
    }
    plan.cost = (double)cost;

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
          for (int d = 0; d < D; ++d) e += 2 * (source.points[(std::size_t)i * D + d] - shift_s[d]) * delta[d];
          plan.potential_source[i] += e;
        }
        for (int j : t.index) {
          double e = 0;
          for (int d = 0; d < D; ++d) e -= 2 * (target.points[(std::size_t)j * D + d] - shift_t[d]) * delta[d];
          plan.potential_target[j] += e;
        }
      }
      detail::completePotentials<D>(source, target, s, t, plan);
    }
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

}  // namespace deblais

#endif
