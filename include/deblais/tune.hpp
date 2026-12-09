// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file tune.hpp
 * @brief deblais::tune(): the fastest options for given clouds on this machine,
 *        found by timing solves.
 */
#ifndef DEBLAIS_TUNE_HPP
#define DEBLAIS_TUNE_HPP

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include "detail/parallel.hpp"
#include "options.hpp"
#include "plan.hpp"
#include "solve.hpp"

namespace deblais {

  /** @brief One timed configuration of tune(). */
  struct Trial {
    /** @brief Options of the solve. */
    Options options;
    /** @brief Best wall time of a solve with these options, in seconds. */
    double seconds = 0;
  };

  /** @brief Result of tune(). */
  struct Tuning {
    /**
     * @brief The fastest options found, every tuning field explicit: pass
     *        them to solve() for problems of the same size and shape.
     */
    Options options;
    /** @brief Wall time of a solve with Tuning::options, in seconds. */
    double seconds = 0;
    /** @brief Wall time of a solve in the automatic mode, in seconds. */
    double seconds_automatic = 0;
    /** @brief The plan of the clouds, from a solve with Tuning::options. */
    Plan plan;
    /** @brief Every configuration timed, in the order of the search. */
    std::vector<Trial> trials;
  };

  /** @brief Bounds of the search of tune(). */
  struct TuneOptions {
    /**
     * @brief Time after which no new configuration is tried, in seconds.
     *        0: no limit.
     *
     * The automatic mode is always timed; the search stops between two
     * configurations, so the bound can be exceeded by one solve.
     */
    double max_seconds = 0;
    /**
     * @brief A configuration replaces the best one when it is faster by at
     *        least this fraction.
     *
     * It keeps the noise of the timings from choosing between equivalent
     * configurations. Fewer threads are kept as long as the time does not
     * grow by more than this fraction: they free the rest of the machine.
     */
    double margin = 0.03;
  };

  /**
   * @brief Finds the fastest options for two clouds on this machine.
   *
   * recipe() predicts the options of the automatic mode from the dimension
   * and the sizes alone. tune() measures instead: it solves the problem with
   * the automatic mode, then improves one choice at a time, keeping a change
   * when it makes the solve faster:
   *
   * 1. the method (simplex from scratch up to 20 000 points, multiscale
   *    start, domain decomposition);
   * 2. the number of threads, halved while the time does not grow, doubled
   *    when it gets faster;
   * 3. the size of the coarsest level of the multiscale start
   *    (Options::min_size), from 100 to 30 000 points;
   * 4. the auctions of assignment problems and their reverse bids
   *    (Options::reverse_bids), and which cloud the solver
   *    treats as the sources (Options::orientation, dimension 2 and above);
   * 5. the sweeps and the cell size of the domain decomposition.
   *
   * Steps 2 to 5 are repeated while one of them changes something, three
   * times at most: the fields interact. Configurations already timed are
   * not timed again.
   *
   * Every configuration is an exact solve, so the search costs 10 to 25 configurations.
   * It pays off when many problems of the same size and shape follow, as in
   * a training loop. Short solves are repeated and the fastest time is kept.
   *
   * @tparam D      Dimension of the points.
   * @param source  Source cloud.
   * @param target  Target cloud.
   * @param base    Starting options. Choices made explicitly in it are kept
   *                (a method other than Method::automatic, a positive number
   *                of threads as the maximum); the flows, the potentials and
   *                the mass tolerance are copied to the result.
   * @param bounds  Bounds of the search.
   * @return The fastest options, their time, the plan and every trial.
   * @throws std::invalid_argument on invalid input, as solve().
   */
  template <int D>
  Tuning tune(const Cloud& source, const Cloud& target, const Options& base = Options(),
              const TuneOptions& bounds = TuneOptions()) {
    const auto t0 = detail::Clock::now();
    Tuning tu;

    // Times a configuration: once, or several times for a short solve.
    // Returns the fastest time and keeps the plan of that solve.
    const auto measure = [&](const Options& o, Plan& plan) {
      double best = 0, total = 0;
      for (int run = 0; run < 7 && (run < 3 || total < 1.0) && (run == 0 || total < 2.0); ++run) {
        Plan p = solve<D>(source, target, o);
        total += p.stats.seconds;
        if (run == 0 || p.stats.seconds < best) {
          best = p.stats.seconds;
          plan = std::move(p);
        }
      }
      tu.trials.push_back({o, best});
      return best;
    };
    const auto out = [&] { return bounds.max_seconds > 0 && detail::seconds(t0) > bounds.max_seconds; };

    // The Kullback-Leibler and quadratic penalties have one method and no tuning field: timed as given.
    if (base.unbalanced && base.penalty != Penalty::total_variation) {
      tu.options = base;
      tu.seconds = tu.seconds_automatic = measure(base, tu.plan);
      return tu;
    }

    // The automatic mode, made explicit
    const std::size_t n1 = source.size, n2 = target.size, n = std::max(n1, n2);
    const int most = base.threads > 0 ? base.threads : detail::maxThreads();
    const Recipe r = recipe(D, n1, n2, base);
    Options best = base;
    best.method = r.method;
    best.threads = most;
    best.sweeps = r.sweeps;
    best.cell = r.cell;
    best.min_size = r.min_size;
    best.orientation = detail::swapClouds<D>(source, target, best) ? Orientation::swapped : Orientation::as_given;
    solve<D>(source, target, best);  // warms the threads and the memory up
    double time = measure(best, tu.plan);
    tu.seconds_automatic = time;

    // Keeps a candidate when it is faster by the margin
    const auto same = [](const Options& a, const Options& b) {
      return a.method == b.method && a.threads == b.threads && a.sweeps == b.sweeps && a.cell == b.cell &&
             a.min_size == b.min_size && a.auction == b.auction && a.reverse_bids == b.reverse_bids &&
             a.orientation == b.orientation;
    };
    const auto attempt = [&](const Options& o) {
      if (out()) return false;
      for (const Trial& t : tu.trials)
        if (same(t.options, o)) return false;  // timed already, and not kept
      Plan plan;
      const double t = measure(o, plan);
      if (t >= time * (1 - bounds.margin)) return false;
      best = o;
      time = t;
      tu.plan = std::move(plan);
      return true;
    };

    if (r.method != Method::line) {
      // 1. Method
      if (base.method == Method::automatic) {
        Options o = best;
        if (n <= 20000 && best.method != Method::simplex) {
          o.method = Method::simplex;
          attempt(o);
        }
        if (n > AutoThresholds::decompositionFrom(D) / 2) {
          for (Method m : {Method::multiscale, Method::decomposition}) {
            if (m == best.method) continue;
            o = best;
            o.method = m;
            o.sweeps = m == Method::decomposition ? 2 : 0;
            if (base.min_size <= 0 && (std::size_t)o.min_size * 4 > n)  // a few levels at least
              for (int v : {100, 300, 1000, 3000})
                if ((std::size_t)v * 4 <= n || v == 100) o.min_size = v;
            attempt(o);
          }
        }
      }

      // 2. Threads: halved while the time stays within the margin of the
      //    fastest time seen (fewer threads free the machine), then doubled
      //    when that makes the solve faster
      const auto threads = [&] {
        bool changed = false;
        double fastest = time;
        for (int t = best.threads / 2; t >= 1 && !out(); t /= 2) {
          Options o = best;
          o.threads = t;
          bool seen = false;
          for (const Trial& tr : tu.trials) seen |= same(tr.options, o);
          if (seen) break;
          Plan plan;
          const double s = measure(o, plan);
          if (s > fastest * (1 + bounds.margin)) break;
          best = o;
          time = s;
          fastest = std::min(fastest, s);
          tu.plan = std::move(plan);
          changed = true;
        }
        for (int t = best.threads * 2; !changed && t <= most; t *= 2) {
          Options o = best;
          o.threads = t;
          if (!attempt(o)) break;
          changed = true;
        }
        return changed;
      };

      // Walks a ladder of values of one field from its current value: down
      // while it gets faster, or up when the first step down does not.
      const auto ladder = [&](const std::vector<int>& values, int Options::*field) {
        const auto at = std::find(values.begin(), values.end(), best.*field);
        if (at == values.end()) return false;
        const std::ptrdiff_t i0 = at - values.begin(), size = (std::ptrdiff_t)values.size();
        bool changed = false;
        for (int step : {-1, 1}) {
          for (std::ptrdiff_t i = i0 + step; i >= 0 && i < size; i += step) {
            if ((int)n <= values[i] && field == &Options::min_size) break;  // a single level
            Options o = best;
            o.*field = values[i];
            if (!attempt(o)) break;
            changed = true;
          }
          if (changed) break;
        }
        return changed;
      };

      // 2 to 5, again while something changes (3 passes at most): the
      // fields interact
      for (int pass = 0; pass < 3; ++pass) {
        bool changed = threads();
        if (best.method == Method::simplex) break;
        // 3. Coarsest level of the multiscale start
        if (base.min_size <= 0) changed |= ladder({100, 300, 1000, 3000, 10000, 30000}, &Options::min_size);
        // 4. Auctions, on assignment problems only
        if (pass == 0 && n1 == n2 && detail::uniformMasses(source) && detail::uniformMasses(target)) {
          Options o = best;
          o.auction = !best.auction;
          changed |= attempt(o);
          //  Reverse bids, when the auctions are kept
          if (best.auction) {
            o = best;
            o.reverse_bids = !best.reverse_bids;
            changed |= attempt(o);
          }
        }
        //    Orientation, unless the caller chose one
        if (pass == 0 && D >= 2 && base.orientation == Orientation::automatic) {
          Options o = best;
          o.orientation = best.orientation == Orientation::swapped ? Orientation::as_given : Orientation::swapped;
          changed |= attempt(o);
        }
        // 5. Domain decomposition: sweeps per level and size of the cells
        if (best.method == Method::decomposition) {
          if (base.sweeps < 0) changed |= ladder({1, 2, 3, 4}, &Options::sweeps);
          if (base.cell <= 0) changed |= ladder({128, 256, 512, 1024, 2048}, &Options::cell);
        }
        if (!changed || out()) break;
      }
    }

    tu.options = best;
    tu.seconds = time;
    return tu;
  }

  namespace detail {
    template <int D>
    Tuning dispatchTune(int dim, const Cloud& source, const Cloud& target, const Options& base,
                        const TuneOptions& bounds) {
      if (dim == D) return tune<D>(source, target, base, bounds);
      if constexpr (D < DEBLAIS_MAX_DIM) return dispatchTune<D + 1>(dim, source, target, base, bounds);
      throw std::invalid_argument("deblais: dimension " + std::to_string(dim) + " is outside 1.." +
                                  std::to_string(DEBLAIS_MAX_DIM) + " (see DEBLAIS_MAX_DIM, or call tune<D>)");
    }
  }  // namespace detail

  /**
   * @brief tune() for a dimension known at run time.
   *
   * @param dim     Dimension of the points, from 1 to #DEBLAIS_MAX_DIM.
   * @param source  Source cloud.
   * @param target  Target cloud.
   * @param base    Starting options.
   * @param bounds  Bounds of the search.
   * @return The fastest options, their time, the plan and every trial.
   */
  inline Tuning tune(int dim, const Cloud& source, const Cloud& target, const Options& base = Options(),
                     const TuneOptions& bounds = TuneOptions()) {
    return detail::dispatchTune<1>(dim, source, target, base, bounds);
  }

}  // namespace deblais

#endif
