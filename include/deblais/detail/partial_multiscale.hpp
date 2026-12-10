// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_PARTIAL_MULTISCALE_HPP
#define DEBLAIS_DETAIL_PARTIAL_MULTISCALE_HPP

#include <map>

#include "../custom_cost.hpp"
#include "multiscale.hpp"

namespace deblais::detail {

  using PartialDistance = double (*)(const double*, const double*, double);

  template <int D>
  double partialDistance(const double* x, const double* y, double p) {
    double value = geometricCost<D>(x, y, p);
    if (!(value > 0 && std::isfinite(value))) {
      long double radius = 0;
      for (int d = 0; d < D; ++d) radius = std::hypot(radius, (long double)x[d] - y[d]);
      value = (double)std::pow(radius, (long double)p);
      if (radius != 0 && value == 0) value = std::numeric_limits<double>::quiet_NaN();
    }
    return value;
  }

  // a,b include one reservoir each, always last. They are never clustered
  // with physical points. Coordinates and capacities of real atoms stay in
  // common physical units throughout the hierarchy.
  // With priced, the level has a price instead of an amount: the reservoir
  // row holds the capacity of all the targets, the reservoir column the one
  // of all the sources, and the reservoir row ships to the reservoir column
  // at the cost mutual, minus the price. Its flow is the transported mass.
  struct PartialLevel {
    int dim;
    double p, bound;
    PartialDistance distance;
    std::vector<double> x, y, a, b;
    bool priced = false;
    double mutual = 0;
    int rows() const { return (int)a.size() - 1; }
    int cols() const { return (int)b.size() - 1; }
    double maxCost() const { return bound; }
    double cost(int i, int j) const {
      if (i == rows() && j == cols()) return priced ? mutual : 0;
      return i == rows() || j == cols() ? 0 :
          distance(x.data() + (std::size_t)i * dim, y.data() + (std::size_t)j * dim, p);
    }
    Pricer pricer() const {
      return makeMatrixPricer(rows() + 1, [this](int i, const auto& visit) {
        for (int j = 0; j < cols(); ++j) visit(j, cost(i, j));
        // No reservoir-to-reservoir route without a price.
        if (i != rows() || priced) visit(cols(), cost(i, cols()));
      });
    }
  };

  // Optimal flows of a level from the arcs of a start; false without a basis.
  // The last argument, when given, receives the potentials of the level as
  // in MatrixStart::offsets.
  using PartialLevelSolver = std::function<bool(const PartialLevel&, const MatrixStart&, const SimplexOptions&,
                                                std::vector<PlanArc>&, std::vector<double>*)>;

  inline void partialCheckStop(const std::atomic<bool>* stop) {
    if (stopRequested(stop)) throw std::runtime_error("deblais: partial solve cancelled by the winning race branch");
  }

  // ties: arcs without flow of optimal local bases. They hang on one
  // another the trees of the shipments, which the simplex would otherwise
  // have to join one pivot at a time.
  inline void partialForest(const PartialLevel& level, const std::vector<PlanArc>& arcs,
                             std::vector<int>& source, std::vector<int>& target,
                             const std::vector<PlanArc>* ties = nullptr) {
    ForestBuilder<1, Squared> forest;
    forest.buildWithCost(level.rows() + 1, level.cols() + 1, arcs, source, target,
                         [&](int i, int j) { return level.cost(i, j); });
    if (ties && !ties->empty()) forest.tie(level.rows() + 1, *ties, source, target);
  }

  inline PartialLevel coarsenPartial(const PartialLevel& fine, int group) {
    PartialLevel coarse{fine.dim, fine.p, fine.bound, fine.distance, {}, {}, {}, {}, fine.priced, fine.mutual};
    for (int side = 0; side != 2; ++side) {
      const auto& points = side ? fine.y : fine.x;
      const auto& masses = side ? fine.b : fine.a;
      auto& positions = side ? coarse.y : coarse.x;
      auto& weights = side ? coarse.b : coarse.a;
      const int count = (int)masses.size() - 1, clusters = (count + group - 1) / group;
      positions.resize((std::size_t)clusters * fine.dim);
      weights.resize(clusters + 1);
      for (int k = 0; k < clusters; ++k) {
        const int lo = k * group, hi = std::min(count, lo + group);
        long double total = 0;
        for (int i = lo; i < hi; ++i) total += std::abs((long double)masses[i]);
        weights[k] = (side ? -1 : 1) * (double)total;
        for (int d = 0; d < fine.dim; ++d) {
          long double mean = 0;
          for (int i = lo; i < hi; ++i)
            mean += (total > 0 ? std::abs((long double)masses[i]) / total : 1.L / (hi - lo)) *
                    points[(std::size_t)i * fine.dim + d];
          positions[(std::size_t)k * fine.dim + d] = (double)mean;
        }
      }
      weights.back() = masses.back();
    }
    return coarse;
  }

  // Rebuild the reservoir shipments from the current real plan. Every sweep
  // without a price preserves its total real flow, while leaving unused
  // capacity free to move. With a price the reservoir row also ships the
  // transported mass to the reservoir column.
  inline void completePartialReservoirs(const PartialLevel& level, std::vector<PlanArc>& arcs) {
    std::vector<long double> a(level.a.begin(), level.a.end() - 1), b(level.cols());
    for (int j = 0; j < level.cols(); ++j) b[j] = -level.b[j];
    std::size_t kept = 0;
    long double transported = 0;
    for (auto arc : arcs) {
      if (arc.i == level.rows() || arc.j == level.cols()) continue;
      arcs[kept++] = arc;
      a[arc.i] -= arc.f;
      b[arc.j] -= arc.f;
      transported += arc.f;
    }
    arcs.resize(kept);
    for (int i = 0; i < level.rows(); ++i)
      if (a[i] > 0) arcs.push_back({i, level.cols(), (double)a[i]});
    for (int j = 0; j < level.cols(); ++j)
      if (b[j] > 0) arcs.push_back({level.rows(), j, (double)b[j]});
    if (level.priced && transported > 0) arcs.push_back({level.rows(), level.cols(), (double)transported});
  }

  // Each cell owns all its source capacities and its current target shares.
  // Unused target capacities are assigned once, spatially, to an occupied
  // cell. Local partial solves can therefore replace used atoms with unused
  // ones, without consuming another cell's target capacity or changing m.
  // With a price, the penalties of the atoms add up over the cells: each
  // cell solves its own problem with this price, and changes its amount.
  // A cell without shipments then counts too, when it has target shares.
  // duals: the potentials of the level as in MatrixStart::offsets, or empty.
  // Each cell starts from them and returns its own. Every cell counts from
  // the reservoir of the sources, so the potentials of the sources are
  // comparable. The cells keep their transported mass, so each one has its
  // own potential of the reservoir row: the level takes their median.
  // ties, when given, receives the arcs without flow that the bases of the
  // cells hold from a real source, for partialForest. The ones it holds on
  // entry, from another sweep, tie the start of the cell that has both ends.
  inline void partialSweep(const PartialLevel& level, std::vector<PlanArc>& arcs, int cell_size, int parity,
                            const Options& options, Stats& stats, const std::atomic<bool>* stop,
                            const PartialLevelSolver& solve = {}, std::vector<double>* duals = nullptr,
                            std::vector<PlanArc>* ties = nullptr) {
    partialCheckStop(stop);
    const int n = level.rows(), m = level.cols(), dim = std::min(3, level.dim);
    const int grid = std::max(2, (int)std::ceil(std::pow((double)n / std::max(1, cell_size), 1. / dim)));
    long double low[3] = {}, high[3] = {};
    for (int d = 0; d < dim; ++d) {
      low[d] = high[d] = level.x[d];
      for (int i = 1; i < n; ++i) {
        low[d] = std::min(low[d], (long double)level.x[(std::size_t)i * level.dim + d]);
        high[d] = std::max(high[d], (long double)level.x[(std::size_t)i * level.dim + d]);
      }
    }
    const auto key = [&](const double* point) {
      std::int64_t value = 0;
      for (int d = 0; d < dim; ++d) {
        const long double fraction = high[d] > low[d] ? ((long double)point[d] - low[d]) / (high[d] - low[d]) : 0;
        const int q = fraction <= 0 ? 0 : fraction >= 1 ? grid - 1 : (int)(fraction * grid);
        value = value * (grid / 2 + 2) + (q + parity) / 2;
      }
      return value;
    };
    std::map<std::int64_t, int> cells;
    std::vector<int> owner(n);
    std::vector<std::vector<int>> sources;
    for (int i = 0; i < n; ++i) {
      const auto entry = cells.emplace(key(level.x.data() + (std::size_t)i * level.dim), (int)cells.size());
      if (entry.second) sources.emplace_back();
      owner[i] = entry.first->second;
      sources[owner[i]].push_back(i);
    }
    const int count = (int)sources.size();
    std::vector<std::vector<PlanArc>> before(count), after(count), tied(ties ? count : 0), hints(ties ? count : 0);
    if (ties)
      for (const auto& arc : *ties) hints[owner[arc.i]].push_back(arc);
    std::vector<std::map<int, long double>> quotas(count);
    std::vector<long double> unused(m);
    for (int j = 0; j < m; ++j) unused[j] = -level.b[j];
    for (const auto& arc : arcs) {
      if (arc.i == n || arc.j == m) continue;
      const int cell = owner[arc.i];
      before[cell].push_back(arc);
      quotas[cell][arc.j] += arc.f;
      unused[arc.j] -= arc.f;
    }
    for (int j = 0; j < m; ++j) {
      if (!(unused[j] > 0)) continue;
      auto cell = cells.lower_bound(key(level.y.data() + (std::size_t)j * level.dim));
      if (cell == cells.end()) --cell;
      quotas[cell->second][j] += unused[j];
    }
    std::size_t problems = 0;
    const bool estimated = duals && (int)duals->size() == n + 1;
    std::vector<double> next, reservoir(count, std::numeric_limits<double>::quiet_NaN());
    if (duals) next = estimated ? *duals : std::vector<double>(n + 1, 0.);
    DEBLAIS_OMP(parallel for schedule(dynamic, 1) num_threads(std::max(1, std::min(maxThreads(), count))) reduction(+ : problems))
    for (int c = 0; c < count; ++c) {
      after[c] = before[c];
      if ((level.priced ? quotas[c].empty() : before[c].empty()) || stopRequested(stop)) continue;
      std::vector<int> targets;
      std::vector<double> x, y, a, b;
      for (int i : sources[c]) {
        a.push_back(level.a[i]);
        x.insert(x.end(), level.x.begin() + (std::size_t)i * level.dim,
                         level.x.begin() + (std::size_t)(i + 1) * level.dim);
      }
      for (const auto& [j, amount] : quotas[c]) {
        targets.push_back(j);
        b.push_back((double)amount);
        y.insert(y.end(), level.y.begin() + (std::size_t)j * level.dim,
                         level.y.begin() + (std::size_t)(j + 1) * level.dim);
      }
      long double amount = 0;
      for (const auto& arc : before[c]) amount += arc.f;
      MatrixOptions local;
      local.threads = 1;
      local.potentials = false;
      if (level.priced) local.unbalanced = -level.mutual / 2;
      else local.transported_mass = (double)amount;
      local.pool = options.pool;
      local.helpers = 0;
      const std::function<void(int, int, int, double*)> fill = [&](int i, int j, int length, double* out) {
        for (int k = 0; k < length; ++k)
          out[k] = level.distance(x.data() + (std::size_t)i * level.dim,
                                  y.data() + (std::size_t)(j + k) * level.dim, level.p);
      };
      ++problems;
      if (solve) {
        // The cell as a small level, started from its current shipments.
        // Its flows only seed the global solve, which certifies the plan.
        long double all_a = 0, all_b = 0;
        for (double v : a) all_a += v;
        for (double v : b) all_b += v;
        for (auto& v : b) v = -v;
        const long double kept = level.priced ? 0 : amount;
        a.push_back((double)(all_b - kept));
        b.push_back(-(double)(all_a - kept));
        if (!(a.back() >= 0) || !(b.back() <= 0)) continue;
        PartialLevel cell{level.dim, level.p, level.bound, level.distance, std::move(x), std::move(y),
                          std::move(a), std::move(b), level.priced, level.mutual};
        std::vector<PlanArc> current, improved;
        for (const auto& arc : before[c]) {
          const int i = (int)(std::lower_bound(sources[c].begin(), sources[c].end(), arc.i) - sources[c].begin());
          const int j = (int)(std::lower_bound(targets.begin(), targets.end(), arc.j) - targets.begin());
          current.push_back({i, j, arc.f});
        }
        completePartialReservoirs(cell, current);
        std::vector<PlanArc> hint;
        if (ties)
          for (const auto& arc : hints[c]) {
            const int i = (int)(std::lower_bound(sources[c].begin(), sources[c].end(), arc.i) - sources[c].begin());
            const auto j = arc.j == m ? targets.end() : std::lower_bound(targets.begin(), targets.end(), arc.j);
            if (arc.j == m || (j != targets.end() && *j == arc.j)) hint.push_back({i, (int)(j - targets.begin()), 0.});
          }
        MatrixStart seed;
        seed.stop = stop;
        partialForest(cell, current, seed.source, seed.target, &hint);
        if (estimated) {
          for (int i : sources[c]) seed.offsets.push_back((*duals)[i]);
          seed.offsets.push_back((*duals)[n]);
        }
        SimplexOptions so;
        so.stop = stop;
        so.pricing_helpers = 0;
        if (options.pool > 0) so.pool_cap = options.pool;
        std::vector<double> local_duals;
        try {
          if (!solve(cell, seed, so, improved, duals ? &local_duals : nullptr)) continue;
        } catch (const std::exception&) {
          continue;
        }
        if (local_duals.size() == sources[c].size() + 1) {
          for (std::size_t k = 0; k < sources[c].size(); ++k) next[sources[c][k]] = local_duals[k];
          reservoir[c] = local_duals.back();
        }
        after[c].clear();
        for (const auto& arc : improved) {
          if (arc.i == cell.rows()) continue;
          const int j = arc.j < cell.cols() ? targets[arc.j] : m;
          if (arc.f > 0) {
            if (j != m) after[c].push_back({sources[c][arc.i], j, arc.f});
          } else if (ties) {
            tied[c].push_back({sources[c][arc.i], j, 0.});
          }
        }
        continue;
      }
      try {
        const auto result = solveCostRows((int)a.size(), (int)b.size(), fill, a.data(), b.data(), local);
        if (result.status != Status::optimal) continue;
        after[c].clear();
        for (std::size_t k = 0; k < result.size(); ++k)
          after[c].push_back({sources[c][result.source[k]], targets[result.target[k]], result.mass[k]});
      } catch (const std::exception&) {
        // A rounded local quota may be infeasible. Keep this cell's previous
        // feasible shipments; the final global solve uses exact capacities.
        after[c] = before[c];
      }
    }
    partialCheckStop(stop);
    stats.local_problems += problems;
    if (duals) {
      reservoir.erase(std::remove_if(reservoir.begin(), reservoir.end(), [](double v) { return std::isnan(v); }),
                      reservoir.end());
      if (!reservoir.empty()) {
        std::nth_element(reservoir.begin(), reservoir.begin() + reservoir.size() / 2, reservoir.end());
        next[n] = reservoir[reservoir.size() / 2];
      }
      duals->swap(next);
    }
    arcs.clear();
    for (const auto& local : after) arcs.insert(arcs.end(), local.begin(), local.end());
    completePartialReservoirs(level, arcs);
    if (ties) {
      ties->clear();
      for (const auto& local : tied) ties->insert(ties->end(), local.begin(), local.end());
    }
  }

  inline void partialMultiscaleStart(const PartialLevel& fine, const Options& options, Stats& stats,
                                      MatrixStart& start, const PartialLevelSolver& solve = {}) {
    partialCheckStop(start.stop);
    const int n = fine.rows(), m = fine.cols(), group = 4;
    std::vector<PlanArc> current;
    if (std::max(n, m) > options.min_size && std::max(n, m) > 1) {
      const auto coarse = coarsenPartial(fine, group);
      MatrixStart seed;
      seed.stop = start.stop;
      partialMultiscaleStart(coarse, options, stats, seed, solve);
      SimplexOptions so;
      so.stop = start.stop;
      if (options.pool > 0) so.pool_cap = options.pool;
      if (options.helpers >= 0) so.pricing_helpers = options.helpers;
      std::vector<PlanArc> arcs;
      std::vector<double> coarse_duals;
      if (solve) {
        solve(coarse, seed, so, arcs, &coarse_duals);
        // Every point starts from the potential of its cluster.
        if ((int)coarse_duals.size() == coarse.rows() + 1) {
          start.offsets.resize(n + 1);
          for (int i = 0; i < n; ++i) start.offsets[i] = coarse_duals[i / group];
          start.offsets[n] = coarse_duals.back();
        }
      } else {
        PoolSimplex<PartialLevel> solver(coarse, coarse.rows() + 1, coarse.cols() + 1);
        solver.supply(coarse.a.data(), coarse.b.data());
        solver.initialArcs(seed.source, seed.target);
        const auto status = solver.run(coarse.pricer(), so);
        if (status == decltype(solver)::OPTIMAL || status == decltype(solver)::STALLED)
          solver.forEachFlow([&](int i, int j, double mass) { arcs.push_back({i, j, mass}); });
      }
      partialCheckStop(start.stop);
      ++stats.levels;
      std::vector<int> rows, cols;
      partialForest(coarse, arcs, rows, cols);
      for (std::size_t k = 0; k < rows.size(); ++k) {
        const int i0 = rows[k] == coarse.rows() ? n : rows[k] * group;
        const int i1 = rows[k] == coarse.rows() ? n + 1 : std::min(n, i0 + group);
        const int j0 = cols[k] == coarse.cols() ? m : cols[k] * group;
        const int j1 = cols[k] == coarse.cols() ? m + 1 : std::min(m, j0 + group);
        std::vector<std::pair<double, std::pair<int, int>>> candidates;
        for (int i = i0; i < i1; ++i)
          for (int j = j0; j < j1; ++j) candidates.push_back({fine.cost(i, j), {i, j}});
        std::sort(candidates.begin(), candidates.end());
        for (const auto& candidate : candidates) {
          start.source.push_back(candidate.second.first);
          start.target.push_back(candidate.second.second);
        }
      }
      // With a price, what the reservoir row keeps after the coarse
      // shipments goes to the reservoir column.
      if (fine.priced) {
        start.source.push_back(n);
        start.target.push_back(m);
      }
      greedyShip(fine.a.data(), n + 1, fine.b.data(), m + 1, start.source, start.target, current);
    }
    if (current.empty()) {
      start.offsets.clear();
      return;
    }
    // A level that fits in one cell is solved whole right after its start.
    std::vector<PlanArc> ties;
    if (options.method == Method::decomposition && std::max(n, m) > options.cell) {
      for (int sweep = 0; sweep < options.sweeps; ++sweep)
        partialSweep(fine, current, options.cell, sweep & 1, options, stats, start.stop, solve,
                     solve ? &start.offsets : nullptr, solve ? &ties : nullptr);
    }
    partialForest(fine, current, start.source, start.target, &ties);
  }

}  // namespace deblais::detail

#endif
