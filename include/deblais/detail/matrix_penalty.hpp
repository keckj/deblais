// SPDX-License-Identifier: MIT OR Apache-2.0
/// @file matrix_penalty.hpp
/// @brief Unbalanced transport on a dense matrix of costs, or on costs that a function writes
///        row by row, under the penalties other than the total variation: the ground that the
///        solve of two clouds reads, made of the costs given.
#ifndef DEBLAIS_DETAIL_MATRIX_PENALTY_HPP
#define DEBLAIS_DETAIL_MATRIX_PENALTY_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "../matrix.hpp"
#include "formula_cloud.hpp"
#include "smooth_penalty.hpp"

namespace deblais::detail {

/// The ground of the penalties other than the total variation (smoothPenaltyPlan) for a
/// dense matrix of costs: no geometry, the pairs are read one by one.
struct DenseGround {
  DenseMatrix matrix;
  const double* mass[2] = {nullptr, nullptr};
  std::vector<double> kept;    // the costs of the nodes kept, when some are left out
  const double* at = nullptr;  // the costs of the nodes kept, row by row
  forest::Given given;         // the same, as the solver reads them

  std::size_t size(int s) const { return (std::size_t)(s ? matrix.cols : matrix.rows); }
  const double* masses(int s) const { return mass[s]; }
  double exponent() const { return std::numeric_limits<double>::quiet_NaN(); }  // costs given have none
  void check() const {}
  bool order(std::vector<int>*, std::vector<double>&) const { return false; }
  void keep(const std::vector<int> index[2], bool) {
    at = matrix.values;
    given.dense = at;
    given.n2 = (int)index[1].size();
    if (index[0].size() == size(0) && index[1].size() == size(1)) return;
    const std::size_t n1 = index[0].size(), n2 = index[1].size();
    kept.resize(n1 * n2);
    DEBLAIS_OMP(parallel for schedule(static) if (n1 * n2 >= 65536))
    for (std::size_t i = 0; i < n1; ++i) {
      const double* row = matrix.values + (std::size_t)index[0][i] * matrix.cols;
      for (std::size_t j = 0; j < n2; ++j) kept[i * n2 + j] = row[index[1][j]];
    }
    at = kept.data();
    given.dense = at;
  }
  void set(forest::Problem& P) const {
    P.dim = 0;
    P.dense = &given;
  }
  /// As CloudGround::least, over the costs given.
  void least(int s, const std::vector<int>* who, const std::vector<int>* others, const double* G, double* out) const {
    const std::size_t count = who ? who->size() : size(s), over = others ? others->size() : size(1 - s);
    const std::size_t cols = (std::size_t)matrix.cols;
    DEBLAIS_OMP(parallel for schedule(static) if (count * over >= 65536))
    for (std::size_t k = 0; k < count; ++k) {
      const std::size_t mine = who ? (std::size_t)(*who)[k] : k;
      double best = forest::INF;
      for (std::size_t l = 0; l < over; ++l) {
        const std::size_t other = others ? (std::size_t)(*others)[l] : l;
        const double cost = s ? matrix.values[other * cols + mine] : matrix.values[mine * cols + other];
        best = std::min(best, cost - G[l]);
      }
      out[k] = best;
    }
  }
};

/// The ground of the penalties other than the total variation for costs that a function writes
/// row by row (a cost of one's own): no matrix is held, and each pricing writes the rows again.
struct RowsGround {
  int rows = 0, cols = 0;
  RowCosts costs;  // over the nodes given
  const double* mass[2] = {nullptr, nullptr};
  const std::vector<int>* index[2] = {nullptr, nullptr};  // the nodes kept, nullptr: all of them
  forest::Given given;                                    // over the nodes kept

  std::size_t size(int s) const { return (std::size_t)(s ? cols : rows); }
  const double* masses(int s) const { return mass[s]; }
  double exponent() const { return std::numeric_limits<double>::quiet_NaN(); }  // costs given have none
  void check() const {}
  bool order(std::vector<int>*, std::vector<double>&) const { return false; }
  /// The costs of the source i and the targets j to j + count - 1, all counted among the nodes
  /// kept. The targets kept are in their order: those that follow one another are written at once.
  static void keptRow(const void* self, int i, int j, int count, double* out) {
    const RowsGround& g = *static_cast<const RowsGround*>(self);
    const int source = g.index[0] ? (*g.index[0])[i] : i;
    if (!g.index[1]) {
      g.costs.fill(g.costs.self, source, j, count, out);
      return;
    }
    const std::vector<int>& targets = *g.index[1];
    for (int k = j, end = j + count; k < end;) {
      int run = 1;
      while (k + run < end && targets[k + run] == targets[k] + run) ++run;
      g.costs.fill(g.costs.self, source, targets[k], run, out + (k - j));
      k += run;
    }
  }
  void keep(const std::vector<int> index_[2], bool) {
    for (int s = 0; s < 2; ++s) index[s] = index_[s].size() == size(s) ? nullptr : &index_[s];
    given.n2 = (int)index_[1].size();
    given.fill = &keptRow;
    given.self = this;
  }
  void set(forest::Problem& P) const {
    P.dim = 0;
    P.dense = &given;
  }
  /// As CloudGround::least, over the costs written by the function.
  void least(int s, const std::vector<int>* who, const std::vector<int>* others, const double* G, double* out) const {
    const std::size_t count = who ? who->size() : size(s), over = others ? others->size() : size(1 - s);
    if (s == 0) {
      DEBLAIS_OMP(parallel if (count * over >= 65536))
      {
        std::vector<double> room((std::size_t)cols);
        DEBLAIS_OMP(for schedule(static))
        for (std::size_t k = 0; k < count; ++k) {
          costs.fill(costs.self, who ? (*who)[k] : (int)k, 0, cols, room.data());
          double best = forest::INF;
          for (std::size_t l = 0; l < over; ++l) best = std::min(best, room[others ? (*others)[l] : l] - G[l]);
          out[k] = best;
        }
      }
      return;
    }
    // A target reads its column: each row is written once, and the threads keep the least of theirs.
    std::fill_n(out, count, forest::INF);
    DEBLAIS_OMP(parallel if (count * over >= 65536))
    {
      std::vector<double> room((std::size_t)cols), best(count, forest::INF);
      DEBLAIS_OMP(for schedule(static) nowait)
      for (std::size_t l = 0; l < over; ++l) {
        costs.fill(costs.self, others ? (*others)[l] : (int)l, 0, cols, room.data());
        for (std::size_t k = 0; k < count; ++k) best[k] = std::min(best[k], room[who ? (*who)[k] : k] - G[l]);
      }
      DEBLAIS_OMP(critical)
      for (std::size_t k = 0; k < count; ++k) out[k] = std::min(out[k], best[k]);
    }
  }
};

/// The ground of the penalties other than the total variation for a formula of two clouds that
/// grows with the gaps of the points (SymbolicCost, monotone): the solver searches boxes of
/// targets, as between two clouds under |x - y|^p, with the cost of the formula.
struct SymbolicGround {
  SymbolicCost cost;
  const Cloud* clouds[2] = {nullptr, nullptr};
  std::vector<double> points[2];  // the nodes kept, where they are not the points given
  forest::Formula formula;        // over the nodes kept
  forest::Given given;
  std::vector<double> scaled[2];  // the nodes kept, at S x and S y (SymbolicCost::power)
  forest::Native native;

  std::size_t size(int s) const { return clouds[s]->size; }
  const double* masses(int s) const { return clouds[s]->masses; }
  double exponent() const { return std::numeric_limits<double>::quiet_NaN(); }  // a formula has none
  void check() const {
    checkPoints(*clouds[0], cost.dim, "source");
    checkPoints(*clouds[1], cost.dim, "target");
  }
  bool order(std::vector<int>*, std::vector<double>&) const { return false; }
  void keep(const std::vector<int> index[2], bool moved) {
    const int dim = cost.dim;
    const double* at[2];
    for (int s = 0; s < 2; ++s) {
      const Cloud& cloud = *clouds[s];
      at[s] = cloud.points;
      if (!moved && index[s].size() == cloud.size) continue;
      points[s].resize(index[s].size() * dim);
      for (std::size_t k = 0; k < index[s].size(); ++k)
        for (int d = 0; d < dim; ++d) points[s][k * dim + d] = cloud.points[(std::size_t)index[s][k] * dim + d];
      at[s] = points[s].data();
    }
    formula.kernel = cost.kernel;
    formula.dim = dim;
    formula.x = at[0];
    formula.y = at[1];
    formula.slack = 1e-13 * spread(at[0], index[0].size(), at[1], index[1].size());
    given.n2 = (int)index[1].size();
    given.formula = &formula;
    native.dim = 0;
    if (cost.power > 0 && std::isfinite(cost.power) && cost.scale.size() == (std::size_t)dim) {
      for (int s = 0; s < 2; ++s) {
        scaled[s].resize(index[s].size() * dim);
        for (std::size_t k = 0; k < scaled[s].size(); ++k) scaled[s][k] = at[s][k] * cost.scale[k % dim];
      }
      native.x = scaled[0].data();
      native.y = scaled[1].data();
      native.dim = dim;
      native.p = cost.power;
    }
  }
  /// The largest cost of a pair, or more: the corners of the box of both clouds apart.
  double spread(const double* x, std::size_t n1, const double* y, std::size_t n2) const {
    const int dim = cost.dim;
    if (n1 == 0 || n2 == 0) return 0;
    std::vector<double> lo(dim, forest::INF), hi(dim, -forest::INF);
    for (int s = 0; s < 2; ++s)
      for (std::size_t i = 0, n = s ? n2 : n1; i < n; ++i)
        for (int k = 0; k < dim; ++k) {
          const double v = (s ? y : x)[i * dim + k];
          lo[k] = std::min(lo[k], v);
          hi[k] = std::max(hi[k], v);
        }
    double far, near;
    cost.kernel(lo.data(), hi.data(), 1, &far);
    cost.kernel(lo.data(), lo.data(), 1, &near);
    return std::max(std::abs(far), std::abs(near));
  }
  void set(forest::Problem& P) const {
    P.dim = 0;
    P.dense = &given;
    P.native = native.dim ? &native : nullptr;
  }
  /// As CloudGround::least, by boxes over the points of the other side.
  void least(int s, const std::vector<int>* who, const std::vector<int>* others, const double* G, double* out) const {
    const int dim = cost.dim;
    std::vector<double> held[2];
    const double* from[2];
    std::size_t count[2];
    const std::vector<int>* list[2] = {who, others};
    for (int k = 0; k < 2; ++k) {
      const Cloud& cloud = *clouds[k ? 1 - s : s];
      from[k] = cloud.points;
      count[k] = cloud.size;
      if (!list[k]) continue;
      count[k] = list[k]->size();
      held[k].resize(count[k] * dim);
      for (std::size_t i = 0; i < count[k]; ++i)
        for (int d = 0; d < dim; ++d) held[k][i * dim + d] = cloud.points[(std::size_t)(*list[k])[i] * dim + d];
      from[k] = held[k].data();
    }
    forest::Formula c;
    c.kernel = cost.kernel;
    c.dim = dim;
    c.slack = formula.slack;
    forest::transformFormula(c, s == 1, (int)count[0], from[0], (int)count[1], from[1], G, out);
  }
};

/// The options of the solve of two clouds that a solve of costs given passes on.
inline Options smoothOptions(const MatrixOptions& options) {
  if (options.unbalanced_target && !options.unbalanced)
    throw std::invalid_argument("deblais: unbalanced_target needs unbalanced, the penalty of the sources");
  Options o;
  o.unbalanced = options.unbalanced;
  o.unbalanced_target = options.unbalanced_target;
  o.penalty = options.penalty;
  o.penalty_function = options.penalty_function;
  o.penalty_function_target = options.penalty_function_target;
  o.penalty_law = options.penalty_law;
  o.penalty_law_target = options.penalty_law_target;
  o.start_source = options.start_source;
  o.start_target = options.start_target;
  o.transported_mass = options.transported_mass;
  o.flows = options.flows;
  o.potentials = options.potentials;
  o.threads = options.threads;
  return o;
}

/// solveMatrix() under a penalty other than the total variation.
inline Plan smoothMatrixPlan(DenseMatrix matrix, const double* a, const double* b, const MatrixOptions& options,
                             Clock::time_point start) {
  const ThreadScope scope(options.threads);
  const Options o = smoothOptions(options);
  const std::size_t pairs = (std::size_t)matrix.rows * matrix.cols;
  for (std::size_t k = 0; k < pairs; ++k)
    if (matrix.values[k] < 0) throw std::invalid_argument("deblais: unbalanced transport needs nonnegative costs");
  DenseGround ground;
  ground.matrix = matrix;
  ground.mass[0] = a;
  ground.mass[1] = b;
  Plan plan = smoothPenaltyPlan<1>(ground, o);
  plan.stats.threads = maxThreads();
  plan.stats.seconds = seconds(start);
  return plan;
}

/// solveCost() under a penalty other than the total variation: every pair is written once to
/// check it, then again at each pricing, and no matrix is held.
inline Plan smoothRowsPlan(int rows, int cols, RowCosts costs, const double* a, const double* b,
                           const MatrixOptions& options, Clock::time_point start) {
  const ThreadScope scope(options.threads);
  const Options o = smoothOptions(options);
  bool finite = true, nonnegative = true;
  DEBLAIS_OMP(parallel reduction(&& : finite, nonnegative))
  {
    std::vector<double> room((std::size_t)cols);
    DEBLAIS_OMP(for schedule(static))
    for (int i = 0; i < rows; ++i) {
      costs.fill(costs.self, i, 0, cols, room.data());
      for (double value : room) {
        finite = finite && std::isfinite(value);
        nonnegative = nonnegative && !(value < 0);
      }
    }
  }
  if (!finite) throw std::invalid_argument("deblais: custom cost must return a finite value for every pair");
  if (!nonnegative) throw std::invalid_argument("deblais: unbalanced transport needs nonnegative costs");
  RowsGround ground;
  ground.rows = rows;
  ground.cols = cols;
  ground.costs = costs;
  ground.mass[0] = a;
  ground.mass[1] = b;
  Plan plan = smoothPenaltyPlan<1>(ground, o);
  plan.stats.threads = maxThreads();
  plan.stats.seconds = seconds(start);
  return plan;
}

/// solveSymbolic() of a monotone formula under a penalty other than the total variation: its
/// costs are checked by boxes (the least of each row, the largest of all), then solved as two
/// clouds are, with the formula in place of |x - y|^p.
inline Plan smoothSymbolicPlan(const SymbolicCost& cost, const Cloud& x, const Cloud& y, const MatrixOptions& options,
                               Clock::time_point start) {
  const ThreadScope scope(options.threads);
  const Options o = smoothOptions(options);
  SymbolicGround ground;
  ground.cost = cost;
  ground.clouds[0] = &x;
  ground.clouds[1] = &y;
  ground.check();
  if (x.size > 0 && y.size > 0) {
    const double most = ground.spread(x.points, x.size, y.points, y.size);
    std::vector<double> zero(y.size, 0.0), least(x.size);
    ground.least(0, nullptr, nullptr, zero.data(), least.data());
    bool finite = std::isfinite(most), nonnegative = true;
    for (double value : least) {
      finite = finite && std::isfinite(value);
      nonnegative = nonnegative && !(value < 0);
    }
    if (!finite) throw std::invalid_argument("deblais: custom cost must return a finite value for every pair");
    if (!nonnegative) throw std::invalid_argument("deblais: unbalanced transport needs nonnegative costs");
  }
  Plan plan = smoothPenaltyPlan<1>(ground, o);
  plan.stats.threads = maxThreads();
  plan.stats.seconds = seconds(start);
  return plan;
}

/// The plan of the clouds S x and S y under |x - y|^power, with the transport of the formula
/// (SymbolicCost::power). False without a statement, or when the clouds are refused.
inline bool symbolicGuide(const SymbolicCost& cost, const Cloud& x, const Cloud& y, const MatrixOptions& options,
                          Plan& guide) {
  const int dim = cost.dim;
  if (!(cost.power > 0) || !std::isfinite(cost.power) || cost.scale.size() != (std::size_t)dim) return false;
  for (const double w : cost.scale)
    if (!std::isfinite(w)) return false;
  // A statement that is wrong makes it a worse start, and nothing more: the formula prices and
  // certifies.
  std::vector<double> points[2];
  const Cloud* clouds[2] = {&x, &y};
  for (int s = 0; s < 2; ++s) {
    points[s].resize(clouds[s]->size * dim);
    for (std::size_t k = 0; k < points[s].size(); ++k) points[s][k] = clouds[s]->points[k] * cost.scale[k % dim];
  }
  Options o;
  o.p = cost.power;
  o.flows = options.flows;
  o.threads = options.threads;
  o.mass_tolerance = options.mass_tolerance;
  o.mass_sum_epsilon = options.mass_sum_epsilon;
  o.transported_mass = options.transported_mass;
  o.unbalanced = options.unbalanced;
  o.unbalanced_target = options.unbalanced_target;
  try {
    guide = solve(dim, Cloud{points[0].data(), x.size, x.masses}, Cloud{points[1].data(), y.size, y.masses}, o);
  } catch (const std::invalid_argument&) {
    return false;  // what the clouds refuse, the formula reports itself
  } catch (const std::runtime_error&) {
    return false;
  }
  return guide.status == Status::optimal;
}

/// matrixPlan() of a formula, from its guide when there is one. row_of and col_of give the
/// index of each point in the problem solved, or are null for the given order. The pricer
/// prices the partial transports too when `partial_pricer`.
template <class Cost>
Plan symbolicMatrixPlan(int rows, int cols, const Cost& cost, const Pricer& pricer, const double* a, const double* b,
                        const MatrixOptions& options, Clock::time_point start, const Plan* guide,
                        const std::vector<int>* row_of, const std::vector<int>* col_of, bool partial_pricer) {
  const auto row = [&](int i) { return row_of ? (*row_of)[i] : i; };
  const auto col = [&](int j) { return col_of ? (*col_of)[j] : j; };
  if (!options.unbalanced && !options.transported_mass) {
    MatrixStart warm;
    if (guide) {
      for (std::size_t k = 0; k < guide->size(); ++k) {
        warm.source.push_back(row(guide->source[k]));
        warm.target.push_back(col(guide->target[k]));
      }
      leafEliminationOrder(rows, cols, warm.source, warm.target);
      // f + g <= c for the guide: u = -f places its components against each other.
      if (guide->potential_source.size() == (std::size_t)rows) {
        warm.offsets.resize(rows);
        for (int i = 0; i < rows; ++i) warm.offsets[row(i)] = -guide->potential_source[i];
      }
    }
    return matrixPlan(rows, cols, cost, pricer, a, b, options, start, nullptr, guide ? &warm : nullptr);
  }
  PartialStrategy strategy;
  if (partial_pricer) strategy.pricer = pricer;
  if (guide)
    // The arcs of the guide, then those of the reservoirs, as a forest. The masses of the guide
    // are those of the clouds, and the supplies of the simplex may be scaled: only the arcs, and
    // the cycles their flows cancel, are kept.
    strategy.initialize = [&](const std::vector<double>& supply, const std::vector<double>& demand, double,
                              MatrixStart& begin, Stats&) {
      long double given = 0, held = 0;
      for (int i = 0; i < rows; ++i) {
        given += a ? a[i] : 1.0 / rows;
        held += supply[i];
      }
      const double scale = given > 0 ? (double)(held / given) : 1.0;
      std::vector<double> ra(supply), rb(demand.size());
      for (std::size_t j = 0; j < demand.size(); ++j) rb[j] = -demand[j];
      std::vector<PlanArc> arcs;
      const auto ship = [&](int i, int j, double most) {
        const double f = std::min(most, std::min(ra[i], rb[j]));
        if (!(f > 0)) return;
        ra[i] -= f;
        rb[j] -= f;
        arcs.push_back({i, j, f});
      };
      const double inf = std::numeric_limits<double>::infinity();
      for (std::size_t k = 0; k < guide->size(); ++k)
        ship(row(guide->source[k]), col(guide->target[k]), guide->mass[k] * scale);
      for (int i = 0; i < rows; ++i) ship(i, cols, inf);
      for (int j = 0; j < cols; ++j) ship(rows, j, inf);
      ship(rows, cols, inf);
      // The potentials of the guide, and that of its mass when partial, as for MatrixStart.
      if (!options.unbalanced && guide->potential_source.size() == (std::size_t)rows && guide->potential_mass) {
        begin.offsets.resize(rows + 1);
        for (int i = 0; i < rows; ++i) begin.offsets[row(i)] = -guide->potential_source[i];
        begin.offsets[rows] = *guide->potential_mass;
      }
      ForestBuilder<1, Squared> forest;
      forest.buildWithCost(rows + 1, cols + 1, arcs, begin.source, begin.target,
                           [&](int i, int j) { return i == rows || j == cols ? 0.0 : cost.cost(i, j); });
    };
  return matrixPlan(rows, cols, cost, pricer, a, b, options, start, &strategy);
}

/// The coarse problems of a formula without a guide group FORMULA_COARSE_GROUP consecutive points
/// of the spatial order, down to FORMULA_COARSE_MIN points a side.
constexpr int FORMULA_COARSE_GROUP = 4, FORMULA_COARSE_MIN = 1024, FORMULA_COARSE_DEPTH = 12;

/// The largest ratio of the mean cost from a point to its cluster to the mean cost of the coarse
/// plan at which the coarse plan guides the fine one. Clusters nearly as wide as the moves of the
/// mass say little of where it goes: the plan they give then takes up to 5 times as many pivots
/// as the start of the simplex. MEASURE: |x - y|^2, 5000 and 20 000 points a side, two threads,
/// time with the guide against without. Below the ratio: 0.26 to 0.34 in the plane, 2.5 to 2.8
/// times faster at 20 000 points; 0.32 to 0.49 for two samples of one cube in dimension 3, 1.5 to
/// 1.7; 0.0002 to 0.1 for clouds apart, 2 to 44; 0.001 for two surfaces apart in dimension 9 and
/// 16, 5 to 7. Above: 0.56 to 1.05 for cubes from dimension 3 to 16, 1.5 to 4.5 times slower; 0.59
/// to 0.70 for one cube sampled twice in dimension 9 and 16, 1.1 to 1.4. One case falls on the
/// wrong side: one cube sampled twice in dimension 5 at 20 000 points (0.62, 1.35 times faster with
/// it). A cube and its shift in dimension 9 (0.42 to 0.53) is left to formula_coarse_centered.
inline double formula_coarse_spread = 0.55;
/// The same ratio against the cost of the plan less the cost between the barycenters of the clouds:
/// a cloud and its shift spread out in dimension 9 or more read far below formula_coarse_spread
/// while the guide makes them slower. MEASURE: see formula_coarse_spread; centred, the shifted
/// cubes read as the cubes: 0.56 to 0.83 in dimension 3 to 5 (the guide 1.6 to 9 times faster),
/// 0.91 to 1.1 in dimension 9 and 16 (1.7 to 2.7 times slower). With this test, a shift of half a
/// width in dimension 9: 1.3 s instead of 2.2 s at 5000 points, 19.5 s instead of 32.7 s at 20 000;
/// a shift of three widths in dimension 16, 35 s instead of 97 s; cubes, Gaussian mixtures and
/// surfaces, and every shift in dimension 3 and 5, take the same pivots as without it.
inline double formula_coarse_centered = 0.87;

inline Plan boxedSymbolicPlan(const SymbolicCost& cost, const Cloud& x, const Cloud& y, const MatrixOptions& options,
                              Clock::time_point start, const Plan* stated, int depth);

/// A guide for the boxes of a formula without a stated form: the plan of the formula between
/// clusters of FORMULA_COARSE_GROUP consecutive points (si, tj: the spatial orders), each at its
/// point nearest to the barycenter of its masses, and, within each of its arcs, the pairs of the
/// clusters by increasing cost, given the mass of the arc. In the given order of the points.
inline bool coarseSymbolicGuide(const SymbolicCost& cost, const Cloud& x, const Cloud& y, const MatrixOptions& options,
                                const std::vector<int>& si, const std::vector<int>& tj, const FormulaCloudCost& boxes,
                                int depth, Plan& guide) {
  const int dim = cost.dim, rows = (int)x.size, cols = (int)y.size, G = FORMULA_COARSE_GROUP;
  if (depth >= FORMULA_COARSE_DEPTH || std::max(rows, cols) <= FORMULA_COARSE_MIN) return false;
  // Masses in the spatial order: the given ones, or the uniform ones of a cloud without them.
  std::vector<double> mass[2];
  std::vector<double> points[2], weights[2];
  const Cloud* clouds[2] = {&x, &y};
  const std::vector<int>* orders[2] = {&si, &tj};
  for (int s = 0; s < 2; ++s) {
    const Cloud& c = *clouds[s];
    const int count = (int)c.size, clusters = (count + G - 1) / G;
    mass[s].resize(count);
    for (int k = 0; k < count; ++k) mass[s][k] = c.masses ? c.masses[(*orders[s])[k]] : 1.0 / count;
    points[s].resize((std::size_t)clusters * dim);
    weights[s].resize(clusters);
    for (int q = 0; q < clusters; ++q) {
      const int lo = q * G, hi = std::min(count, lo + G);
      long double total = 0;
      for (int k = lo; k < hi; ++k) total += mass[s][k];
      weights[s][q] = (double)total;
      std::vector<long double> center(dim, 0);
      for (int k = lo; k < hi; ++k) {
        const long double w = total > 0 ? mass[s][k] / total : 1.0L / (hi - lo);
        for (int d = 0; d < dim; ++d) center[d] += w * c.points[(std::size_t)(*orders[s])[k] * dim + d];
      }
      // A point of the cloud, where the formula is surely defined.
      int best = lo;
      long double nearest = std::numeric_limits<long double>::infinity();
      for (int k = lo; k < hi; ++k) {
        long double distance = 0;
        for (int d = 0; d < dim; ++d) {
          const long double t = c.points[(std::size_t)(*orders[s])[k] * dim + d] - center[d];
          distance += t * t;
        }
        if (distance < nearest) {
          nearest = distance;
          best = k;
        }
      }
      std::copy_n(c.points + (std::size_t)(*orders[s])[best] * dim, dim, points[s].data() + (std::size_t)q * dim);
    }
  }
  const int crows = (int)weights[0].size(), ccols = (int)weights[1].size();
  Plan coarse;
  try {
    coarse = boxedSymbolicPlan(cost, Cloud{points[0].data(), (std::size_t)crows, weights[0].data()},
                               Cloud{points[1].data(), (std::size_t)ccols, weights[1].data()}, options, Clock::now(),
                               nullptr, depth + 1);
  } catch (const std::invalid_argument&) {
    return false;
  } catch (const std::runtime_error&) {
    return false;
  }
  if (coarse.status != Status::optimal) return false;
  {
    // The coarse plan guides only where the clusters are small next to the moves of the mass.
    long double spread = 0;
    for (int s = 0; s < 2; ++s) {
      const Cloud& c = *clouds[s];
      for (int k = 0; k < (int)c.size; ++k) {
        const double* point = c.points + (std::size_t)(*orders[s])[k] * dim;
        const double* centre = points[s].data() + (std::size_t)(k / G) * dim;
        double there, back;
        cost.kernel(point, centre, 1, &there);
        cost.kernel(centre, point, 1, &back);
        spread += mass[s][k] * 0.5L * ((long double)there + back);
      }
    }
    // The mean over both sides against the mean of the plan, which carries the mass of one.
    if (!(spread <= formula_coarse_spread * (long double)coarse.cost * 2)) return false;
    // A shift of the whole cloud moves every cluster alike: what the guide can tell is what is left
    // of the plan once the barycenters meet.
    long double total[2] = {0, 0};
    std::vector<long double> mean[2];
    std::vector<double> centre[2];
    for (int s = 0; s < 2; ++s) {
      mean[s].assign(dim, 0);
      for (std::size_t q = 0; q < weights[s].size(); ++q) {
        total[s] += weights[s][q];
        for (int d = 0; d < dim; ++d) mean[s][d] += weights[s][q] * (long double)points[s][q * dim + d];
      }
      centre[s].resize(dim);
      for (int d = 0; d < dim; ++d) centre[s][d] = total[s] > 0 ? (double)(mean[s][d] / total[s]) : 0.0;
    }
    double there, back;
    cost.kernel(centre[0].data(), centre[1].data(), 1, &there);
    cost.kernel(centre[1].data(), centre[0].data(), 1, &back);
    const long double shift = 0.5L * ((long double)there + back) * total[0];
    if (std::isfinite((double)shift) &&
        !(spread <= formula_coarse_centered * ((long double)coarse.cost - std::max(shift, 0.0L)) * 2))
      return false;
  }
  // The arcs of the coarse plan as a forest from its leaves, then within each the pairs of its
  // clusters by increasing cost, each given what the arc and both points still hold.
  std::vector<int> cs(coarse.source), ct(coarse.target);
  std::vector<double> quota(coarse.mass);
  {
    std::vector<std::size_t> index(cs.size());
    std::iota(index.begin(), index.end(), (std::size_t)0);
    std::vector<int> ls(cs), lt(ct);
    leafEliminationOrder(crows, ccols, ls, lt);
    if (ls != cs || lt != ct) {
      // The same arcs in another order: find the mass of each.
      std::vector<std::pair<std::pair<int, int>, double>> keyed(cs.size());
      for (std::size_t k = 0; k < cs.size(); ++k) keyed[k] = {{cs[k], ct[k]}, quota[k]};
      std::sort(keyed.begin(), keyed.end());
      for (std::size_t k = 0; k < ls.size(); ++k) {
        const auto it = std::lower_bound(keyed.begin(), keyed.end(), std::pair{std::pair{ls[k], lt[k]}, -1.0},
                                         [](const auto& u, const auto& v) { return u.first < v.first; });
        quota[k] = it->second;
      }
      cs.swap(ls);
      ct.swap(lt);
    }
  }
  std::vector<double> ra(mass[0]), rb(mass[1]);
  std::vector<std::pair<double, std::pair<int, int>>> candidates;
  for (std::size_t k = 0; k < cs.size(); ++k) {
    candidates.clear();
    const int i0 = cs[k] * G, i1 = std::min(rows, i0 + G), j0 = ct[k] * G, j1 = std::min(cols, j0 + G);
    for (int i = i0; i < i1; ++i)
      for (int j = j0; j < j1; ++j) candidates.push_back({boxes.cost(i, j), {i, j}});
    std::sort(candidates.begin(), candidates.end());
    double left = quota[k];
    for (const auto& candidate : candidates) {
      const int i = candidate.second.first, j = candidate.second.second;
      const double f = std::min(left, std::min(ra[i], rb[j]));
      if (!(f > 0)) continue;
      ra[i] -= f;
      rb[j] -= f;
      left -= f;
      guide.source.push_back(si[i]);
      guide.target.push_back(tj[j]);
      guide.mass.push_back(f);
      if (!(left > 0)) break;
    }
  }
  if (coarse.potential_source.size() == (std::size_t)crows) {
    guide.potential_source.assign(rows, 0.0);
    for (int k = 0; k < rows; ++k) guide.potential_source[si[k]] = coarse.potential_source[k / G];
  }
  guide.potential_mass = coarse.potential_mass;
  guide.status = Status::optimal;
  return true;
}

/// The plan of a monotone formula, priced and certified by boxes, from `stated` when given, else
/// from its coarse problems.
inline Plan boxedSymbolicPlan(const SymbolicCost& cost, const Cloud& x, const Cloud& y, const MatrixOptions& options,
                              Clock::time_point start, const Plan* stated, int depth) {
  const int dim = cost.dim, rows = (int)x.size, cols = (int)y.size;
  checkMatrixShape(rows, cols);
  // The points in a spatial order, which keeps the boxes of consecutive targets small, and the
  // clusters of the coarse problems too: each leaf is ordered again, down to these.
  const int units[3] = {FormulaCloudCost::LEAF, FormulaCloudCost::LEAF * FormulaCloudCost::GROUP,
                        FormulaCloudCost::LEAF * FormulaCloudCost::GROUP * FormulaCloudCost::SUPER};
  const auto ordered = [&](const Cloud& c) {
    std::vector<int> order = formulaOrder(c.points, (int)c.size, dim, units);
    const int fine[3] = {FORMULA_COARSE_GROUP, FORMULA_COARSE_GROUP, FORMULA_COARSE_GROUP};
    std::vector<double> leaf;
    for (int lo = 0; lo < (int)c.size; lo += FormulaCloudCost::LEAF) {
      const int count = std::min((int)c.size - lo, (int)FormulaCloudCost::LEAF);
      leaf.resize((std::size_t)count * dim);
      for (int k = 0; k < count; ++k)
        std::copy_n(c.points + (std::size_t)order[lo + k] * dim, dim, leaf.data() + (std::size_t)k * dim);
      const std::vector<int> within = formulaOrder(leaf.data(), count, dim, fine);
      std::vector<int> moved(count);
      for (int k = 0; k < count; ++k) moved[k] = order[lo + within[k]];
      std::copy(moved.begin(), moved.end(), order.begin() + lo);
    }
    return order;
  };
  const std::vector<int> si = ordered(x), tj = ordered(y);
  std::vector<int> row_of(rows), col_of(cols);
  std::vector<double> xs((std::size_t)rows * dim), ys((std::size_t)cols * dim), as, bs;
  if (x.masses) as.resize(rows);
  if (y.masses) bs.resize(cols);
  for (int k = 0; k < rows; ++k) {
    row_of[si[k]] = k;
    std::copy_n(x.points + (std::size_t)si[k] * dim, dim, xs.data() + (std::size_t)k * dim);
    if (x.masses) as[k] = x.masses[si[k]];
  }
  for (int k = 0; k < cols; ++k) {
    col_of[tj[k]] = k;
    std::copy_n(y.points + (std::size_t)tj[k] * dim, dim, ys.data() + (std::size_t)k * dim);
    if (y.masses) bs[k] = y.masses[tj[k]];
  }
  // A formula that grows with the gaps is largest at the widest gap of each coordinate between the
  // clouds, and least at the narrowest: no pass over the pairs for its range. Those gaps need not
  // meet in one pair: when they make the range too wide, or a cost negative where unbalanced
  // transport needs none, the pairs decide, in a pass that stores none.
  double bound = 0, slack = 0;
  if (rows && cols) {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> lo[2], hi[2];
    for (int s = 0; s < 2; ++s) {
      lo[s].assign(dim, inf);
      hi[s].assign(dim, -inf);
      for (std::size_t k = 0, count = s ? cols : rows; k < count * dim; ++k) {
        const double v = (s ? ys : xs)[k];
        lo[s][k % dim] = std::min(lo[s][k % dim], v);
        hi[s][k % dim] = std::max(hi[s][k % dim], v);
      }
    }
    std::vector<double> widest(dim), narrowest(dim), zero(dim, 0.0);
    for (int d = 0; d < dim; ++d) {
      widest[d] = std::max(hi[0][d] - lo[1][d], hi[1][d] - lo[0][d]);
      narrowest[d] = std::max(0.0, std::max(lo[0][d] - hi[1][d], lo[1][d] - hi[0][d]));
    }
    double far, near;
    cost.kernel(widest.data(), zero.data(), 1, &far);
    cost.kernel(narrowest.data(), zero.data(), 1, &near);
    const double spread = std::max(std::abs(far), std::abs(near));
    const double padded = spread * (1 + 1e-12) + 1e-13 * spread;
    if (std::isfinite(padded) && padded <= std::numeric_limits<double>::max() / (4.0 * (rows + cols)) &&
        !(options.unbalanced && near < 0)) {
      bound = padded;
      slack = 1e-13 * spread;
    } else {
      double least = inf, largest = 0;
      bool finite = true;
      DEBLAIS_OMP(parallel for num_threads(passThreads(rows)) reduction(min : least) reduction(max : largest) \
                  reduction(&& : finite))
      for (int i = 0; i < rows; ++i) {
        double block[PRICE_BLOCK];
        for (int j = 0; j < cols; j += PRICE_BLOCK) {
          const int count = std::min<int>(PRICE_BLOCK, cols - j);
          cost.kernel(xs.data() + (std::size_t)i * dim, ys.data() + (std::size_t)j * dim, count, block);
          for (int k = 0; k < count; ++k) {
            finite = finite && std::isfinite(block[k]);
            least = std::min(least, block[k]);
            largest = std::max(largest, std::abs(block[k]));
          }
        }
      }
      if (!finite) throw std::invalid_argument("deblais: custom cost must return a finite value for every pair");
      if (options.unbalanced && least < 0)
        throw std::invalid_argument("deblais: unbalanced transport needs nonnegative costs");
      bound = checkCostBound(largest, rows + cols);
      slack = 1e-13 * bound;
    }
  }
  const FormulaCloudCost boxes(xs.data(), rows, ys.data(), cols, dim, cost.kernel, bound, slack);
  Plan coarse;
  const auto before = Clock::now();
  const bool guided = stated || coarseSymbolicGuide(cost, x, y, options, si, tj, boxes, depth, coarse);
  const double coarse_seconds = stated ? 0 : seconds(before);
  Plan plan = symbolicMatrixPlan(rows, cols, boxes, makeFormulaCloudPricer(boxes), x.masses ? as.data() : nullptr,
                                 y.masses ? bs.data() : nullptr, options, start,
                                 stated   ? stated
                                 : guided ? &coarse
                                          : nullptr,
                                 &row_of, &col_of, true);
  plan.stats.seconds_start += coarse_seconds;
  // Back to the given order.
  for (auto& i : plan.source) i = si[i];
  for (auto& j : plan.target) j = tj[j];
  std::vector<std::size_t> order(plan.size());
  std::iota(order.begin(), order.end(), (std::size_t)0);
  std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
    return std::pair{plan.source[i], plan.target[i]} < std::pair{plan.source[j], plan.target[j]};
  });
  const auto sources = plan.source, targets = plan.target;
  const auto mass = plan.mass;
  for (std::size_t k = 0; k < order.size(); ++k) {
    plan.source[k] = sources[order[k]];
    plan.target[k] = targets[order[k]];
    plan.mass[k] = mass[order[k]];
  }
  if (plan.potential_source.size() == (std::size_t)rows) {
    const auto f = plan.potential_source;
    for (int k = 0; k < rows; ++k) plan.potential_source[si[k]] = f[k];
  }
  if (plan.potential_target.size() == (std::size_t)cols) {
    const auto g = plan.potential_target;
    for (int k = 0; k < cols; ++k) plan.potential_target[tj[k]] = g[k];
  }
  return plan;
}

inline bool guidedSymbolicPlan(const SymbolicCost& cost, const Cloud& x, const Cloud& y, const MatrixOptions& options,
                               Plan& plan) {
  if (options.unbalanced && options.penalty != Penalty::total_variation) return false;
  const int dim = cost.dim, rows = (int)x.size, cols = (int)y.size;
  const bool boxed = cost.monotone && dim <= FORMULA_BOX_DIM;
  const auto start = Clock::now();
  Plan guide;
  const bool guided = symbolicGuide(cost, x, y, options, guide);
  if (!boxed && !guided) return false;
  const double guide_seconds = seconds(start);
  checkMatrixShape(rows, cols);
  if (!boxed) {
    auto fill = [&](int i, int j, int count, double* out) {
      cost.kernel(x.points + (std::size_t)i * dim, y.points + (std::size_t)j * dim, count, out);
    };
    ImplicitCost<decltype(fill)> implicit{rows, cols, fill};
    implicit.bound = implicit.scan();
    plan = symbolicMatrixPlan(rows, cols, implicit, makeCpuPricer(implicit), x.masses, y.masses, options, start, &guide,
                              nullptr, nullptr, false);
    plan.stats.seconds_start += guide_seconds;
    return true;
  }
  plan = boxedSymbolicPlan(cost, x, y, options, start, guided ? &guide : nullptr, 0);
  plan.stats.seconds_start += guide_seconds;
  return true;
}

}  // namespace deblais::detail

#endif
