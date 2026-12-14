// SPDX-License-Identifier: MIT OR Apache-2.0
/// @file custom_cost.hpp
/// @brief Matrix-free transport with callable unit costs.
#ifndef DEBLAIS_CUSTOM_COST_HPP
#define DEBLAIS_CUSTOM_COST_HPP

#include "matrix.hpp"

namespace deblais {
namespace detail {

// Fill a contiguous block of one cost row. Both C++ callables and native
// kernels compiled from Python use the same pricing pass and flow solver.
template <class Fill>
struct ImplicitCost {
  int n1, n2;
  const Fill& fill;
  double bound = -1;  // that of scan(), which every simplex of the solve takes
  double maxCost() const { return bound; }
  double scan() const {
    // The simplex needs a bound for artificial arcs. Validate every pair
    // once and retain only the largest absolute cost.
    double largest = 0;
    bool finite = true;
    DEBLAIS_OMP(parallel for num_threads(passThreads(n1)) reduction(max : largest) reduction(&& : finite))
    for (int i = 0; i < n1; ++i) {
      double block[PRICE_BLOCK];
      for (int j = 0; j < n2; j += PRICE_BLOCK) {
        const int count = std::min<int>(PRICE_BLOCK, n2 - j);
        fill(i, j, count, block);
        for (int k = 0; k < count; ++k) {
          finite = finite && std::isfinite(block[k]);
          largest = std::max(largest, std::abs(block[k]));
        }
      }
    }
    if (!finite) throw std::invalid_argument("deblais: custom cost must return a finite value for every pair");
    return checkCostBound(largest, n1 + n2);
  }
  double cost(int i, int j) const {
    double value;
    fill(i, j, 1, &value);
    return value;
  }
  const double* rowCostsRange(int i, int begin, int end, double* out) const {
    fill(i, begin, end - begin, out);
    return out;
  }
};

template <class Fill>
Plan solveCostRows(int rows, int cols, const Fill& fill, const double* a, const double* b, const MatrixOptions& options,
                   const PartialStrategy* strategy = nullptr, const MatrixStart* warm = nullptr) {
  const auto start = Clock::now();
  checkMatrixShape(rows, cols);
  if (options.unbalanced && options.penalty != Penalty::total_variation) {
    if (strategy) needTotalVariation(options);
    const RowCosts costs{[](const void* self, int i, int j, int count, double* out) {
                           (*static_cast<const Fill*>(self))(i, j, count, out);
                         },
                         &fill};
    return smoothRowsPlan(rows, cols, costs, a, b, options, start);
  }
  ImplicitCost<Fill> cost{rows, cols, fill};
  cost.bound = cost.scan();
  return matrixPlan(rows, cols, cost, makeCpuPricer(cost), a, b, options, start, strategy, warm);
}
}  // namespace detail

/// Matrix-free simplex with a deterministic, thread-safe, finite cost(i,j).
/// @tparam Cost Callable accepting two integer indices and returning a unit price.
/// @param rows Number of sources.
/// @param cols Number of targets.
/// @param cost Unit price for a zero-based source and target index.
/// @param a Source masses, or nullptr for uniform probabilities.
/// @param b Target masses, or nullptr for uniform probabilities.
/// @param options Flow arithmetic, threads, mass tolerance, potential output and the penalty of
///   unbalanced transport. A penalty other than the total variation calls the cost on every
///   pair, row by row, at each full pricing pass of its solver, a few to a few tens per solve.
/// @return Sparse transport plan and its objective for the callable cost.
template <class Cost>
Plan solveCost(int rows, int cols, const Cost& cost, const double* a = nullptr, const double* b = nullptr,
               const MatrixOptions& options = {}) {
  auto fill = [&](int i, int j, int count, double* out) {
    try {
      for (int k = 0; k < count; ++k) out[k] = cost(i, j + k);
    } catch (...) {
      // Exceptions cannot propagate across an OpenMP region. The initial
      // full pass reports an invalid callback after the threads rejoin.
      std::fill_n(out, count, std::numeric_limits<double>::quiet_NaN());
    }
  };
  return detail::solveCostRows(rows, cols, fill, a, b, options);
}

/// Solve with a finite, deterministic, thread-safe cost on point coordinates.
/// @tparam D Number of coordinates per point.
/// @tparam Cost Callable accepting two pointers to D original double coordinates.
/// @param x Source cloud and its optional masses.
/// @param y Target cloud and its optional masses.
/// @param cost Unit price for one source point and one target point.
/// @param options Flow arithmetic, threads, mass tolerance, potential output and the penalty of
///   unbalanced transport, as in the solve above.
/// @return Sparse transport plan and its objective for the callable cost.
template <int D, class Cost>
Plan solveCost(const Cloud& x, const Cloud& y, const Cost& cost, const MatrixOptions& options = {}) {
  static_assert(D > 0, "the dimension must be positive");
  detail::checkPoints(x, D, "source");
  detail::checkPoints(y, D, "target");
  return solveCost((int)x.size, (int)y.size,
                   [&](int i, int j) { return cost(x.points + (std::size_t)i * D, y.points + (std::size_t)j * D); },
                   x.masses, y.masses, options);
}

/// Solve with a cost compiled from a formula of the points, as in `deblais.solve(x, y, cost=formula)`.
/// A formula proven `monotone` allows pricing by boxes of targets in any dimension for the
/// forest simplex and through dimension 32 for the network simplex. Otherwise each full
/// pricing pass visits every pair, as with solveCost().
/// A nonempty starting plan requires `cost.monotone` and unbalanced transport with
/// `options.penalty` other than Penalty::total_variation.
/// @param x Source cloud of cost.dim coordinates per point, and its optional masses.
/// @param y Target cloud, likewise.
/// @param cost The kernel of the formula, its dimension, and what is proven of it.
/// @param options As for solveCost().
/// @return Sparse transport plan and its objective for the formula.
inline Plan solveSymbolic(const Cloud& x, const Cloud& y, const SymbolicCost& cost, const MatrixOptions& options = {}) {
  if (cost.dim <= 0 || !cost.kernel)
    throw std::invalid_argument("deblais: a symbolic cost needs a kernel and a dimension");
  detail::checkPoints(x, cost.dim, "source");
  detail::checkPoints(y, cost.dim, "target");
  if (cost.monotone && options.unbalanced && options.penalty != Penalty::total_variation) {
    const auto start = detail::Clock::now();
    detail::checkMatrixShape((int)x.size, (int)y.size);
    return detail::smoothSymbolicPlan(cost, x, y, options, start);
  }
  detail::refuseStart(options);
  if (Plan plan; detail::guidedSymbolicPlan(cost, x, y, options, plan)) return plan;
  const int dim = cost.dim;
  auto fill = [&](int i, int j, int count, double* out) {
    cost.kernel(x.points + (std::size_t)i * dim, y.points + (std::size_t)j * dim, count, out);
  };
  return detail::solveCostRows((int)x.size, (int)y.size, fill, x.masses, y.masses, options);
}
}  // namespace deblais

// solve.hpp reads this file, and solveMatrix() ends in it (matrix.hpp): it comes last.
#include "solve.hpp"

#endif
