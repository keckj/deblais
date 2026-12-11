// SPDX-License-Identifier: MIT OR Apache-2.0
/// @file matrix_penalty.hpp
/// @brief Unbalanced transport on a dense matrix of costs under the penalties other than the
///        total variation: the ground that the solve of two clouds reads, made of the costs given.
#ifndef DEBLAIS_DETAIL_MATRIX_PENALTY_HPP
#define DEBLAIS_DETAIL_MATRIX_PENALTY_HPP

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../matrix.hpp"
#include "smooth_penalty.hpp"

namespace deblais::detail {

/// The ground of the penalties other than the total variation (smoothPenaltyPlan) for a
/// dense matrix of costs: no geometry, the pairs are read one by one.
struct DenseGround {
  DenseMatrix matrix;
  const double* mass[2] = {nullptr, nullptr};
  std::vector<double> kept;    // the costs of the nodes kept, when some are left out
  const double* at = nullptr;  // the costs of the nodes kept, row by row

  std::size_t size(int s) const { return (std::size_t)(s ? matrix.cols : matrix.rows); }
  const double* masses(int s) const { return mass[s]; }
  double exponent() const { return std::numeric_limits<double>::quiet_NaN(); }  // costs given have none
  void check() const {}
  bool order(std::vector<int>*, std::vector<double>&) const { return false; }
  void keep(const std::vector<int> index[2], bool) {
    at = matrix.values;
    if (index[0].size() == size(0) && index[1].size() == size(1)) return;
    const std::size_t n1 = index[0].size(), n2 = index[1].size();
    kept.resize(n1 * n2);
    DEBLAIS_OMP(parallel for schedule(static) if (n1 * n2 >= 65536))
    for (std::size_t i = 0; i < n1; ++i) {
      const double* row = matrix.values + (std::size_t)index[0][i] * matrix.cols;
      for (std::size_t j = 0; j < n2; ++j) kept[i * n2 + j] = row[index[1][j]];
    }
    at = kept.data();
  }
  void set(forest::Problem& P) const {
    P.dim = 0;
    P.dense = at;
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

/// solveMatrix() under a penalty other than the total variation.
inline Plan smoothMatrixPlan(DenseMatrix matrix, const double* a, const double* b, const MatrixOptions& options,
                             Clock::time_point start) {
  const ThreadScope scope(options.threads);
  if (options.unbalanced_target && !options.unbalanced)
    throw std::invalid_argument("deblais: unbalanced_target needs unbalanced, the penalty of the sources");
  const std::size_t pairs = (std::size_t)matrix.rows * matrix.cols;
  for (std::size_t k = 0; k < pairs; ++k)
    if (matrix.values[k] < 0) throw std::invalid_argument("deblais: unbalanced transport needs nonnegative costs");
  Options o;
  o.unbalanced = options.unbalanced;
  o.unbalanced_target = options.unbalanced_target;
  o.penalty = options.penalty;
  o.penalty_function = options.penalty_function;
  o.penalty_function_target = options.penalty_function_target;
  o.penalty_law = options.penalty_law;
  o.penalty_law_target = options.penalty_law_target;
  o.transported_mass = options.transported_mass;
  o.flows = options.flows;
  o.potentials = options.potentials;
  o.threads = options.threads;
  DenseGround ground;
  ground.matrix = matrix;
  ground.mass[0] = a;
  ground.mass[1] = b;
  Plan plan = smoothPenaltyPlan<1>(ground, o);
  plan.stats.threads = maxThreads();
  plan.stats.seconds = seconds(start);
  return plan;
}

}  // namespace deblais::detail

#endif
