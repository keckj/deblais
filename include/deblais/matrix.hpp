// SPDX-License-Identifier: MIT OR Apache-2.0
/// @file matrix.hpp
/// @brief Balanced transport with dense or CSR unit costs.
#ifndef DEBLAIS_MATRIX_HPP
#define DEBLAIS_MATRIX_HPP

#include "solve.hpp"

namespace deblais {

  /// Non-owning row-major rows-by-cols array of finite transport costs.
  struct DenseMatrix {
    const double* values;  ///< Row-major array of rows * cols finite unit prices.
    int rows;              ///< Number of sources.
    int cols;              ///< Number of targets.
  };

  /// Non-owning CSR view. Only the listed source-target pairs allow transport.
  struct CsrMatrix {
    const double* values;         ///< Unit price per allowed route. Zero means free.
    const std::int64_t* offsets;  ///< Array of rows + 1 offsets, starting at zero and ending at nnz.
    const std::int64_t* indices;  ///< Target indices, strictly increasing within each row.
    std::size_t nnz;              ///< Number of allowed routes, including free routes.
    int rows;                     ///< Number of sources.
    int cols;                     ///< Number of targets.
  };

  /// Network simplex options shared by solveMatrix() and solveCost().
  struct MatrixOptions {
    Flows flows = Flows::automatic;  ///< Flow arithmetic for the supplied marginals.
    int threads = 0;                 ///< Worker threads, zero for the OpenMP default.
    bool potentials = true;          ///< Return source and target dual potentials.
    double mass_tolerance = 1e-6;    ///< Maximum relative difference between marginal totals.
  };

  namespace detail {

    inline void checkMatrixShape(int rows, int cols) {
      if (rows <= 0 || cols <= 0 || rows >= (1 << 29) || cols >= (1 << 29))
        throw std::invalid_argument("deblais: matrix dimensions must be positive and below 2^29");
    }

    inline double checkCostBound(double bound, int nodes) {
      if (bound > std::numeric_limits<double>::max() / (4.0 * nodes))
        throw std::invalid_argument("deblais: costs exceed the numeric range of the simplex");
      return bound;
    }

    inline double matrixCostBound(const double* values, std::size_t count, int nodes) {
      if (count && !values) throw std::invalid_argument("deblais: null matrix values");
      double bound = 0;
      for (std::size_t k = 0; k < count; ++k) {
        if (!std::isfinite(values[k])) throw std::invalid_argument("deblais: matrix costs must be finite");
        bound = std::max(bound, std::abs(values[k]));
      }
      return checkCostBound(bound, nodes);
    }

    struct DenseMatrixCost {
      DenseMatrix matrix;
      int n1, n2;
      double bound;
      double maxCost() const { return bound; }
      const double* rowCostsRange(int i, int j, int, double*) const {
        return matrix.values + (std::size_t)i * n2 + j;
      }
      double cost(int i, int j) const { return *rowCostsRange(i, j, j + 1, nullptr); }
    };

    struct CsrMatrixCost {
      CsrMatrix matrix;
      double bound;
      double maxCost() const { return bound; }
      // Called only for arcs returned by the pricer or leaving the basis.
      double cost(int i, int j) const {
        const auto* entry = std::lower_bound(matrix.indices + matrix.offsets[i],
                                             matrix.indices + matrix.offsets[i + 1], j);
        return matrix.values[entry - matrix.indices];
      }
    };

    inline Pricer makeCsrPricer(const CsrMatrix& m) {
      return [m](const PricingInput& in, std::vector<Candidate>& out) {
        const int K = std::min<int>(in.per_row, TopK::MAXK);
        std::vector<Candidate> best((std::size_t)m.rows * K);
        std::vector<int> count(m.rows);
        DEBLAIS_OMP(parallel for schedule(dynamic, 16) num_threads(passThreads(m.rows)))
        for (int i = 0; i < m.rows; ++i) {
          const double* v = in.ku[i] ? in.v1 : in.v0;
          TopK top(K, -in.tol);
          for (auto k = m.offsets[i]; k < m.offsets[i + 1]; ++k) {
            const int j = (int)m.indices[k];
            const double rc = (m.values[k] + in.u[i]) - v[j];
            if (rc < top.thr) top.push(rc, j);
          }
          count[i] = top.cnt;
          for (int k = 0; k < top.cnt; ++k) best[(std::size_t)i * K + k] = {top.rc[k], i, top.j[k]};
        }
        appendCandidates(best, count, K, out);
      };
    }

    template <class Cost, class Flow>
    void runMatrix(const Cost& cost, const Pricer& pricer, const std::vector<double>& supply,
                   const std::vector<double>& demand, double unit, bool potentials, Plan& plan) {
      using Solver = PoolSimplex<Cost, Flow>;
      const int n = (int)supply.size(), m = (int)demand.size();
      Solver solver(cost, n, m);
      solver.supply(supply.data(), demand.data());
      SimplexOptions options;
      options.greedy_start = true;
      const auto status = solver.run(pricer, options);
      if (status == Solver::INFEASIBLE || solver.hasDeficientCut())
        throw std::invalid_argument("deblais: transport is infeasible on the supplied matrix arcs");
      if (status != Solver::OPTIMAL && status != Solver::STALLED)
        throw std::runtime_error("deblais: matrix simplex did not find a plan");

      std::vector<PlanArc> arcs;
      solver.forEachFlow([&](int i, int j, double f) { arcs.push_back({i, j, f}); });
      std::sort(arcs.begin(), arcs.end(), [](const PlanArc& a, const PlanArc& b) {
        return a.i != b.i ? a.i < b.i : a.j < b.j;
      });
      long double objective = 0;
      for (const auto& arc : arcs) {
        plan.source.push_back(arc.i);
        plan.target.push_back(arc.j);
        plan.mass.push_back(arc.f * unit);
        objective += (long double)plan.mass.back() * cost.cost(arc.i, arc.j);
      }
      plan.cost = (double)objective;
      plan.status = status == Solver::STALLED ? Status::stalled : Status::optimal;
      plan.stats.pivots = solver.stats().pivots;
      plan.stats.passes = solver.stats().passes;
      plan.stats.max_violation = solver.stats().max_violation;
      if (potentials) {
        plan.potential_source.resize(n);
        plan.potential_target.resize(m);
        for (int i = 0; i < n; ++i) plan.potential_source[i] = -solver.potentialSource(i);
        for (int j = 0; j < m; ++j) plan.potential_target[j] = solver.potentialTarget(j);
      }
    }

    template <class Cost>
    Plan matrixPlan(int rows, int cols, const Cost& cost, const Pricer& pricer, const double* a, const double* b,
                    const MatrixOptions& options, Clock::time_point start) {
      if (!std::isfinite(options.mass_tolerance) || options.mass_tolerance < 0)
        throw std::invalid_argument("deblais: mass_tolerance must be finite and nonnegative");
      const ThreadScope scope(options.threads);
      Side s = readMasses(rows, a, "source"), t = readMasses(cols, b, "target");
      if (!std::isfinite(s.total) || !std::isfinite(t.total) ||
          std::max(s.total, t.total) > std::numeric_limits<double>::max() / 4)
        throw std::invalid_argument("deblais: total mass exceeds the numeric range of the simplex");
      Plan plan;
      plan.p = std::numeric_limits<double>::quiet_NaN();  // precomputed costs have no geometric exponent
      plan.stats.threads = maxThreads();
      const double unit = balance(s, t, options.flows, options.mass_tolerance,
                                  std::numeric_limits<std::int32_t>::max() / 4, plan.stats.integer_flows);
      // Keep zero-mass vertices: their dual constraints still apply, including on a sparse support.
      std::vector<double> supply(rows), demand(cols);
      for (std::size_t k = 0; k < s.index.size(); ++k) supply[s.index[k]] = s.mass[k];
      for (std::size_t k = 0; k < t.index.size(); ++k) demand[t.index[k]] = -t.mass[k];
      if (plan.stats.integer_flows)
        runMatrix<Cost, std::int32_t>(cost, pricer, supply, demand, unit, options.potentials, plan);
      else
        runMatrix<Cost, double>(cost, pricer, supply, demand, unit, options.potentials, plan);
      plan.stats.seconds = seconds(start);
      return plan;
    }
  }  // namespace detail

  /// Solve balanced transport with precomputed costs. Omitted marginals are uniform probabilities.
  /// @param matrix Dense view of finite unit prices for every source-target pair. Keep its arrays alive during the call.
  /// @param a Source masses, or nullptr for uniform probabilities.
  /// @param b Target masses, or nullptr for uniform probabilities.
  /// @param options Flow arithmetic, thread count, mass tolerance and potential output.
  /// @return Sparse plan in the input mass units, with the supplied-cost objective.
  inline Plan solveMatrix(DenseMatrix matrix, const double* a = nullptr, const double* b = nullptr,
                          const MatrixOptions& options = {}) {
    const auto start = detail::Clock::now();
    detail::checkMatrixShape(matrix.rows, matrix.cols);
    const double bound = detail::matrixCostBound(matrix.values, (std::size_t)matrix.rows * matrix.cols,
                                                 matrix.rows + matrix.cols);
    const detail::DenseMatrixCost cost{matrix, matrix.rows, matrix.cols, bound};
    return detail::matrixPlan(matrix.rows, matrix.cols, cost, detail::makeCpuPricer(cost), a, b, options, start);
  }

  /// Solve transport restricted to the stored arcs. Infeasible marginals raise std::invalid_argument.
  /// @param matrix CSR view listing each allowed route and its finite unit price. Keep its arrays alive during the call.
  /// @param a Source masses, or nullptr for uniform probabilities.
  /// @param b Target masses, or nullptr for uniform probabilities.
  /// @param options Flow arithmetic, thread count, mass tolerance and potential output.
  /// @return Sparse plan in the input mass units, with the supplied-cost objective.
  inline Plan solveMatrix(CsrMatrix matrix, const double* a = nullptr, const double* b = nullptr,
                          const MatrixOptions& options = {}) {
    const auto start = detail::Clock::now();
    detail::checkMatrixShape(matrix.rows, matrix.cols);
    if (!matrix.offsets || matrix.offsets[0] != 0 || matrix.offsets[matrix.rows] < 0 ||
        (std::size_t)matrix.offsets[matrix.rows] != matrix.nnz || (matrix.nnz && !matrix.indices))
      throw std::invalid_argument("deblais: invalid CSR offsets or indices");
    for (int i = 0; i < matrix.rows; ++i) {
      const auto begin = matrix.offsets[i], end = matrix.offsets[i + 1];
      if (end < begin || (std::size_t)end > matrix.nnz)
        throw std::invalid_argument("deblais: invalid CSR row offsets");
      for (auto k = begin; k < end; ++k)
        if (matrix.indices[k] < 0 || matrix.indices[k] >= matrix.cols ||
            (k > begin && matrix.indices[k] <= matrix.indices[k - 1]))
          throw std::invalid_argument("deblais: CSR columns must be in range and strictly increasing in each row");
    }
    const double bound = detail::matrixCostBound(matrix.values, matrix.nnz, matrix.rows + matrix.cols);
    const detail::CsrMatrixCost cost{matrix, bound};
    return detail::matrixPlan(matrix.rows, matrix.cols, cost, detail::makeCsrPricer(matrix), a, b, options, start);
  }

}  // namespace deblais

#endif
