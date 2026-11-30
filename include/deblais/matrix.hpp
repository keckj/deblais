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

    template <class Cost, class Visit>
    void matrixRow(const Cost& cost, int cols, int i, const Visit& visit) {
      double block[PRICE_BLOCK];
      for (int j = 0; j < cols; j += PRICE_BLOCK) {
        const int end = std::min(j + PRICE_BLOCK, cols);
        const double* values = cost.rowCostsRange(i, j, end, block);
        for (int h = j; h < end; ++h) visit(h, values[h - j]);
      }
    }

    template <class Visit>
    void matrixRow(const CsrMatrixCost& cost, int, int i, const Visit& visit) {
      const auto& m = cost.matrix;
      for (auto k = m.offsets[i]; k < m.offsets[i + 1]; ++k) visit((int)m.indices[k], m.values[k]);
    }

    template <class Row>
    Pricer makeMatrixPricer(int rows, Row row) {
      return [rows, row](const PricingInput& in, std::vector<Candidate>& out) {
        const int K = std::min<int>(in.per_row, TopK::MAXK);
        std::vector<Candidate> best((std::size_t)rows * K);
        std::vector<int> count(rows);
        DEBLAIS_OMP(parallel for schedule(dynamic, 16) num_threads(passThreads(rows)))
        for (int i = 0; i < rows; ++i) {
          const double* v = in.ku[i] ? in.v1 : in.v0;
          TopK top(K, -in.tol);
          row(i, [&](int j, double value) {
            const double rc = (value + in.u[i]) - v[j];
            if (rc < top.thr) top.push(rc, j);
          });
          count[i] = top.cnt;
          for (int k = 0; k < top.cnt; ++k) best[(std::size_t)i * K + k] = {top.rc[k], i, top.j[k]};
        }
        appendCandidates(best, count, K, out);
      };
    }

    // Signed prices can leave a tiny objective after several nested
    // cancellations. Retain the rounding tails of sums and products.
    struct MatrixSum {
      std::vector<long double> terms;
      void add(long double x) {
        std::size_t kept = 0;
        for (long double y : terms) {
          if (std::abs(x) < std::abs(y)) std::swap(x, y);
          const long double hi = x + y, lo = y - (hi - x);
          if (lo != 0) terms[kept++] = lo;
          x = hi;
        }
        terms.resize(kept);
        if (x != 0) terms.push_back(x);
      }
      void product(double a, double b) {
        const long double hi = (long double)a * b;
        add(hi);
        add(std::fma((long double)a, (long double)b, -hi));
      }
      long double value() const {
        long double result = 0;
        for (long double x : terms) result += x;
        return result;
      }
    };

    inline long double matrixReducedCost(double price, double source, double target) {
      // If the target cancels a large partial sum, keep the residual of the
      // first subtraction. Three terms need only one rounding tail.
      const long double a = price, b = -(long double)source, first = a + b;
      const long double tail = std::abs(a) >= std::abs(b) ? (a - first) + b : (b - first) + a;
      return (first - (long double)target) + tail;
    }

    template <class Cost, class Flow>
    Plan matrixSimplex(const Cost& cost, const Pricer& pricer, const std::vector<double>& supply,
                        const std::vector<double>& demand, double unit) {
      Plan plan;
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
      for (const auto& arc : arcs) {
        plan.source.push_back(arc.i);
        plan.target.push_back(arc.j);
        plan.mass.push_back(arc.f * unit);
      }
      plan.stats.pivots = solver.stats().pivots;
      plan.stats.passes = solver.stats().passes;
      plan.potential_source.resize(n);
      plan.potential_target.resize(m);
      for (int j = 0; j < m; ++j) plan.potential_target[j] = solver.potentialTarget(j);
      return plan;
    }

    struct MatrixCheck {
      long double slack = 0;
      bool optimal = false;
    };

    // Tighten each source potential for the returned target potentials. Rounding
    // down on the limiting arc also enforces every allowed dual inequality.
    template <class Cost>
    MatrixCheck checkMatrixPlan(const Cost& cost, const std::vector<double>& supply,
                                const std::vector<double>& demand, double unit, Plan& plan) {
      const int n = (int)supply.size(), m = (int)demand.size();
      auto& f = plan.potential_source;
      auto& g = plan.potential_target;
      // A common artificial-arc offset carries no information in a balanced
      // problem. Remove it before tightening the source side.
      const auto ends = std::minmax_element(g.begin(), g.end());
      const double origin = std::max(*ends.first, 0.) + std::min(*ends.second, 0.);
      if (origin != 0)
        for (auto& v : g) v -= origin;
      double least_nonzero = std::numeric_limits<double>::infinity();
      DEBLAIS_OMP(parallel for schedule(static) num_threads(passThreads(n)) reduction(min : least_nonzero))
      for (int i = 0; i < n; ++i) {
        double upper = std::numeric_limits<double>::infinity();
        matrixRow(cost, m, i, [&](int j, double c) {
          if (c != 0) least_nonzero = std::min(least_nonzero, std::abs(c));
          double limit = c - g[j];
          if (limit <= upper) {
            if (matrixReducedCost(c, limit, g[j]) < 0)
              limit = std::nextafter(limit, -std::numeric_limits<double>::infinity());
            upper = std::min(upper, limit);
          }
        });
        f[i] = upper == std::numeric_limits<double>::infinity() ? 0 : upper;
      }
      if (!std::isfinite(least_nonzero)) least_nonzero = 0;
      constexpr long double relative = 128 * std::numeric_limits<double>::epsilon();
      const long double price_resolution = std::sqrt(std::numeric_limits<double>::epsilon()) * (long double)least_nonzero;
      MatrixSum primal;
      MatrixCheck check;
      bool tight = true;
      for (std::size_t k = 0; k < plan.size(); ++k) {
        const int i = plan.source[k], j = plan.target[k];
        const double price = cost.cost(i, j);
        primal.product(plan.mass[k], price);
        const long double slack = matrixReducedCost(price, f[i], g[j]);
        check.slack = std::max(check.slack, slack);
        // Allow roundoff of the stored potentials, but preserve at least
        // half the significand of the smallest nonzero input price.
        const long double rounding = relative * (std::abs((long double)price) + std::abs((long double)f[i]) +
                                                  std::abs((long double)g[j]));
        tight = tight && slack >= 0 && slack <= std::min(rounding, price_resolution);
      }
      MatrixSum difference = primal;
      for (int i = 0; i < n; ++i) difference.product(-supply[i] * unit, f[i]);
      for (int j = 0; j < m; ++j) difference.product(demand[j] * unit, g[j]);
      const long double objective = primal.value();
      plan.cost = (double)objective;
      check.optimal = tight && std::isfinite(plan.cost) && std::abs(difference.value()) <= relative * std::abs(objective);
      return check;
    }

    // Subtract the first dual to expose the costs that its global pricing
    // tolerance hid. All reduced costs are nonnegative and every used arc
    // costs at most one after division by the largest complementary slack.
    // Capping unused arcs keeps the second simplex well scaled. Its plan
    // and dual are always rechecked at the original, uncapped prices.
    template <class Cost>
    struct ReducedMatrixCost {
      const Cost& original;
      const Plan& first;
      long double scale;
      double cap;
      double maxCost() const { return cap; }
      double reduced(int i, int j, double c) const {
        return (double)std::min((long double)cap, matrixReducedCost(c, first.potential_source[i],
                                                                    first.potential_target[j]) / scale);
      }
      double cost(int i, int j) const { return reduced(i, j, original.cost(i, j)); }
    };

    template <class Cost, class Flow>
    Plan runMatrix(const Cost& cost, const Pricer& pricer, const std::vector<double>& supply,
                   const std::vector<double>& demand, double unit) {
      Plan plan = matrixSimplex<Cost, Flow>(cost, pricer, supply, demand, unit);
      MatrixCheck check = checkMatrixPlan(cost, supply, demand, unit, plan);
      if (!check.optimal && check.slack > 0 && std::isfinite(check.slack)) {
        const int n = (int)supply.size(), m = (int)demand.size();
        const ReducedMatrixCost<Cost> residual{cost, plan, check.slack, (double)(n + m + 1)};
        const auto residual_pricer = makeMatrixPricer(n, [&](int i, const auto& visit) {
          matrixRow(cost, m, i, [&](int j, double c) { visit(j, residual.reduced(i, j, c)); });
        });
        auto second = matrixSimplex<ReducedMatrixCost<Cost>, Flow>(residual, residual_pricer, supply, demand, unit);
        for (int j = 0; j < m; ++j)
          second.potential_target[j] = (double)std::fma(check.slack, (long double)second.potential_target[j],
                                                        (long double)plan.potential_target[j]);
        const MatrixCheck next = checkMatrixPlan(cost, supply, demand, unit, second);
        const auto pivots = plan.stats.pivots + second.stats.pivots;
        const auto passes = plan.stats.passes + second.stats.passes;
        if (next.optimal || second.cost < plan.cost) {
          plan = std::move(second);
          check = next;
        }
        plan.stats.pivots = pivots;
        plan.stats.passes = passes;
      }
      if (!std::isfinite(plan.cost)) throw std::overflow_error("deblais: matrix objective exceeds the numeric range");
      plan.status = check.optimal ? Status::optimal : Status::stalled;
      plan.stats.max_violation = check.optimal ? 0 : (double)check.slack;
      return plan;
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
      bool integer = false;
      const double unit = balance(s, t, options.flows, options.mass_tolerance,
                                  std::numeric_limits<std::int32_t>::max() / 4, integer);
      // Keep zero-mass vertices: their dual constraints still apply, including on a sparse support.
      std::vector<double> supply(rows), demand(cols);
      for (std::size_t k = 0; k < s.index.size(); ++k) supply[s.index[k]] = s.mass[k];
      for (std::size_t k = 0; k < t.index.size(); ++k) demand[t.index[k]] = -t.mass[k];
      Plan plan = integer ? runMatrix<Cost, std::int32_t>(cost, pricer, supply, demand, unit)
                          : runMatrix<Cost, double>(cost, pricer, supply, demand, unit);
      if (!options.potentials) {
        plan.potential_source.clear();
        plan.potential_target.clear();
      }
      plan.p = std::numeric_limits<double>::quiet_NaN();  // precomputed costs have no geometric exponent
      plan.stats.threads = maxThreads();
      plan.stats.integer_flows = integer;
      plan.stats.seconds = seconds(start);
      return plan;
    }
  }  // namespace detail

  /// Solve balanced transport with precomputed costs. Omitted marginals are uniform probabilities.
  /// The simplex checks the original objective and complementary slackness on all shipments.
  /// Unresolved roundoff on mixed price scales yields Status::stalled, also for the CSR and callable overloads.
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
    const auto pricer = detail::makeMatrixPricer(matrix.rows, [&](int i, const auto& visit) {
      detail::matrixRow(cost, matrix.cols, i, visit);
    });
    return detail::matrixPlan(matrix.rows, matrix.cols, cost, pricer, a, b, options, start);
  }

}  // namespace deblais

#endif
