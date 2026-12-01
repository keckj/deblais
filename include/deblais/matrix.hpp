// SPDX-License-Identifier: MIT OR Apache-2.0
/// @file matrix.hpp
/// @brief Balanced transport with dense or CSR unit costs.
#ifndef DEBLAIS_MATRIX_HPP
#define DEBLAIS_MATRIX_HPP

#include <deque>

#include "detail/forest_marginals.hpp"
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
    using MatrixSum = Expansion<long double>;

    // A binary64 long double cannot always hold the products of original
    // masses and signed costs, even when the final flow and price fit.
    // Retry just those solves with exponent-independent signed arithmetic.
    struct MatrixExponentRange {};
    constexpr bool narrow_matrix_sums = std::numeric_limits<long double>::max_exponent ==
                                        std::numeric_limits<double>::max_exponent;

    struct DyadicMatrixSum : DyadicObjective {
      using DyadicObjective::DyadicObjective;
      void add(double v) { DyadicObjective::add(DyadicObjective(v)); }
      void addScaled(const DyadicMatrixSum& other, double scale) {
        if (scale == 1 || scale == -1) DyadicObjective::add(other, (int)scale);
        else addProduct(other, DyadicObjective(scale));
      }
      void product(double a, double b) { addProduct(DyadicObjective(a), DyadicObjective(b)); }
      double value() const { return roundedDyadicRatio(*this, DyadicObjective(1)); }
    };

    template <class Sum>
    void checkMatrixExponent(double v) {
      // Up to four original factors enter a normalized objective. Leave
      // room for the low bits of each binary64 factor and for node totals.
      if constexpr (narrow_matrix_sums && std::is_same_v<Sum, MatrixSum>)
        if (v != 0 && (std::abs(v) < 0x1p-128 || std::abs(v) > 0x1p128)) throw MatrixExponentRange{};
    }

    inline long double matrixSign(const MatrixSum& v) { return v.value(); }
    inline int matrixSign(const DyadicMatrixSum& v) { return v.sign(); }

    inline double matrixRatio(const MatrixSum& a, const MatrixSum& b) { return roundedQuotient(a, b); }
    inline double matrixRatio(const DyadicMatrixSum& a, const DyadicMatrixSum& b) { return roundedDyadicRatio(a, b); }

    template <class Sum>
    bool matrixWithinTolerance(const Sum& residual, const Sum& scale) {
      constexpr double tolerance = 128 * std::numeric_limits<double>::epsilon();
      if constexpr (std::is_same_v<Sum, DyadicMatrixSum>) {
        if (residual.sign() == 0) return true;
        Sum bound, magnitude;
        bound.addScaled(scale, scale.sign() * tolerance);
        magnitude.addScaled(residual, residual.sign());
        return magnitude.compare(bound) <= 0;
      } else {
        return std::abs(residual.value()) <= tolerance * std::abs(scale.value());
      }
    }

    // Used only if double pivots lose a small marginal. The simplex needs
    // additions, subtractions and comparisons of flow, all exact in an
    // expansion of the original binary floating-point masses.
    template <class Sum>
    struct MatrixFlow : Sum {
      MatrixFlow(long double x = 0) : Sum(x) {}
      explicit operator double() const { return (double)this->value(); }
      explicit operator long double() const { return this->value(); }
      MatrixFlow& operator+=(const MatrixFlow& b) { this->addScaled(b, 1); return *this; }
      MatrixFlow& operator-=(const MatrixFlow& b) { this->addScaled(b, -1); return *this; }
      MatrixFlow operator-() const { MatrixFlow r; r.addScaled(*this, -1); return r; }
      friend MatrixFlow operator+(MatrixFlow a, const MatrixFlow& b) { a += b; return a; }
      friend MatrixFlow operator-(MatrixFlow a, const MatrixFlow& b) { a -= b; return a; }
      friend bool operator<(const MatrixFlow& a, const MatrixFlow& b) { return matrixSign(a - b) < 0; }
      friend bool operator>(const MatrixFlow& a, const MatrixFlow& b) { return b < a; }
      friend bool operator<=(const MatrixFlow& a, const MatrixFlow& b) { return !(b < a); }
      friend bool operator>=(const MatrixFlow& a, const MatrixFlow& b) { return !(a < b); }
      friend bool operator==(const MatrixFlow& a, const MatrixFlow& b) { return matrixSign(a - b) == 0; }
      friend bool operator!=(const MatrixFlow& a, const MatrixFlow& b) { return !(a == b); }
    };

    // Share one expansion-flow simplex instantiation between all pricing policies.
    struct MatrixFallbackCost {
      std::function<double(int, int)> cost;
      double bound;
      double maxCost() const { return bound; }
    };

    inline long double matrixReducedCost(double price, double source, double target) {
      // If the target cancels a large partial sum, keep the residual of the
      // first subtraction. Three terms need only one rounding tail.
      const long double a = price, b = -(long double)source, first = a + b;
      const long double tail = std::abs(a) >= std::abs(b) ? (a - first) + b : (b - first) + a;
      return (first - (long double)target) + tail;
    }

    // With original weights a,b and totals A,B, every feasible plan has
    // row sums a and column sums b A/B. Work with exact numerators, scaled
    // by a common power of two to keep the simplex's flows in range.
    template <class Sum>
    struct MatrixMarginals {
      int n, m;
      const double* a;
      const double* b;
      Sum source_scale, target_scale, denominator;

      double source(int i) const { return a ? a[i] : 1.; }
      double target(int j) const { return b ? b[j] : 1.; }

      MatrixMarginals(int rows, int cols, const double* sources, const double* targets)
          : n(rows), m(cols), a(sources), b(targets) {
        Sum A, B;
        for (int i = 0; i < n; ++i) {
          checkMatrixExponent<Sum>(source(i));
          A.add(source(i));
        }
        for (int j = 0; j < m; ++j) {
          checkMatrixExponent<Sum>(target(j));
          B.add(target(j));
        }
        Sum imbalance = A;
        imbalance.addScaled(B, -1);
        if (matrixSign(imbalance) == 0) {
          source_scale.add(1);
          target_scale.add(1);
        } else {
          // A subnormal B needs only a bounded common multiplier; the
          // divisor retains any remaining shift for the final quotient.
          const int exponent = std::min(-std::ilogb(B.value()), std::numeric_limits<double>::max_exponent - 1);
          const long double numerator_scale = std::ldexp(1.L, exponent);
          source_scale.addScaled(B, numerator_scale);
          target_scale.addScaled(A, numerator_scale);
        }
        // Implicit source probabilities use exact weights 1/n.
        denominator.addScaled(source_scale, a ? 1 : n);
      }

      MatrixFlow<Sum> capacity(int u) const {
        MatrixFlow<Sum> cap;
        if (u < n) cap.addScaled(source_scale, source(u));
        else cap.addScaled(target_scale, -target(u - n));
        return cap;
      }

      // Reconstruct the unique flows of this forest. A negligible local
      // residual could otherwise hide an expensive transfer between two
      // components, or an infeasible cut on a sparse matrix.
      template <class Cost>
      bool restore(Plan& plan, const Cost& original_cost, Sum& scaled_primal) const {
        Sum objective;
        std::vector<double> mass(plan.source.size());
        bool underflow = false;
        std::vector<Sum> net(n + m);
        for (int u = 0; u < n + m; ++u) net[u] = capacity(u);
        const bool feasible = eliminateMarginalForest(n, m, plan.source, plan.target, net,
            [](const Sum& v) { return matrixSign(v); },
            [](Sum& v, const Sum& d, int sign) { v.addScaled(d, sign); },
            [&](std::size_t k, const Sum& flow) {
              if (matrixSign(flow) == 0) return;
              const double price = original_cost.cost(plan.source[k], plan.target[k]);
              checkMatrixExponent<Sum>(price);
              objective.addScaled(flow, price);
              mass[k] = matrixRatio(flow, denominator);
              if (mass[k] == 0) underflow = true;
            });
        if (!feasible) return false;
        if (underflow) throw std::range_error("deblais: a positive matrix shipment rounds to zero");

        std::vector<Sum> shipped(n + m);
        std::size_t kept = 0;
        for (std::size_t k = 0; k < mass.size(); ++k) {
          if (mass[k] == 0) continue;
          const int i = plan.source[k], j = plan.target[k];
          shipped[i].add(mass[k]);
          shipped[n + j].add(mass[k]);
          plan.source[kept] = i;
          plan.target[kept] = j;
          mass[kept++] = mass[k];
        }
        plan.source.resize(kept);
        plan.target.resize(kept);
        mass.resize(kept);
        plan.mass = std::move(mass);
        // Rounding the exact shipments to the public representation must
        // still preserve every local marginal, including subnormal atoms.
        for (int u = 0; u < n + m; ++u) {
          Sum expected, residual;
          if (u < n) expected.addScaled(source_scale, source(u));
          else expected.addScaled(target_scale, target(u - n));
          residual.addProduct(shipped[u], denominator);
          residual.addScaled(expected, -1);
          if (!matrixWithinTolerance(residual, expected))
            throw std::range_error("deblais: matrix shipments cannot represent the requested marginal masses");
        }
        scaled_primal = std::move(objective);
        return true;
      }
    };

    template <class Cost, class Flow, class Sum>
    Plan matrixSimplex(const Cost& cost, const Pricer& pricer, const std::vector<double>& supply,
                        const std::vector<double>& demand, const MatrixMarginals<Sum>& marginals) {
      Plan plan;
      using Solver = PoolSimplex<Cost, Flow>;
      const int n = (int)supply.size(), m = (int)demand.size();
      Solver solver(cost, n, m);
      if constexpr (std::is_same_v<Flow, MatrixFlow<Sum>>) {
        solver.supplyInFlowUnits([&](int u) { return marginals.capacity(u); });
      } else {
        solver.supply(supply.data(), demand.data());
      }
      SimplexOptions options;
      options.greedy_start = !std::is_same_v<Flow, MatrixFlow<Sum>>;
      options.keep_greedy_residuals = true;
      const auto status = solver.run(pricer, options);
      if constexpr (std::is_same_v<Flow, MatrixFlow<Sum>>) {
        if (!solver.stats().stalled && solver.hasDeficientCut())
          throw std::invalid_argument("deblais: transport is infeasible on the supplied matrix arcs");
      }
      if (status != Solver::OPTIMAL && status != Solver::STALLED && status != Solver::INFEASIBLE)
        throw std::runtime_error("deblais: matrix simplex did not find a plan");

      std::vector<std::pair<int, int>> support;
      solver.forEachFlow([&](int i, int j, const Flow& f) {
        if (f > 0) support.emplace_back(i, j);
      });
      std::sort(support.begin(), support.end());
      for (auto [i, j] : support) {
        plan.source.push_back(i);
        plan.target.push_back(j);
      }
      plan.stats.pivots = solver.stats().pivots;
      plan.stats.passes = solver.stats().passes;
      plan.potential_source.resize(n);
      plan.potential_target.resize(m);
      for (int j = 0; j < m; ++j) plan.potential_target[j] = solver.potentialTarget(j);
      return plan;
    }

    template <class Cost, class Flow, class OriginalCost, class Sum>
    Plan matrixSimplexWithMarginals(const Cost& cost, const Pricer& pricer, const std::vector<double>& supply,
                                    const std::vector<double>& demand, const MatrixMarginals<Sum>& marginals,
                                    const OriginalCost& original_cost, Sum& scaled_primal) {
      auto plan = matrixSimplex<Cost, Flow>(cost, pricer, supply, demand, marginals);
      if (!marginals.restore(plan, original_cost, scaled_primal)) {
        const MatrixFallbackCost original{[&](int i, int j) { return cost.cost(i, j); }, cost.maxCost()};
        auto retry = matrixSimplex<MatrixFallbackCost, MatrixFlow<Sum>>(original, pricer, supply, demand, marginals);
        if (!marginals.restore(retry, original_cost, scaled_primal))
          throw std::runtime_error("deblais: matrix simplex could not recover both marginal masses");
        retry.stats.pivots += plan.stats.pivots;
        retry.stats.passes += plan.stats.passes;
        plan = std::move(retry);
      }
      return plan;
    }

    struct MatrixCheck {
      long double slack = 0;
      bool optimal = false;
      bool rounding = false;
    };

    // A tolerance on rounded public potentials can hide a genuine improving
    // cycle under large row/column offsets. Reconstruct exactly tight prices
    // on the occupied forest and check dual feasibility in the original units.
    template <class Cost>
    bool matrixSupportOptimal(const Cost& cost, const Plan& plan, int n, int m) {
      std::vector<std::vector<std::pair<int, double>>> edges(n + m);
      for (std::size_t k = 0; k < plan.size(); ++k) {
        const int i = plan.source[k], j = plan.target[k];
        const double price = cost.cost(i, j);
        edges[i].emplace_back(n + j, price);
        edges[n + j].emplace_back(i, price);
      }
      std::vector<MatrixSum> potential(n + m);
      std::vector<int> component(n + m, -1), stack;
      std::vector<std::vector<int>> rows;
      for (int j = 0; j < m; ++j) {
        const int root = n + j;
        if (component[root] >= 0 || edges[root].empty()) continue;
        const int id = (int)rows.size();
        rows.emplace_back();
        potential[root].add(plan.potential_target[j]);
        component[root] = id;
        stack.push_back(root);
        while (!stack.empty()) {
          const int u = stack.back();
          stack.pop_back();
          if (u < n) rows[id].push_back(u);
          for (const auto& [v, price] : edges[u]) {
            if (component[v] >= 0) continue;
            potential[v].add(price);
            potential[v].addScaled(potential[u], -1);
            component[v] = id;
            stack.push_back(v);
          }
        }
      }

      // Each component c admits an arbitrary shift +h[c] on its sources
      // and -h[c] on its targets. An arc (i,j) gives a difference constraint
      // h[target] >= h[source] + f[i] + g[j] - price. Relax these using
      // exact expansions. A positive cycle rules out this support; an
      // empty queue gives a feasible dual with equality on every shipment.
      const auto upperBound = [](const MatrixSum& value) {
        long double hi = 0;
        value.forEachTerm([&](long double t) {
          hi = std::nextafter(hi + t, std::numeric_limits<long double>::infinity());
        });
        return hi;
      };
      std::vector<long double> target_upper(m);
      for (int j = 0; j < m; ++j) target_upper[j] = upperBound(potential[n + j]);

      const int count = (int)rows.size();
      std::vector<MatrixSum> shift(count);
      std::vector<int> depth(count, 0);
      std::deque<int> queue(count);
      std::iota(queue.begin(), queue.end(), 0);
      std::vector<bool> queued(count, true);
      while (!queue.empty()) {
        const int c = queue.front();
        queue.pop_front();
        queued[c] = false;
        for (int i : rows[c]) {
          MatrixSum source = potential[i];
          source.addScaled(shift[c], 1);
          const long double source_upper = upperBound(source);
          bool feasible = true;
          matrixRow(cost, m, i, [&](int j, double price) {
            const int d = component[n + j];
            // Zero-mass sites can lower their dual without changing the objective.
            // Every shift is nonnegative, so target_upper remains an upper bound.
            if (!feasible || d < 0 || price > source_upper + target_upper[j]) return;
            MatrixSum violation = source;
            violation.addScaled(potential[n + j], 1);
            violation.add(-price);
            violation.addScaled(shift[d], -1);
            const long double v = violation.value();
            if (v <= 0) return;
            if (!std::isfinite(v) || c == d || depth[c] + 1 >= count) {
              feasible = false;
              return;
            }
            shift[d].addScaled(violation, 1);
            depth[d] = depth[c] + 1;
            if (!queued[d]) {
              queue.push_back(d);
              queued[d] = true;
            }
          });
          if (!feasible) return false;
        }
      }
      return true;
    }

    // Tighten each source potential for the returned target potentials. Rounding
    // down on the limiting arc also enforces every allowed dual inequality.
    template <class Cost, class Sum>
    MatrixCheck checkMatrixPlan(const Cost& cost, const MatrixMarginals<Sum>& marginals, const Sum& scaled_primal,
                                Plan& plan, bool centered = false) {
      const int n = marginals.n, m = marginals.m;
      auto& f = plan.potential_source;
      auto& g = plan.potential_target;
      // A common artificial-arc offset carries no information in a balanced
      // problem. Remove it before tightening the source side.
      const auto ends = std::minmax_element(g.begin(), g.end());
      const double origin = centered ? .5 * *ends.first + .5 * *ends.second
                                     : std::max(*ends.first, 0.) + std::min(*ends.second, 0.);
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
      MatrixCheck check;
      bool tight = true;
      for (std::size_t k = 0; k < plan.size(); ++k) {
        const int i = plan.source[k], j = plan.target[k];
        const double price = cost.cost(i, j);
        const long double slack = matrixReducedCost(price, f[i], g[j]);
        check.slack = std::max(check.slack, slack);
        // Allow roundoff of the stored potentials, but preserve at least
        // half the significand of the smallest nonzero input price.
        const long double rounding = relative * (std::abs((long double)price) + std::abs((long double)f[i]) +
                                                  std::abs((long double)g[j]));
        tight = tight && slack >= 0 && slack <= std::min(rounding, price_resolution);
      }
      Sum source_dual, target_dual, difference = scaled_primal;
      for (int i = 0; i < n; ++i) {
        checkMatrixExponent<Sum>(f[i]);
        source_dual.product(-marginals.source(i), f[i]);
      }
      for (int j = 0; j < m; ++j) {
        checkMatrixExponent<Sum>(g[j]);
        target_dual.product(-marginals.target(j), g[j]);
      }
      difference.addProduct(source_dual, marginals.source_scale);
      difference.addProduct(target_dual, marginals.target_scale);
      plan.cost = matrixRatio(scaled_primal, marginals.denominator);
      const bool gap_ok = std::isfinite(plan.cost) && matrixWithinTolerance(difference, scaled_primal);
      check.optimal = tight && gap_ok && (check.slack == 0 || matrixSupportOptimal(cost, plan, n, m));
      check.rounding = !check.optimal && gap_ok && check.slack <= price_resolution;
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

    template <class Cost, class Flow, class Sum>
    Plan runMatrix(const Cost& cost, const Pricer& pricer, const std::vector<double>& supply,
                   const std::vector<double>& demand, const MatrixMarginals<Sum>& marginals) {
      Sum scaled_primal;
      Plan plan = matrixSimplexWithMarginals<Cost, Flow>(cost, pricer, supply, demand, marginals, cost, scaled_primal);
      MatrixCheck check = checkMatrixPlan(cost, marginals, scaled_primal, plan);
      if (!check.optimal && check.slack > 0 && std::isfinite(check.slack)) {
        const int n = (int)supply.size(), m = (int)demand.size();
        const ReducedMatrixCost<Cost> residual{cost, plan, check.slack, (double)(n + m + 1)};
        const auto residual_pricer = makeMatrixPricer(n, [&](int i, const auto& visit) {
          matrixRow(cost, m, i, [&](int j, double c) { visit(j, residual.reduced(i, j, c)); });
        });
        Sum second_primal;
        auto second = matrixSimplexWithMarginals<ReducedMatrixCost<Cost>, Flow>(
            residual, residual_pricer, supply, demand, marginals, cost, second_primal);
        for (int j = 0; j < m; ++j)
          second.potential_target[j] = (double)std::fma(check.slack, (long double)second.potential_target[j],
                                                        (long double)plan.potential_target[j]);
        const MatrixCheck next = checkMatrixPlan(cost, marginals, second_primal, second);
        const auto pivots = plan.stats.pivots + second.stats.pivots;
        const auto passes = plan.stats.passes + second.stats.passes;
        Sum improvement = scaled_primal;
        improvement.addScaled(second_primal, -1);
        if (next.optimal || matrixSign(improvement) > 0) {
          scaled_primal = std::move(second_primal);
          plan = std::move(second);
          check = next;
        }
        plan.stats.pivots = pivots;
        plan.stats.passes = passes;
      }
      if (check.rounding) {
        // A tight low-price arc can have two near-zero potentials in the
        // original gauge. Center the targets and verify the same plan again.
        auto f = plan.potential_source, g = plan.potential_target;
        const auto centered = checkMatrixPlan(cost, marginals, scaled_primal, plan, true);
        if (centered.optimal) check = centered;
        else {
          plan.potential_source = std::move(f);
          plan.potential_target = std::move(g);
        }
      }
      if (!std::isfinite(plan.cost)) throw std::overflow_error("deblais: matrix objective exceeds the numeric range");
      plan.status = check.optimal ? Status::optimal : Status::stalled;
      plan.stats.max_violation = check.optimal ? 0 : (double)check.slack;
      return plan;
    }

    template <class Cost>
    Plan matrixPlan(int rows, int cols, const Cost& cost, const Pricer& pricer, const double* a, const double* b,
                    const MatrixOptions& options, Clock::time_point start) {
      const ThreadScope scope(options.threads);
      Side s = readMasses(rows, a, "source"), t = readMasses(cols, b, "target");
      if (std::max(s.total, t.total) > std::numeric_limits<double>::max() / 4)
        throw std::invalid_argument("deblais: total mass exceeds the numeric range of the simplex");
      bool integer = false;
      balance(s, t, options.flows, options.mass_tolerance, std::numeric_limits<std::int32_t>::max() / 4, integer);
      // Keep zero-mass vertices: their dual constraints still apply, including on a sparse support.
      std::vector<double> supply(rows), demand(cols);
      for (std::size_t k = 0; k < s.index.size(); ++k) supply[s.index[k]] = s.mass[k];
      for (std::size_t k = 0; k < t.index.size(); ++k) demand[t.index[k]] = -t.mass[k];
      const auto compute = [&](auto sum) {
        const MatrixMarginals<decltype(sum)> marginals(rows, cols, a, b);
        return integer ? runMatrix<Cost, std::int32_t>(cost, pricer, supply, demand, marginals)
                       : runMatrix<Cost, double>(cost, pricer, supply, demand, marginals);
      };
      Plan plan;
      if constexpr (narrow_matrix_sums) {
        try { plan = compute(MatrixSum{}); }
        catch (const MatrixExponentRange&) { plan = compute(DyadicMatrixSum{}); }
      } else {
        plan = compute(MatrixSum{});
      }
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
  /// @return Sparse plan in the input mass units, with the supplied-cost objective evaluated
  ///         before the individual normalized shipments are rounded to double.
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
  /// @return Sparse plan in the input mass units, with the supplied-cost objective evaluated
  ///         before the individual normalized shipments are rounded to double.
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
