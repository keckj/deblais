// SPDX-License-Identifier: MIT OR Apache-2.0
/// @file matrix.hpp
/// @brief Balanced transport with dense or CSR unit costs.
#ifndef DEBLAIS_MATRIX_HPP
#define DEBLAIS_MATRIX_HPP

#include <atomic>
#include <deque>
#include <numeric>

#include "detail/forest_marginals.hpp"
#include "detail/input.hpp"
#include "detail/pool_simplex.hpp"
#include "detail/pricing.hpp"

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
  Flows flows = Flows::automatic;          ///< Flow arithmetic for the supplied marginals.
  int threads = 0;                         ///< Worker threads, zero for the OpenMP default.
  bool potentials = true;                  ///< Return source and target dual potentials.
  double mass_tolerance = 1e-6;            ///< Maximum relative difference between marginal totals.
  std::optional<double> transported_mass;  ///< Partial transport: fixed mass in [0, min(sum(a), sum(b))].
  int pool = 0;                            ///< Arcs kept per source, zero for the default.
  int helpers = -1;                        ///< Pricing helper threads, negative for automatic.
  double mass_sum_epsilon =
      std::numeric_limits<double>::epsilon();  ///< Precision of a supplied rounded marginal total.
  /// Unbalanced transport: penalty of the total variation of both marginals. The plan minimizes
  /// <C,P> + unbalanced * (|P1 - a|_1 + |P^T1 - b|_1). Needs nonnegative costs; excludes transported_mass.
  std::optional<double> unbalanced;
  /// Penalty of the targets when it is not the one of the sources, which unbalanced then is:
  /// <C,P> + unbalanced * |P1 - a|_1 + unbalanced_target * |P^T1 - b|_1. Either one may be
  /// infinite: that side keeps its masses. The side that pays less may hold more than its masses.
  std::optional<double> unbalanced_target;
  /// Unbalanced transport: the penalty that `unbalanced` weighs, as Options::penalty does for
  /// two clouds. The penalties other than the total variation take a dense matrix, and give
  /// real flows.
  Penalty penalty = Penalty::total_variation;
  PenaltyFunction penalty_function;         ///< Penalty::custom: the divergence, as Options::penalty_function.
  PenaltyFunction penalty_function_target;  ///< The divergence of the targets, when it is another one.
  PenaltyLaw penalty_law;                   ///< Penalty::custom: its law of terms, as Options::penalty_law.
  PenaltyLaw penalty_law_target;            ///< The law of the targets.
  std::vector<std::int32_t> start_source;   ///< A plan to start from, as Options::start_source.
  std::vector<std::int32_t> start_target;   ///< Its targets, as Options::start_target.
};

namespace detail {

struct MatrixStart {
  std::vector<int> source, target;
  // Partial starts: estimated potentials of the sources, then of the
  // reservoir row, counted from the reservoir of the sources. Balanced
  // starts: those of the sources alone, u in the reduced cost c + u - v.
  // They only place the components of the start against each other, so
  // any values are valid. Empty without an estimate.
  std::vector<double> offsets;
  const std::atomic<bool>* stop = nullptr;
};

// Geometry supplies a specialized pricer and/or a coarse-to-fine basis.
// Marginals, reservoirs, flow recovery and final certificates stay shared.
struct PartialStrategy {
  Pricer pricer;  // real arcs only: the reservoir arcs are priced by the matrix layer
  std::function<void(const std::vector<double>&, const std::vector<double>&, double, MatrixStart&, Stats&)> initialize;
  const std::atomic<bool>* stop = nullptr;
  // With a price, when set: the mass that the plan leaves on each
  // source, then the mass that each target lacks.
  std::vector<double>* left = nullptr;
};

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
  const double* rowCostsRange(int i, int j, int, double*) const { return matrix.values + (std::size_t)i * n2 + j; }
  double cost(int i, int j) const { return *rowCostsRange(i, j, j + 1, nullptr); }
};

struct CsrMatrixCost {
  CsrMatrix matrix;
  double bound;
  double maxCost() const { return bound; }
  // Called only for arcs returned by the pricer or leaving the basis.
  double cost(int i, int j) const {
    const auto* entry = std::lower_bound(matrix.indices + matrix.offsets[i], matrix.indices + matrix.offsets[i + 1], j);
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

// Two reservoirs balance a partial problem. Their mutual arc is absent,
// so exactly the prescribed mass crosses between the original vertices.
// Keep the original cost storage, including explicit zeros on sparse arcs.
// With a price instead of an amount (priced), the reservoirs hold the
// whole capacity of the other side and their mutual arc exists, at the
// cost -price: its flow is the transported mass, and each unit earns
// the price.
template <class Cost>
struct PartialMatrixCost {
  const Cost& original;
  int rows, cols;
  double bound;
  bool priced = false;
  double mutual = 0;
  double maxCost() const { return bound; }
  double cost(int i, int j) const {
    if (i == rows) return j == cols ? mutual : 0;
    return j == cols ? 0 : original.cost(i, j);
  }
};

template <class Cost, class Visit>
void matrixRow(const PartialMatrixCost<Cost>& cost, int, int i, const Visit& visit) {
  if (i == cost.rows) {
    for (int j = 0; j < cost.cols; ++j) visit(j, 0.);
    if (cost.priced) visit(cost.cols, cost.mutual);
  } else {
    matrixRow(cost.original, cost.cols, i, visit);
    visit(cost.cols, 0.);
  }
}

// Row scans of the certificates. Every scan compares c(i,j) - g[j] with
// a limit that only decreases. A cost with geometry may specialize this
// class and skip the columns whose exact c(i,j) - g[j] exceeds limit():
// they cannot change the result. A null g stands for zeros.
template <class Cost>
struct MatrixScan {
  static constexpr bool pruning = false;
  const Cost& cost;
  int cols;
  MatrixScan(const Cost& c, int count, const double*) : cost(c), cols(count) {}
  template <class Limit, class Visit>
  void row(int i, const Limit&, const Visit& visit) const {
    matrixRow(cost, cols, i, visit);
  }
};

template <class Cost>
struct MatrixScan<PartialMatrixCost<Cost>> {
  static constexpr bool pruning = MatrixScan<Cost>::pruning;
  const PartialMatrixCost<Cost>& cost;
  MatrixScan<Cost> inner;
  MatrixScan(const PartialMatrixCost<Cost>& c, int, const double* g) : cost(c), inner(c.original, c.cols, g) {}
  template <class Limit, class Visit>
  void row(int i, const Limit& limit, const Visit& visit) const {
    if (i == cost.rows) {
      for (int j = 0; j < cost.cols; ++j) visit(j, 0.);
      if (cost.priced) visit(cost.cols, cost.mutual);
    } else {
      inner.row(i, limit, visit);
      visit(cost.cols, 0.);
    }
  }
};

// The sum of two numbers, rounded down or up.
inline double directedSum(double a, double b, bool up) {
  const double s = a + b, part = s - a;
  const double error = (a - (s - part)) + (b - part);
  const double inf = std::numeric_limits<double>::infinity();
  if (up) return error > 0 ? std::nextafter(s, inf) : s;
  return error < 0 ? std::nextafter(s, -inf) : s;
}

// A cost minus an offset, rounded down: potentials that are valid for
// the lowered costs are valid, with the offsets back, for the given ones.
inline double loweredCost(double cost, double offset) {
  return directedSum(cost, -offset, false);
}

// Costs minus an offset of each row, or of each column: the costs of a
// total variation with a penalty per side, see SidedPenalty.
template <class Cost>
struct OffsetCost {
  const Cost& original;
  const double* row;  // one of the two is null
  const double* column;
  // The points whose offset is high - low, which no double holds: their offset above is that
  // difference rounded up, so that their lowered costs stay below the exact ones, and the exact
  // sums take high and -low apart. Null when there are none.
  const char* split = nullptr;
  double high = 0, low = 0;
  double maxCost() const { return original.maxCost(); }
  double offset(int i, int j) const { return row ? row[i] : column[j]; }
  bool exactGap(int i, int j) const { return split && split[row ? i : j]; }
  double cost(int i, int j) const { return loweredCost(original.cost(i, j), offset(i, j)); }
  const double* rowCostsRange(int i, int j, int end, double* out) const {
    const double* values = original.rowCostsRange(i, j, end, out);
    for (int h = j; h < end; ++h) out[h - j] = loweredCost(values[h - j], offset(i, h));
    return out;
  }
};

template <class Cost, class Visit>
void matrixRow(const OffsetCost<Cost>& cost, int cols, int i, const Visit& visit) {
  matrixRow(cost.original, cols, i, [&](int j, double value) { visit(j, loweredCost(value, cost.offset(i, j))); });
}

// The scan of the given costs, which keeps its pruning: an offset of the
// columns moves g, an offset of a row moves its limit.
template <class Cost>
struct MatrixScan<OffsetCost<Cost>> {
  static constexpr bool pruning = MatrixScan<Cost>::pruning;
  const OffsetCost<Cost>& cost;
  std::vector<double> moved;  // g plus the offsets of the columns, rounded up
  MatrixScan<Cost> inner;
  double slack;  // more than the rounding of a lowered cost
  static std::vector<double> move(const OffsetCost<Cost>& c, int count, const double* g) {
    std::vector<double> sum;
    if (!c.column) return sum;
    sum.resize(count);
    for (int j = 0; j < count; ++j) sum[j] = directedSum(g ? g[j] : 0., c.column[j], true);
    return sum;
  }
  MatrixScan(const OffsetCost<Cost>& c, int count, const double* g)
      : cost(c),
        moved(move(c, count, g)),
        inner(c.original, count, moved.empty() ? g : moved.data()),
        slack(4 * std::numeric_limits<double>::epsilon() * c.maxCost()) {}
  template <class Limit, class Visit>
  void row(int i, const Limit& limit, const Visit& visit) const {
    // A column that the inner scan skips has c - g - offsets > limit + slack,
    // and its lowered cost is within the slack of c - offset.
    const auto wider = [&] {
      const long double value = (long double)limit() + (cost.row ? cost.row[i] : 0.);
      return value + slack + 4 * std::numeric_limits<double>::epsilon() * std::abs(value);
    };
    inner.row(i, wider, [&](int j, double price) { visit(j, loweredCost(price, cost.offset(i, j))); });
  }
};

// Prices the real arcs of costs with offsets by the pricer of the given
// costs: an offset moves the potential of its row or of its column.
inline Pricer offsetPricer(Pricer real, int rows, int cols, const double* row, const double* column) {
  double most = 0;
  for (int k = 0; k < (row ? rows : cols); ++k) most = std::max(most, std::abs((row ? row : column)[k]));
  return [=](const PricingInput& in, std::vector<Candidate>& out) {
    PricingInput moved = in;
    std::vector<double> u, v0, v1;
    if (row) {
      u.resize(rows);
      for (int i = 0; i < rows; ++i) u[i] = in.u[i] - row[i];
      moved.u = u.data();
    } else {
      v0.resize(cols);
      v1.resize(cols);
      for (int j = 0; j < cols; ++j) {
        v0[j] = in.v0[j] + column[j];
        v1[j] = in.v1[j] + column[j];
      }
      moved.v0 = v0.data();
      moved.v1 = v1.data();
    }
    moved.max_abs = in.max_abs + most;
    real(moved, out);
  };
}

inline double matrixRoundUp(long double value) {
  double rounded = (double)value;
  if (rounded < value) rounded = std::nextafter(rounded, std::numeric_limits<double>::infinity());
  return rounded;
}

template <class Row>
Pricer makeMatrixPricer(int rows, Row row) {
  return [rows, row](const PricingInput& in, std::vector<Candidate>& out) {
    const int K = std::min<int>(in.per_row, TopK::MAXK);
    std::vector<Candidate> best((std::size_t)rows * K);
    std::vector<int> count(rows);
    DEBLAIS_OMP(parallel for schedule(dynamic, 16) num_threads(passThreads(rows)))
    for (int i = 0; i < rows; ++i) {
      if (stopRequested(in.stop)) continue;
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
constexpr bool narrow_matrix_sums =
    std::numeric_limits<long double>::max_exponent == std::numeric_limits<double>::max_exponent;

struct DyadicMatrixSum : DyadicObjective {
  using DyadicObjective::DyadicObjective;
  void add(double v) { DyadicObjective::add(DyadicObjective(v)); }
  void addScaled(const DyadicMatrixSum& other, double scale) {
    if (scale == 1 || scale == -1)
      DyadicObjective::add(other, (int)scale);
    else
      addProduct(other, DyadicObjective(scale));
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

inline long double matrixSign(const MatrixSum& v) {
  return v.value();
}
inline int matrixSign(const DyadicMatrixSum& v) {
  return v.sign();
}

inline double matrixRatio(const MatrixSum& a, const MatrixSum& b) {
  return roundedQuotient(a, b);
}
inline double matrixRatio(const DyadicMatrixSum& a, const DyadicMatrixSum& b) {
  return roundedDyadicRatio(a, b);
}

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
  MatrixFlow& operator+=(const MatrixFlow& b) {
    this->addScaled(b, 1);
    return *this;
  }
  MatrixFlow& operator-=(const MatrixFlow& b) {
    this->addScaled(b, -1);
    return *this;
  }
  MatrixFlow operator-() const {
    MatrixFlow r;
    r.addScaled(*this, -1);
    return r;
  }
  friend MatrixFlow operator+(MatrixFlow a, const MatrixFlow& b) {
    a += b;
    return a;
  }
  friend MatrixFlow operator-(MatrixFlow a, const MatrixFlow& b) {
    a -= b;
    return a;
  }
  // The sign of a - b. An expansion finds it in one pass over the terms, without forming a - b.
  static int compare(const MatrixFlow& a, const MatrixFlow& b) {
    if constexpr (std::is_same_v<Sum, MatrixSum>) {
      return MatrixSum::differenceSign(a, b);
    } else {
      const auto sign = matrixSign(a - b);
      return (sign > 0) - (sign < 0);
    }
  }
  friend bool operator<(const MatrixFlow& a, const MatrixFlow& b) { return compare(a, b) < 0; }
  friend bool operator>(const MatrixFlow& a, const MatrixFlow& b) { return b < a; }
  friend bool operator<=(const MatrixFlow& a, const MatrixFlow& b) { return !(b < a); }
  friend bool operator>=(const MatrixFlow& a, const MatrixFlow& b) { return !(a < b); }
  friend bool operator==(const MatrixFlow& a, const MatrixFlow& b) { return compare(a, b) == 0; }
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
  Sum partial_amount;
  std::vector<Sum> partial_capacity;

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

  // A zero amount leaves in each reservoir the whole capacity of the
  // other side: the marginals of a problem with a price, whose mutual
  // arc carries the transported mass.
  MatrixMarginals(int rows, int cols, const double* sources, const double* targets, double transported,
                  double mass_sum_epsilon)
      : n(rows + 1), m(cols + 1), a(sources), b(targets), partial_capacity(n + m) {
    if (!(transported >= 0) || !std::isfinite(transported))
      throw std::invalid_argument("deblais: transported mass must be finite and nonnegative");
    checkMatrixExponent<Sum>(transported);
    // Implicit marginals are exact probabilities, including 1/3, etc.
    // A common denominator also keeps B-m and A-m exact when m is tiny.
    const double da = a ? 1. : rows, db = b ? 1. : cols;
    denominator.product(da, db);
    Sum A, B, amount;
    int positive[2] = {};
    amount.addScaled(denominator, transported);
    for (int side = 0; side < 2; ++side) {
      const int count = side ? cols : rows, offset = side ? n : 0;
      const double* weights = side ? b : a;
      for (int k = 0; k < count; ++k) {
        const double w = weights ? weights[k] : 1.;
        if (!(w >= 0) || !std::isfinite(w))
          throw std::invalid_argument("deblais: partial marginal masses must be finite and nonnegative");
        checkMatrixExponent<Sum>(w);
        positive[side] += w > 0;
        Sum value;
        if (weights)
          value.addScaled(denominator, w);
        else
          value.product(side ? da : db, w);
        (side ? B : A).addScaled(value, 1);
        partial_capacity[offset + k].addScaled(value, side ? -1 : 1);
      }
    }
    // m=a.sum() / b.sum() is a rounded scalar. At the smaller total,
    // recognize summation roundoff and use the exact capacity sum for
    // the reservoirs. Capacities themselves are never enlarged. A sum in
    // a loop (std::accumulate) is off by up to n roundings, not log2 n as
    // a pairwise sum: 72 of them on 180,000 masses in the fuzz, seed 22100798.
    // Equal totals snap on either side that qualifies, with the larger count, so that swapped
    // clouds (Orientation::swapped) read the same amount.
    Sum difference = A;
    difference.addScaled(B, -1);
    // matrixSign is a long double for MatrixSum: compared, never truncated to an int.
    const auto signed_difference = matrixSign(difference);
    const int sign = (signed_difference > 0) - (signed_difference < 0);
    const int smaller = sign > 0 ? 1 : 0;
    const Sum& limit = smaller ? B : A;
    const auto snaps = [&](int side) { return (side ? b : a) != nullptr && positive[side] > 1; };
    int counted = snaps(smaller) ? positive[smaller] : 0;
    if (sign == 0 && snaps(1 - smaller)) counted = std::max(counted, positive[1 - smaller]);
    if (transported > 0 && counted > 0) {
      Sum error = amount, allowance;
      error.addScaled(limit, -1);
      if (matrixSign(error) < 0) {
        Sum magnitude;
        magnitude.addScaled(error, -1);
        error = std::move(magnitude);
      }
      const double count = counted;
      const double epsilon =
          mass_sum_epsilon + std::numeric_limits<double>::epsilon() * std::max(4 * std::ceil(std::log2(count)), count);
      allowance.addScaled(limit, epsilon);
      error.addScaled(allowance, -1);
      if (matrixSign(error) <= 0) amount = limit;
    }
    partial_amount = amount;
    partial_capacity[rows] = B;
    partial_capacity[rows].addScaled(amount, -1);
    partial_capacity[n + cols] = amount;
    partial_capacity[n + cols].addScaled(A, -1);
    if (matrixSign(partial_capacity[rows]) < 0 || matrixSign(partial_capacity[n + cols]) > 0)
      throw std::invalid_argument("deblais: transported mass exceeds a marginal total");
    Sum total = A;
    total.addScaled(B, 1);
    total.addScaled(amount, -1);
    if (matrixRatio(total, denominator) > std::numeric_limits<double>::max() / 4)
      throw std::invalid_argument("deblais: total mass exceeds the numeric range of the simplex");
  }

  MatrixFlow<Sum> capacity(int u) const {
    MatrixFlow<Sum> cap;
    if (!partial_capacity.empty()) {
      cap.addScaled(partial_capacity[u], 1);
      return cap;
    }
    if (u < n)
      cap.addScaled(source_scale, source(u));
    else
      cap.addScaled(target_scale, -target(u - n));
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
    const bool feasible = eliminateMarginalForest(
        n, m, plan.source, plan.target, net, [](const Sum& v) { return matrixSign(v); },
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
      expected.addScaled(capacity(u), u < n ? 1 : -1);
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
                   const std::vector<double>& demand, const MatrixMarginals<Sum>& marginals,
                   const MatrixOptions& settings, const MatrixStart* start) {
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
  if (start) {
    solver.initialArcs(start->source, start->target);
    if (start->offsets.size() == supply.size()) solver.rootOffsets(start->offsets.data());
    options.stop = start->stop;
  }
  if (settings.pool > 0) options.pool_cap = settings.pool;
  if (settings.helpers >= 0) options.pricing_helpers = settings.helpers;
  // Preserve a supplied coarse/local basis. Rebuilding a greedy basis on
  // the first pricing pool would discard it as soon as one arc improves.
  options.greedy_start = !std::is_same_v<Flow, MatrixFlow<Sum>> && (!start || start->source.empty());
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

template <class Cost>
struct IsPartialCost : std::false_type {};
template <class Cost>
struct IsPartialCost<PartialMatrixCost<Cost>> : std::true_type {};

// The simplex scans its rows in turn, and a row holds a bounded pool
// of candidate arcs. A single reservoir row would carry every free
// arc towards an unserved target: one eligible row per sweep of all
// the others. Split it instead. Each group of consecutive targets has
// its own row, holding the whole capacity of the group: this mass
// either stays on the targets of the group (unserved capacity) or goes
// to one extra column, whose demand is the transported mass. Exactly
// the reservoir mass then stays on the targets, as with a single row.
// Simplex rows: real sources, then groups. Columns: real targets, the
// reservoir of the sources, then the column of the groups.
// With a price instead of an amount, the groups ship to the reservoir
// of the sources itself (column == cols), at the cost link = -price:
// this column takes the whole mass of the sources, from the sources
// that keep it and from the groups for what is transported.
template <class Cost>
struct PartialSplitCost {
  const Cost& original;
  int rows, cols, group;
  double bound;
  int column;
  double link;
  double maxCost() const { return bound; }
  double cost(int i, int j) const {
    if (i < rows) return j < cols ? original.cost(i, j) : j == cols ? 0 : bound;
    return j == column ? link : j < cols && j / group == i - rows ? 0 : bound;
  }
};

// The real arcs of `real`, then the free arcs of the split reservoirs.
// The result holds a reference to `real`.
inline Pricer partialSplitPricer(const Pricer& real, int rows, int cols, int group, int column, double link) {
  return [&real, rows, cols, group, column, link](const PricingInput& in, std::vector<Candidate>& out) {
    const int n = rows + (cols + group - 1) / group;
    std::vector<Candidate> found;
    real(in, found);
    // Keep the rows grouped when the real pricer returns them in order.
    bool ordered = true;
    for (std::size_t k = 1; k < found.size() && ordered; ++k) ordered = found[k - 1].i <= found[k].i;
    if (!ordered) out.insert(out.end(), found.begin(), found.end());
    std::size_t k = 0;
    for (int i = 0; i < rows; ++i) {
      while (ordered && k < found.size() && found[k].i == i) out.push_back(found[k++]);
      const double* v = in.ku[i] ? in.v1 : in.v0;
      const double rc = in.u[i] - v[cols];
      if (rc < -in.tol) out.push_back({rc, i, cols});
    }
    for (int i = rows; i < n; ++i) {
      const double* v = in.ku[i] ? in.v1 : in.v0;
      const int first = (i - rows) * group;
      for (int j = first; j < std::min(cols, first + group); ++j)
        if (in.u[i] - v[j] < -in.tol) out.push_back({in.u[i] - v[j], i, j});
      const double rc = (link + in.u[i]) - v[column];
      if (rc < -in.tol) out.push_back({rc, i, column});
    }
  };
}

// Arcs of a start on one reservoir row, moved to the rows of the groups.
// The simplex ships as much as it can on each arc in turn. A start in
// leaf elimination order fills a target from the reservoir, except on
// the last arc of the reservoir when it leads to its parent: this arc
// ships what the reservoir has left. A group has the same amount left
// once its column has what the targets receive, so the arcs to this
// column come just before, the group of this last arc after the others.
inline void partialSplitStart(const std::vector<int>& source, const std::vector<int>& target, int rows, int cols,
                              int group, int column, std::vector<int>& si, std::vector<int>& tj) {
  const int groups = (cols + group - 1) / group;
  si.reserve(source.size() + groups);
  tj.reserve(source.size() + groups);
  std::size_t last = source.size();
  for (std::size_t k = source.size(); k-- > 0;)
    if (source[k] == rows && target[k] < cols) {
      last = k;
      break;
    }
  // What a group does not leave on its targets is the mass they receive.
  const auto columns = [&](int final_group) {
    for (int g = 0; g < groups; ++g)
      if (g != final_group) {
        si.push_back(rows + g);
        tj.push_back(column);
      }
    if (final_group >= 0) {
      si.push_back(rows + final_group);
      tj.push_back(column);
    }
  };
  for (std::size_t k = 0; k < source.size(); ++k) {
    const int i = source[k], j = target[k];
    if (i == rows && j == cols) continue;
    if (k == last) columns(j / group);
    si.push_back(i == rows ? rows + j / group : i);
    tj.push_back(j);
  }
  if (last == source.size()) columns(-1);
}

// Supplies of the split problem, from those of the single reservoirs.
inline void partialSplitSupply(const double* supply, const double* demand, int rows, int cols, int group, int column,
                               std::vector<double>& s, std::vector<double>& d) {
  const int groups = (cols + group - 1) / group;
  s.assign(rows + groups, 0.);
  d.assign(column + 1, 0.);
  std::copy(supply, supply + rows, s.begin());
  std::copy(demand, demand + cols + 1, d.begin());
  long double total = 0;
  for (int j = 0; j < cols; ++j) {
    s[rows + j / group] -= demand[j];
    total -= demand[j];
  }
  // The groups hold the whole capacity of the targets. With a fixed
  // amount their column asks for what the reservoir row lacks: the
  // transported mass. With a price the reservoir row holds everything.
  d[column] += (double)(supply[rows] - total);
}

constexpr int kPartialGroup = 16;

// MatrixStart::offsets on the rows of the split problem: every group
// row stands for the reservoir row.
template <class Solver>
void partialSplitOffsets(Solver& solver, const std::vector<double>& offsets, int rows, int groups) {
  if ((int)offsets.size() != rows + 1) return;
  std::vector<double> split(offsets.begin(), offsets.end() - 1);
  split.resize(rows + groups, offsets[rows]);
  solver.rootOffsets(split.data());
}

// Floating-point split simplex of a level of a multiscale start, from
// arcs on single reservoirs and back to them. False without a basis.
// duals, when given, receives the potentials as in MatrixStart::offsets.
// With priced, the reservoirs have the capacities of a problem with a
// price, and the reservoir row ships to the reservoir column at the cost
// mutual: the arcs of the groups to this column are visited as one arc.
template <class Cost, class Visit>
bool partialSplitFlows(const Cost& original, int rows, int cols, double bound, const Pricer& real, const double* supply,
                       const double* demand, const MatrixStart& start, SimplexOptions options, const Visit& visit,
                       std::vector<double>* duals = nullptr, bool priced = false, double mutual = 0) {
  const int group = kPartialGroup, groups = (cols + group - 1) / group;
  const int column = priced ? cols : cols + 1;
  const double link = priced ? mutual : 0.;
  const PartialSplitCost<Cost> split{original, rows, cols, group, bound, column, link};
  PoolSimplex<PartialSplitCost<Cost>> solver(split, rows + groups, column + 1);
  std::vector<double> s, d;
  partialSplitSupply(supply, demand, rows, cols, group, column, s, d);
  solver.supply(s.data(), d.data());
  std::vector<int> si, tj;
  partialSplitStart(start.source, start.target, rows, cols, group, column, si, tj);
  solver.initialArcs(si, tj);
  partialSplitOffsets(solver, start.offsets, rows, groups);
  if (options.pool_cap <= group) options.pool_cap = group + 1;
  options.potential_tolerance = true;
  const auto status = solver.run(partialSplitPricer(real, rows, cols, group, column, link), options);
  if (status != decltype(solver)::OPTIMAL && status != decltype(solver)::STALLED) return false;
  // The arcs without flow that the basis holds from a real source are
  // visited too, with a zero mass: they tie the trees of the shipments.
  double transported = 0;
  solver.forEachFlow(
      [&](int i, int j, double mass) {
        if (priced && i >= rows && j == cols)
          transported += mass;
        else if (j <= cols && (i < rows || mass != 0))
          visit(std::min(i, rows), j, mass);
      },
      true);
  if (transported > 0) visit(rows, cols, transported);
  if (duals) {
    // A node that an artificial arc separates from the reservoir of the
    // sources has no estimate: it keeps the one of the start, or 0.
    const double zero = solver.potentialTargetLow(cols);
    const int level = solver.potentialTargetLevel(cols);
    const bool given = (int)start.offsets.size() == rows + 1;
    duals->resize(rows + 1);
    for (int i = 0; i < rows; ++i)
      (*duals)[i] = solver.potentialSourceLevel(i) == level ? solver.potentialSourceLow(i) - zero
                    : given                                 ? start.offsets[i]
                                                            : 0;
    // The reservoir row is the row of a group that ships to its column.
    (*duals)[rows] = solver.potentialTargetLevel(column) == level ? solver.potentialTargetLow(column) - link - zero
                     : given                                      ? start.offsets[rows]
                                                                  : 0;
    for (auto& value : *duals)
      if (!std::isfinite(value)) value = 0;
  }
  return true;
}

template <class Flow, class Cost, class Sum>
Plan partialSplitSimplex(const PartialMatrixCost<Cost>& cost, const Pricer& real, const std::vector<double>& supply,
                         const std::vector<double>& demand, const MatrixMarginals<Sum>& marginals,
                         const MatrixOptions& settings, const MatrixStart* start, int group) {
  const int rows = cost.rows, cols = cost.cols, groups = (cols + group - 1) / group;
  const int column = cost.priced ? cols : cols + 1;
  const int n = rows + groups, m = column + 1;
  const PartialSplitCost<Cost> split{cost.original, rows, cols, group, cost.bound, column, cost.mutual};
  using Solver = PoolSimplex<PartialSplitCost<Cost>, Flow>;
  Solver solver(split, n, m);
  if constexpr (std::is_same_v<Flow, MatrixFlow<Sum>>) {
    solver.supplyInFlowUnits([&](int u) {
      if (u < rows) return marginals.capacity(u);
      MatrixFlow<Sum> cap;
      if (u < n) {
        const int first = (u - rows) * group;
        for (int j = first; j < std::min(cols, first + group); ++j) cap.addScaled(marginals.capacity(rows + 1 + j), -1);
      } else if (u - n <= cols) {
        cap = marginals.capacity(rows + 1 + (u - n));
      } else {
        cap.addScaled(marginals.partial_amount, -1);
      }
      return cap;
    });
  } else {
    std::vector<double> s, d;
    partialSplitSupply(supply.data(), demand.data(), rows, cols, group, column, s, d);
    solver.supply(s.data(), d.data());
  }
  SimplexOptions options;
  const bool warm = start && !start->source.empty();
  if (start) options.stop = start->stop;
  if (warm) {
    std::vector<int> si, tj;
    partialSplitStart(start->source, start->target, rows, cols, group, column, si, tj);
    solver.initialArcs(si, tj);
    partialSplitOffsets(solver, start->offsets, rows, groups);
  }
  if (settings.pool > 0) options.pool_cap = std::max(settings.pool, group + 1);
  if (settings.helpers >= 0) options.pricing_helpers = settings.helpers;
  options.greedy_start = !std::is_same_v<Flow, MatrixFlow<Sum>> && !warm;
  // The rounded flows of a start leave residuals of the order of the
  // rounding: kept, they hang whole components by artificial arcs, and
  // the plan fails the exact restoration. Only the exact flows and the
  // cold starts keep them.
  options.keep_greedy_residuals = std::is_same_v<Flow, MatrixFlow<Sum>> || !warm;
  options.potential_tolerance = true;
  const Pricer pricer = partialSplitPricer(real, rows, cols, group, column, cost.mutual);
  const auto status = solver.run(pricer, options);
  if constexpr (std::is_same_v<Flow, MatrixFlow<Sum>>) {
    if (!solver.stats().stalled && solver.hasDeficientCut())
      throw std::invalid_argument("deblais: transport is infeasible on the supplied matrix arcs");
  }
  if (status != Solver::OPTIMAL && status != Solver::STALLED && status != Solver::INFEASIBLE)
    throw std::runtime_error("deblais: matrix simplex did not find a plan");

  // Back to one reservoir row. The groups that ship to their column
  // meet there, and the others only feed targets without real inflow:
  // merging the group rows keeps the support a forest.
  Plan plan;
  std::vector<std::pair<int, int>> support;
  solver.forEachFlow([&](int i, int j, const Flow& f) {
    if (f > 0 && j <= cols) support.emplace_back(std::min(i, rows), j);
  });
  std::sort(support.begin(), support.end());
  // With a price, the arcs of the groups to their column are one arc.
  support.erase(std::unique(support.begin(), support.end()), support.end());
  for (auto [i, j] : support) {
    plan.source.push_back(i);
    plan.target.push_back(j);
  }
  plan.stats.pivots = solver.stats().pivots;
  plan.stats.passes = solver.stats().passes;
  // With z the potential of the column of the groups, a group row has
  // a potential of at most -z, and of -z when it ships to this column.
  // Then min(g_j, z) on the targets and g on the reservoir of the
  // sources are feasible for a single reservoir row at potential -z,
  // with the same dual objective. A potential is a low part on a level
  // of artificial cost: the sum would round the low part away, so
  // compare by level first and only add the levels that differ.
  plan.potential_source.resize(rows + 1);
  plan.potential_target.resize(cols + 1);
  // With a price, a group row has a potential of at most -(g + price)
  // for the potential g of the reservoir of the sources: z = g + price,
  // and the mutual arc of the single reservoirs is tight.
  const double z = solver.potentialTargetLow(column) - cost.mutual;
  const int z_level = solver.potentialTargetLevel(column);
  std::vector<int> level(cols + 1);
  int top = std::numeric_limits<int>::min();
  for (int j = 0; j <= cols; ++j) {
    double low = solver.potentialTargetLow(j);
    level[j] = solver.potentialTargetLevel(j);
    if (j < cols && (level[j] > z_level || (level[j] == z_level && low > z))) {
      low = z;
      level[j] = z_level;
    }
    plan.potential_target[j] = low;
    top = std::max(top, level[j]);
  }
  for (int j = 0; j <= cols; ++j)
    if (level[j] != top) plan.potential_target[j] += (level[j] - top) * solver.artificialCost();
  return plan;
}

// Arcs of a forest by leaf elimination: the simplex ships as much as it
// can on each arc of a start in turn, here the remainder of a leaf.
// Other lists are left as they are.
inline void leafEliminationOrder(int n, int m, std::vector<int>& source, std::vector<int>& target) {
  const std::size_t count = source.size();
  // A node with one arc left finds it in the xor of the arcs it had.
  std::vector<int> degree(n + m, 0), queue;
  std::vector<std::size_t> arcs(n + m, 0);
  for (std::size_t k = 0; k < count; ++k) {
    const int i = source[k], j = n + target[k];
    ++degree[i];
    ++degree[j];
    arcs[i] ^= k;
    arcs[j] ^= k;
  }
  for (int u = 0; u < n + m; ++u)
    if (degree[u] == 1) queue.push_back(u);
  std::vector<int> si, tj;
  si.reserve(count);
  tj.reserve(count);
  for (std::size_t head = 0; head < queue.size(); ++head) {
    const int u = queue[head];
    if (degree[u] != 1) continue;
    const std::size_t k = arcs[u];
    const int other = u < n ? n + target[k] : source[k];
    si.push_back(source[k]);
    tj.push_back(target[k]);
    degree[u] = 0;
    arcs[other] ^= k;
    if (--degree[other] == 1) queue.push_back(other);
  }
  if (si.size() != count) return;
  source = std::move(si);
  target = std::move(tj);
}

template <class Cost, class Flow, class OriginalCost, class Sum>
Plan matrixSimplexWithMarginals(const Cost& cost, const Pricer& pricer, const std::vector<double>& supply,
                                const std::vector<double>& demand, const MatrixMarginals<Sum>& marginals,
                                const OriginalCost& original_cost, Sum& scaled_primal, const MatrixOptions& settings,
                                const MatrixStart* start, int split = 0) {
  if constexpr (IsPartialCost<Cost>::value) {
    if (split > 0) {
      auto plan = partialSplitSimplex<Flow>(cost, pricer, supply, demand, marginals, settings, start, split);
      if (!marginals.restore(plan, original_cost, scaled_primal)) {
        auto retry =
            partialSplitSimplex<MatrixFlow<Sum>>(cost, pricer, supply, demand, marginals, settings, start, split);
        if (!marginals.restore(retry, original_cost, scaled_primal))
          throw std::runtime_error("deblais: matrix simplex could not recover both marginal masses");
        retry.stats.pivots += plan.stats.pivots;
        retry.stats.passes += plan.stats.passes;
        plan = std::move(retry);
      }
      return plan;
    }
  }
  auto plan = matrixSimplex<Cost, Flow>(cost, pricer, supply, demand, marginals, settings, start);
  if (!marginals.restore(plan, original_cost, scaled_primal)) {
    const MatrixFallbackCost original{[&](int i, int j) { return cost.cost(i, j); }, cost.maxCost()};
    // The first plan is optimal up to the masses that its rounding
    // lost. Its support is a far better basis than the original start,
    // and a pivot on exact flows costs sums of many terms.
    MatrixStart warm;
    warm.source = plan.source;
    warm.target = plan.target;
    leafEliminationOrder((int)supply.size(), (int)demand.size(), warm.source, warm.target);
    if (start) warm.stop = start->stop;
    auto retry = matrixSimplex<MatrixFallbackCost, MatrixFlow<Sum>>(original, pricer, supply, demand, marginals,
                                                                    settings, &warm);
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
  // The plan is optimal: only its rounded potentials are too loose.
  bool rounding = false;
  // The exact prices of the support rule the plan out.
  bool refuted = false;
};

// The cost of an arc, added exactly to a sum with a sign of +1 or -1. A cost lowered by an offset
// is rounded down; the sum takes the cost and the offset apart, so that the plan proved optimal
// is optimal for the given costs, and not only for their lowered roundings.
template <class Cost>
struct ExactArc {
  static void add(MatrixSum& sum, const Cost&, int, int, double price, double sign) { sum.add(sign * price); }
  static bool rounded(const Cost&, int, int) { return false; }
};
template <class Cost>
struct ExactArc<OffsetCost<Cost>> {
  static void add(MatrixSum& sum, const OffsetCost<Cost>& cost, int i, int j, double, double sign) {
    sum.add(sign * cost.original.cost(i, j));
    if (cost.exactGap(i, j)) {
      sum.add(-sign * cost.high);
      sum.add(sign * cost.low);
    } else {
      sum.add(-sign * cost.offset(i, j));
    }
  }
  static bool rounded(const OffsetCost<Cost>& cost, int i, int j) {
    if (cost.exactGap(i, j)) return true;
    const double c = cost.original.cost(i, j), offset = cost.offset(i, j);
    return directedSum(c, -offset, false) != directedSum(c, -offset, true);
  }
};
template <class Cost>
struct ExactArc<PartialMatrixCost<Cost>> {
  static bool real(const PartialMatrixCost<Cost>& cost, int i, int j) { return i < cost.rows && j < cost.cols; }
  static void add(MatrixSum& sum, const PartialMatrixCost<Cost>& cost, int i, int j, double price, double sign) {
    if (real(cost, i, j))
      ExactArc<Cost>::add(sum, cost.original, i, j, price, sign);
    else
      sum.add(sign * price);
  }
  static bool rounded(const PartialMatrixCost<Cost>& cost, int i, int j) {
    return real(cost, i, j) && ExactArc<Cost>::rounded(cost.original, i, j);
  }
};

// A tolerance on rounded public potentials can hide a genuine improving
// cycle under large row/column offsets. Reconstruct exactly tight prices
// on the occupied forest and check dual feasibility in the original units.
// A plan is optimal exactly when this succeeds. On success, exact
// receives the target potentials of this dual, rounded.
template <class Cost>
bool matrixSupportOptimal(const Cost& cost, const Plan& plan, int n, int m, std::vector<double>* exact = nullptr) {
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
  std::size_t reached = 0;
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
      ++reached;
      if (u < n) rows[id].push_back(u);
      for (const auto& [v, price] : edges[u]) {
        if (component[v] >= 0) continue;
        ExactArc<Cost>::add(potential[v], cost, u < n ? u : v, (u < n ? v : u) - n, price, 1);
        potential[v].addScaled(potential[u], -1);
        component[v] = id;
        stack.push_back(v);
      }
    }
  }
  // A support with a cycle has shipments off the tree that gave the
  // prices: they need the same equality.
  if (plan.size() + rows.size() != reached)
    for (std::size_t k = 0; k < plan.size(); ++k) {
      MatrixSum value = potential[plan.source[k]];
      value.addScaled(potential[n + plan.target[k]], 1);
      ExactArc<Cost>::add(value, cost, plan.source[k], plan.target[k], cost.cost(plan.source[k], plan.target[k]), -1);
      if (value.value() != 0) return false;
    }

  // Each component c admits an arbitrary shift +h[c] on its sources
  // and -h[c] on its targets. An arc (i,j) gives a difference constraint
  // h[target] >= h[source] + f[i] + g[j] - price. Relax these using
  // exact expansions. A positive cycle rules out this support; a round
  // without request gives a feasible dual with equality on every shipment.
  const auto upperBound = [](const MatrixSum& value) {
    long double hi = 0;
    // A zero term is exact: rounding it up would give a subnormal
    // bound, and every later operation on it a slow one.
    value.forEachTerm([&](long double t) {
      if (t != 0) hi = std::nextafter(hi + t, std::numeric_limits<long double>::infinity());
    });
    return hi;
  };
  std::vector<long double> target_upper(m);
  std::vector<double> target_limit(m);
  for (int j = 0; j < m; ++j) {
    target_upper[j] = upperBound(potential[n + j]);
    target_limit[j] = matrixRoundUp(target_upper[j]);
  }
  const MatrixScan<Cost> scan(cost, m, target_limit.data());

  const int count = (int)rows.size();
  std::vector<MatrixSum> shift(count);
  // A raise remembers the component it comes from: a cycle of these
  // origins is a positive cycle.
  std::vector<int> origin(count, -1);
  const auto cyclic = [&] {
    std::vector<int> walk(count, -1);
    for (int c = 0; c < count; ++c) {
      int u = c;
      for (; u >= 0 && walk[u] < 0; u = origin[u]) walk[u] = c;
      if (u >= 0 && walk[u] == c) return true;
    }
    return false;
  };

  // First the arcs between components that are tight or nearly so, in
  // one scan of every row. While no shift leaves the margin of this
  // scan, the other arcs stay slack and the longest paths follow the
  // kept ones alone: a degenerate plan has many components, and their
  // rounded offsets ask for many small raises.
  struct Near {
    int from, to;
    MatrixSum value;
  };
  std::vector<long double> source_upper(n, 0);
  long double size = 0;
  for (int j = 0; j < m; ++j) size = std::max(size, std::abs(target_upper[j]));
  for (const auto& list : rows)
    for (int i : list) {
      source_upper[i] = upperBound(potential[i]);
      size = std::max(size, std::abs(source_upper[i]));
    }
  const long double near = std::isfinite(size) ? 0x1p-30L * size : 0, margin = near / 2;
  // A cost tight along whole rays, as |x - y|_1 between masses of a size, can
  // have a near arc on most pairs: past a budget linear in the points, the
  // list is given up for the rounds below, which keep none.
  const std::size_t budget = 16 * ((std::size_t)n + (std::size_t)m) + (std::size_t(1) << 16);
  std::atomic<std::size_t> kept{0};
  std::atomic<bool> crowded{false};
  std::vector<Near> arcs;
  bool feasible = true;
  DEBLAIS_OMP(parallel num_threads(passThreads(n)))
  {
    std::vector<Near> local;
    bool fine = true;
    // Charged by bundles, so that no thread passes the budget by more than one.
    std::size_t pending = 0;
    const auto charge = [&] {
      if (pending && kept.fetch_add(pending, std::memory_order_relaxed) + pending > budget)
        crowded.store(true, std::memory_order_relaxed);
      pending = 0;
    };
    DEBLAIS_OMP(for schedule(dynamic, 64) nowait)
    for (int i = 0; i < n; ++i) {
      const int c = component[i];
      if (c < 0 || crowded.load(std::memory_order_relaxed)) continue;
      const long double wide = std::nextafter(source_upper[i] + near, std::numeric_limits<long double>::infinity());
      scan.row(
          i, [&] { return wide; },
          [&](int j, double price) {
            const int d = component[n + j];
            // Zero-mass sites can lower their dual without changing the objective.
            // Every shift is nonnegative, so target_upper remains an upper bound.
            if (!fine || d < 0 || price > wide + target_upper[j]) return;
            MatrixSum value = potential[i];
            value.addScaled(potential[n + j], 1);
            ExactArc<Cost>::add(value, cost, i, j, price, -1);
            const long double v = value.value();
            if (v <= -near) return;
            if (!std::isfinite(v) || (c == d && v > 0))
              fine = false;
            else if (c != d && !crowded.load(std::memory_order_relaxed)) {
              local.push_back({c, d, std::move(value)});
              if (++pending == 4096) charge();
            }
          });
      charge();
      if (crowded.load(std::memory_order_relaxed) && !local.empty()) std::vector<Near>().swap(local);
    }
    DEBLAIS_OMP(critical(deblais_matrix_support))
    {
      feasible = feasible && fine;
      if (!crowded.load(std::memory_order_relaxed))
        for (auto& arc : local) arcs.push_back(std::move(arc));
    }
  }
  if (!feasible) return false;
  std::vector<int> active, todo;
  std::vector<char> marked(count, 0);
  bool left = crowded.load();
  if (left) std::vector<Near>().swap(arcs);
  if (!left) {
    std::sort(arcs.begin(), arcs.end(), [](const Near& a, const Near& b) { return a.from < b.from; });
    std::vector<std::size_t> first(count + 1, 0);
    for (const auto& arc : arcs) ++first[arc.from + 1];
    for (int c = 0; c < count; ++c) {
      if (first[c + 1]) active.push_back(c);
      first[c + 1] += first[c];
    }
    for (int round = 0; !active.empty() && !left; ++round) {
      // A shift that still grows after a round per component follows a positive cycle.
      if (round > count || (round % 8 == 7 && cyclic())) return false;
      todo.clear();
      for (int c : active)
        for (std::size_t k = first[c]; k < first[c + 1]; ++k) {
          const int d = arcs[k].to;
          MatrixSum value = shift[c];
          value.addScaled(arcs[k].value, 1);
          MatrixSum more = value;
          more.addScaled(shift[d], -1);
          if (!(more.value() > 0)) continue;
          left = left || upperBound(value) > margin;
          shift[d] = std::move(value);
          origin[d] = c;
          if (!marked[d]) todo.push_back(d);
          marked[d] = 1;
        }
      for (int c : todo) marked[c] = 0;
      active.swap(todo);
    }
  }

  // A shift beyond the margin can reach arcs that the first scan left
  // out. Longest paths by rounds: every thread scans the rows of the
  // components whose shift grew in the previous round, then the
  // largest requests are applied.
  struct Raise {
    int from, target;
    MatrixSum value;
  };
  // Only the largest raise of a component counts: a list that grows keeps
  // those alone, so that its size follows the components, not the arcs.
  const auto keepLargest = [](std::vector<Raise>& list) {
    std::sort(list.begin(), list.end(), [](const Raise& a, const Raise& b) { return a.target < b.target; });
    std::size_t out = 0;
    for (std::size_t k = 0; k < list.size(); ++k) {
      if (out > 0 && list[out - 1].target == list[k].target) {
        MatrixSum more = list[k].value;
        more.addScaled(list[out - 1].value, -1);
        if (more.value() > 0) list[out - 1] = std::move(list[k]);
      } else {
        if (out != k) list[out] = std::move(list[k]);
        ++out;
      }
    }
    list.resize(out);
  };
  if (left) {
    active.resize(count);
    std::iota(active.begin(), active.end(), 0);
  }
  // A cycle of origins is looked for once the rows scanned since the last search outnumber the
  // components: its cost stays below that of the scans, and a plan that can improve is refuted in
  // a few rounds.
  std::size_t scanned = 0;
  for (int round = 0; !active.empty(); ++round) {
    // A shift that still grows after a round per component follows a positive cycle.
    if (round > count) return false;
    if (round > 0 && scanned >= (std::size_t)count) {
      if (cyclic()) return false;
      scanned = 0;
    }
    todo.clear();
    for (int c : active) todo.insert(todo.end(), rows[c].begin(), rows[c].end());
    scanned += todo.size();
    std::vector<Raise> raises;
    const int threads = passThreads((int)todo.size());
    DEBLAIS_OMP(parallel num_threads(threads))
    {
      std::vector<Raise> local;
      std::size_t threshold = 4 * (std::size_t)count / (std::size_t)threads + 4096;
      bool fine = true;
      DEBLAIS_OMP(for schedule(dynamic, 64) nowait)
      for (std::int64_t k = 0; k < (std::int64_t)todo.size(); ++k) {
        const int i = todo[k], c = component[i];
        MatrixSum source = potential[i];
        source.addScaled(shift[c], 1);
        const long double limit = upperBound(source);
        scan.row(
            i, [&] { return limit; },
            [&](int j, double price) {
              const int d = component[n + j];
              if (!fine || d < 0 || price > limit + target_upper[j]) return;
              MatrixSum value = source;
              value.addScaled(potential[n + j], 1);
              ExactArc<Cost>::add(value, cost, i, j, price, -1);
              MatrixSum violation = value;
              violation.addScaled(shift[d], -1);
              const long double v = violation.value();
              if (v <= 0) return;
              if (!std::isfinite(v) || c == d)
                fine = false;
              else
                local.push_back({c, d, std::move(value)});
            });
        if (local.size() > threshold) {
          keepLargest(local);
          threshold = std::max(threshold, 2 * local.size());
        }
      }
      DEBLAIS_OMP(critical(deblais_matrix_support))
      {
        feasible = feasible && fine;
        for (auto& raise : local) raises.push_back(std::move(raise));
      }
    }
    if (!feasible) return false;
    active.clear();
    for (auto& raise : raises) {
      MatrixSum more = raise.value;
      more.addScaled(shift[raise.target], -1);
      if (!(more.value() > 0)) continue;
      shift[raise.target] = std::move(raise.value);
      origin[raise.target] = raise.from;
      if (!marked[raise.target]) active.push_back(raise.target);
      marked[raise.target] = 1;
    }
    for (int c : active) marked[c] = 0;
  }
  if (exact) {
    // A target without shipment keeps its potential, lowered like the
    // most shifted of the others: it stays below every source.
    long double largest = 0;
    for (const auto& value : shift) largest = std::max(largest, upperBound(value));
    for (int j = 0; j < m; ++j) {
      const int d = component[n + j];
      if (d >= 0) {
        MatrixSum value = potential[n + j];
        value.addScaled(shift[d], -1);
        (*exact)[j] = (double)value.value();
      } else if (largest > 0) {
        (*exact)[j] = -matrixRoundUp(largest - (long double)(*exact)[j]);
      }
    }
  }
  return true;
}

// Tighten each source potential for the returned target potentials. Rounding
// down on the limiting arc also enforces every allowed dual inequality.
template <class Cost, class Sum>
MatrixCheck checkMatrixPlan(const Cost& cost, const MatrixMarginals<Sum>& marginals, const Sum& scaled_primal,
                            Plan& plan, bool centered = false, const Sum* margin = nullptr) {
  const int n = marginals.n, m = marginals.m;
  auto& f = plan.potential_source;
  auto& g = plan.potential_target;
  // A common artificial-arc offset carries no information in a balanced
  // problem. Remove it before tightening the source side.
  const auto ends = std::minmax_element(g.begin(), g.end());
  const double origin =
      centered ? .5 * *ends.first + .5 * *ends.second : std::max(*ends.first, 0.) + std::min(*ends.second, 0.);
  if (origin != 0)
    for (auto& v : g) v -= origin;
  // Tighten each source for the current targets. Its potential is a
  // rounded difference on its limiting arc: reach keeps the size of
  // the two terms, the scale of this roundoff.
  std::vector<double> reach(n);
  const auto tighten = [&] {
    const MatrixScan<Cost> scan(cost, m, g.data());
    DEBLAIS_OMP(parallel for schedule(dynamic, 64) num_threads(passThreads(n)))
    for (int i = 0; i < n; ++i) {
      double upper = std::numeric_limits<double>::infinity(), size = 0;
      scan.row(
          i, [&] { return upper; },
          [&](int j, double c) {
            double limit = c - g[j];
            if (limit <= upper) {
              if (matrixReducedCost(c, limit, g[j]) < 0)
                limit = std::nextafter(limit, -std::numeric_limits<double>::infinity());
              const double terms = std::abs(c) + std::abs(g[j]);
              size = limit < upper ? terms : std::max(size, terms);
              upper = std::min(upper, limit);
            }
          });
      f[i] = upper == std::numeric_limits<double>::infinity() ? 0 : upper;
      reach[i] = size;
    }
  };
  constexpr long double relative = 128 * std::numeric_limits<double>::epsilon();
  MatrixCheck check;
  bool tight = true, gap_ok = true;
  const auto measure = [&] {
    check.slack = 0;
    tight = true;
    for (std::size_t k = 0; k < plan.size(); ++k) {
      const int i = plan.source[k], j = plan.target[k];
      const double price = cost.cost(i, j);
      const long double slack = matrixReducedCost(price, f[i], g[j]);
      check.slack = std::max(check.slack, slack);
      // Allow roundoff of the stored potentials, on this arc and on
      // the one that limits its source.
      const long double rounding = relative * (std::abs((long double)price) + std::abs((long double)f[i]) +
                                               std::abs((long double)g[j]) + (long double)reach[i]);
      tight = tight && slack >= 0 && slack <= rounding;
    }
    // An arc of negative price can cancel the objective, not the
    // roundoff of the potentials: the margin restores its scale.
    Sum base = scaled_primal;
    if (margin) base.addScaled(*margin, 1);
    // The dual is a sum of rounded potentials on the masses, and its
    // roundoff has their scale. A dear arc that carries little, or a
    // part of the support that no shipment ties to the rest, sets them
    // far above the objective.
    Sum scale;
    scale.addScaled(base, matrixSign(base) < 0 ? -1 : 1);
    Sum difference = scaled_primal;
    for (int i = 0; i < n; ++i) {
      checkMatrixExponent<Sum>(f[i]);
      difference.addScaled(marginals.capacity(i), -f[i]);
      scale.addScaled(marginals.capacity(i), std::abs(f[i]));
    }
    for (int j = 0; j < m; ++j) {
      checkMatrixExponent<Sum>(g[j]);
      difference.addScaled(marginals.capacity(n + j), g[j]);
      scale.addScaled(marginals.capacity(n + j), -std::abs(g[j]));
    }
    gap_ok = matrixWithinTolerance(difference, scale);
  };
  tighten();
  measure();
  plan.cost = matrixRatio(scaled_primal, marginals.denominator);
  const bool finite = std::isfinite(plan.cost);
  // Potentials tight to the last bit are a proof. A positive slack can
  // hide an improving cycle: the exact prices of the support then
  // decide, and give the potentials when the rounded ones are loose.
  // Tight to the bit on rounded costs, they prove nothing: the exact prices decide.
  bool exact_support = true;
  for (std::size_t k = 0; k < plan.size() && exact_support; ++k)
    exact_support = !ExactArc<Cost>::rounded(cost, plan.source[k], plan.target[k]);
  bool proved = tight && gap_ok && check.slack == 0 && exact_support;
  if (!proved && finite) {
    std::vector<double> exact = g;
    proved = matrixSupportOptimal(cost, plan, n, m, &exact);
    check.refuted = !proved;
    if (proved && !(tight && gap_ok)) {
      g = std::move(exact);
      tighten();
      measure();
    }
  }
  check.optimal = proved && finite && tight && gap_ok;
  check.rounding = proved && !check.optimal;
  return check;
}

// Subtract the first dual to expose the costs that its global pricing
// tolerance hid. All reduced costs are nonnegative and every used arc
// costs at most one after division by the largest complementary slack.
// Capping unused arcs keeps the second simplex well scaled. Its plan
// and dual are always rechecked at the original, uncapped prices.
//
// With exact set, an arc whose cost is a rounding (ExactArc::rounded) takes its reduced cost from its
// exact price: the pass that follows a plan refuted by the exact prices alone, below the rounding of
// its costs, sees the improvement on the scale of that rounding.
template <class Cost>
struct ReducedMatrixCost {
  const Cost& original;
  const Plan& first;
  long double scale;
  double cap;
  bool exact = false;
  double maxCost() const { return cap; }
  double reduced(int i, int j, double c) const {
    const double f = first.potential_source[i], g = first.potential_target[j];
    if (exact && ExactArc<Cost>::rounded(original, i, j)) {
      MatrixSum sum;
      ExactArc<Cost>::add(sum, original, i, j, c, 1);
      sum.add(-f);
      sum.add(-g);
      return (double)std::min((long double)cap, sum.value() / scale);
    }
    return (double)std::min((long double)cap, matrixReducedCost(c, f, g) / scale);
  }
  double cost(int i, int j) const { return reduced(i, j, original.cost(i, j)); }
};

// Pricing of the second simplex. With u, v its potentials and s its
// scale, the reduced cost of an arc is negative only when
// c - (g + s v) < f - s u: a scan with geometry skips the other columns.
template <class Cost>
Pricer makeReducedMatrixPricer(const ReducedMatrixCost<Cost>& residual, int n, int m) {
  return [&residual, n, m](const PricingInput& in, std::vector<Candidate>& out) {
    const int K = std::min<int>(in.per_row, TopK::MAXK);
    const Cost& cost = residual.original;
    const auto& f = residual.first.potential_source;
    const auto& g = residual.first.potential_target;
    const long double scale = residual.scale;
    // Targets as the rows of each level of artificial cost see them,
    // rounded up: a scan may visit too many columns, never too few.
    std::vector<double> shifted[2];
    long double largest[2] = {0, 0};
    if (MatrixScan<Cost>::pruning) {
      bool level[2] = {false, false};
      for (int i = 0; i < n; ++i) level[in.ku[i] != 0] = true;
      for (int k = 0; k < 2; ++k) {
        if (!level[k]) continue;
        const double* v = k ? in.v1 : in.v0;
        shifted[k].resize(m);
        for (int j = 0; j < m; ++j) {
          shifted[k][j] = matrixRoundUp((long double)g[j] + scale * (long double)v[j]);
          largest[k] = std::max(largest[k], std::abs((long double)v[j]));
        }
      }
    }
    const MatrixScan<Cost> scans[2] = {{cost, m, shifted[0].empty() ? nullptr : shifted[0].data()},
                                       {cost, m, shifted[1].empty() ? nullptr : shifted[1].data()}};
    std::vector<Candidate> best((std::size_t)n * K);
    std::vector<int> count(n);
    DEBLAIS_OMP(parallel for schedule(dynamic, 16) num_threads(passThreads(n)))
    for (int i = 0; i < n; ++i) {
      if (stopRequested(in.stop)) continue;
      const int k = in.ku[i] != 0;
      const double* v = k ? in.v1 : in.v0;
      TopK top(K, -in.tol);
      // The margin covers the rounding of the reduced cost below.
      const long double u = in.u[i], margin = 0x1p-40L * (1 + std::abs(u) + largest[k]);
      const long double base = (long double)f[i] - scale * (u - margin);
      scans[k].row(
          i, [&] { return matrixRoundUp(base + scale * (long double)top.thr); },
          [&](int j, double c) {
            const double rc = (residual.reduced(i, j, c) + in.u[i]) - v[j];
            if (rc < top.thr) top.push(rc, j);
          });
      count[i] = top.cnt;
      for (int q = 0; q < top.cnt; ++q) best[(std::size_t)i * K + q] = {top.rc[q], i, top.j[q]};
    }
    appendCandidates(best, count, K, out);
  };
}

template <class Cost, class Flow, class Sum>
Plan runMatrix(const Cost& cost, const Pricer& pricer, const std::vector<double>& supply,
               const std::vector<double>& demand, const MatrixMarginals<Sum>& marginals, const MatrixOptions& settings,
               Sum* objective = nullptr, const MatrixStart* start = nullptr, int split = 0,
               const Sum* margin = nullptr) {
  // With split > 0, a partial cost takes a pricer of its real arcs only.
  // The margin is added to the objective as the scale of the duality gap.
  Sum scaled_primal;
  Plan plan = matrixSimplexWithMarginals<Cost, Flow>(cost, pricer, supply, demand, marginals, cost, scaled_primal,
                                                     settings, start, split);
  MatrixCheck check = checkMatrixPlan(cost, marginals, scaled_primal, plan, false, margin);
  // Potentials of an optimal plan can stay loose in the original gauge.
  // Center the targets and verify the same plan again.
  const auto center = [&] {
    if (!check.rounding) return;
    auto f = plan.potential_source, g = plan.potential_target;
    const auto centered = checkMatrixPlan(cost, marginals, scaled_primal, plan, true, margin);
    if (centered.optimal)
      check = centered;
    else {
      plan.potential_source = std::move(f);
      plan.potential_target = std::move(g);
    }
  };
  // The second simplex is for a plan that can improve. One that only the exact prices refute, with
  // no slack in its rounded costs beyond their rounding, improves below it: its pass reads the
  // exact reduced costs on the scale of the rounding of the potentials. Ties broken by the
  // rounding of lowered costs, as on a lattice under total variation, leave such plans.
  long double scale = check.slack;
  bool exact = false;
  if (!check.optimal && !check.rounding && check.refuted) {
    long double size = 0;
    for (double v : plan.potential_source) size = std::max(size, (long double)std::abs(v));
    for (double v : plan.potential_target) size = std::max(size, (long double)std::abs(v));
    for (std::size_t k = 0; k < plan.size(); ++k)
      size = std::max(size, (long double)std::abs(cost.cost(plan.source[k], plan.target[k])));
    if (check.slack <= 0x1p-40L * size) {
      exact = true;
      scale = 0x1p-50L * size;
    }
  }
  if (!check.optimal && !check.rounding && scale > 0 && std::isfinite(scale)) {
    const int n = (int)supply.size(), m = (int)demand.size();
    const ReducedMatrixCost<Cost> residual{cost, plan, scale, (double)(n + m + 1), exact};
    const auto residual_pricer = makeReducedMatrixPricer(residual, n, m);
    // The first plan is optimal up to its pricing tolerance: its
    // support is a far better basis than the original start.
    MatrixStart warm;
    warm.source = plan.source;
    warm.target = plan.target;
    leafEliminationOrder(n, m, warm.source, warm.target);
    if (start) warm.stop = start->stop;
    Sum second_primal;
    auto second = matrixSimplexWithMarginals<ReducedMatrixCost<Cost>, Flow>(
        residual, residual_pricer, supply, demand, marginals, cost, second_primal, settings, &warm);
    for (int j = 0; j < m; ++j)
      second.potential_target[j] =
          (double)std::fma(scale, (long double)second.potential_target[j], (long double)plan.potential_target[j]);
    const MatrixCheck next = checkMatrixPlan(cost, marginals, second_primal, second, false, margin);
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
  center();
  if (!std::isfinite(plan.cost)) throw std::overflow_error("deblais: matrix objective exceeds the numeric range");
  plan.status = check.optimal ? Status::optimal : Status::stalled;
  plan.stats.max_violation = check.optimal ? 0 : (double)check.slack;
  if (objective) *objective = std::move(scaled_primal);
  return plan;
}

template <class Cost, class Sum>
Plan partialMatrixPlan(int rows, int cols, const Cost& original, const double* a, const double* b,
                       const MatrixOptions& options, Sum, const PartialStrategy* strategy = nullptr) {
  // Total variation penalties make a problem with a price: a unit left
  // on a source and a unit missing on a target cost the penalty each,
  // so a transported unit earns twice the penalty. With nonnegative
  // costs no atom ships or receives more than its mass, and the
  // marginals are capacities.
  const bool priced = options.unbalanced.has_value();
  const double penalty = priced ? *options.unbalanced : 0, reward = 2 * penalty;
  if (priced && options.transported_mass)
    throw std::invalid_argument("deblais: unbalanced transport takes no transported mass");
  if (priced && !(penalty >= 0 && std::isfinite(reward)))
    throw std::invalid_argument("deblais: the unbalanced penalty must be finite and nonnegative");
  const double transported = priced ? 0 : *options.transported_mass;
  if (options.flows == Flows::integer && std::floor(transported) != transported)
    throw std::invalid_argument("deblais: partial integer flows need an integer transported mass");
  const MatrixMarginals<Sum> marginals(rows, cols, a, b, transported, options.mass_sum_epsilon);
  const PartialMatrixCost<Cost> cost{
      original, rows, cols, checkCostBound(std::max(original.maxCost(), reward), rows + cols + 2), priced, -reward};
  const int n = rows + 1, m = cols + 1;
  std::vector<double> supply(n), demand(m);
  bool integral = true;
  long double total = 0;
  for (int u = 0; u < n + m; ++u) {
    const auto cap = marginals.capacity(u);
    const double value = matrixRatio(cap, marginals.denominator);
    Sum residual = cap;
    residual.addScaled(marginals.denominator, -value);
    integral = integral && std::floor(value) == value && matrixSign(residual) == 0;
    if (u < n) {
      supply[u] = value;
      total += value;
    } else
      demand[u - n] = value;
  }
  const bool eligible = integral && total < std::numeric_limits<std::int32_t>::max() / 4;
  if (options.flows == Flows::integer && !eligible)
    throw std::invalid_argument(
        priced ? "deblais: unbalanced integer flows need integer masses within range"
               : "deblais: partial integer flows need integer capacities and transported mass within range");
  const bool integer = options.flows != Flows::real && eligible;
  Plan plan;
  double found = 0;  // with a price: the transported mass
  if (!priced && transported == 0) {
    plan.potential_source.assign(rows, 0.);
    plan.potential_target.assign(cols, 0.);
    plan.potential_mass = -cost.bound;
  } else {
    const auto pricer =
        strategy && strategy->pricer
            ? strategy->pricer
            : makeMatrixPricer(rows, [&](int i, const auto& visit) { matrixRow(original, cols, i, visit); });
    const int split = kPartialGroup;
    MatrixStart start;
    Stats initial;
    if (strategy) {
      start.stop = strategy->stop;
      // With a price, the levels of the start have the same price.
      if (strategy->initialize) {
        const auto time = Clock::now();
        strategy->initialize(supply, demand, cost.bound, start, initial);
        initial.seconds_start = seconds(time);
      }
    }
    Sum objective, rebate;
    // The mutual arc takes up to the price of the smaller total from
    // the objective, which can vanish while the potentials do not.
    if (priced) {
      rebate.addScaled(marginals.capacity(rows), reward);
      rebate.addScaled(marginals.capacity(n + cols), -reward);
    }
    const Sum* margin = priced ? &rebate : nullptr;
    plan = integer ? runMatrix<PartialMatrixCost<Cost>, std::int32_t>(cost, pricer, supply, demand, marginals, options,
                                                                      &objective, &start, split, margin)
                   : runMatrix<PartialMatrixCost<Cost>, double>(cost, pricer, supply, demand, marginals, options,
                                                                &objective, &start, split, margin);
    plan.stats.seconds_start = initial.seconds_start;
    plan.stats.levels = initial.levels;
    plan.stats.local_problems = initial.local_problems;
    plan.stats.auction_bids = initial.auction_bids;
    const double f_reservoir = plan.potential_source[rows], g_reservoir = plan.potential_target[cols];
    plan.potential_source.resize(rows);
    plan.potential_target.resize(cols);
    const auto add_down = [](double x, double y) {
      double value = x + y;
      if (!std::isfinite(value)) throw std::overflow_error("deblais: partial potential exceeds the numeric range");
      Sum tail(x);
      tail.add(y);
      tail.add(-value);
      if (matrixSign(tail) < 0) value = std::nextafter(value, -std::numeric_limits<double>::infinity());
      return value;
    };
    // All three terms must round down: their exact sums inherit the
    // augmented dual inequalities, whereas independent nearest rounding
    // can turn a tight original arc into a small positive violation.
    for (auto& f : plan.potential_source) f = add_down(f, g_reservoir);
    for (auto& g : plan.potential_target) g = add_down(g, f_reservoir);
    plan.potential_mass = add_down(-f_reservoir, -g_reservoir);

    if (priced) {
      // The potentials of the penalized problem: phi = f + penalty and
      // psi = g + penalty, with phi_i + psi_j <= C_ij and both within
      // [-penalty, penalty]. Raising a capacity potential to -2 penalty
      // keeps every inequality of nonnegative costs.
      plan.potential_mass.reset();
      for (auto* side : {&plan.potential_source, &plan.potential_target})
        for (auto& v : *side) v = add_down(std::max(v, -reward), penalty);
    }

    std::size_t kept = 0;
    Sum shipped;
    std::vector<double>* left = priced && strategy ? strategy->left : nullptr;
    if (left) left->assign((std::size_t)rows + cols, 0.);
    for (std::size_t k = 0; k < plan.size(); ++k) {
      if (plan.source[k] == rows && plan.target[k] == cols)
        found = plan.mass[k];
      else if (left && plan.source[k] == rows)
        (*left)[rows + plan.target[k]] += plan.mass[k];
      else if (left && plan.target[k] == cols)
        (*left)[plan.source[k]] += plan.mass[k];
      if (plan.source[k] == rows || plan.target[k] == cols) continue;
      shipped.add(plan.mass[k]);
      plan.source[kept] = plan.source[k];
      plan.target[kept] = plan.target[k];
      plan.mass[kept++] = plan.mass[k];
    }
    plan.source.resize(kept);
    plan.target.resize(kept);
    plan.mass.resize(kept);
    const double rounded_amount = priced ? found : matrixRatio(marginals.partial_amount, marginals.denominator);
    Sum amount(rounded_amount), mass_error = shipped;
    mass_error.add(-rounded_amount);
    if (!matrixWithinTolerance(mass_error, amount))
      throw std::range_error(priced ? "deblais: matrix shipments cannot represent the transported mass"
                                    : "deblais: matrix shipments cannot represent the prescribed transported mass");

    // The augmented solve certifies the support. Also check the returned
    // dual after changing its gauge and rounding its terms. With a
    // price, the objective is the penalized one: what the reservoirs
    // hold pays the penalty, and the mutual arc gave the price back.
    Sum gap = objective, scale = objective;
    if (priced) {
      gap.addScaled(marginals.capacity(rows), penalty);
      gap.addScaled(marginals.capacity(n + cols), -penalty);
      plan.cost = matrixRatio(gap, marginals.denominator);
      if (!std::isfinite(plan.cost)) throw std::overflow_error("deblais: matrix objective exceeds the numeric range");
      // The potentials reach the penalty: their roundoff has the scale
      // of the penalty of the whole mass, also when the objective is small.
      scale = gap;
      scale.addScaled(marginals.capacity(rows), penalty);
      scale.addScaled(marginals.capacity(n + cols), -penalty);
    } else {
      gap.addScaled(marginals.partial_amount, -*plan.potential_mass);
      // The potential of the mass can be far above the mean cost, when the last unit has a
      // dear way and the others cheap ones: the source and target potentials then cancel it
      // in the dual, and their roundoff has the scale of that potential on the whole mass.
      scale.addScaled(marginals.partial_amount, std::abs(*plan.potential_mass));
    }
    // Each potential comes from sums with the reservoir potentials: an unsaturated point of
    // mass a million, whose potential is zero, keeps their rounding, -7e-18 of 0.03 in the fuzz
    // (seed 29300038), a gap of 9e-14 of an objective that only counted the costs. These terms,
    // on the capacity of each point, also bound the roundoff of the gap.
    // Capacity potentials are at most 0, penalized ones at most the penalty.
    const double ceiling = penalty, mass_potential = priced ? 0 : *plan.potential_mass;
    const double distant = priced ? reward : mass_potential;
    const double reservoirs = std::abs(f_reservoir) + std::abs(g_reservoir);
    double violation = 0;
    int negative = 0;
    for (int i = 0; i < rows; ++i) {
      const double f = plan.potential_source[i];
      if (!std::isfinite(f)) throw std::overflow_error("deblais: partial source potential exceeds the numeric range");
      gap.addScaled(marginals.capacity(i), -f);
      scale.addScaled(marginals.capacity(i), std::abs(f) + reservoirs);
      violation = std::max(violation, f - ceiling);
    }
    // A column with price - g_j > f_i + h has a positive slack.
    const MatrixScan<Cost> scan(original, cols, plan.potential_target.data());
    DEBLAIS_OMP(parallel for schedule(dynamic, 64) num_threads(passThreads(rows)) reduction(max : violation, negative))
    for (int i = 0; i < rows; ++i) {
      const double f = plan.potential_source[i];
      const long double limit =
          std::nextafter((long double)f + mass_potential, std::numeric_limits<long double>::infinity());
      scan.row(
          i, [&] { return limit; },
          [&](int j, double price) {
            if (priced && price < 0) negative = 1;
            // With nonpositive capacity potentials, f_i + g_j + h <= h
            // exactly. Most distant pairs satisfy price >= h, so no expanded
            // sum is needed to certify them. Keep the exact check otherwise.
            // Penalized potentials are at most the penalty, half the price.
            if (f <= ceiling && plan.potential_target[j] <= ceiling && price >= distant) return;
            Sum slack(price);
            slack.add(-f);
            slack.add(-plan.potential_target[j]);
            slack.add(-mass_potential);
            if (matrixSign(slack) < 0) violation = std::max(violation, (double)-slack.value());
          });
    }
    if (negative) throw std::invalid_argument("deblais: unbalanced transport needs nonnegative costs");
    for (int j = 0; j < cols; ++j) {
      const double g = plan.potential_target[j];
      if (!std::isfinite(g)) throw std::overflow_error("deblais: partial target potential exceeds the numeric range");
      gap.addScaled(marginals.capacity(n + j), g);
      scale.addScaled(marginals.capacity(n + j), -std::abs(g) - reservoirs);  // negative capacities
      violation = std::max(violation, g - ceiling);
    }
    if (violation > 0 || !matrixWithinTolerance(gap, scale)) plan.status = Status::stalled;
    plan.stats.max_violation = std::max(plan.stats.max_violation, violation);
  }
  plan.transported_mass = priced ? found : matrixRatio(marginals.partial_amount, marginals.denominator);
  plan.stats.integer_flows = integer;
  return plan;
}

template <class Cost>
Plan partialMatrixSums(int rows, int cols, const Cost& cost, const double* a, const double* b,
                       const MatrixOptions& options, const PartialStrategy* strategy) {
  if constexpr (narrow_matrix_sums) {
    try {
      return partialMatrixPlan(rows, cols, cost, a, b, options, MatrixSum{}, strategy);
    } catch (const MatrixExponentRange&) {
      return partialMatrixPlan(rows, cols, cost, a, b, options, DyadicMatrixSum{}, strategy);
    }
  } else
    return partialMatrixPlan(rows, cols, cost, a, b, options, MatrixSum{}, strategy);
}

// The total variation with a penalty per side,
//
//   min <C,P> + low |P1 - a|_1 + high |P^T1 - b|_1,   low < high,   C >= 0,
//
// written for dearer targets: the other case is its transpose. No
// target receives more than its mass: taking a unit back saves
// C + high - low >= 0. A source ships more than its mass when that
// pays: a unit that target j lacks costs high, or d_j + low once
// created on its nearest source, at the cost d_j = min_i C_ij. Created
// mass has no capacity, so it needs no arc of its own: target j lacks
// a unit at the price min(high, d_j + low) = low + delta_j, with
// delta_j = min(d_j, high - low). This is the problem of the single
// penalty low on the costs C_ij - delta_j >= 0, up to the constant
// sum_j delta_j b_j. Its plan is completed by what each target with
// d_j < high - low still lacks, from its nearest source. Its potentials
// (f, g + delta) are those of the given costs: f_i + g_j + delta_j <= C_ij,
// |f| <= low, |g + delta| <= high. An infinite high fixes the targets.
struct SidedPenalty {
  bool columns = true;  // the targets pay more: the offsets are theirs
  // The smaller penalty, the larger one, and their difference rounded down and up. high may be
  // infinite.
  double low = 0, high = 0, gap = 0, gap_up = 0;
  std::vector<double> nearest;  // least cost of each point of the dearer side
  std::vector<int> who;         // the point that gives it
  // min(nearest, high - low): the nearest cost when it is less than the difference, which is then
  // at most gap, else the difference. When no double holds it, the offset is gap_up and split
  // marks the point: its costs are lowered by high - low exactly in the proofs, see OffsetCost.
  std::vector<double> offset;
  std::vector<char> split;
  bool anySplit() const { return std::find(split.begin(), split.end(), 1) != split.end(); }
  // The difference of the penalties plus a value, rounded down.
  double plusGap(double value, std::size_t k) const {
    if (!split[k]) return directedSum(value, offset[k], false);
    MatrixSum sum;
    sum.add(value);
    sum.add(high);
    sum.add(-low);
    double rounded = (double)sum.value();
    MatrixSum rest = sum;
    rest.add(-rounded);
    if (rest.value() < 0) rounded = std::nextafter(rounded, -std::numeric_limits<double>::infinity());
    return rounded;
  }
};

// g++ 13 takes the penalty of a side that holds none for a value read before it is set, once this is
// inlined into a caller that fills one side only, although the test of presence comes first.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
inline bool sidedPenalties(const std::optional<double>& sources, const std::optional<double>& targets) {
  return sources && targets && !(*sources == *targets);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

inline SidedPenalty sidedPenalty(double sources, double targets) {
  if (!(sources >= 0 && targets >= 0) || !std::isfinite(2 * std::min(sources, targets)))
    throw std::invalid_argument("deblais: the unbalanced penalties must be nonnegative, and one of them finite");
  SidedPenalty sided;
  sided.columns = sources < targets;
  sided.low = std::min(sources, targets);
  sided.high = std::max(sources, targets);
  sided.gap = std::isfinite(sided.high) ? directedSum(sided.high, -sided.low, false) : sided.high;
  sided.gap_up = std::isfinite(sided.high) ? directedSum(sided.high, -sided.low, true) : sided.high;
  return sided;
}

// Whether a unit that the dearer point k lacks costs less created at its nearest point and sent
// than left to pay the larger penalty: nearest + low < high, decided exactly.
inline bool sidedCreates(const SidedPenalty& sided, std::size_t k) {
  const double near = sided.nearest[k], s = near + sided.low;
  if (!std::isfinite(s)) return s < sided.high;
  const double part = s - near, error = (near - (s - part)) + (sided.low - part);
  return s < sided.high || (s == sided.high && error < 0);
}

// The offsets, from the nearest costs. masses: those of the dearer side, null when uniform.
inline void sidedOffsets(SidedPenalty& sided, const double* masses) {
  const std::size_t count = sided.nearest.size();
  sided.offset.resize(count);
  sided.split.assign(count, 0);
  for (std::size_t k = 0; k < count; ++k) {
    if (sided.nearest[k] < 0) throw std::invalid_argument("deblais: unbalanced transport needs nonnegative costs");
    double value = std::min(sided.nearest[k], sided.gap);
    // A nearest cost of at least the exact difference: the offset is the difference.
    if (std::isfinite(value) && sided.gap != sided.gap_up && !sidedCreates(sided, k)) {
      value = sided.gap_up;
      sided.split[k] = 1;
    }
    if (!std::isfinite(value)) {
      // No route reaches this point, whose side is fixed.
      if (!masses || masses[k] != 0)
        throw std::invalid_argument("deblais: a side with an infinite penalty needs a route to each of its masses");
      value = 0;
    }
    sided.offset[k] = value;
  }
}

// Completes the plan of the lowered costs: the created mass, the cost
// and the potentials of the given costs. left: see PartialStrategy.
inline void completeSided(Plan& plan, const SidedPenalty& sided, const std::vector<double>& left, int rows, int cols) {
  const int count = sided.columns ? cols : rows;
  const std::size_t first = sided.columns ? rows : 0;
  std::vector<long double> held(count, 0.L);
  const auto& side = sided.columns ? plan.target : plan.source;
  for (std::size_t k = 0; k < plan.size(); ++k) held[side[k]] += plan.mass[k];
  long double constant = 0, created = 0;
  for (int k = 0; k < count; ++k) {
    const double rest = left.empty() ? 0 : left[first + k];
    const long double offset =
        sided.split[k] ? (long double)sided.high - (long double)sided.low : (long double)sided.offset[k];
    constant += (held[k] + rest) * offset;
    // Its offset is then its nearest cost itself: a double below the difference of the
    // penalties is at most that difference rounded down.
    if (!(rest > 0) || !sidedCreates(sided, (std::size_t)k)) continue;
    plan.source.push_back(sided.columns ? sided.who[k] : k);
    plan.target.push_back(sided.columns ? k : sided.who[k]);
    plan.mass.push_back(rest);
    created += rest;
  }
  plan.cost = (double)(plan.cost + constant);
  if (!std::isfinite(plan.cost)) throw std::overflow_error("deblais: matrix objective exceeds the numeric range");
  if (plan.transported_mass) plan.transported_mass = (double)(*plan.transported_mass + created);
  // A created unit may follow an arc of the plan.
  std::vector<std::size_t> order(plan.size());
  std::iota(order.begin(), order.end(), (std::size_t)0);
  std::sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
    return plan.source[x] != plan.source[y] ? plan.source[x] < plan.source[y] : plan.target[x] < plan.target[y];
  });
  auto sources = plan.source, targets = plan.target;
  auto masses = plan.mass;
  std::size_t kept = 0;
  for (const std::size_t k : order) {
    if (kept && plan.source[kept - 1] == sources[k] && plan.target[kept - 1] == targets[k]) {
      plan.mass[kept - 1] += masses[k];
      continue;
    }
    plan.source[kept] = sources[k];
    plan.target[kept] = targets[k];
    plan.mass[kept++] = masses[k];
  }
  plan.source.resize(kept);
  plan.target.resize(kept);
  plan.mass.resize(kept);
  auto& dearer = sided.columns ? plan.potential_target : plan.potential_source;
  for (std::size_t k = 0; k < dearer.size() && k < (std::size_t)count; ++k) dearer[k] = sided.plusGap(dearer[k], k);
}

template <class Cost>
Plan sidedMatrixPlan(int rows, int cols, const Cost& cost, const double* a, const double* b,
                     const MatrixOptions& options, const PartialStrategy* strategy) {
  SidedPenalty sided = sidedPenalty(*options.unbalanced, *options.unbalanced_target);
  const double inf = std::numeric_limits<double>::infinity();
  sided.nearest.assign(sided.columns ? cols : rows, inf);
  sided.who.assign(sided.nearest.size(), 0);
  if (sided.columns) {
    for (int i = 0; i < rows; ++i)
      matrixRow(cost, cols, i, [&](int j, double value) {
        if (value < sided.nearest[j]) {
          sided.nearest[j] = value;
          sided.who[j] = i;
        }
      });
  } else {
    DEBLAIS_OMP(parallel for schedule(dynamic, 64) num_threads(passThreads(rows)))
    for (int i = 0; i < rows; ++i)
      matrixRow(cost, cols, i, [&](int j, double value) {
        if (value < sided.nearest[i]) {
          sided.nearest[i] = value;
          sided.who[i] = j;
        }
      });
  }
  sidedOffsets(sided, sided.columns ? b : a);
  MatrixOptions single = options;
  single.unbalanced = sided.low;
  single.unbalanced_target.reset();
  std::vector<double> left;
  PartialStrategy completed;
  if (strategy) completed = *strategy;
  completed.left = &left;
  const double* row = sided.columns ? nullptr : sided.offset.data();
  const double* column = sided.columns ? sided.offset.data() : nullptr;
  if (completed.pricer) completed.pricer = offsetPricer(completed.pricer, rows, cols, row, column);
  const OffsetCost<Cost> lowered{cost,       row,      column, sided.anySplit() ? sided.split.data() : nullptr,
                                 sided.high, sided.low};
  Plan plan = partialMatrixSums(rows, cols, lowered, a, b, single, &completed);
  completeSided(plan, sided, left, rows, cols);
  return plan;
}

template <class Cost>
Plan matrixPlan(int rows, int cols, const Cost& cost, const Pricer& pricer, const double* a, const double* b,
                const MatrixOptions& options, Clock::time_point start, const PartialStrategy* strategy = nullptr,
                const MatrixStart* warm = nullptr) {
  // warm: the arcs that a balanced plan starts from, in a leaf elimination order.
  refuseStart(options);
  const ThreadScope scope(options.threads);
  if (options.unbalanced_target && !options.unbalanced)
    throw std::invalid_argument("deblais: unbalanced_target needs unbalanced, the penalty of the sources");
  if (options.transported_mass || options.unbalanced) {
    if (options.mass_tolerance < 0 || !std::isfinite(options.mass_tolerance))
      throw std::invalid_argument("deblais: mass_tolerance must be finite and nonnegative");
    if (!(options.mass_sum_epsilon >= 0 && options.mass_sum_epsilon < 1))
      throw std::invalid_argument("deblais: mass_sum_epsilon must be finite and in [0, 1)");
    if (options.unbalanced_target && options.transported_mass)
      throw std::invalid_argument("deblais: unbalanced transport takes no transported mass");
    Plan partial = sidedPenalties(options.unbalanced, options.unbalanced_target)
                       ? sidedMatrixPlan(rows, cols, cost, a, b, options, strategy)
                       : partialMatrixSums(rows, cols, cost, a, b, options, strategy);
    if (!options.potentials) {
      partial.potential_source.clear();
      partial.potential_target.clear();
      partial.potential_mass.reset();
    }
    partial.p = std::numeric_limits<double>::quiet_NaN();
    partial.stats.threads = maxThreads();
    partial.stats.seconds = seconds(start);
    return partial;
  }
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
    using Sum = decltype(marginals.source_scale);
    return integer
               ? runMatrix<Cost, std::int32_t>(cost, pricer, supply, demand, marginals, options, (Sum*)nullptr, warm)
               : runMatrix<Cost, double>(cost, pricer, supply, demand, marginals, options, (Sum*)nullptr, warm);
  };
  Plan plan;
  if constexpr (narrow_matrix_sums) {
    try {
      plan = compute(MatrixSum{});
    } catch (const MatrixExponentRange&) {
      plan = compute(DyadicMatrixSum{});
    }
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

namespace detail {

/// solveMatrix() under a penalty other than the total variation (detail/matrix_penalty.hpp).
inline Plan smoothMatrixPlan(DenseMatrix matrix, const double* a, const double* b, const MatrixOptions& options,
                             Clock::time_point start);

/// Costs that a function writes row by row: those of the source i and the targets j to
/// j + count - 1 to out. Deterministic and safe to call from several threads at once.
struct RowCosts {
  void (*fill)(const void* self, int i, int j, int count, double* out) = nullptr;
  const void* self = nullptr;
};

/// solveCost() under a penalty other than the total variation (detail/matrix_penalty.hpp).
inline Plan smoothRowsPlan(int rows, int cols, RowCosts costs, const double* a, const double* b,
                           const MatrixOptions& options, Clock::time_point start);
}  // namespace detail

/// A cost compiled from a formula of two points of `dim` coordinates, as the symbolic costs of
/// the Python module are (deblais.solve(..., cost=formula)). In every case the memory stays
/// linear in the points: no cost is stored.
struct SymbolicCost {
  /// The compiled formula: `kernel(x, y, count, out)` writes c(x, y + k dim) to out[k] for
  /// k < count. Deterministic and safe to call from several threads at once.
  using Kernel = void (*)(const double* x, const double* y, int count, double* out) noexcept;
  /// The compiled formula, required.
  Kernel kernel = nullptr;
  /// The number of coordinates of a point, the same on both sides.
  int dim = 0;
  /// True when the caller has proven of the formula that c(x, y) = H(|x_1 - y_1|, ...,
  /// |x_dim - y_dim|) with H nondecreasing in each argument. The least cost to a box of points
  /// is then the cost to its point nearest to x, and the solvers prune boxes of targets with it,
  /// as for |x - y|^p, balanced, partial or unbalanced; a false claim gives a wrong plan. Without
  /// it every pair is priced at each full pricing pass.
  bool monotone = false;
  /// Optional, read to start only: power > 0 states that the cost is |S (x - y)|_2^power, S the
  /// diagonal matrix of `scale` (dim numbers). The solve, balanced, partial or unbalanced (the
  /// smooth penalties then need `monotone`), starts from the plan of the clouds S x and S y under
  /// |x - y|^power, solved as two clouds are, and prices and certifies the formula itself: a
  /// statement that is wrong slows the solve, and leaves its plan exact. deblais.analyze_cost
  /// proves it of a symbolic cost (`native`).
  double power = 0;
  /// The diagonal of S when `power` > 0: dim positive numbers.
  std::vector<double> scale = {};
};

namespace detail {
/// solveSymbolic() of a monotone formula under a penalty other than the total variation
/// (detail/matrix_penalty.hpp).
inline Plan smoothSymbolicPlan(const SymbolicCost& cost, const Cloud& x, const Cloud& y, const MatrixOptions& options,
                               Clock::time_point start);

/// solveSymbolic() balanced, partial or under the total variation, of a monotone formula, by
/// boxes of targets, or of one stated as |S (x - y)|^power (SymbolicCost::power), from the plan
/// of the clouds S x and S y, solved as clouds are; both when both hold
/// (detail/matrix_penalty.hpp). False, and `plan` untouched, when neither holds.
inline bool guidedSymbolicPlan(const SymbolicCost& cost, const Cloud& x, const Cloud& y, const MatrixOptions& options,
                               Plan& plan);

/// The penalties other than the total variation read every pair: of a dense matrix, or of a
/// cost of one's own.
inline void needTotalVariation(const MatrixOptions& options) {
  if (options.unbalanced && options.penalty != Penalty::total_variation)
    throw std::invalid_argument(
        "deblais: the penalties other than the total variation take two clouds, a dense "
        "matrix of costs or a cost of your own");
}
}  // namespace detail

/// Solve balanced, fixed-mass partial or unbalanced transport. Omitted marginals are uniform probabilities.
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
  const double bound =
      detail::matrixCostBound(matrix.values, (std::size_t)matrix.rows * matrix.cols, matrix.rows + matrix.cols);
  if (options.unbalanced && options.penalty != Penalty::total_variation)
    return detail::smoothMatrixPlan(matrix, a, b, options, start);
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
  detail::needTotalVariation(options);
  detail::checkMatrixShape(matrix.rows, matrix.cols);
  if (!matrix.offsets || matrix.offsets[0] != 0 || matrix.offsets[matrix.rows] < 0 ||
      (std::size_t)matrix.offsets[matrix.rows] != matrix.nnz || (matrix.nnz && !matrix.indices))
    throw std::invalid_argument("deblais: invalid CSR offsets or indices");
  for (int i = 0; i < matrix.rows; ++i) {
    const auto begin = matrix.offsets[i], end = matrix.offsets[i + 1];
    if (end < begin || (std::size_t)end > matrix.nnz) throw std::invalid_argument("deblais: invalid CSR row offsets");
    for (auto k = begin; k < end; ++k)
      if (matrix.indices[k] < 0 || matrix.indices[k] >= matrix.cols ||
          (k > begin && matrix.indices[k] <= matrix.indices[k - 1]))
        throw std::invalid_argument("deblais: CSR columns must be in range and strictly increasing in each row");
  }
  const double bound = detail::matrixCostBound(matrix.values, matrix.nnz, matrix.rows + matrix.cols);
  const detail::CsrMatrixCost cost{matrix, bound};
  const auto pricer = detail::makeMatrixPricer(
      matrix.rows, [&](int i, const auto& visit) { detail::matrixRow(cost, matrix.cols, i, visit); });
  return detail::matrixPlan(matrix.rows, matrix.cols, cost, pricer, a, b, options, start);
}

}  // namespace deblais

// The penalties other than the total variation are solved by solve.hpp, which reads this file and
// custom_cost.hpp: they come last, one after the other, and end with detail/matrix_penalty.hpp.
#include "custom_cost.hpp"

#endif
