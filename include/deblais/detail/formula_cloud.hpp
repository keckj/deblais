// SPDX-License-Identifier: MIT OR Apache-2.0

// First, out of the guard: matrix.hpp ends with matrix_penalty.hpp, which reads this file and
// needs it whole, whichever of the two a program includes first.
#include "../matrix.hpp"

#ifndef DEBLAIS_DETAIL_FORMULA_CLOUD_HPP
#define DEBLAIS_DETAIL_FORMULA_CLOUD_HPP

// The costs of a monotone formula between two clouds, read by boxes: a
// formula H(|x_1 - y_1|, ..., |x_d - y_d|), H nondecreasing in each gap,
// costs no less over a box than at the projection of the source on it.
// The pricing and the certificates of the matrix simplex then skip the
// boxes of targets that cannot matter, as they do between two clouds.

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "partial_geometric.hpp"

namespace deblais::detail {

/// The boxes of a formula are searched in dimension FORMULA_BOX_DIM at most: above it, few are
/// ever skipped, and each pair is read as SymbolicCost costs are without boxes.
constexpr int FORMULA_BOX_DIM = 32;

/// A spatial order of points of any dimension: each range is halved along its widest axis, at a
/// multiple of the largest of `units` (sizes of the boxes, increasing) that fits in its half, so
/// that the boxes of consecutive points are subtrees.
inline std::vector<int> formulaOrder(const double* points, int n, int dim, const int (&units)[3]) {
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::vector<std::pair<int, int>> ranges{{0, n}};
  while (!ranges.empty()) {
    const auto [begin, end] = ranges.back();
    ranges.pop_back();
    if (end - begin <= units[0]) continue;
    int axis = 0;
    double widest = 0;
    for (int d = 0; d < dim; ++d) {
      double lo = std::numeric_limits<double>::infinity(), hi = -lo;
      for (int k = begin; k < end; ++k) {
        const double v = points[(std::size_t)order[k] * dim + d];
        lo = std::min(lo, v);
        hi = std::max(hi, v);
      }
      if (hi - lo > widest) {
        widest = hi - lo;
        axis = d;
      }
    }
    if (!(widest > 0)) continue;  // one point, repeated
    const int half = (end - begin) / 2;
    int unit = units[0];
    for (const int u : units)
      if (u <= half) unit = u;
    const int middle = begin + (half + unit - 1) / unit * unit;
    std::nth_element(order.begin() + begin, order.begin() + middle, order.begin() + end, [&](int i, int j) {
      const double a = points[(std::size_t)i * dim + axis], b = points[(std::size_t)j * dim + axis];
      return a != b ? a < b : i < j;
    });
    ranges.push_back({begin, middle});
    ranges.push_back({middle, end});
  }
  return order;
}

/// The costs of a monotone formula between two ordered clouds, with the boxes of consecutive
/// targets (leaves of LEAF, groups of GROUP leaves, supers of SUPER groups).
struct FormulaCloudCost {
  enum { LEAF = 64, GROUP = 32, SUPER = 32 };
  int n1, n2, dim;
  double bound, slack;  // slack: more than the rounding of the formula, as forest::Formula::slack
  const double *x, *y;
  SymbolicCost::Kernel kernel;
  std::vector<double> leaf_lo, leaf_hi, group_lo, group_hi, super_lo, super_hi;

  FormulaCloudCost(const double* x_, int n, const double* y_, int m, int dim_, SymbolicCost::Kernel kernel_,
                   double bound_, double slack_)
      : n1(n), n2(m), dim(dim_), bound(bound_), slack(slack_), x(x_), y(y_), kernel(kernel_) {
    const double inf = std::numeric_limits<double>::infinity();
    leaf_lo.assign((std::size_t)leaves() * dim, inf);
    leaf_hi.assign((std::size_t)leaves() * dim, -inf);
    group_lo.assign((std::size_t)groups() * dim, inf);
    group_hi.assign((std::size_t)groups() * dim, -inf);
    super_lo.assign((std::size_t)supers() * dim, inf);
    super_hi.assign((std::size_t)supers() * dim, -inf);
    for (int j = 0; j < m; ++j)
      for (int d = 0; d < dim; ++d) {
        const double v = y[(std::size_t)j * dim + d];
        const std::size_t l = (std::size_t)(j / LEAF) * dim + d, g = (std::size_t)(j / (LEAF * GROUP)) * dim + d;
        const std::size_t s = (std::size_t)(j / (LEAF * GROUP * SUPER)) * dim + d;
        leaf_lo[l] = std::min(leaf_lo[l], v);
        leaf_hi[l] = std::max(leaf_hi[l], v);
        group_lo[g] = std::min(group_lo[g], v);
        group_hi[g] = std::max(group_hi[g], v);
        super_lo[s] = std::min(super_lo[s], v);
        super_hi[s] = std::max(super_hi[s], v);
      }
  }

  int leaves() const { return (n2 + LEAF - 1) / LEAF; }
  int groups() const { return (leaves() + GROUP - 1) / GROUP; }
  int supers() const { return (groups() + SUPER - 1) / SUPER; }
  double maxCost() const { return bound; }
  void fill(int i, int j, int count, double* out) const {
    kernel(x + (std::size_t)i * dim, y + (std::size_t)j * dim, count, out);
  }
  double cost(int i, int j) const {
    double value;
    fill(i, j, 1, &value);
    return value;
  }
  const double* rowCostsRange(int i, int j, int end, double* out) const {
    fill(i, j, end - j, out);
    return out;
  }
  /// No more than the cost from xi to any point of the box [lo, hi]: the cost to the projection
  /// of xi, lowered for the rounding. Not a number when the formula gives none: it prunes nothing.
  double lower(const double* xi, const double* lo, const double* hi) const {
    double room[FORMULA_BOX_DIM];
    for (int d = 0; d < dim; ++d) room[d] = std::min(std::max(xi[d], lo[d]), hi[d]);
    double value;
    kernel(xi, room, 1, &value);
    return value - (slack + 1e-12 * std::abs(value));
  }
};

template <>
struct MatrixScan<FormulaCloudCost> {
  static constexpr bool pruning = true;
  using Cost = FormulaCloudCost;
  const Cost& cost;
  std::vector<double> leaf_g, group_g, super_g;  // largest g of each box

  MatrixScan(const Cost& c, int, const double* g)
      : cost(c), leaf_g(c.leaves(), 0.), group_g(c.groups(), 0.), super_g(c.supers(), 0.) {
    if (!g) return;
    const double inf = std::numeric_limits<double>::infinity();
    std::fill(leaf_g.begin(), leaf_g.end(), -inf);
    std::fill(group_g.begin(), group_g.end(), -inf);
    std::fill(super_g.begin(), super_g.end(), -inf);
    for (int j = 0; j < c.n2; ++j) {
      const double v = g[j] == g[j] ? g[j] : inf;  // a NaN potential must not hide its column
      const int group = j / (Cost::LEAF * Cost::GROUP);
      leaf_g[j / Cost::LEAF] = std::max(leaf_g[j / Cost::LEAF], v);
      group_g[group] = std::max(group_g[group], v);
      super_g[group / Cost::SUPER] = std::max(super_g[group / Cost::SUPER], v);
    }
  }

  /// Lower bounds of c - g over the boxes first to first + count of a level (0 the leaves, 1 the
  /// groups, 2 the supers), from the source i, rounded down.
  void bounds(int i, int level, int first, int count, double* out) const {
    const double eps = std::numeric_limits<double>::epsilon();
    const double* xi = cost.x + (std::size_t)i * cost.dim;
    const double* lo = (level == 2 ? cost.super_lo : level == 1 ? cost.group_lo : cost.leaf_lo).data();
    const double* hi = (level == 2 ? cost.super_hi : level == 1 ? cost.group_hi : cost.leaf_hi).data();
    const double* g = (level == 2 ? super_g : level == 1 ? group_g : leaf_g).data();
    for (int k = 0; k < count; ++k) {
      const std::size_t box = (std::size_t)(first + k);
      const double lb = cost.lower(xi, lo + box * cost.dim, hi + box * cost.dim);
      out[k] = (lb - g[box]) - 4 * eps * (std::abs(lb) + std::abs(g[box]));
    }
  }

  template <class Limit, class Visit>
  void row(int i, const Limit& limit, const Visit& visit) const {
    partialCloudRow(*this, i, limit, visit);
  }
};

/// The pricing of the arcs of a formula by boxes: those of the row i with a reduced cost below
/// the threshold of its best ones, whose cost minus the potential of the target, c - v, is at
/// most that threshold minus u_i.
inline Pricer makeFormulaCloudPricer(const FormulaCloudCost& cost) {
  return [&cost](const PricingInput& in, std::vector<Candidate>& out) {
    const int n1 = cost.n1, K = std::min<int>(in.per_row, TopK::MAXK);
    const MatrixScan<FormulaCloudCost> scan0(cost, cost.n2, in.v0);
    std::optional<MatrixScan<FormulaCloudCost>> scan1;
    if (in.v1 != in.v0)
      for (int i = 0; i < n1; ++i)
        if (in.ku[i]) {
          scan1.emplace(cost, cost.n2, in.v1);
          break;
        }
    std::vector<Candidate> best((std::size_t)n1 * K);
    std::vector<int> count(n1);
    const double eps = std::numeric_limits<double>::epsilon();
    DEBLAIS_OMP(parallel for schedule(dynamic, 16) num_threads(passThreads(n1)))
    for (int i = 0; i < n1; ++i) {
      if (stopRequested(in.stop)) continue;
      const double ui = in.u[i];
      const bool one = in.ku[i] && scan1;
      const double* v = in.ku[i] ? in.v1 : in.v0;
      TopK top(K, -in.tol);
      // The rounding of (c + u) - v is left to the limit.
      (one ? *scan1 : scan0)
          .row(
              i, [&] { return (top.thr - ui) + 4 * eps * (std::abs(top.thr) + std::abs(ui)); },
              [&](int j, double value) {
                const double rc = (value + ui) - v[j];
                if (rc < top.thr) top.push(rc, j);
              });
      count[i] = top.cnt;
      for (int k = 0; k < top.cnt; ++k) best[(std::size_t)i * K + k] = {top.rc[k], i, top.j[k]};
    }
    appendCandidates(best, count, K, out);
  };
}

}  // namespace deblais::detail

#endif
