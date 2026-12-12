// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_PARTIAL_GEOMETRIC_HPP
#define DEBLAIS_DETAIL_PARTIAL_GEOMETRIC_HPP

#include "curve.hpp"
#include "partial_line.hpp"
#include "partial_multiscale.hpp"

namespace deblais::detail {

template <int D>
std::vector<int> partialOrder(const Cloud& cloud) {
  std::vector<int> order(cloud.size);
  std::iota(order.begin(), order.end(), 0);
  if constexpr (D == 1) {
    std::sort(order.begin(), order.end(), [&](int i, int j) {
      return cloud.points[i] != cloud.points[j] ? cloud.points[i] < cloud.points[j] : i < j;
    });
  } else {
    // Ordering keys only: physical distances never use independently centered clouds.
    long double low[D], width = 0;
    for (int d = 0; d < D; ++d) {
      long double high = low[d] = cloud.points[d];
      for (std::size_t i = 1; i < cloud.size; ++i) {
        low[d] = std::min(low[d], (long double)cloud.points[i * D + d]);
        high = std::max(high, (long double)cloud.points[i * D + d]);
      }
      width = std::max(width, high - low[d]);
    }
    std::vector<double> keys(cloud.size * D);
    double origin[D] = {};
    for (std::size_t i = 0; i < cloud.size; ++i)
      for (int d = 0; d < D; ++d)
        keys[i * D + d] = width > 0 ? (double)(((long double)cloud.points[i * D + d] - low[d]) / width) : 0;
    hilbertOrder<D>(keys.data(), (int)cloud.size, origin, 1., order);
  }
  return order;
}

// Physical costs of two Hilbert-ordered clouds, with the bounding boxes of
// consecutive targets. The boxes bound the cost from below over a whole
// block: the certificates skip the blocks that cannot matter instead of
// reading every pair. cost() and rowCostsRange() share one kernel, so
// the exact checks see a single value per pair.
template <int D>
struct PartialCloudCost {
  enum { LEAF = 64, GROUP = 32, SUPER = 32 };
  int n1, n2;
  double p, bound;
  const double *x, *y;
  std::vector<double> leaf_lo, leaf_hi, group_lo, group_hi, super_lo, super_hi;

  PartialCloudCost(const double* x_, int n, const double* y_, int m, double p_, double bound_)
      : n1(n), n2(m), p(p_), bound(bound_), x(x_), y(y_) {
    const int L = leaves(), G = groups(), S = supers();
    const double inf = std::numeric_limits<double>::infinity();
    leaf_lo.assign((std::size_t)L * D, inf);
    leaf_hi.assign((std::size_t)L * D, -inf);
    group_lo.assign((std::size_t)G * D, inf);
    group_hi.assign((std::size_t)G * D, -inf);
    super_lo.assign((std::size_t)S * D, inf);
    super_hi.assign((std::size_t)S * D, -inf);
    for (int j = 0; j < m; ++j)
      for (int d = 0; d < D; ++d) {
        const double v = y[(std::size_t)j * D + d];
        const std::size_t l = (std::size_t)(j / LEAF) * D + d, g = (std::size_t)(j / (LEAF * GROUP)) * D + d;
        const std::size_t s = (std::size_t)(j / (LEAF * GROUP * SUPER)) * D + d;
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

  __attribute__((noinline)) void fill(int i, int j, int count, double* out) const {
    const double* xi = x + (std::size_t)i * D;
    for (int k = 0; k < count; ++k) out[k] = partialDistance<D>(xi, y + (std::size_t)(j + k) * D, p);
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

  // At most the cost from the source to any point of the box. Each
  // coordinate gap is at most the one of a pair after rounding, and the
  // cost is increasing in every gap. The factor covers the rounding of
  // the sum and of the power. Tiny values lose that relative accuracy.
  double lower(const double* xi, const double* lo, const double* hi) const {
    double gap[D];
    const double zero[D] = {};
    for (int d = 0; d < D; ++d) gap[d] = std::max(0., std::max(lo[d] - xi[d], xi[d] - hi[d]));
    const double value = geometricCost<D>(gap, zero, p) * (1 - 64 * std::numeric_limits<double>::epsilon());
    return value >= 1e-290 ? value : 0;
  }
};

// The walk of a scan over the boxes of the targets, which does not depend
// on the dimension: the supers, then the groups of those that the limit
// keeps, then their leaves, whose costs are read by blocks.
template <class Scan, class Limit, class Visit>
void partialCloudRow(const Scan& scan, int i, const Limit& limit, const Visit& visit) {
  using Cost = typename Scan::Cost;
  const Cost& cost = scan.cost;
  const double inf = std::numeric_limits<double>::infinity();
  const int S = cost.supers(), G = cost.groups(), L = cost.leaves();
  static thread_local std::vector<double> super_lb;
  super_lb.resize(S);
  scan.bounds(i, 2, 0, S, super_lb.data());
  // The nearest boxes come first: they lower the limit for the others.
  int first_super = 0;
  double least = inf;
  for (int s = 0; s < S; ++s)
    if (super_lb[s] < least) {
      least = super_lb[s];
      first_super = s;
    }
  const auto visitSuper = [&](int s) {
    if (super_lb[s] > limit()) return;
    const int g0 = s * Cost::SUPER, g1 = std::min(G, g0 + Cost::SUPER);
    double group_lb[Cost::SUPER] = {};  // all of it, for a compiler that cannot see that g stays in the group
    scan.bounds(i, 1, g0, g1 - g0, group_lb);
    int first_group = g0;
    double closest = inf;
    for (int g = g0; g < g1; ++g)
      if (group_lb[g - g0] < closest) {
        closest = group_lb[g - g0];
        first_group = g;
      }
    const auto visitGroup = [&](int g) {
      if (group_lb[g - g0] > limit()) return;
      const int l0 = g * Cost::GROUP, l1 = std::min(L, l0 + Cost::GROUP);
      double lb[Cost::GROUP] = {};
      scan.bounds(i, 0, l0, l1 - l0, lb);
      int first_leaf = l0;
      double nearest = inf;
      for (int l = l0; l < l1; ++l)
        if (lb[l - l0] < nearest) {
          nearest = lb[l - l0];
          first_leaf = l;
        }
      const auto visitLeaf = [&](int l) {
        if (lb[l - l0] > limit()) return;
        double block[Cost::LEAF];
        const int j0 = l * Cost::LEAF, count = std::min<int>(Cost::LEAF, cost.n2 - j0);
        cost.fill(i, j0, count, block);
        for (int k = 0; k < count; ++k) visit(j0 + k, block[k]);
      };
      visitLeaf(first_leaf);
      for (int l = l0; l < l1; ++l)
        if (l != first_leaf) visitLeaf(l);
    };
    visitGroup(first_group);
    for (int g = g0; g < g1; ++g)
      if (g != first_group) visitGroup(g);
  };
  visitSuper(first_super);
  for (int s = 0; s < S; ++s)
    if (s != first_super) visitSuper(s);
}

// The pairs (i, j) with c_ij - g_j <= limit, by blocks of targets. A block
// is skipped when a lower bound of c - g over its box exceeds the limit.
//
// Between two clouds apart, g follows the displacement: over a box its
// largest value says little, and neither does the smallest cost. With
// p = 2 the slope w of g moves to the source,
//
//   |x - y|^2 - g(y) = |x + w/2 - y|^2 - <w, x> - |w|^2/4 - (g(y) - <w, y>),
//
// for any w: the balanced solver moves each cloud to its centre of mass
// for this, which a partial transport cannot do, since the translation
// would price every atom that takes part. Here only the bounds move,
// and the costs that are compared stay the ones of the given points.
// The targets at the largest g take no part and keep the plain bound: a
// box is skipped by the larger of the two.
template <int D>
struct MatrixScan<PartialCloudCost<D>> {
  static constexpr bool pruning = true;
  using Cost = PartialCloudCost<D>;
  const Cost& cost;
  std::vector<double> leaf_g, group_g, super_g;  // largest g of each box
  // Largest g - <w, y> of each box, and the scale of its rounding.
  std::vector<double> leaf_t, group_t, super_t, leaf_e, group_e, super_e;
  double w[D] = {}, quarter = 0;
  bool tilted = false;

  MatrixScan(const Cost& c, int, const double* g)
      : cost(c), leaf_g(c.leaves(), 0.), group_g(c.groups(), 0.), super_g(c.supers(), 0.) {
    if (!g) return;
    const double inf = std::numeric_limits<double>::infinity();
    std::fill(leaf_g.begin(), leaf_g.end(), -inf);
    std::fill(group_g.begin(), group_g.end(), -inf);
    std::fill(super_g.begin(), super_g.end(), -inf);
    for (int j = 0; j < c.n2; ++j) {
      // A NaN potential must not hide its column.
      const double v = g[j] == g[j] ? g[j] : inf;
      const int group = j / (Cost::LEAF * Cost::GROUP);
      leaf_g[j / Cost::LEAF] = std::max(leaf_g[j / Cost::LEAF], v);
      group_g[group] = std::max(group_g[group], v);
      super_g[group / Cost::SUPER] = std::max(super_g[group / Cost::SUPER], v);
    }
    if (c.p != 2 || !slope(g)) return;
    tilted = true;
    leaf_t.assign(c.leaves(), -inf);
    group_t.assign(c.groups(), -inf);
    super_t.assign(c.supers(), -inf);
    leaf_e.assign(c.leaves(), 0.);
    group_e.assign(c.groups(), 0.);
    super_e.assign(c.supers(), 0.);
    for (int j = 0; j < c.n2; ++j) {
      const double v = g[j] == g[j] ? g[j] : inf;
      double moved = v, size = std::abs(v);
      for (int d = 0; d < D; ++d) {
        const double term = w[d] * c.y[(std::size_t)j * D + d];
        moved -= term;
        size += std::abs(term);
      }
      if (!(size < inf)) moved = size = inf;
      const int leaf = j / Cost::LEAF, group = leaf / Cost::GROUP, super = group / Cost::SUPER;
      leaf_t[leaf] = std::max(leaf_t[leaf], moved);
      group_t[group] = std::max(group_t[group], moved);
      super_t[super] = std::max(super_t[super], moved);
      leaf_e[leaf] = std::max(leaf_e[leaf], size);
      group_e[group] = std::max(group_e[group], size);
      super_e[super] = std::max(super_e[super], size);
    }
  }

  // The least squares slope of g over the targets below its largest
  // value. False when it explains too little of g to pay for a second
  // bound per box.
  bool slope(const double* g) {
    const int m = cost.n2;
    double top = -std::numeric_limits<double>::infinity();
    for (int j = 0; j < m; ++j)
      if (std::isfinite(g[j])) top = std::max(top, g[j]);
    long double count = 0, mean_g = 0, mean_y[D] = {};
    for (int j = 0; j < m; ++j) {
      if (!(g[j] < top)) continue;
      ++count;
      mean_g += g[j];
      for (int d = 0; d < D; ++d) mean_y[d] += cost.y[(std::size_t)j * D + d];
    }
    if (count < 4 * (D + 1)) return false;
    mean_g /= count;
    for (int d = 0; d < D; ++d) mean_y[d] /= count;
    long double a[D][D + 1] = {}, total = 0;
    for (int j = 0; j < m; ++j) {
      if (!(g[j] < top)) continue;
      long double dy[D];
      const long double dg = g[j] - mean_g;
      for (int d = 0; d < D; ++d) dy[d] = cost.y[(std::size_t)j * D + d] - mean_y[d];
      for (int d = 0; d < D; ++d) {
        for (int e = 0; e < D; ++e) a[d][e] += dy[d] * dy[e];
        a[d][D] += dy[d] * dg;
      }
      total += dg * dg;
    }
    long double moment[D], solution[D];
    for (int d = 0; d < D; ++d) moment[d] = a[d][D];
    for (int d = 0; d < D; ++d) {
      int pivot = d;
      for (int e = d + 1; e < D; ++e)
        if (std::abs(a[e][d]) > std::abs(a[pivot][d])) pivot = e;
      if (!(std::abs(a[pivot][d]) > 0)) return false;
      std::swap(a[d], a[pivot]);
      for (int e = d + 1; e < D; ++e) {
        const long double factor = a[e][d] / a[d][d];
        for (int k = d; k <= D; ++k) a[e][k] -= factor * a[d][k];
      }
    }
    for (int d = D - 1; d >= 0; --d) {
      long double value = a[d][D];
      for (int e = d + 1; e < D; ++e) value -= a[d][e] * solution[e];
      solution[d] = value / a[d][d];
    }
    long double explained = 0;
    quarter = 0;
    for (int d = 0; d < D; ++d) {
      w[d] = (double)solution[d];
      if (!std::isfinite(w[d])) return false;
      explained += solution[d] * moment[d];
      quarter += w[d] * w[d] / 4;
    }
    return std::isfinite(quarter) && explained > total / 2;
  }

  // Lower bounds of c - g over the boxes first to first + count of a level
  // (0 the leaves, 1 the groups, 2 the supers), from the source i. Rounded
  // down: a skipped block has c - g > limit exactly.
  void bounds(int i, int level, int first, int count, double* out) const {
    const double inf = std::numeric_limits<double>::infinity();
    const double eps = std::numeric_limits<double>::epsilon();
    const double* xi = cost.x + (std::size_t)i * D;
    // The source moved by half the slope, and -<w, x> - |w|^2/4.
    double moved[D] = {}, constant = -quarter, size = quarter;
    if (tilted)
      for (int d = 0; d < D; ++d) {
        moved[d] = xi[d] + w[d] / 2;
        constant -= w[d] * xi[d];
        size += std::abs(w[d] * xi[d]);
      }
    const double* lo = (level == 2 ? cost.super_lo : level == 1 ? cost.group_lo : cost.leaf_lo).data();
    const double* hi = (level == 2 ? cost.super_hi : level == 1 ? cost.group_hi : cost.leaf_hi).data();
    const double* g = (level == 2 ? super_g : level == 1 ? group_g : leaf_g).data();
    const double* t = (level == 2 ? super_t : level == 1 ? group_t : leaf_t).data();
    const double* e = (level == 2 ? super_e : level == 1 ? group_e : leaf_e).data();
    for (int k = 0; k < count; ++k) {
      const std::size_t box = (std::size_t)(first + k);
      const double* low = lo + box * D;
      const double* high = hi + box * D;
      const double lb = cost.lower(xi, low, high);
      double value = (lb - g[box]) - 4 * eps * (lb + std::abs(g[box]));
      if (tilted && e[box] < inf) {
        // The rounding of the moved source counts with the gap it enters.
        double square = 0, slip = 0;
        for (int d = 0; d < D; ++d) {
          const double gap = std::max(0., std::max(low[d] - moved[d], moved[d] - high[d]));
          square += gap * gap;
          slip += gap * std::abs(moved[d]);
        }
        const double other = ((square + constant) - t[box]) - 8 * (D + 4) * eps * (square + slip + size + e[box]);
        if (other > value) value = other;
      }
      out[k] = value;
    }
  }

  template <class Limit, class Visit>
  void row(int i, const Limit& limit, const Visit& visit) const {
    partialCloudRow(*this, i, limit, visit);
  }
};

// The costs of the clouds of any dimension behind one type. The matrix
// simplex is compiled once per type of costs: with the dimension in the
// type, each of its variants came once per dimension, for a code that
// only differs by the two kernels below. Those stay compiled per
// dimension, and are reached by a pointer once per block of targets.
struct PartialCloud {
  enum { LEAF = 64, GROUP = 32, SUPER = 32 };
  int n1, n2;
  double bound;
  const void* typed;  // the PartialCloudCost<D>, which outlives this view
  void (*fill_)(const void*, int, int, int, double*);
  std::shared_ptr<const void> (*scan_)(const void*, int, const double*);
  void (*bounds_)(const void*, int, int, int, int, double*);

  template <int D>
  explicit PartialCloud(const PartialCloudCost<D>& c)
      : n1(c.n1),
        n2(c.n2),
        bound(c.bound),
        typed(&c),
        fill_([](const void* cloud, int i, int j, int count, double* out) {
          static_cast<const PartialCloudCost<D>*>(cloud)->fill(i, j, count, out);
        }),
        scan_([](const void* cloud, int m, const double* g) -> std::shared_ptr<const void> {
          return std::make_shared<const MatrixScan<PartialCloudCost<D>>>(
              *static_cast<const PartialCloudCost<D>*>(cloud), m, g);
        }),
        bounds_([](const void* scan, int i, int level, int first, int count, double* out) {
          static_cast<const MatrixScan<PartialCloudCost<D>>*>(scan)->bounds(i, level, first, count, out);
        }) {
    static_assert((int)LEAF == (int)PartialCloudCost<D>::LEAF && (int)GROUP == (int)PartialCloudCost<D>::GROUP &&
                      (int)SUPER == (int)PartialCloudCost<D>::SUPER,
                  "the two block sizes must agree");
  }

  int leaves() const { return (n2 + LEAF - 1) / LEAF; }
  int groups() const { return (leaves() + GROUP - 1) / GROUP; }
  int supers() const { return (groups() + SUPER - 1) / SUPER; }
  double maxCost() const { return bound; }
  void fill(int i, int j, int count, double* out) const { fill_(typed, i, j, count, out); }
  double cost(int i, int j) const {
    double value;
    fill(i, j, 1, &value);
    return value;
  }
  const double* rowCostsRange(int i, int j, int end, double* out) const {
    fill(i, j, end - j, out);
    return out;
  }
};

template <>
struct MatrixScan<PartialCloud> {
  static constexpr bool pruning = true;
  using Cost = PartialCloud;
  const Cost& cost;
  std::shared_ptr<const void> typed;  // the scan of the dimension

  MatrixScan(const Cost& c, int m, const double* g) : cost(c), typed(c.scan_(c.typed, m, g)) {}

  void bounds(int i, int level, int first, int count, double* out) const {
    cost.bounds_(typed.get(), i, level, first, count, out);
  }
  template <class Limit, class Visit>
  void row(int i, const Limit& limit, const Visit& visit) const {
    partialCloudRow(*this, i, limit, visit);
  }
};

// Block-pruned pricing of the real arcs.
template <int D, class H>
Pricer makePartialCloudPricer(const double* x, int n, const double* y, int m, H h) {
  const auto radial = std::make_shared<RadialCost<D, H>>(x, n, y, m, h);
  const Pricer real = makeCpuPricer(*radial);
  return [radial, real](const PricingInput& in, std::vector<Candidate>& out) { real(in, out); };
}

template <int D>
Pricer partialCloudPricer(const double* x, int n, const double* y, int m, double p) {
  if (p == 2) return makePartialCloudPricer<D, Squared>(x, n, y, m, Squared{});
  if (p == 1) return makePartialCloudPricer<D, Distance>(x, n, y, m, Distance{});
  return makePartialCloudPricer<D, Power>(x, n, y, m, Power{p});
}

// The box bound of the costs replaces a pass over every pair when no cost
// can overflow, and no positive distance can underflow to a zero price.
// Returns a negative value otherwise: the caller then validates each pair.
template <int D>
double partialCloudBound(const double* x, std::size_t n, const double* y, std::size_t m, double p, int nodes) {
  const double inf = std::numeric_limits<double>::infinity();
  double extent[D], least = inf;
  const double zero[D] = {};
  for (int d = 0; d < D; ++d) {
    double lo = inf, hi = -inf;
    for (int side = 0; side != 2; ++side) {
      const double* points = side ? y : x;
      const std::size_t count = side ? m : n;
      for (std::size_t k = 0; k < count; ++k) {
        const double v = points[k * D + d];
        lo = std::min(lo, v);
        hi = std::max(hi, v);
        if (v != 0) least = std::min(least, std::abs(v));
      }
    }
    extent[d] = hi - lo;
  }
  double square = 0;
  for (int d = 0; d < D; ++d) square += extent[d] * extent[d];
  const double bound = geometricCost<D>(extent, zero, p) * (1 + 64 * std::numeric_limits<double>::epsilon());
  if (!(4 * square <= std::numeric_limits<double>::max()) ||
      !(bound <= std::numeric_limits<double>::max() / (8.0 * nodes)))
    return -1;
  // Two distinct coordinates differ by at least 2^-53 times the smaller magnitude.
  if (least != inf && !(std::max(p, 2.) * (std::log2(least) - 53) >= -960)) return -1;
  return bound;
}

// Atoms that can ship mass: all of them without capacities.
inline std::size_t partialAtoms(const Cloud& cloud) {
  if (!cloud.masses) return cloud.size;
  return (std::size_t)std::count_if(cloud.masses, cloud.masses + cloud.size, [](double v) { return v != 0; });
}

// Potentials of atoms without capacity, which the solve left out. Lowers
// each value until value + other_j + h <= cost exactly for every atom of
// the other side: the largest such value below its entry. The costs are
// symmetric, so either side can stand for the rows. A value at most zero
// against potentials at most zero only reads the pairs cheaper than h.
template <int D>
void partialEmptyPotentials(const double* points, int count, const double* others, int m, const double* other, double h,
                            double p, double bound, std::vector<double>& values) {
  if (!count || !m) return;
  const double inf = std::numeric_limits<double>::infinity();
  const PartialCloudCost<D> cost(points, count, others, m, p, bound);
  const MatrixScan<PartialCloudCost<D>> scan(cost, m, other);
  DEBLAIS_OMP(parallel for schedule(dynamic, 64) num_threads(passThreads(count)))
  for (int i = 0; i < count; ++i) {
    double value = values[i];
    const auto reach = [&] { return std::nextafter((long double)value + h, (long double)inf); };
    long double limit = reach();
    scan.row(
        i, [&] { return limit; },
        [&](int j, double price) {
          if (value <= 0 && other[j] <= 0 && price >= h) return;
          const auto slack = [&](double v) {
            MatrixSum sum(price);
            sum.add(-v);
            sum.add(-other[j]);
            sum.add(-h);
            return matrixSign(sum);
          };
          if (slack(value) >= 0) return;
          // From the exact difference: rounded term by term, a price far below the two potentials
          // leaves a value whose error is many times its own spacing, and as many steps down.
          MatrixSum exact(price);
          exact.add(-other[j]);
          exact.add(-h);
          double lower = (double)exact.value();
          if (!std::isfinite(lower)) throw std::overflow_error("deblais: partial potential exceeds the numeric range");
          while (slack(lower) < 0) lower = std::nextafter(lower, -inf);
          value = lower;
          limit = reach();
        });
    values[i] = value;
  }
}

template <int D>
Plan solvePartialGeometric(const Cloud& source, const Cloud& target, const Options& options,
                           const std::atomic<bool>* stop = nullptr) {
  if (!(options.p > 0) || !std::isfinite(options.p))
    throw std::invalid_argument("deblais: the exponent p of the cost must be positive and finite");
  if (options.method == Method::line && (D != 1 || options.p < 1))
    throw std::invalid_argument("deblais: Method::line needs dimension 1 and p >= 1");
  checkPoints(source, D, "source");
  checkPoints(target, D, "target");
  // A penalty per side, see SidedPenalty: the dearer side becomes the
  // targets, which the symmetric cost allows.
  const bool sided = sidedPenalties(options.unbalanced, options.unbalanced_target);
  SidedPenalty side;
  if (sided) side = sidedPenalty(*options.unbalanced, *options.unbalanced_target);
  if (sided && !side.columns) {
    Options transposed = options;
    std::swap(transposed.unbalanced, transposed.unbalanced_target);
    Plan plan = solvePartialGeometric<D>(target, source, transposed, stop);
    std::swap(plan.potential_source, plan.potential_target);
    std::vector<std::size_t> order(plan.size());
    std::iota(order.begin(), order.end(), (std::size_t)0);
    std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
      return std::pair{plan.target[i], plan.source[i]} < std::pair{plan.target[j], plan.source[j]};
    });
    const auto rows = plan.target, cols = plan.source;
    const auto mass = plan.mass;
    for (std::size_t k = 0; k < order.size(); ++k) {
      plan.source[k] = rows[order[k]];
      plan.target[k] = cols[order[k]];
      plan.mass[k] = mass[order[k]];
    }
    return plan;
  }
  const auto t0 = Clock::now();
  auto si = partialOrder<D>(source), tj = partialOrder<D>(target);
  // An atom without capacity ships nothing, yet it would enter the simplex
  // as one more degenerate node. Such atoms leave the problem, and their
  // potentials are completed from the others at the end. Extreme scales
  // keep them: every pair is then validated as it is given.
  std::vector<int> empty_sources, empty_targets;
  if (partialAtoms(source) && partialAtoms(target) &&
      partialCloudBound<D>(
          source.points, source.size, target.points, target.size, options.p,
          (int)std::min<std::size_t>(source.size + target.size + 2, std::numeric_limits<int>::max())) >= 0) {
    const auto drop = [](const Cloud& cloud, std::vector<int>& order, std::vector<int>& dropped) {
      if (!cloud.masses) return;
      const auto kept = std::stable_partition(order.begin(), order.end(), [&](int i) { return cloud.masses[i] != 0; });
      dropped.assign(kept, order.end());
      order.erase(kept, order.end());
    };
    drop(source, si, empty_sources);
    drop(target, tj, empty_targets);
  }
  const std::size_t kept_sources = si.size(), kept_targets = tj.size();
  std::vector<double> x(kept_sources * D), y(kept_targets * D), a, b;
  if (source.masses) a.resize(kept_sources);
  if (target.masses) b.resize(kept_targets);
  for (std::size_t i = 0; i < kept_sources; ++i) {
    for (int d = 0; d < D; ++d) x[i * D + d] = source.points[(std::size_t)si[i] * D + d];
    if (source.masses) a[i] = source.masses[si[i]];
  }
  for (std::size_t j = 0; j < kept_targets; ++j) {
    for (int d = 0; d < D; ++d) y[j * D + d] = target.points[(std::size_t)tj[j] * D + d];
    if (target.masses) b[j] = target.masses[tj[j]];
  }
  const int n = (int)kept_sources, m = (int)kept_targets;
  const double* masses_a = source.masses ? a.data() : nullptr;
  const double* masses_b = target.masses ? b.data() : nullptr;
  const double bound = partialCloudBound<D>(x.data(), kept_sources, y.data(), kept_targets, options.p, n + m + 2);
  const auto gather = [](const Cloud& cloud, const std::vector<int>& index) {
    std::vector<double> points(index.size() * D);
    for (std::size_t k = 0; k < index.size(); ++k)
      for (int d = 0; d < D; ++d) points[k * D + d] = cloud.points[(std::size_t)index[k] * D + d];
    return points;
  };
  const auto xe = gather(source, empty_sources), ye = gather(target, empty_targets);
  const int ne = (int)empty_sources.size(), me = (int)empty_targets.size();
  // A penalty per side: the least cost from each target to a source, the
  // ones without mass included, since they may create mass. Their
  // numbers follow the ones of the others.
  std::vector<double> nearest_empty(sided ? me : 0, std::numeric_limits<double>::infinity());
  if (sided) {
    const auto nearest = [&](const std::vector<double>& points, int count, const std::vector<double>& others, int total,
                             int first, std::vector<double>& least, std::vector<int>* who) {
      if (!count || !total) return;
      std::optional<PartialCloudCost<D>> cost;
      std::optional<MatrixScan<PartialCloudCost<D>>> scan;
      if (bound >= 0) {
        cost.emplace(points.data(), count, others.data(), total, options.p, bound);
        scan.emplace(*cost, total, nullptr);
      }
      DEBLAIS_OMP(parallel for schedule(dynamic, 64) num_threads(passThreads(count)))
      for (int i = 0; i < count; ++i) {
        double best = least[i];
        int at = -1;
        const auto visit = [&](int j, double price) {
          if (price < best) {
            best = price;
            at = first + j;
          }
        };
        if (scan)
          scan->row(
              i, [&] { return best; }, visit);
        else
          for (int j = 0; j < total; ++j)
            visit(j, partialDistance<D>(points.data() + (std::size_t)i * D, others.data() + (std::size_t)j * D,
                                        options.p));
        least[i] = best;
        if (who && at >= 0) (*who)[i] = at;
      }
    };
    side.nearest.assign(m, std::numeric_limits<double>::infinity());
    side.who.assign(m, 0);
    nearest(y, m, x, n, 0, side.nearest, &side.who);
    nearest(y, m, xe, ne, n, side.nearest, &side.who);
    nearest(ye, me, x, n, 0, nearest_empty, nullptr);
    nearest(ye, me, xe, ne, n, nearest_empty, nullptr);
    sidedOffsets(side, masses_b);
    si.insert(si.end(), empty_sources.begin(), empty_sources.end());
  }
  const double* offsets = sided ? side.offset.data() : nullptr;
  const auto price = [&x, &y, offsets, p = options.p](int i, int j) {
    const double value = partialDistance<D>(x.data() + (std::size_t)i * D, y.data() + (std::size_t)j * D, p);
    return offsets ? loweredCost(value, offsets[j]) : value;
  };
  const double ordering_seconds = seconds(t0);
  MatrixOptions common;
  common.flows = options.flows;
  common.threads = options.threads;
  common.potentials = options.potentials;
  common.mass_tolerance = options.mass_tolerance;
  common.transported_mass = options.transported_mass;
  common.pool = options.pool;
  common.helpers = options.helpers;
  common.mass_sum_epsilon = options.mass_sum_epsilon;
  common.unbalanced = options.unbalanced;  // the two penalties are handled here, by the lowered costs
  const std::function<void(int, int, int, double*)> fill = [&](int i, int j, int count, double* out) {
    for (int k = 0; k < count; ++k) out[k] = price(i, j + k);
  };
  PartialStrategy strategy;
  strategy.stop = stop;
  std::vector<double> left;
  if (sided) strategy.left = &left;
  if (options.method == Method::line)
    strategy.pricer = makePartialLinePricer((int)kept_sources, (int)kept_targets, price);
  if (options.method == Method::multiscale || options.method == Method::decomposition) {
    PartialLevelSolver levels;
    if (bound >= 0)
      levels = [&](const PartialLevel& level, const MatrixStart& seed, const SimplexOptions& so,
                   std::vector<PlanArc>& arcs, std::vector<double>* duals) {
        const int rows = level.rows(), cols = level.cols();
        const PartialCloudCost<D> cloud(level.x.data(), rows, level.y.data(), cols, level.p, level.bound);
        const PartialCloud cost(cloud);
        const Pricer real = partialCloudPricer<D>(level.x.data(), rows, level.y.data(), cols, level.p);
        return partialSplitFlows(
            cost, rows, cols, level.bound, real, level.a.data(), level.b.data(), seed, so,
            [&](int i, int j, double mass) {
              arcs.push_back({i, j, mass});
            },
            duals, level.priced, level.mutual);
      };
    strategy.initialize = [&, levels](const std::vector<double>& supply, const std::vector<double>& demand, double cap,
                                      MatrixStart& start, Stats& stats) {
      PartialLevel level{D,
                         options.p,
                         cap,
                         &partialDistance<D>,
                         x,
                         y,
                         supply,
                         demand,
                         options.unbalanced.has_value(),
                         options.unbalanced ? -2 * *options.unbalanced : 0.};
      partialMultiscaleStart(level, options, stats, start, levels);
    };
  }
  Plan plan;
  if (bound >= 0) {
    const auto start = Clock::now();
    checkMatrixShape(n, m);
    const PartialCloudCost<D> cloud(x.data(), n, y.data(), m, options.p, bound);
    const PartialCloud cost(cloud);
    if (!strategy.pricer) {
      strategy.pricer = partialCloudPricer<D>(x.data(), n, y.data(), m, options.p);
      if (sided) strategy.pricer = offsetPricer(strategy.pricer, n, m, nullptr, offsets);
    }
    if (sided) {
      const OffsetCost<PartialCloud> lowered{cost,      nullptr, offsets, side.anySplit() ? side.split.data() : nullptr,
                                             side.high, side.low};
      plan = matrixPlan(n, m, lowered, Pricer{}, masses_a, masses_b, common, start, &strategy);
    } else {
      plan = matrixPlan(n, m, cost, Pricer{}, masses_a, masses_b, common, start, &strategy);
    }
  } else {
    // Extreme scales: every pair is validated, priced and checked.
    plan = solveCostRows(n, m, fill, masses_a, masses_b, common, &strategy);
  }
  if (sided) completeSided(plan, side, left, n, m);
  plan.p = options.p;
  plan.method = options.method;
  plan.stats.seconds_start += ordering_seconds;
  for (auto& i : plan.source) i = si[i];
  for (auto& j : plan.target) j = tj[j];
  std::vector<std::size_t> order(plan.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
    return std::pair{plan.source[i], plan.target[i]} < std::pair{plan.source[j], plan.target[j]};
  });
  auto rows = plan.source, cols = plan.target;
  auto mass = plan.mass, f = plan.potential_source, g = plan.potential_target;
  for (std::size_t k = 0; k < order.size(); ++k) {
    plan.source[k] = rows[order[k]];
    plan.target[k] = cols[order[k]];
    plan.mass[k] = mass[order[k]];
  }
  if (f.empty() && g.empty()) return plan;
  plan.potential_source.assign(source.size, 0.);
  plan.potential_target.assign(target.size, 0.);
  for (std::size_t i = 0; i < f.size(); ++i) plan.potential_source[si[i]] = f[i];
  for (std::size_t j = 0; j < g.size(); ++j) plan.potential_target[tj[j]] = g[j];
  if (empty_sources.empty() && empty_targets.empty()) return plan;
  // The empty targets first, against the sources of the plan. Then the
  // empty sources against every target, the empty ones included.
  // Penalized potentials satisfy phi_i + psi_j <= C_ij and are at most the penalty.
  const double h = options.unbalanced ? 0 : *plan.potential_mass, top = options.unbalanced ? *options.unbalanced : 0;
  std::vector<double> fe(ne, top), ge(me, top);
  // With a penalty per side, the targets pay more: theirs, or the
  // creation of the unit on the nearest source.
  if (sided)
    for (int k = 0; k < me; ++k)
      ge[k] = std::min(directedSum(side.low, side.gap, false), directedSum(side.low, nearest_empty[k], false));
  partialEmptyPotentials<D>(ye.data(), me, x.data(), n, f.data(), h, options.p, bound, ge);
  partialEmptyPotentials<D>(xe.data(), ne, y.data(), m, g.data(), h, options.p, bound, fe);
  partialEmptyPotentials<D>(xe.data(), ne, ye.data(), me, ge.data(), h, options.p, bound, fe);
  for (int k = 0; k < ne; ++k) plan.potential_source[empty_sources[k]] = fe[k];
  for (int k = 0; k < me; ++k) plan.potential_target[empty_targets[k]] = ge[k];
  return plan;
}

}  // namespace deblais::detail

#endif
