// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file grid.hpp
 * @brief Clouds that fill a rectilinear grid, and the separable c-transform
 *        of the squared Euclidean cost on them.
 *
 * On a grid the cost is a sum over the axes, so
 * @f$\min_j |x - y_j|^2 + h_j@f$ for all the cells x is computed one axis
 * after the other, each line by the lower envelope of parabolas of the same
 * curvature (Felzenszwalb and Huttenlocher): O(D V) for V cells, instead of
 * one pass over all the targets per cell.
 */
#ifndef DEBLAIS_DETAIL_GRID_HPP
#define DEBLAIS_DETAIL_GRID_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include "../plan.hpp"
#include "parallel.hpp"
#include "pricing.hpp"

namespace deblais {
  namespace detail {

    /// A cloud whose points are exactly the cells of a rectilinear grid: the
    /// product of D sorted coordinate vectors, each cell once, in any order.
    /// Cell flat index: sum of idx[d] * stride[d], axis 0 fastest.
    template <int D>
    struct Lattice {
      std::vector<double> axis[D];
      std::size_t stride[D + 1] = {};
      std::vector<std::int64_t> point;  ///< point of each cell, -1 for an empty cell
      std::vector<std::int64_t> cell;   ///< cell of each point
      std::size_t volume() const { return stride[D]; }
    };

    /// The grid of the n points coord(i, d), if they lie on one of at most
    /// fill * n cells, each point on its own cell (fill = 1: the points fill
    /// the grid).
    template <int D, typename Coord>
    std::optional<Lattice<D>> findLattice(std::size_t n, const Coord& coord, double fill) {
      if (n == 0) return std::nullopt;
      // Quick rejection of the scattered clouds: on a grid, among a few
      // thousand consecutive points, some axis repeats its coordinates.
      {
        const std::size_t k = std::min<std::size_t>(n, 4096);
        bool repeats = D == 1;
        std::vector<double> a(k);
        for (int d = 0; d < D && !repeats; ++d) {
          for (std::size_t i = 0; i < k; ++i) a[i] = coord(i, d);
          std::sort(a.begin(), a.end());
          repeats = (std::size_t)(std::unique(a.begin(), a.end()) - a.begin()) * 2 <= k;
        }
        if (!repeats && k >= 64) return std::nullopt;
      }
      Lattice<D> L;
      L.stride[0] = 1;
      for (int d = 0; d < D; ++d) {
        std::vector<double>& a = L.axis[d];
        a.resize(n);
        for (std::size_t i = 0; i < n; ++i) a[i] = coord(i, d);
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
        if ((double)L.stride[d] * (double)a.size() > fill * (double)n) return std::nullopt;
        L.stride[d + 1] = L.stride[d] * a.size();
      }
      L.point.assign(L.volume(), -1);
      L.cell.resize(n);
      DEBLAIS_OMP(parallel for schedule(static) if (n >= 100000))
      for (long long i = 0; i < (long long)n; ++i) {
        std::size_t c = 0;
        for (int d = 0; d < D; ++d) {
          const auto it = std::lower_bound(L.axis[d].begin(), L.axis[d].end(), coord((std::size_t)i, d));
          c += (std::size_t)(it - L.axis[d].begin()) * L.stride[d];
        }
        L.cell[i] = (std::int64_t)c;
      }
      // Invert the map while checking uniqueness: different points can
      // occupy the same rounded coordinate, including on an affine grid.
      for (std::size_t i = 0; i < n; ++i) {
        auto& point = L.point[L.cell[i]];
        if (point >= 0) return std::nullopt;
        point = (std::int64_t)i;
      }
      return L;
    }

    /// The grid filled by the points of c, if they fill one.
    template <int D>
    std::optional<Lattice<D>> findLattice(const Cloud& c) {
      if (!c.points) return std::nullopt;
      return findLattice<D>(c.size, [&](std::size_t i, int d) { return c.points[i * D + d]; }, 1.0);
    }

    /// Lower envelope on one line: out[q] = min_r (x_q - c_r)^2 + h[r * hs],
    /// with arg[q] = the minimising r (-1 when every h is infinite). c and x
    /// sorted increasing. z[k] is the start of parabola v[k] relative to its centre.
    inline void envelope1(const double* c, const double* h, std::size_t hs, std::size_t nc, const double* x,
                          std::size_t nx, double* out, std::size_t os, std::int64_t* arg, std::vector<int>& v,
                          std::vector<double>& z) {
      constexpr double inf = std::numeric_limits<double>::infinity();
      int k = -1;
      for (std::size_t r = 0; r < nc; ++r) {
        const double hr = h[r * hs];
        if (!(hr < inf)) continue;
        while (k >= 0) {
          const int p = v[k];
          // The crossing lies at the midpoint plus the height difference divided
          // by twice the spacing. Compare it relative to p, then store it relative
          // to r so a large common translation cannot round away the breakpoint.
          const double spacing = c[r] - c[p];
          const double shift = (hr - h[p * hs]) / (2 * spacing);
          if (shift + 0.5 * spacing > z[k]) {
            v[++k] = (int)r;
            z[k] = shift - 0.5 * spacing;
            break;
          }
          --k;
        }
        if (k < 0) {
          k = 0;
          v[0] = (int)r;
          z[0] = -inf;
        }
      }
      if (k < 0) {
        for (std::size_t q = 0; q < nx; ++q) out[q * os] = inf, arg[q] = -1;
        return;
      }
      int j = 0;
      for (std::size_t q = 0; q < nx; ++q) {
        while (j < k && z[j + 1] < x[q] - c[v[j + 1]]) ++j;
        const int r = v[j];
        const double e = x[q] - c[r];
        out[q * os] = e * e + h[r * hs];
        arg[q] = r;
      }
    }

    // A pass replaces one input extent by the corresponding output extent.
    // Contract first, then expand: no intermediate has more cells than the
    // larger endpoint grid, even for perpendicular strips. Keep axis order
    // within each group, including on equal-shaped grids.
    template <int D>
    std::array<int, D> transformAxisOrder(const Lattice<D>& input, const Lattice<D>& output) {
      std::array<int, D> order;
      int k = 0;
      for (bool contract : {true, false})
        for (int d = 0; d < D; ++d)
          if ((output.axis[d].size() < input.axis[d].size()) == contract) order[k++] = d;
      return order;
    }

    /// out[a] = min_b |x_a - y_b|^2 + h[b] over the cells a of A and b of B
    /// (h may be +inf), and arg[a] the minimising cell of B (-1 if none).
    /// The values are those of the envelopes: recompute the exact cost of
    /// the pair (a, arg[a]) where it matters.
    template <int D>
    void separableTransform(const Lattice<D>& B, const std::vector<double>& h, const Lattice<D>& A,
                            std::vector<double>& out, std::vector<std::int64_t>& arg) {
      // shape records the extents of the current tensor, in its original
      // storage order. Only the selected axis changes in each pass.
      std::size_t shape[D];
      for (int d = 0; d < D; ++d) shape[d] = B.axis[d].size();
      std::vector<double> cur = h, next;
      std::vector<std::int64_t> carg(cur.size()), narg;
      for (std::size_t k = 0; k < carg.size(); ++k) carg[k] = (std::int64_t)k;
      for (int d : transformAxisOrder(B, A)) {
        const std::size_t nb = B.axis[d].size(), na = A.axis[d].size();
        std::size_t lower = 1, upper = 1;
        for (int e = 0; e < d; ++e) lower *= shape[e];
        for (int e = d + 1; e < D; ++e) upper *= shape[e];
        next.assign(lower * na * upper, 0.0);
        narg.assign(next.size(), -1);
        const long long lines = (long long)(lower * upper);
        const double *cb = B.axis[d].data(), *xa = A.axis[d].data();
        DEBLAIS_OMP(parallel if (lines * (long long)(na + nb) >= 200000))
        {
          std::vector<int> v(nb);
          std::vector<double> z(nb);
          std::vector<std::int64_t> la(na);
          DEBLAIS_OMP(for schedule(static))
          for (long long L = 0; L < lines; ++L) {
            const std::size_t lo = (std::size_t)L % lower, up = (std::size_t)L / lower;
            const std::size_t in = lo + up * lower * nb, ou = lo + up * lower * na;
            envelope1(cb, cur.data() + in, lower, nb, xa, na, next.data() + ou, lower, la.data(), v, z);
            for (std::size_t q = 0; q < na; ++q)
              narg[ou + q * lower] = la[q] < 0 ? -1 : carg[in + (std::size_t)la[q] * lower];
          }
        }
        shape[d] = na;
        cur.swap(next);
        carg.swap(narg);
      }
      out.swap(cur);
      arg.swap(carg);
    }

    /// Pricer of the squared cost between two clouds on grids. The c-transform
    /// gives the smallest reduced cost of every row in O(D V): when no row
    /// holds a violated arc, the pass (the last one of a solve, which certifies
    /// the plan) returns nothing without a scan of the pairs. Else the pass is
    /// the one of base: its candidates near violation fill the pool of the
    /// simplex, which pricing the violated rows alone would starve.
    template <int D, typename Cost>
    class GridPricer {
    public:
      GridPricer(const Cost& cost, Lattice<D> A, Lattice<D> B, Pricer base)
          : cost_(cost), A_(std::move(A)), B_(std::move(B)), base_(std::move(base)) {
        for (int d = 0; d < D; ++d) {
          const double e = std::max(std::abs(A_.axis[d].back() - B_.axis[d].front()),
                                    std::abs(B_.axis[d].back() - A_.axis[d].front()));
          max_cost_ += e * e;
        }
      }

      void operator()(const PricingInput& in, std::vector<Candidate>& out) {
        ++passes_;
        if (!violated(in)) {
          ++skipped_;
          return;
        }
        base_(in, out);
      }

      /// Number of passes asked, and of the passes cleared by the transforms.
      long long passes() const { return passes_; }
      long long skipped() const { return skipped_; }

    private:
      // Whether a row may hold an arc of reduced cost below -in.strict_tol.
      bool violated(const PricingInput& in) {
        constexpr double inf = std::numeric_limits<double>::infinity();
        const int n1 = cost_.n1, n2 = cost_.n2;
        bool any1 = false;
        for (int i = 0; i < n1 && !any1; ++i) any1 = in.ku[i] != 0;
        long long live = 0;
        for (int k = 0; k < (any1 ? 2 : 1) && live == 0; ++k) {
          const double* v = k ? in.v1 : in.v0;
          h_.assign(B_.volume(), inf);
          double vmax = 0;
          for (int j = 0; j < n2; ++j) {
            h_[B_.cell[j]] = -v[j];
            vmax = std::max(vmax, std::abs(v[j]));
          }
          separableTransform<D>(B_, h_, A_, t_, arg_);
          // The reduced cost of the arc picked by the envelopes, exactly. It
          // exceeds the smallest one of the row by the rounding of the
          // envelopes at most (a few ulps per axis of the values involved).
          const double eps = std::numeric_limits<double>::epsilon(), base = 3.0 * D * eps * (max_cost_ + vmax);
          DEBLAIS_OMP(parallel for schedule(static) reduction(+ : live) if (n1 >= 100000))
          for (int i = 0; i < n1; ++i) {
            if ((in.ku[i] != 0) != (k == 1)) continue;
            const std::int64_t b = arg_[A_.cell[i]];
            if (b < 0) {
              ++live;
              continue;
            }
            const int j = (int)B_.point[b];
            double c = 0;
            for (int d = 0; d < D; ++d) {
              const double e = cost_.xs[d][i] - cost_.ys[d][j];
              c += e * e;
            }
            live += (c + in.u[i]) - v[j] < -in.strict_tol + base + 3.0 * D * eps * std::abs(in.u[i]);
          }
        }
        return live > 0;
      }

      const Cost& cost_;
      Lattice<D> A_, B_;
      Pricer base_;
      double max_cost_ = 0;
      std::vector<double> h_, t_;
      std::vector<std::int64_t> arg_;
      long long passes_ = 0, skipped_ = 0;
    };

    /// A GridPricer when both clouds of cost lie on grids of at most 4 cells
    /// per point, else nothing.
    template <int D, typename Cost>
    std::shared_ptr<GridPricer<D, Cost>> makeGridPricer(const Cost& cost, const Pricer& base) {
      if (D < 2) return nullptr;
      auto A = findLattice<D>((std::size_t)cost.n1, [&](std::size_t i, int d) { return cost.xs[d][i]; }, 4.0);
      if (!A) return nullptr;
      auto B = findLattice<D>((std::size_t)cost.n2, [&](std::size_t j, int d) { return cost.ys[d][j]; }, 4.0);
      if (!B) return nullptr;
      return std::make_shared<GridPricer<D, Cost>>(cost, std::move(*A), std::move(*B), base);
    }

  }  // namespace detail
}  // namespace deblais

#endif
