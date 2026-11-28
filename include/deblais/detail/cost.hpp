// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Cost policy of the solvers: a power of the Euclidean distance between two
// point clouds of dimension D, |x - y|^p, computed on the fly from the
// coordinates as h(|x - y|^2). Nothing is stored per arc, so the memory of a
// solve is linear in the number of points.
#ifndef DEBLAIS_DETAIL_COST_HPP
#define DEBLAIS_DETAIL_COST_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "parallel.hpp"

namespace deblais::detail {

  // Transforms h of the squared distance: the cost is h(|x - y|^2) = |x - y|^p.
  // Each one is increasing, so a lower bound of the squared distance gives a
  // lower bound of the cost. Squared (p = 2) alone keeps the float32 filter
  // of the pricing, and the translation of each cloud to its centre of mass.

  /// p = 2: the squared Euclidean distance.
  struct Squared {
    static constexpr bool squared = true;
    static Squared of(double) { return {}; }
    double operator()(double s) const { return s; }
  };
  /// p = 1: the Euclidean distance.
  struct Distance {
    static constexpr bool squared = false;
    static Distance of(double) { return {}; }
    double operator()(double s) const { return std::sqrt(s); }
  };
  /// Any other p > 0.
  struct Power {
    static constexpr bool squared = false;
    double half_p = 1;
    static Power of(double p) { return {p / 2}; }
    double operator()(double s) const { return std::pow(s, half_p); }
  };

  /// |x - y|^p for any p > 0, without the fast paths (summaries, potentials of the points of zero mass).
  inline double powerOfSquared(double s, double p) { return p == 2 ? s : p == 1 ? std::sqrt(s) : std::pow(s, p / 2); }

  template <int D, typename H = Squared>
  struct RadialCost {
    int n1, n2;
    std::vector<double> xs[D], ys[D];  // structure of arrays, one per axis
    H h;

    /// x: n1 points, y: n2 points, both interleaved (x0 y0 x1 y1 ... in 2D)
    RadialCost(const double* x, int n1_, const double* y, int n2_, H h_ = H()) : n1(n1_), n2(n2_), h(h_) {
      for (int d = 0; d < D; ++d) {
        xs[d].resize(n1);
        ys[d].resize(n2);
        for (int i = 0; i < n1; ++i) xs[d][i] = x[(std::size_t)i * D + d];
        for (int j = 0; j < n2; ++j) ys[d][j] = y[(std::size_t)j * D + d];
      }
    }

    double cost(int i, int j) const {
      double s = 0;
      for (int d = 0; d < D; ++d) {
        const double t = xs[d][i] - ys[d][j];
        s += t * t;
      }
      return h(s);
    }

    /// Upper bound of the cost of any arc (from the bounding boxes)
    double maxCost() const {
      double s = 0;
      for (int d = 0; d < D; ++d) {
        const auto [xmin, xmax] = std::minmax_element(xs[d].begin(), xs[d].end());
        const auto [ymin, ymax] = std::minmax_element(ys[d].begin(), ys[d].end());
        const double t = std::max(std::abs(*xmax - *ymin), std::abs(*ymax - *xmin));
        s += t * t;
      }
      return h(s);
    }

    /// Exact costs of the arcs (i, j0 .. j1 - 1), written to buf[0 .. j1 - j0 - 1]
    const double* rowCostsRange(int i, int j0, int j1, double* buf) const {
      double xi[D];
      const double* yp[D];
      for (int d = 0; d < D; ++d) {
        xi[d] = xs[d][i];
        yp[d] = ys[d].data() + j0;
      }
      const int len = j1 - j0;
      DEBLAIS_OMP(simd)
      for (int j = 0; j < len; ++j) {
        double s = 0;
        for (int d = 0; d < D; ++d) {
          const double t = xi[d] - yp[d][j];
          s += t * t;
        }
        buf[j] = h(s);
      }
      return buf;
    }
  };

  /// The squared Euclidean cost (p = 2).
  template <int D>
  using SqEuclideanCost = RadialCost<D, Squared>;

}  // namespace deblais::detail

#endif
