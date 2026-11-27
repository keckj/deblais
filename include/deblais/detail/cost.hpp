// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Cost policy of the solvers: squared Euclidean distance between two point
// clouds of dimension D, computed on the fly from the coordinates. Nothing is
// stored per arc, so the memory of a solve is linear in the number of points.
#ifndef DEBLAIS_DETAIL_COST_HPP
#define DEBLAIS_DETAIL_COST_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "parallel.hpp"

namespace deblais::detail {

  template <int D>
  struct SqEuclideanCost {
    int n1, n2;
    std::vector<double> xs[D], ys[D];  // structure of arrays, one per axis

    /// x: n1 points, y: n2 points, both interleaved (x0 y0 x1 y1 ... in 2D)
    SqEuclideanCost(const double* x, int n1_, const double* y, int n2_) : n1(n1_), n2(n2_) {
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
      return s;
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
      return s;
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
        buf[j] = s;
      }
      return buf;
    }
  };

}  // namespace deblais::detail

#endif
