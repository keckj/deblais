// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Ordering of a point cloud along a Hilbert curve, in any dimension.
//
// The solvers rely on it twice: consecutive points are close in space, so
// that the clusters of the multiscale start are compact, and so that the
// blocks of consecutive targets of the pricing have small bounding boxes,
// which is what lets a pricing pass skip most of the n1 * n2 arcs.
#ifndef DEBLAIS_DETAIL_CURVE_HPP
#define DEBLAIS_DETAIL_CURVE_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "parallel.hpp"

namespace deblais::detail {

  /// Grid coordinates (bits bits per axis) to the transposed Hilbert index, in
  /// place. J. Skilling, "Programming the Hilbert curve", AIP Conference
  /// Proceedings 707 (2004).
  inline void axesToTranspose(std::uint32_t* X, int bits, int dim) {
    const std::uint32_t M = 1u << (bits - 1);
    for (std::uint32_t Q = M; Q > 1; Q >>= 1) {
      const std::uint32_t P = Q - 1;
      for (int i = 0; i < dim; ++i) {
        if (X[i] & Q) {
          X[0] ^= P;
        } else {
          const std::uint32_t t = (X[0] ^ X[i]) & P;
          X[0] ^= t;
          X[i] ^= t;
        }
      }
    }
    for (int i = 1; i < dim; ++i) X[i] ^= X[i - 1];
    std::uint32_t t = 0;
    for (std::uint32_t Q = M; Q > 1; Q >>= 1)
      if (X[dim - 1] & Q) t ^= Q - 1;
    for (int i = 0; i < dim; ++i) X[i] ^= t;
  }

  /// Bits per axis of the keys: 63 bits in total, at most 21 per axis.
  constexpr int curveBits(int dim) { return 63 / dim < 21 ? 63 / dim : 21; }

  /// Position along the Hilbert curve of the point p of the box of corner lo
  /// and of side 1 / inv_side.
  template <int D>
  std::uint64_t hilbertKey(const double* p, const double* lo, double inv_side) {
    const int bits = curveBits(D);
    const double cells = (double)(1u << bits);
    std::uint32_t X[D];
    for (int d = 0; d < D; ++d) {
      const double f = (p[d] - lo[d]) * inv_side * cells;
      X[d] = f <= 0 ? 0u : f >= cells - 1 ? (1u << bits) - 1 : (std::uint32_t)f;
    }
    if (D > 1 && bits > 1) axesToTranspose(X, bits, D);
    std::uint64_t key = 0;
    for (int bit = bits - 1; bit >= 0; --bit)
      for (int d = 0; d < D; ++d) key = (key << 1) | ((X[d] >> bit) & 1u);
    return key;
  }

  /// order[k]: index of the k-th point of the cloud along the Hilbert curve of
  /// the box (lo, side). Ties are broken by the index: the order is unique.
  template <int D>
  void hilbertOrder(const double* pts, int n, const double* lo, double side, std::vector<int>& order) {
    std::vector<std::pair<std::uint64_t, int>> keys((std::size_t)n);
    const double inv_side = side > 0 ? 1.0 / side : 0.0;
    DEBLAIS_OMP(parallel for schedule(static) if (n >= 100000))
    for (int i = 0; i < n; ++i) keys[i] = {hilbertKey<D>(pts + (std::size_t)i * D, lo, inv_side), i};
    std::sort(keys.begin(), keys.end());
    order.resize((std::size_t)n);
    for (int i = 0; i < n; ++i) order[i] = keys[i].second;
  }

}  // namespace deblais::detail

#endif
