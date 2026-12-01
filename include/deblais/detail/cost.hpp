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
#include <limits>
#include <type_traits>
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
  // For binary64 coordinates and an int dimension, |log(radius)| < 760
  // on every positive route. Thus |p log(radius)| < 0.19 on this path.
  inline bool smallPower(double p) { return p <= 0x1p-12; }

  template <class T>
  T smallPowerCorrection(T log_radius, T p) {
    const T z = p * log_radius;
    return std::abs(z) < std::numeric_limits<T>::epsilon() ? log_radius : log_radius * (std::expm1(z) / z);
  }

  /// Any other p > 0.
  struct Power {
    static constexpr bool squared = false;
    double p = 2;
    bool centered = false;
    static Power of(double p) { return {p, smallPower(p)}; }

    // Preprice a feasible basis without the common unit hiding every
    // distance difference. A bounded shift leaves positive working prices,
    // with an exact zero for coincident sites. The final cycle check uses
    // the physical unit term even when the candidate contains both kinds.
    template <class T>
    T fromRadius(T radius) const {
      if (!centered) return std::pow(radius, (T)p);
      if (radius == 0 || !std::isfinite(radius)) return radius;
      return 1024 + smallPowerCorrection(std::log(radius), (T)p);
    }

    double operator()(double s) const {
      if (!centered) return std::pow(s, p / 2);
      if (s == 0 || !std::isfinite(s)) return s;
      return 1024 + smallPowerCorrection(0.5 * std::log(s), p);
    }
  };

  // The requested power can be representable even when the intermediate
  // squared norm is not. Keep the vectorizable sum on ordinary coordinates.
  template <int D, typename H, typename Difference>
  inline double radialValue(H h, Difference delta) {
    if constexpr (D == 1 && std::is_same_v<H, Distance>) return std::abs(delta(0));
    if constexpr (D == 1 && std::is_same_v<H, Power>) return h.fromRadius(std::abs(delta(0)));
    double s = 0;
    for (int d = 0; d < D; ++d) {
      const double t = delta(d);
      s += t * t;
    }
    if constexpr (std::is_same_v<H, Distance> || std::is_same_v<H, Power>) {
      if (!(s >= std::numeric_limits<double>::min() && std::isfinite(s))) {
        long double norm = 0;
        for (int d = 0; d < D; ++d) norm = std::hypot(norm, (long double)delta(d));
        if constexpr (std::is_same_v<H, Power>) return (double)h.fromRadius(norm);
        return (double)norm;
      }
    }
    return h(s);
  }

  template <int D>
  inline double geometricCost(const double* x, const double* y, double p) {
    const auto delta = [&](int d) { return x[d] - y[d]; };
    if (p == 2) return radialValue<D>(Squared{}, delta);
    if (p == 1) return radialValue<D>(Distance{}, delta);
    return radialValue<D>(Power{p}, delta);  // the public objective uses the physical unit price
  }

  // Used only when the unit price is outside the normal double range.
  // Multiplying by the mass before the second coordinate factor preserves
  // a representable shipment even when long double has binary64 range.
  template <int D>
  long double weightedSquaredDistance(const double* x, const double* y, double mass) {
    long double sum = 0;
    for (int d = 0; d < D; ++d) {
      long double e = (long double)x[d] - y[d];
      if (std::isfinite(e)) {
        sum += ((long double)mass * e) * e;
      } else {
        e = 0.5L * x[d] - 0.5L * y[d];
        sum += 4 * (((long double)mass * e) * e);
      }
    }
    return sum;
  }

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
      return radialValue<D>(h, [&](int d) { return xs[d][i] - ys[d][j]; });
    }

    /// Upper bound of the cost of any arc (from the bounding boxes)
    double maxCost() const {
      return radialValue<D>(h, [&](int d) {
        const auto [xmin, xmax] = std::minmax_element(xs[d].begin(), xs[d].end());
        const auto [ymin, ymax] = std::minmax_element(ys[d].begin(), ys[d].end());
        return std::max(std::abs(*xmax - *ymin), std::abs(*ymax - *xmin));
      });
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
        buf[j] = radialValue<D>(h, [&](int d) { return xi[d] - yp[d][j]; });
      }
      return buf;
    }
  };

  /// The squared Euclidean cost (p = 2).
  template <int D>
  using SqEuclideanCost = RadialCost<D, Squared>;

}  // namespace deblais::detail

#endif
