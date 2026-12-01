// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_RELATIVE_POWER_COST_HPP
#define DEBLAIS_DETAIL_RELATIVE_POWER_COST_HPP

#include "certificate_power.hpp"

namespace deblais::detail {

  // A finite log radius also orders opposite endpoints whose distance
  // would overflow before a power-of-two change of coordinates.
  inline long double transportLogRadius(const double* x, const double* y, int dim) {
    const int e = displacementExponent(x, y, dim);
    if (e == std::numeric_limits<int>::min()) return -std::numeric_limits<long double>::infinity();
    long double norm = 0;
    for (int d = 0; d < dim; ++d) {
      const long double v = (long double)x[d] - y[d];
      const long double z = std::isfinite(v) ? std::ldexp(v, -e) :
          std::ldexp((long double)x[d], -e) - std::ldexp((long double)y[d], -e);
      norm = std::hypot(norm, z);
    }
    return e + std::log2(norm);
  }

  // Price relative to a reference shipment, instead of the bounding-box
  // diameter. An arc beyond the cap cannot improve on a feasible forest
  // whose prices are at most one: each difference cycle reverses at most
  // n1+n2 of its arcs. The original prices still decide final acceptance.
  struct RelativePowerCost {
    const std::vector<double>& x;
    const std::vector<double>& y;
    int dim, n1, n2;
    double p, cap;
    long double log_reference, log_cap;
    DyadicObjective reference;

    RelativePowerCost(const std::vector<double>& a, const std::vector<double>& b, int dimension, double power, int i, int j)
        : x(a), y(b), dim(dimension), n1((int)(a.size() / dim)), n2((int)(b.size() / dim)), p(power), cap((double)n1 + n2 + 1),
          log_reference(transportLogRadius(&a[(std::size_t)i * dim], &b[(std::size_t)j * dim], dim)),
          log_cap(std::log2(cap)), reference(dyadicSquaredCost(&a[(std::size_t)i * dim], &b[(std::size_t)j * dim], dim)) {}

    double maxCost() const { return cap; }
    double cost(int i, int j) const {
      const double *a = &x[(std::size_t)i * dim], *b = &y[(std::size_t)j * dim];
      const long double radius = transportLogRadius(a, b, dim);
      if (!std::isfinite(radius)) return 0;
      if (!std::isfinite(log_reference)) return cap;
      const long double d = radius - log_reference;
      const long double error = 32 * std::numeric_limits<long double>::epsilon() *
          (dim + std::abs(radius) + std::abs(log_reference));
      if ((d - error) * p > log_cap) return cap;
      if ((d + error) * p < -1075) return 0;
      if (std::abs(d) > 0.25L || p <= 1024)
        return (double)std::min((long double)cap, std::exp2(d * p));
      // Large p magnifies the low bits of S/R near one. Scale the signed
      // residual by p first, even if (S-R)/R itself is below binary64.
      auto delta = dyadicSquaredCost(a, b, dim);
      delta.add(reference, -1);
      DyadicObjective linear;
      linear.addProduct(delta, DyadicObjective(0.5 * p));
      const long double t = roundedDyadicRatio(linear, reference), u = roundedDyadicRatio(delta, reference);
      const long double log_price = u == 0 ? t : t * (std::log1p(u) / u);
      return (double)std::min((long double)cap, std::exp(log_price));
    }

    const double* rowCostsRange(int i, int first, int end, double* buffer) const {
      for (int j = first; j < end; ++j) buffer[j - first] = cost(i, j);
      return buffer;
    }
  };

}  // namespace deblais::detail

#endif
