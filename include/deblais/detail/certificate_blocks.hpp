// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_CERTIFICATE_BLOCKS_HPP
#define DEBLAIS_DETAIL_CERTIFICATE_BLOCKS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "grid.hpp"

namespace deblais::detail {

// A hierarchy of consecutive targets in a spatial order: the cells of a
// lattice, or the leaves of a median split of a cloud. Each box bounds all of
// its targets, including their potentials. The certificate evaluates
// ambiguous boxes directly, even when large offsets make their bounds
// indistinguishable.
template <int D>
class CertificateBlocks {
  struct Block {
    std::array<double, D> low{}, high{};
    double max_g;
    std::size_t begin, end, right = 0;
  };
  const Cloud& target_;
  std::vector<std::int64_t> split_;  // the order of a cloud, made here
  const std::int64_t* order_;
  const std::vector<double>& g_;
  std::vector<Block> blocks_;

  // The targets of [begin, end) split at the middle of build(), along the
  // widest axis of their box: each block of build() is then one cell of the split.
  void split(std::size_t begin, std::size_t end) {
    if (end - begin <= 16) return;
    std::array<double, D> low, high;
    low.fill(std::numeric_limits<double>::infinity());
    high.fill(-std::numeric_limits<double>::infinity());
    for (auto k = begin; k < end; ++k)
      for (int d = 0; d < D; ++d) {
        const double y = target_.points[split_[k] * D + d];
        low[d] = std::min(low[d], y);
        high[d] = std::max(high[d], y);
      }
    int axis = 0;
    for (int d = 1; d < D; ++d)
      if (high[d] - low[d] > high[axis] - low[axis]) axis = d;
    const auto middle = begin + (end - begin) / 2;
    std::nth_element(
        split_.begin() + begin, split_.begin() + middle, split_.begin() + end,
        [&](std::int64_t a, std::int64_t b) { return target_.points[a * D + axis] < target_.points[b * D + axis]; });
    split(begin, middle);
    split(middle, end);
  }

  std::size_t build(std::size_t begin, std::size_t end) {
    const auto index = blocks_.size();
    Block b{};
    b.begin = begin;
    b.end = end;
    if (end - begin <= 16) {
      b.max_g = -std::numeric_limits<double>::infinity();
      b.low.fill(std::numeric_limits<double>::infinity());
      b.high.fill(-std::numeric_limits<double>::infinity());
      for (auto k = begin; k < end; ++k) {
        const auto j = order_[k];
        b.max_g = std::max(b.max_g, g_[j]);
        for (int d = 0; d < D; ++d) {
          const double y = target_.points[j * D + d];
          b.low[d] = std::min(b.low[d], y);
          b.high[d] = std::max(b.high[d], y);
        }
      }
      blocks_.push_back(b);
    } else {
      blocks_.emplace_back();
      const auto middle = begin + (end - begin) / 2;
      const auto left = build(begin, middle);
      b.right = build(middle, end);
      b.max_g = std::max(blocks_[left].max_g, blocks_[b.right].max_g);
      for (int d = 0; d < D; ++d) {
        b.low[d] = std::min(blocks_[left].low[d], blocks_[b.right].low[d]);
        b.high[d] = std::max(blocks_[left].high[d], blocks_[b.right].high[d]);
      }
      blocks_[index] = b;
    }
    return index;
  }

  long double upper(const Block& b, const double* x, long double f) const {
    long double squared = 0;
    for (int d = 0; d < D; ++d) {
      const long double e = (long double)x[d] - std::clamp(x[d], b.low[d], b.high[d]);
      squared += e * e;
    }
    const long double scale = std::max({std::abs(f), std::abs((long double)b.max_g), squared});
    const long double bound = (f - squared) + b.max_g;
    // Round towards the conservative side before pruning close comparisons.
    const long double error = (8.L * D + 16) * std::numeric_limits<long double>::epsilon() * scale;
    return std::isfinite(bound) ? std::nextafter(bound + error, std::numeric_limits<long double>::infinity())
                                : std::numeric_limits<long double>::infinity();
  }

  template <class Violation>
  void visit(std::size_t k, const double* x, long double f, const Violation& violation, long double& best) const {
    const auto& b = blocks_[k];
    if (!b.right) {
      for (auto cell = b.begin; cell < b.end; ++cell) best = std::max(best, violation(order_[cell]));
      return;
    }
    auto first = k + 1, second = b.right;
    auto a = upper(blocks_[first], x, f), z = upper(blocks_[second], x, f);
    if (a < z) {
      std::swap(first, second);
      std::swap(a, z);
    }
    if (a > best) visit(first, x, f, violation, best);
    if (z > best) visit(second, x, f, violation, best);
  }

  // At least the squared distance from x to any point of the box.
  static long double farthest(const Block& b, const double* x) {
    long double squared = 0;
    for (int d = 0; d < D; ++d) {
      const long double e = std::max(std::abs((long double)x[d] - b.low[d]), std::abs((long double)x[d] - b.high[d]));
      squared += e * e;
    }
    return std::nextafter(squared * (1 + (4.L * D + 8) * std::numeric_limits<long double>::epsilon()),
                          std::numeric_limits<long double>::infinity());
  }

  template <class Cost>
  void reach(std::size_t k, const double* x, const Cost& cost, long double& best) const {
    const auto& b = blocks_[k];
    if (!b.right) {
      for (auto cell = b.begin; cell < b.end; ++cell) best = std::max(best, cost(order_[cell]));
      return;
    }
    auto first = k + 1, second = b.right;
    auto a = farthest(blocks_[first], x), z = farthest(blocks_[second], x);
    if (a < z) {
      std::swap(first, second);
      std::swap(a, z);
    }
    if (a > best) reach(first, x, cost, best);
    if (z > best) reach(second, x, cost, best);
  }

 public:
  CertificateBlocks(const Cloud& target, const Lattice<D>& lattice, const std::vector<double>& potentials)
      : target_(target), order_(lattice.point.data()), g_(potentials) {
    build(0, target.size);
  }
  CertificateBlocks(const Cloud& target, const std::vector<double>& potentials)
      : target_(target), split_(target.size), order_(nullptr), g_(potentials) {
    for (std::size_t j = 0; j < target.size; ++j) split_[j] = (std::int64_t)j;
    split(0, target.size);
    order_ = split_.data();
    build(0, target.size);
  }

  template <class Violation>
  long double largestViolation(const double* x, long double f, const Violation& violation) const {
    long double best = -std::numeric_limits<long double>::infinity();
    visit(0, x, f, violation, best);
    return best;
  }

  /// The largest cost(j) of a squared distance from x, the boxes no farther than `best` left out:
  /// `best` when no target is farther.
  template <class Cost>
  long double largestCost(const double* x, long double best, const Cost& cost) const {
    reach(0, x, cost, best);
    return best;
  }
};

}  // namespace deblais::detail
#endif
