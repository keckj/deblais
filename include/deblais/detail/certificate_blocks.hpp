// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_CERTIFICATE_BLOCKS_HPP
#define DEBLAIS_DETAIL_CERTIFICATE_BLOCKS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "grid.hpp"

namespace deblais::detail {

  // A hierarchy of consecutive lattice cells. Each box bounds all of its
  // targets, including their potentials. The certificate evaluates ambiguous
  // boxes directly, even when large offsets make their bounds indistinguishable.
  template <int D>
  class CertificateBlocks {
    struct Block {
      std::array<double, D> low{}, high{};
      double max_g;
      std::size_t begin, end, right = 0;
    };
    const Cloud& target_;
    const Lattice<D>& lattice_;
    const std::vector<double>& g_;
    std::vector<Block> blocks_;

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
          const auto j = lattice_.point[k];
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
        for (auto cell = b.begin; cell < b.end; ++cell) best = std::max(best, violation(lattice_.point[cell]));
        return;
      }
      auto first = k + 1, second = b.right;
      auto a = upper(blocks_[first], x, f), z = upper(blocks_[second], x, f);
      if (a < z) { std::swap(first, second); std::swap(a, z); }
      if (a > best) visit(first, x, f, violation, best);
      if (z > best) visit(second, x, f, violation, best);
    }

   public:
    CertificateBlocks(const Cloud& target, const Lattice<D>& lattice, const std::vector<double>& potentials)
        : target_(target), lattice_(lattice), g_(potentials) {
      build(0, target.size);
    }

    template <class Violation>
    long double largestViolation(const double* x, double f, const Violation& violation) const {
      long double best = -std::numeric_limits<long double>::infinity();
      visit(0, x, f, violation, best);
      return best;
    }
  };

}  // namespace deblais::detail
#endif
