// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_DYADIC_OBJECTIVE_HPP
#define DEBLAIS_DETAIL_DYADIC_OBJECTIVE_HPP

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <vector>

#include "../plan.hpp"

namespace deblais::detail {

  // Rare fallback when long double cannot hold the exponent of an
  // intermediate product. Signed radix digits keep binary64 inputs and
  // their products exact without depending on a wider floating-point type.
  class DyadicObjective {
    static constexpr int bits = 24;
    static constexpr std::int64_t radix = std::int64_t{1} << bits;
    std::map<int, std::int64_t> digits_;

    void addDigit(int exponent, std::int64_t digit) {
      while (digit != 0) {
        auto& current = digits_[exponent];
        const auto sum = current + digit;
        current = sum % radix;
        if (current == 0) digits_.erase(exponent);
        digit = sum / radix;
        ++exponent;
      }
    }

   public:
    explicit DyadicObjective(double value = 0) {
      if (value == 0) return;
      int e;
      auto mantissa = (std::int64_t)std::ldexp(std::frexp(value, &e), 53);
      e -= 53;
      int pos = e / bits - (e % bits < 0);
      const auto shift = std::int64_t{1} << (e - pos * bits);
      while (mantissa != 0) {
        addDigit(pos++, (mantissa % radix) * shift);
        mantissa /= radix;
      }
    }

    // A type can share binary64's exponent range but carry more
    // significand bits. Preserve every bit of an expansion component.
    template <class T>
    static DyadicObjective fromFloating(T v) {
      if constexpr (std::numeric_limits<T>::digits == std::numeric_limits<double>::digits &&
                    std::numeric_limits<T>::max_exponent == std::numeric_limits<double>::max_exponent)
        return DyadicObjective((double)v);
      DyadicObjective result;
      if (v == 0) return result;
      int e;
      T fraction = std::frexp(v, &e);
      int pos = (e - 1) / bits - ((e - 1) % bits < 0);
      fraction = std::ldexp(fraction, e - pos * bits);
      while (fraction != 0) {
        const auto digit = (std::int64_t)fraction;
        result.addDigit(pos--, digit);
        fraction = std::ldexp(fraction - digit, bits);
      }
      return result;
    }

    // Scale even when the result lies outside the floating-point exponent range.
    DyadicObjective shifted(int exponent) const {
      const int pos = exponent / bits - (exponent % bits < 0);
      const auto factor = std::int64_t{1} << (exponent - pos * bits);
      DyadicObjective result;
      for (const auto& [i, digit] : digits_) result.addDigit(i + pos, digit * factor);
      return result;
    }

    // Fixed-point operations used by the small-power objective. The
    // requested precision is a multiple of the radix digit width.
    void truncateFraction(int precision) {
      digits_.erase(digits_.begin(), digits_.lower_bound(-precision / bits));
    }

    // Round toward the indicated endpoint, keeping at least precision
    // significant bits. The omitted radix digits can have either sign.
    DyadicObjective roundedMantissa(int precision, bool upper) const {
      if (digits_.empty()) return DyadicObjective();
      const int bit = binaryExponent() - precision;
      const int digit = bit / bits - (bit % bits < 0);
      auto first = digits_.lower_bound(digit);
      if (first == digits_.begin()) return *this;
      DyadicObjective result;
      result.digits_.insert(first, digits_.end());
      const bool positive = std::prev(first)->second > 0;
      if (positive == upper) result.addDigit(digit, positive ? 1 : -1);
      return result;
    }

    DyadicObjective divideSmall(int divisor, int precision) const {
      DyadicObjective result;
      if (digits_.empty()) return result;
      std::int64_t remainder = 0;
      for (int i = digits_.rbegin()->first; i >= -precision / bits; --i) {
        const auto digit = digits_.find(i);
        const auto value = remainder * radix + (digit == digits_.end() ? 0 : digit->second);
        result.addDigit(i, value / divisor);
        remainder = value % divisor;
      }
      return result;
    }

    int lowestBit() const {  // exponent of the least significant set bit, for nonzero x
      auto value = std::abs(digits_.begin()->second);
      int exponent = digits_.begin()->first * bits;
      while ((value & 1) == 0) { value >>= 1; ++exponent; }
      return exponent;
    }

    int binaryExponent() const {  // floor(log2(x)), for positive x
      int low = digits_.begin()->first * bits, high = (digits_.rbegin()->first + 1) * bits;
      while (high - low > 1) {
        const int middle = low + (high - low) / 2;
        if (compare(DyadicObjective(1).shifted(middle)) >= 0) low = middle;
        else high = middle;
      }
      return low;
    }

    int sign() const { return digits_.empty() ? 0 : (digits_.rbegin()->second > 0 ? 1 : -1); }

    void add(const DyadicObjective& other, int sign = 1) {
      for (const auto& [e, d] : other.digits_) addDigit(e, sign * d);
    }

    int compare(const DyadicObjective& other) const {
      auto delta = *this;
      delta.add(other, -1);
      return delta.sign();
    }

    void addProduct(const DyadicObjective& a, const DyadicObjective& b, int sign = 1) {
      for (const auto& [i, x] : a.digits_)
        for (const auto& [j, y] : b.digits_) addDigit(i + j, sign * x * y);
    }
  };

  // At a midpoint the sign of a known infinitesimal tail resolves the tie.
  inline double roundedDyadicRatio(const DyadicObjective& numerator, const DyadicObjective& denominator, int tail = 0) {
    const int sign = numerator.sign();
    if (sign == 0) return 0;
    DyadicObjective absolute;
    absolute.add(numerator, sign);
    const auto value = [](std::uint64_t encoding) {
      double result;
      static_assert(sizeof(result) == sizeof(encoding) && std::numeric_limits<double>::is_iec559);
      std::memcpy(&result, &encoding, sizeof(result));
      return result;
    };
    // Positive IEEE binary64 encodings are ordered by value. Compare in
    // integer arithmetic, even at midpoints below the smallest subnormal.
    std::uint64_t low = 0, high = UINT64_C(0x7ff0000000000000);
    while (high - low > 1) {
      const auto middle = low + (high - low) / 2;
      auto difference = absolute;
      difference.addProduct(denominator, DyadicObjective(value(middle)), -1);
      if (difference.sign() == 0) return sign * value(middle);
      if (difference.sign() > 0) low = middle;
      else high = middle;
    }
    DyadicObjective neighbors(value(low));
    if (std::isfinite(value(high))) neighbors.add(DyadicObjective(value(high)));
    else neighbors.addProduct(DyadicObjective(0x1p1023), DyadicObjective(2));
    auto twice = absolute;
    twice.add(absolute);
    twice.addProduct(denominator, neighbors, -1);
    const int side = twice.sign() != 0 ? twice.sign() : sign * tail;
    return sign * value(side > 0 || (side == 0 && (low & 1)) ? high : low);
  }

  inline DyadicObjective dyadicSquaredCost(const double* x, const double* y, int dim) {
    DyadicObjective price;
    for (int d = 0; d < dim; ++d) {
      DyadicObjective delta(x[d]);
      delta.add(DyadicObjective(y[d]), -1);
      price.addProduct(delta, delta);
    }
    return price;
  }

  template <int D>
  DyadicObjective dyadicSquaredCost(const double* x, const double* y) {
    return dyadicSquaredCost(x, y, D);
  }

  template <int D>
  DyadicObjective squaredObjective(const Cloud& source, const Cloud& target, const Plan& plan) {
    DyadicObjective result;
    for (std::size_t k = 0; k < plan.size(); ++k) {
      const auto price = dyadicSquaredCost<D>(source.points + std::size_t(plan.source[k]) * D,
                                              target.points + std::size_t(plan.target[k]) * D);
      result.addProduct(price, DyadicObjective(plan.mass[k]));
    }
    return result;
  }

  struct DyadicDual {
    DyadicObjective numerator, denominator;
    DyadicDual(const Cloud& x, const Cloud& y, const Plan& plan) {
      DyadicObjective a, b, f, g;
      const auto measure = [](const Cloud& cloud, const std::vector<double>& potentials, DyadicObjective& total,
                              DyadicObjective& objective) {
        for (std::size_t i = 0; i < cloud.size; ++i) {
          DyadicObjective w(cloud.masses ? cloud.masses[i] : 1.);
          total.add(w);
          objective.addProduct(w, DyadicObjective(potentials[i]));
        }
      };
      measure(x, plan.potential_source, a, f);
      measure(y, plan.potential_target, b, g);
      numerator.addProduct(f, b);
      numerator.addProduct(g, a);
      denominator.addProduct(b, DyadicObjective(x.masses ? 1. : (double)x.size));
    }
  };

}  // namespace deblais::detail
#endif
