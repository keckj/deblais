// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_EXPANSION_HPP
#define DEBLAIS_DETAIL_EXPANSION_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace deblais::detail {

// A nonoverlapping expansion, ordered by magnitude. FastTwoSum retains
// the rounding tail of every addition and fma that of every product.
// Exact for finite operations within the exponent range of T.
template <class T>
class Expansion {
  T leading_ = 0;
  std::vector<T> tails_;  // no allocation for a single representable value

  static T merge(T& x, T y) {
    if (std::abs(x) < std::abs(y)) std::swap(x, y);
    const T hi = x + y, lo = y - (hi - x);
    x = hi;
    return lo;
  }

  static constexpr T powerOfTwo(int exponent) {
    T value = 1;
    for (int k = 0; k < exponent; ++k) value *= 2;
    return value;
  }

  // The rounding tail of the product hi = fl(a b). The fma of an x87
  // long double is a slow software routine: split the two factors
  // instead (Dekker), away from the exponents where a half overflows or
  // a partial product underflows. Both give the same exact tail.
  static T productTail(T a, T b, T hi) {
    if constexpr (std::numeric_limits<T>::radix == 2 && std::numeric_limits<T>::digits == 64) {
      constexpr T large = powerOfTwo(std::numeric_limits<T>::max_exponent / 2 - 192), small = 1 / large;
      const T x = std::abs(a), y = std::abs(b);
      if (x > small && x < large && y > small && y < large) {
        constexpr T splitter = powerOfTwo(32) + 1;
        T c = splitter * a;
        const T ah = c - (c - a), al = a - ah;
        c = splitter * b;
        const T bh = c - (c - b), bl = b - bh;
        return (((ah * bh - hi) + ah * bl) + al * bh) + al * bl;
      }
    }
    return std::fma(a, b, -hi);
  }

 public:
  explicit Expansion(T initial = 0) : leading_(initial) {}

  void clear() {
    leading_ = 0;
    tails_.clear();
  }

  void add(T x) {
    if (x == 0) return;
    if (!std::isfinite(x) || !std::isfinite(leading_)) {
      leading_ += x;
      tails_.clear();
      return;
    }
    std::size_t kept = 0;
    for (T y : tails_) {
      const T lo = merge(x, y);
      if (lo != 0) tails_[kept++] = lo;
    }
    tails_.resize(kept);
    const T lo = merge(x, leading_);
    if (lo != 0 && std::isfinite(x)) tails_.push_back(lo);
    leading_ = x;
  }

  void product(T a, T b) {
    if (a == 0 || b == 0) return;
    const T hi = a * b;
    add(hi);
    if (std::isfinite(hi)) add(productTail(a, b, hi));
  }

 private:
  // The terms of a + sign b in one pass over their terms merged by magnitude (Shewchuk's
  // Linear-Expansion-Sum): emit gets the tails by increasing magnitude, zeros included, and the
  // largest term is returned. Nonoverlapping for nonoverlapping terms, under any rounding tie.
  // Only for finite terms: the result is not finite where the sum overflows.
  template <class Emit>
  static T linearSum(const Expansion& a, const Expansion& b, T sign, Emit emit) {
    const std::size_t n = a.tails_.size() + 1, m = b.tails_.size() + 1;
    const auto mine = [&](std::size_t k) { return k + 1 < n ? a.tails_[k] : a.leading_; };
    const auto theirs = [&](std::size_t k) { return sign * (k + 1 < m ? b.tails_[k] : b.leading_); };
    std::size_t i = 0, j = 0;
    const auto next = [&]() {
      if (i < n && (j >= m || std::abs(mine(i)) <= std::abs(theirs(j)))) return mine(i++);
      return theirs(j++);
    };
    T q = next(), big = next();
    q = merge(big, q);
    while (i < n || j < m) {
      T r = next();
      emit(merge(r, q));
      q = merge(big, r);
    }
    emit(q);
    return big;
  }

  // MEASURE: the simplex on exact flows of a cost matrix, five pairs of Gaussian masses of 500
  // points (the emd2_multi series of POT): 23.3 to 24.2 s with one sum per term, 8.9 to 9.2 s with
  // the linear merge and differenceSign, same pivots, cost and plan.
  bool addLinear(const Expansion& other, T sign) {
    if (!std::isfinite(leading_) || !std::isfinite(other.leading_)) return false;
    thread_local std::vector<T> sum;
    sum.clear();
    T big = linearSum(*this, other, sign, [&](T low) {
      if (low != 0) sum.push_back(low);
    });
    if (!std::isfinite(big)) return false;
    if (big == 0 && !sum.empty()) {
      big = sum.back();
      sum.pop_back();
    }
    tails_.assign(sum.begin(), sum.end());
    leading_ = big;
    return true;
  }

 public:
  // The sign of a - b, without forming it.
  static int differenceSign(const Expansion& a, const Expansion& b) {
    if (std::isfinite(a.leading_) && std::isfinite(b.leading_)) {
      T last = 0;
      const T big = linearSum(a, b, -1, [&](T low) {
        if (low != 0) last = low;
      });
      if (std::isfinite(big)) {
        const T top = big != 0 ? big : last;
        return (top > 0) - (top < 0);
      }
    }
    Expansion d = a;
    d.addScaled(b, -1);
    const T v = d.value();
    return (v > 0) - (v < 0);
  }

  void addScaled(const Expansion& other, T scale) {
    if (scale == 1 || scale == -1) {
      if (!other.tails_.empty() && !tails_.empty() && addLinear(other, scale)) return;
      for (T x : other.tails_) add(scale * x);
      add(scale * other.leading_);
    } else {
      for (T x : other.tails_) product(x, scale);
      product(other.leading_, scale);
    }
  }

  void addProduct(const Expansion& a, const Expansion& b) {
    for (T x : b.tails_) addScaled(a, x);
    addScaled(a, b.leading_);
  }

  template <class Visitor>
  void forEachTerm(Visitor visit) const {
    for (T term : tails_) visit(term);
    visit(leading_);
  }

  template <class Predicate>
  bool anyTerm(Predicate test) const {
    return test(leading_) || std::any_of(tails_.begin(), tails_.end(), test);
  }

  T value() const {
    T result = 0;
    for (T x : tails_) result += x;
    return result + leading_;
  }
};

// Round the quotient of two expansions to binary64, for a positive
// denominator. At an exact midpoint, an additional strictly positive
// infinitesimal tail on the signed numerator selects the upper neighbor.
inline double roundedQuotient(const Expansion<long double>& numerator, const Expansion<long double>& denominator,
                              bool positive_tail = false) {
  const long double quotient = numerator.value() / denominator.value();
  if (!std::isfinite(quotient)) return (double)quotient;
  const long double limit = std::numeric_limits<double>::max();
  double rounded = (double)std::clamp(quotient, -limit, limit);
  for (;;) {
    Expansion<long double> residual = numerator;
    residual.addScaled(denominator, -rounded);
    const long double r = residual.value();
    if (r == 0) return positive_tail && rounded == 0 ? 0. : rounded;
    const double direction = r < 0 ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
    const double other = std::nextafter(rounded, direction);
    const long double step = std::isfinite(other) ? std::abs((long double)other - rounded)
                                                  : std::abs((long double)rounded - std::nextafter(rounded, 0.));
    Expansion<long double> midpoint;
    midpoint.addScaled(residual, r > 0 ? 2 : -2);
    midpoint.addScaled(denominator, -step);
    const long double side = midpoint.value();
    if (side < 0) return rounded;
    if (side == 0) {
      if (positive_tail) return r > 0 ? other : rounded;
      return std::remainder((long double)rounded, 2 * step) == 0 ? rounded : other;
    }
    if (!std::isfinite(other)) return other;
    rounded = other;
  }
}

// Split the coordinate difference as well as its square. The residual
// can determine a reduced cost when two large costs nearly cancel.
inline void addSquaredDifference(Expansion<long double>& sum, long double x, long double y, int sign = 1) {
  const long double d = x - y, b = x - d;
  const long double tail = (x - (d + b)) + (b - y);
  sum.product(sign * d, d);
  if (tail != 0) {
    sum.product(sign * 2 * d, tail);
    sum.product(sign * tail, tail);
  }
}

}  // namespace deblais::detail
#endif
