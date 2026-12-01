// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Exact optimal transport on the line, in closed form.
//
// For a cost c(x, y) = h(x - y) with h convex (squared distance, |x - y|^p
// with p >= 1, ...), the monotone rearrangement is optimal: both clouds are
// sorted and the mass is shipped in order (north-west corner rule). The cost
// of the run is two sorts, everything else is linear:
//   - parallel sample sort of the two clouds;
//   - integer flows use exact cumulative masses A and B in sorted order;
//   - source i ships to the targets lo[i] .. hi[i], the flow of the arc (i, j)
//     being min(A[i], B[j]) - max(A[i-1], B[j-1]);
//   - real flows merge the two sorted lists with an exact running residual;
//   - the staircase of these arcs is a spanning tree, optimal for any cost
//     with the Monge property, which gives the potentials by a prefix sum.
// The result does not depend on the number of threads (sums by fixed blocks).
//
// Same conventions as PoolSimplex: supplies >= 0 at the sources and <= 0 at
// the targets, reduced cost c(i, j) + u[i] - v[j] >= 0, zero on the plan.
// The problem must be balanced (equal total masses, up to rounding).
#ifndef DEBLAIS_DETAIL_LINE_HPP
#define DEBLAIS_DETAIL_LINE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include "expansion.hpp"
#include "parallel.hpp"

namespace deblais::detail {

  struct SqDist1D {
    template <typename T>
    T operator()(T x, T y) const {
      const T d = x - y;
      return d * d;
    }
  };

  template <typename Flow = double>
  class LineTransport {
    // cumulative masses: exact for integer flows
    using Sum = typename std::conditional<std::is_integral<Flow>::value, int64_t, double>::type;
    struct Key {
      double k;
      int i;
      bool operator<(const Key &o) const { return k < o.k || (k == o.k && i < o.i); }
    };
    static const int BLOCK = 1 << 15;

   public:
    LineTransport(const double *x, int n1, const double *y, int n2) : _x(x), _y(y), _n1(n1), _n2(n2), _cost(0), _has_pot(false) {}

    /// Supplies of the n1 sources (>= 0) and of the n2 targets (<= 0), same total mass.
    /// With an integer Flow, the supplies must be integers.
    void supply(const double *s1, const double *s2) {
      _s1 = s1;
      _s2 = s2;
      _original_weights = nullptr;
      _normalize_source = false;
    }

    // Original weights of the public target, in this solver's index order,
    // before rounding its normalization. A null pointer means its supplied
    // weights are unchanged. In a transposed solve the public target is _s1.
    void normalizedSide(const double* original, bool source_side) {
      _original_weights = original;
      _normalize_source = source_side;
    }

    /// Solves for the cost c(x, y), which must be a convex function of x - y.
    template <typename Cost>
    void run(Cost c, bool potentials = true) {
      sortKeys(_x, _n1, _sx);
      sortKeys(_y, _n2, _sy);
      if constexpr (std::is_integral_v<Flow>) {
        cumulate(_s1, _sx, 1.0, _A);
        cumulate(_s2, _sy, -1.0, _B);
        staircase();
      } else {
        realStaircase();
      }
      const int nb = (_n1 + BLOCK - 1) / BLOCK;
      std::vector<double> part(nb, 0);
      DEBLAIS_OMP(parallel for schedule(dynamic, 1))
      for (int b = 0; b < nb; ++b) {
        double s = 0;
        for (int i = b * BLOCK, e = std::min(_n1, i + BLOCK); i < e; ++i)
          for (int j = _lo[i]; j <= _hi[i]; ++j) {
            const Sum f = flow(i, j);
            if (f > 0) s += (double)f * c(_sx[i].k, _sy[j].k);
          }
        part[b] = s;
      }
      _cost = 0;
      for (int b = 0; b < nb; ++b) _cost += part[b];
      _has_pot = potentials;
      if (potentials) {
        dual(c);
        if (!checkDual(c)) {
          anchoredDual(c);
          _dual_valid = checkDual<narrow_precision>(c);
        } else {
          _dual_valid = true;
        }
      }
    }
    void run() { run(SqDist1D()); }

    double totalCost() const { return _cost; }
    bool dualValid() const { return _dual_valid; }
    double residualBound() const { return _residual; }

    /// Number of arcs of the plan (at most n1 + n2 - 1).
    size_t arcs() const {
      size_t m = 0;
      DEBLAIS_OMP(parallel for schedule(static) reduction(+ : m))
      for (int i = 0; i < _n1; ++i)
        for (int j = _lo[i]; j <= _hi[i]; ++j) m += flow(i, j) > 0;
      return m;
    }

    /// f(i, j, flow) for every arc of the plan, in increasing position on the line.
    template <typename F>
    void forEachFlow(F f) const {
      for (int i = 0; i < _n1; ++i)
        for (int j = _lo[i]; j <= _hi[i]; ++j) {
          const Sum fl = flow(i, j);
          if (fl > 0) f(_sx[i].i, _sy[j].i, (Flow)fl);
        }
    }

    /// For an assignment (n1 == n2, unit masses): the target of every source.
    void assignment(std::vector<int> &target) const {
      target.assign(_n1, -1);
      DEBLAIS_OMP(parallel for schedule(static))
      for (int i = 0; i < _n1; ++i)
        for (int j = _lo[i]; j <= _hi[i]; ++j)
          if (flow(i, j) > 0) target[_sx[i].i] = _sy[j].i;
    }

    /// Potentials (run with potentials = true): c(i, j) + lo[i] - v[j] >= 0, zero on the plan.
    void sourcePotentials(std::vector<double> &lo) const {
      lo.assign(_n1, 0);
      if (!_has_pot) return;
      DEBLAIS_OMP(parallel for schedule(static))
      for (int i = 0; i < _n1; ++i) lo[_sx[i].i] = _u[i];
    }
    void targetPotentials(std::vector<double> &v) const {
      v.assign(_n2, 0);
      if (!_has_pot) return;
      DEBLAIS_OMP(parallel for schedule(static))
      for (int j = 0; j < _n2; ++j) v[_sy[j].i] = _v[j];
    }

   private:
    static Sum toSum(double m) { return std::is_integral<Flow>::value ? (Sum)std::llround(m) : (Sum)m; }

    Sum flow(int i, int j) const {
      if constexpr (!std::is_integral_v<Flow>) return j == _hi[i] ? _A[i] : _B[j];
      const Sum a0 = i ? _A[i - 1] : Sum(0), b0 = j ? _B[j - 1] : Sum(0);
      return std::min(_A[i], _B[j]) - std::max(a0, b0);
    }

    // Zero-flow arcs finish the layout for potentials on trailing empty
    // sites in the low-level line API. The public solve removes these sites.
    void finishEmptySites(int i, int j) {
      if (i == _n1 && j < _n2) {
        _B[_hi[_n1 - 1]] = _A[_n1 - 1];
        _A[_n1 - 1] = 0;
        _hi[_n1 - 1] = _n2 - 1;
      }
      for (; i < _n1; ++i) _lo[i] = _hi[i] = _n2 - 1;
    }

    // Compare normalized source and target masses without first rounding the
    // ratio of their totals. With totals A and B the two numerators are a_i B
    // and b_j A. Divide only the final shipment by the total opposite the
    // public source. Powers of two keep the products in its mass units.
    void normalizedStaircase() {
      using Wide = Expansion<long double>;
      auto source = [&](int i) { return _normalize_source && _original_weights ? _original_weights[i] : _s1[i]; };
      auto target = [&](int j) { return !_normalize_source && _original_weights ? _original_weights[j] : -_s2[j]; };
      long double sum_a = 0, sum_b = 0;
      for (int i = 0; i < _n1; ++i) sum_a += source(i);
      for (int j = 0; j < _n2; ++j) sum_b += target(j);
      if (!(sum_a > 0 && sum_b > 0))
        throw std::invalid_argument("deblais: normalization requires positive mass on both sides");
      const int ea = std::ilogb(sum_a), eb = std::ilogb(sum_b);
      auto scaled = [](double value, int exponent) {
        const long double result = std::scalbn((long double)value, exponent);
        if (value > 0 && result == 0)
          throw std::underflow_error("deblais: normalized line mass is below the working range");
        return result;
      };
      Wide a_total, b_total;
      for (int i = 0; i < _n1; ++i) a_total.add(scaled(source(i), -ea));
      for (int j = 0; j < _n2; ++j) b_total.add(scaled(target(j), -eb));
      const int mass_exponent = _normalize_source ? eb : ea;
      // On platforms where long double has the exponent range of double,
      // lift the numerators when possible so that rounding a subnormal
      // shipment can be checked before its significand is lost.
      const int guard = std::numeric_limits<long double>::min_exponent < std::numeric_limits<double>::min_exponent
          ? 0 : std::clamp(std::numeric_limits<long double>::max_exponent - 4 - mass_exponent,
                           0, std::numeric_limits<double>::digits + 1);
      const int output_exponent = mass_exponent + guard;
      const Wide& total = _normalize_source ? a_total : b_total;
      Wide denominator;
      denominator.addScaled(total, std::scalbn(1.L, guard));
      const long double total_value = total.value();
      auto shipment = [&](const Wide& numerator) {
        const long double amount = std::abs(numerator.value());
        const long double lifted = amount / total_value;
        const long double estimate = std::scalbn(lifted, -guard);
        double mass = (double)estimate;
        // A wide estimate well inside its binary64 rounding interval is
        // sufficient. At a midpoint, or without extra precision, keep the
        // tails of both the shipment numerator and the normalization total.
        bool exact = true;
        if constexpr (!narrow_precision) {
          const double neighbor = std::nextafter(mass, estimate < mass ? 0. : std::numeric_limits<double>::infinity());
          const long double margin = 0.5L * std::abs((long double)neighbor - mass) - std::abs(estimate - mass);
          exact = !std::isfinite(neighbor) || !(margin > 8 * std::numeric_limits<long double>::epsilon() * estimate);
        }
        if (exact) mass = std::abs(roundedQuotient(numerator, denominator));
        if (amount != 0 && mass == 0)
          throw std::underflow_error("deblais: positive normalized line shipment is below the floating-point range");
        if (std::fpclassify(mass) == FP_SUBNORMAL &&
            std::abs(std::scalbn((long double)mass, guard) / lifted - 1) > 1e-9L)
          throw std::underflow_error("deblais: a normalized line shipment loses precision in the subnormal range");
        return mass;
      };

      Wide residual, a, b;
      int i = 0, j = 0;
      long double remaining = 0;
      while (i < _n1 && j < _n2) {
        // Positive source and negative target numerators share units. The
        // unfinished side takes over the exact residual of the previous arc.
        if (remaining > 0) std::swap(a, residual);
        else {
          _lo[i] = j;
          a.clear();
          a.addScaled(b_total, scaled(source(_sx[i].i), output_exponent - ea));
        }
        if (remaining < 0) std::swap(b, residual);
        else {
          b.clear();
          b.addScaled(a_total, -scaled(target(_sy[j].i), output_exponent - eb));
        }
        residual = a;
        residual.addScaled(b, 1);
        remaining = residual.value();
        if (remaining <= 0) {
          _A[i] = shipment(a);
          _hi[i++] = j;
        }
        if (remaining >= 0) _B[j++] = shipment(b);
      }
      if (remaining != 0 ||
          std::any_of(_sx.begin() + i, _sx.end(), [&](const Key& k) { return source(k.i) > 0; }) ||
          std::any_of(_sy.begin() + j, _sy.end(), [&](const Key& k) { return target(k.i) > 0; }))
        throw std::runtime_error("deblais: could not normalize the two line marginals to working precision");
      finishEmptySites(i, j);
    }

    // Merge in sorted order. Each shipment exhausts a source or a target:
    // store the last shipment of row i in A[i], and every earlier one in B[j]
    // (unique, since it exhausts column j). No per-arc allocation is needed.
    void realStaircase() {
      _lo.resize(_n1);
      _hi.resize(_n1);
      _A.assign(_n1, 0);
      _B.assign(_n2, 0);
      if (_original_weights) {
        normalizedStaircase();
        return;
      }
      Expansion<double> residual;
      int i = 0, j = 0;
      double remaining = 0;
      while (i < _n1 && j < _n2) {
        const double a = remaining > 0 ? remaining : _s1[_sx[i].i];
        const double b = remaining < 0 ? -remaining : -_s2[_sy[j].i];
        if (remaining <= 0) {
          _lo[i] = j;
          residual.add(a);
        }
        if (remaining >= 0) residual.add(-b);
        remaining = residual.value();
        if (remaining <= 0) {
          _A[i] = a;
          _hi[i++] = j;
        }
        if (remaining >= 0) _B[j++] = b;
      }
      // Preserve the usual single merge for exactly balanced inputs. A
      // rounding discrepancy at the end can move real mass across a long
      // interval even when it is below one ulp of the last atom.
      if (remaining != 0 ||
          std::any_of(_sx.begin() + i, _sx.end(), [&](const Key& k) { return _s1[k.i] > 0; }) ||
          std::any_of(_sy.begin() + j, _sy.end(), [&](const Key& k) { return _s2[k.i] < 0; }))
        normalizedStaircase();
      else
        finishEmptySites(i, j);
    }

    // Parallel sample sort of the points by coordinate (ties by index).
    static void sortKeys(const double *x, int n, std::vector<Key> &s) {
      s.resize(n);
      DEBLAIS_OMP(parallel for schedule(static))
      for (int i = 0; i < n; ++i) s[i].k = x[i], s[i].i = i;
      int T = 1;
#ifdef _OPENMP
      T = omp_get_max_threads();
#endif
      if (T == 1 || n < (1 << 16)) {
        std::sort(s.begin(), s.end());
        return;
      }
      const int nbuck = std::min(4 * T, n / 4096), over = 32;
      std::vector<Key> sample((size_t)nbuck * over);
      for (size_t q = 0; q < sample.size(); ++q) sample[q] = s[(size_t)((double)q * n / sample.size())];
      std::sort(sample.begin(), sample.end());
      std::vector<Key> split(nbuck - 1);
      for (int b = 1; b < nbuck; ++b) split[b - 1] = sample[(size_t)b * over];
      std::vector<std::vector<size_t>> cnt(T, std::vector<size_t>(nbuck + 1, 0));
      std::vector<int> buck(n);
      std::vector<Key> out(n);
      std::vector<size_t> start(nbuck + 1, 0);
      DEBLAIS_OMP(parallel num_threads(T))
      {
        const int t = omp_get_thread_num();
        std::vector<size_t> &c = cnt[t];
        DEBLAIS_OMP(for schedule(static))
        for (int i = 0; i < n; ++i) {
          buck[i] = (int)(std::upper_bound(split.begin(), split.end(), s[i]) - split.begin());
          ++c[buck[i]];
        }
        DEBLAIS_OMP(single)
        {
          size_t pos = 0;
          for (int b = 0; b < nbuck; ++b) {
            start[b] = pos;
            for (int q = 0; q < T; ++q) {
              const size_t k = cnt[q][b];
              cnt[q][b] = pos;
              pos += k;
            }
          }
          start[nbuck] = pos;
        }
        DEBLAIS_OMP(for schedule(static))
        for (int i = 0; i < n; ++i) out[c[buck[i]]++] = s[i];
        DEBLAIS_OMP(for schedule(dynamic, 1))
        for (int b = 0; b < nbuck; ++b) std::sort(out.begin() + start[b], out.begin() + start[b + 1]);
      }
      s.swap(out);
    }

    // Cumulative masses in sorted order, by fixed blocks.
    void cumulate(const double *m, const std::vector<Key> &s, double sign, std::vector<Sum> &C) const {
      const int n = (int)s.size(), nb = (n + BLOCK - 1) / BLOCK;
      C.resize(n);
      std::vector<Sum> tot(nb + 1, 0);
      DEBLAIS_OMP(parallel for schedule(static))
      for (int b = 0; b < nb; ++b) {
        Sum acc = 0;
        for (int i = b * BLOCK, e = std::min(n, i + BLOCK); i < e; ++i) C[i] = acc += toSum(sign * m[s[i].i]);
        tot[b + 1] = acc;
      }
      for (int b = 0; b < nb; ++b) tot[b + 1] += tot[b];
      DEBLAIS_OMP(parallel for schedule(static))
      for (int b = 1; b < nb; ++b)
        for (int i = b * BLOCK, e = std::min(n, i + BLOCK); i < e; ++i) C[i] += tot[b];
    }

    // hi[i]: first target whose cumulative mass reaches the one of source i;
    // lo[i]: hi[i-1], or the next one when target hi[i-1] is full. The
    // intervals lo..hi cover the targets and consecutive ones overlap by at
    // most one target: a monotone staircase.
    void staircase() {
      _lo.resize(_n1), _hi.resize(_n1);
      const int nb = (_n1 + BLOCK - 1) / BLOCK;
      DEBLAIS_OMP(parallel for schedule(dynamic, 1))
      for (int b = 0; b < nb; ++b) {
        const int i0 = b * BLOCK, e = std::min(_n1, i0 + BLOCK);
        int j = (int)(std::lower_bound(_B.begin(), _B.end(), _A[i0]) - _B.begin());
        for (int i = i0; i < e; ++i) {
          while (j < _n2 - 1 && _B[j] < _A[i]) ++j;
          _hi[i] = std::min(j, _n2 - 1);
        }
      }
      _hi[_n1 - 1] = _n2 - 1;
      DEBLAIS_OMP(parallel for schedule(static))
      for (int i = 0; i < _n1; ++i) {
        if (i == 0) {
          _lo[i] = 0;
          continue;
        }
        const int p = _hi[i - 1];
        _lo[i] = std::min(_hi[i], p + (_B[p] <= _A[i - 1] ? 1 : 0));
      }
    }

    // A shared target fixes the increment between adjacent source potentials.
    // At a simultaneous exhaustion, Monge gives an interval between the two
    // neighbouring targets. Choose its value closest to zero: a distant
    // unused cross arc need not force enormous cancelling potentials.
    template <typename Cost>
    void dual(Cost c) {
      _u.resize(_n1), _v.resize(_n2);
      const int nb = (_n1 + BLOCK - 1) / BLOCK;
      std::vector<double> tot(nb + 1, 0);
      DEBLAIS_OMP(parallel for schedule(static))
      for (int b = 0; b < nb; ++b) {
        double acc = 0;
        for (int i = b * BLOCK, e = std::min(_n1, i + BLOCK); i < e; ++i) {
          _u[i] = acc;  // potential of i relative to the first source of the block
          if (i + 1 < _n1) {
            const auto increment = [&](int j) { return c(_sx[i].k, _sy[j].k) - c(_sx[i + 1].k, _sy[j].k); };
            double delta = increment(_hi[i]);
            if (_hi[i] < _lo[i + 1] && delta < 0) delta = std::min(0.0, increment(_lo[i + 1]));
            acc += delta;
          }
        }
        tot[b + 1] = acc;
      }
      for (int b = 0; b < nb; ++b) tot[b + 1] += tot[b];
      DEBLAIS_OMP(parallel for schedule(static))
      for (int b = 0; b < nb; ++b)
        for (int i = b * BLOCK, e = std::min(_n1, i + BLOCK); i < e; ++i) {
          _u[i] += tot[b];
          // the target shared with the previous source is written by that one
          for (int j = _lo[i] + (i > 0 && _lo[i] == _hi[i - 1] ? 1 : 0); j <= _hi[i]; ++j) _v[j] = c(_sx[i].k, _sy[j].k) + _u[i];
        }
    }

    template <typename Cost>
    long double sourceIncrement(Cost c, int i, int j) const {
      const long double x = _sx[i].k, next = _sx[i + 1].k, y = _sy[j].k;
      if constexpr (std::is_same_v<Cost, SqDist1D>)
        return (x - next) * ((x - y) + (next - y));
      return c(x, y) - c(next, y);
    }

    // For left <= j <= right, C(i,j)-C(i+1,j) is nondecreasing (Monge).
    // For a target owned by a later row, its violation at i is bounded by
    // its support violation plus the intervening du - upper increments.
    // For an earlier owner the increments are lower - du. The maximum sum
    // of a contiguous interval in either direction bounds every pair.
    template <bool refined = false, typename Cost>
    bool checkDual(Cost c) {
      long double left = 0, right = 0, path = 0, support_violation = 0, support_error = 0;
      long double mass = 0, primal = 0, gap = 0;
      _residual = std::numeric_limits<double>::infinity();
      const long double total = std::accumulate(_s1, _s1 + _n1, 0.0L);
      const long double threshold = 1e-12L * _cost / (total * _n1);
      Expansion<long double> words;
      // Reduced cost on a support arc, or its difference across adjacent
      // sources. Return an absolute rounding allowance along with the value.
      const auto residual = [&](int i, int j, long double arc, bool difference, long double& error) {
        const long double x = _sx[i].k, y = _sy[j].k;
        const long double other = difference ? _u[i + 1] : _v[j];
        const long double price_delta = (long double)_u[i] - other;
        long double cost_delta = arc, cost_scale = arc;
        if (difference) {
          const long double next = _sx[i + 1].k;
          if constexpr (std::is_same_v<Cost, SqDist1D>) {
            // Difference of squares. Bound the rounding of the sum even
            // when the two offsets from the shared target have opposite signs.
            cost_delta = sourceIncrement(c, i, j);
            cost_scale = std::abs(x - next) * (std::abs(x - y) + std::abs(next - y));
          } else {
            const long double next_arc = c(next, y);
            cost_delta -= next_arc;
            cost_scale += next_arc;
          }
        }
        // Subtract the stored prices first. Rounding is relative to their
        // difference, even when both prices carry a large common gauge.
        const long double value = cost_delta + price_delta;
        error = 16 * std::numeric_limits<long double>::epsilon() *
                (cost_scale + std::abs(price_delta));
        if constexpr (std::is_same_v<Cost, SqDist1D>) {
          // In the binary64 recovery pass, an allowance on every boundary
          // can swamp the total even when the signed residuals cancel.
          if (error > threshold && (refined || std::abs(value) <= 4 * error)) {
            words.clear();
            addSquaredDifference(words, x, y, 1);
            if (difference) addSquaredDifference(words, _sx[i + 1].k, y, -1);
            words.add(_u[i]);
            words.add(-other);
            const long double precise = words.value();
            error = 4 * std::numeric_limits<long double>::epsilon() * std::abs(precise);
            return precise;
          }
        }
        return value;
      };
      for (int i = 0; i < _n1; ++i) {
        for (int j = _lo[i]; j <= _hi[i]; ++j) {
          const long double arc = c((long double)_sx[i].k, (long double)_sy[j].k);
          long double error;
          const long double reduced = residual(i, j, arc, false, error);
          if (!std::isfinite(reduced) || !std::isfinite(error)) return false;
          support_violation = std::max(support_violation, error - reduced);
          const long double f = flow(i, j);
          if (f > 0) {
            mass += f;
            primal += f * arc;
            gap += f * (std::abs(reduced) + error);
            support_error = std::max(support_error, std::abs(reduced) + error);
          }
        }
        if (i + 1 == _n1) continue;
        long double error;
        const auto boundary = [&](int j) {
          return residual(i, j, c((long double)_sx[i].k, (long double)_sy[j].k), true, error);
        };
        const long double low = boundary(_hi[i]);
        const long double over_left = low + error;
        const long double high = _lo[i + 1] == _hi[i] ? low : boundary(_lo[i + 1]);
        const long double over_right = error - high;
        if (!std::isfinite(over_left) || !std::isfinite(over_right)) return false;
        left = std::max(0.0L, left + over_left);
        right = std::max(0.0L, right + over_right);
        path = std::max({path, left, right});
      }
      const long double violation = support_violation + path;
      _residual = (double)std::max(support_error, violation);
      return gap + mass * violation <= 1e-9L * primal;
    }

    // Recover in a different gauge. Walk outwards from a source median by
    // mass, so a distant light atom does not set the offset on the bulk of
    // the plan. Subtracting a gauge from already rounded potentials would
    // not recover increments which were lost in the original prefix sum.
    template <typename Cost>
    void anchoredDual(Cost c) {
      long double total = 0, prefix = 0;
      for (int i = 0; i < _n1; ++i) total += _s1[i];
      int anchor = 0;
      while (anchor + 1 < _n1 && (prefix += _s1[_sx[anchor].i]) < total / 2) ++anchor;
      long double acc = 0;
      Expansion<long double> increments;
      const auto advance = [&](int i, int direction) {
        int j = _hi[i];
        long double step = sourceIncrement(c, i, j);
        if (j != _lo[i + 1] && step < 0) {
          j = _lo[i + 1];
          step = sourceIncrement(c, i, j);
          if (step > 0) return (double)acc;
        }
        if constexpr (std::is_same_v<Cost, SqDist1D> && narrow_precision) {
          // Preserve both the square tails and the prefix-sum tail. Each
          // published binary64 price rounds once from this common gauge.
          addSquaredDifference(increments, _sx[i].k, _sy[j].k, direction);
          addSquaredDifference(increments, _sx[i + 1].k, _sy[j].k, -direction);
          acc = increments.value();
        } else {
          acc += direction * step;
        }
        return (double)acc;
      };
      _u[anchor] = 0;
      for (int i = anchor - 1; i >= 0; --i) _u[i] = advance(i, -1);
      acc = 0;
      increments.clear();
      for (int i = anchor; i + 1 < _n1; ++i) _u[i + 1] = advance(i, 1);
      DEBLAIS_OMP(parallel for schedule(static))
      for (int i = 0; i < _n1; ++i)
        for (int j = _lo[i] + (i > 0 && _lo[i] == _hi[i - 1] ? 1 : 0); j <= _hi[i]; ++j)
          _v[j] = (double)(c((long double)_sx[i].k, (long double)_sy[j].k) + _u[i]);
    }

    static constexpr bool narrow_precision =
        std::numeric_limits<long double>::digits == std::numeric_limits<double>::digits;

    const double *_x, *_y, *_s1 = nullptr, *_s2 = nullptr, *_original_weights = nullptr;
    bool _normalize_source = false;
    int _n1, _n2;
    double _cost;
    bool _has_pot;
    bool _dual_valid = true;
    double _residual = 0;
    std::vector<Key> _sx, _sy;
    std::vector<Sum> _A, _B;
    std::vector<int> _lo, _hi;
    std::vector<double> _u, _v;
  };


}  // namespace deblais::detail

#endif
