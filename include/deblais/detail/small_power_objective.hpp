// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_SMALL_POWER_OBJECTIVE_HPP
#define DEBLAIS_DETAIL_SMALL_POWER_OBJECTIVE_HPP

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>
#include <vector>

#include "cost.hpp"
#include "dyadic_objective.hpp"

namespace deblais::detail {

  struct WeightedSquare {
    DyadicObjective square, mass;
  };

  inline void combineEqualSquares(std::vector<WeightedSquare>& routes) {
    std::sort(routes.begin(), routes.end(), [](const auto& a, const auto& b) { return a.square.compare(b.square) < 0; });
    std::size_t kept = 0;
    for (std::size_t i = 0; i < routes.size(); ++i) {
      if (kept && routes[kept - 1].square.compare(routes[i].square) == 0) routes[kept - 1].mass.add(routes[i].mass);
      else {
        if (kept != i) routes[kept] = std::move(routes[i]);
        ++kept;
      }
    }
    routes.resize(kept);
    routes.erase(std::remove_if(routes.begin(), routes.end(), [](const auto& r) { return !r.mass.sign(); }), routes.end());
  }

  // Fixed-point arithmetic for a few ambiguous output rounding boundaries.
  // Truncation costs less than one unit 2^-precision per operation.
  struct SmallPowerSeries {
    int precision;

    DyadicObjective product(const DyadicObjective& a, const DyadicObjective& b) const {
      DyadicObjective v;
      v.addProduct(a, b);
      v.truncateFraction(precision);
      return v;
    }

    DyadicObjective reciprocal(const DyadicObjective& d) const {
      DyadicObjective x(roundedDyadicRatio(DyadicObjective(1), d));
      for (int valid = 48; valid < precision + 8; valid *= 2) {
        DyadicObjective residual(1);
        residual.add(product(x, d), -1);
        x.add(product(x, residual));
      }
      return x;
    }

    // log(m) = 2 atanh(z), z=(m-1)/(m+1). Here |z| <= 1/3.
    DyadicObjective logFromRatio(const DyadicObjective& z) const {
      const auto step = product(z, z);
      DyadicObjective term = z, sum = z;
      for (int k = 3; ; k += 2) {
        term = product(term, step);
        if (!term.sign()) return sum.shifted(1);
        sum.add(term.divideSmall(k, precision));
      }
    }

    DyadicObjective logRadius(const DyadicObjective& square) const {
      int e = square.binaryExponent();
      auto m = square.shifted(-e);
      if (m.compare(DyadicObjective(1.5)) > 0) {
        ++e;
        m = m.shifted(-1);
      }
      DyadicObjective num = m, den = m;
      num.add(DyadicObjective(1), -1);
      den.add(DyadicObjective(1));
      auto log = logFromRatio(product(num, reciprocal(den)));
      if (e != 0) {
        // At most seven precisions are used. Share the constant across all
        // routes and calls on this thread, and skip it for radii near one.
        static thread_local std::map<int, DyadicObjective> constants;
        auto found = constants.find(precision);
        if (found == constants.end())
          found = constants.emplace(precision, logFromRatio(DyadicObjective(1).divideSmall(3, precision))).first;
        log.addProduct(found->second, DyadicObjective(e));
      }
      return log.shifted(-1);
    }

    // expm1(p*h)/p = h + h*(p*h)/2 + ... . Keeping the factor p
    // outside the sum preserves a correction even below binary64 range.
    DyadicObjective correction(const DyadicObjective& square, const DyadicObjective& power) const {
      const auto h = logRadius(square);
      const auto step = product(power, h);
      DyadicObjective sum = h, term = h;
      for (int k = 2; ; ++k) {
        term = product(term, step).divideSmall(k, precision);
        if (!term.sign()) return sum;
        sum.add(term);
      }
    }
  };

  template <int D>
  double roundedSmallPowerCost(const Cloud& source, const Cloud& target, const Plan& plan) {
    const DyadicObjective one(1), power(plan.p);
    DyadicObjective base, absolute;
    const auto points = [&](const Cloud& c, int i) { return c.points + std::size_t(i) * D; };
    for (std::size_t k = 0; k < plan.size(); ++k) {
      const double* x = points(source, plan.source[k]);
      if (plan.mass[k] == 0 || std::equal(x, x + D, points(target, plan.target[k]))) continue;
      base.add(DyadicObjective(plan.mass[k]));
      absolute.add(DyadicObjective(std::abs(plan.mass[k])));
    }
    const auto bounds = [&](const DyadicObjective& center, const DyadicObjective& radius) {
      auto low = center, high = center;
      low.add(radius, -1);
      high.add(radius);
      return std::make_pair(roundedDyadicRatio(low, one), roundedDyadicRatio(high, one));
    };
    DyadicObjective scale;
    scale.addProduct(absolute, power);
    // |expm1(p*h)| <= 2048*p. The usual positive objective already
    // rounds uniquely without evaluating any logarithms.
    auto interval = bounds(base, scale.shifted(11));
    const auto same = [](const auto& pair) {
      return pair.first == pair.second && std::signbit(pair.first) == std::signbit(pair.second);
    };
    if (same(interval)) return interval.first;

    std::vector<WeightedSquare> routes;
    for (std::size_t k = 0; k < plan.size(); ++k) {
      if (plan.mass[k] == 0) continue;
      auto square = dyadicSquaredCost<D>(points(source, plan.source[k]), points(target, plan.target[k]));
      if (square.sign() && square.compare(one)) routes.push_back({std::move(square), DyadicObjective(plan.mass[k])});
    }
    combineEqualSquares(routes);
    if (routes.empty()) return roundedDyadicRatio(base, one);

    const int direction = routes.front().mass.sign() * routes.front().square.compare(one);
    if (std::all_of(routes.begin(), routes.end(), [&](const auto& r) {
          return r.mass.sign() * r.square.compare(one) == direction;
        })) {
      double closest = roundedDyadicRatio(base, one, direction);
      if (!base.sign() && direction < 0) closest = -0.;
      if (same(std::make_pair(closest, direction > 0 ? interval.second : interval.first))) return closest;
    }

    for (int bits = 96; ; bits *= 2) {
      SmallPowerSeries series{bits};
      DyadicObjective first, center = base;
      for (const auto& route : routes) first.addProduct(route.mass, series.correction(route.square, power));
      center.addProduct(first, power);
      // At <=6144 bits there are fewer than 2048 atanh terms. Their
      // truncation errors accumulate linearly (|z| <= 1/3); the binary
      // exponent in log(S) is at most 2150. The expm1 series has
      // |step| < .19, so 2^26 fixed-point units cover both evaluations.
      interval = bounds(center, scale.shifted(26 - bits));
      if (same(interval)) return interval.first;
      if (bits >= 6144) {
        if (std::any_of(plan.mass.begin(), plan.mass.end(), [](double m) { return m < 0; }))
          return std::numeric_limits<double>::quiet_NaN();
        return roundedDyadicRatio(center, one);
      }
    }
  }
}  // namespace deblais::detail

#endif
