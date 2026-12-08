// SPDX-License-Identifier: MIT OR Apache-2.0
// Shared input validation and marginal preparation for geometric and matrix solves.
#ifndef DEBLAIS_DETAIL_INPUT_HPP
#define DEBLAIS_DETAIL_INPUT_HPP

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "../plan.hpp"
#include "dyadic_objective.hpp"
#include "expansion.hpp"
#include "mass.hpp"
#include "parallel.hpp"

namespace deblais::detail {

    using Clock = std::chrono::steady_clock;
    inline double seconds(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

    /// One side of a problem after validation: the points with a positive
    /// mass, in the order handed to the solver.
    struct Side {
      std::vector<int> index;    ///< position in the cloud of the caller
      std::vector<double> mass;  ///< masses in flow units (see Masses::unit)
      double total = 0;          ///< total mass, in the units of the caller
      bool implicit = false;     ///< the caller supplied a uniform probability measure
      bool uniform = true;       ///< all the positive masses are equal
      bool integral = true;      ///< all the masses are integers
    };

    inline Side readMasses(int n, const double* masses, const std::string& who) {
      Side s;
      if (!masses) {
        s.index.resize(n);
        std::iota(s.index.begin(), s.index.end(), 0);
        s.mass.assign(n, 1.0 / (double)n);
        s.total = 1;
        s.implicit = true;
        s.integral = false;
        return s;
      }
      long double total = 0;
      double first = 0;
      for (int i = 0; i < n; ++i) {
        const double m = masses[i];
        if (!(m >= 0) || !std::isfinite(m))
          throw std::invalid_argument("deblais: the " + who + " masses must be finite and non negative");
        if (m == 0) continue;
        if (s.index.empty()) first = m;
        s.uniform = s.uniform && m == first;
        s.integral = s.integral && m == std::floor(m);
        s.index.push_back(i);
        s.mass.push_back(m);
        total += m;
      }
      if (s.index.empty()) throw std::invalid_argument("deblais: the " + who + " masses are all zero");
      s.total = (double)total;
      if (!std::isfinite(s.total))
        throw std::invalid_argument("deblais: the " + who + " total mass exceeds the numeric range");
      return s;
    }

    inline void checkPoints(const Cloud& c, int dim, const char* name) {
      const std::string who(name);
      if (c.size == 0) throw std::invalid_argument("deblais: the " + who + " cloud is empty");
      if (c.size >= (std::size_t)1 << 29) throw std::invalid_argument("deblais: the " + who + " cloud has 2^29 points or more");
      if (!c.points) throw std::invalid_argument("deblais: the " + who + " points are null");
      const int n = (int)c.size;
      bool finite = true;
      DEBLAIS_OMP(parallel for schedule(static) reduction(&& : finite) if (n >= 100000))
      for (int i = 0; i < n; ++i)
        for (int d = 0; d < dim; ++d) finite = finite && std::isfinite(c.points[(std::size_t)i * dim + d]);
      if (!finite) throw std::invalid_argument("deblais: the " + who + " points contain a NaN or an infinite coordinate");
    }

    template <int D>
    Side readSide(const Cloud& c, const char* name) {
      checkPoints(c, D, name);
      return readMasses((int)c.size, c.masses, name);
    }

    /// Brings the masses of both sides to the flow units of the solver.
    /// Returns the mass of one flow unit, in the units of the caller.
    ///   - uniform masses on both sides: integers n2 / g and n1 / g (g: gcd),
    ///     by default only when n1 = n2;
    ///   - balanced integer masses below the limit: keep their original units.
    ///     In automatic mode the simplex can perturb nonuniform masses during
    ///     optimization, then recover exact flows in these units;
    ///   - otherwise reals, the targets being rescaled to the total of the sources.
    /// Sets integer when the plan must carry integer multiples of the returned unit.
    inline double balance(Side& s, Side& t, Flows flows, double mass_tolerance, double limit, bool& integer) {
      if (!std::isfinite(mass_tolerance) || mass_tolerance < 0)
        throw std::invalid_argument("deblais: mass_tolerance must be finite and nonnegative");
      const long double scale = std::max(s.total, t.total);
      const long double gap = std::abs((long double)s.total - t.total);
      bool unbalanced = gap > mass_tolerance * scale;
      // Away from the threshold the rounded totals decide the comparison.
      // Near it, sum the original inputs exactly and compare before rounding
      // either total. This also makes a zero tolerance independent of order.
      const long double uncertainty = 4 * (std::numeric_limits<double>::epsilon() +
          std::numeric_limits<long double>::epsilon() * std::max(s.mass.size(), t.mass.size())) * scale;
      if (mass_tolerance < 1 && std::abs(gap - mass_tolerance * scale) <= uncertainty) {
        const auto exactTotal = [](const Side& side) {
          Expansion<long double> sum;
          if (side.implicit) sum.add(1);
          else for (double m : side.mass) sum.add(m);
          return sum;
        };
        auto a = exactTotal(s), b = exactTotal(t);
        s.total = (double)a.value();
        t.total = (double)b.value();
        auto difference = a;
        difference.addScaled(b, -1);
        const long double delta = difference.value();
        if (delta == 0 || mass_tolerance == 0) {
          unbalanced = delta != 0;
        } else {
          // A subnormal product can lose the tail even of an fma. Compare
          // |A-B| and tolerance * max(A,B) without an exponent-range limit.
          const int sign = delta > 0 ? 1 : -1;
          DyadicObjective margin;
          difference.forEachTerm([&](long double v) { margin.add(DyadicObjective::fromFloating(v), sign); });
          const DyadicObjective tolerance(mass_tolerance);
          const auto& larger = sign > 0 ? a : b;
          larger.forEachTerm([&](long double v) {
            margin.addProduct(DyadicObjective::fromFloating(v), tolerance, -1);
          });
          unbalanced = margin.sign() > 0;
        }
      }
      if (unbalanced)
        throw std::invalid_argument("deblais: the total masses differ (" + std::to_string(s.total) + " and " +
                                    std::to_string(t.total) + "): the problem must be balanced");
      // Uniform masses on clouds of different sizes: real flows by default. The
      // integer masses n2 / g and n1 / g make most pivots degenerate (200 000
      // and 800 000 points: 1.3 to 2.6 times slower than with real flows).
      const bool uneven = s.uniform && t.uniform && s.mass.size() != t.mass.size();
      const bool want = flows == Flows::integer || (flows == Flows::automatic && !uneven);
      if (want && s.uniform && t.uniform) {
        const std::size_t n1 = s.mass.size(), n2 = t.mass.size(), g = std::gcd(n1, n2);
        const double total = (double)(n1 / g) * (double)n2;
        const double unit = s.total / total;
        // A subnormal flow unit can round by a large fraction. Multiplying
        // it back must recover the uniform source mass in the caller's units.
        const bool representable = std::isnormal(unit) ||
            (unit > 0 && (long double)unit * (n2 / g) == s.mass.front());
        if (total < limit && representable) {
          std::fill(s.mass.begin(), s.mass.end(), (double)(n2 / g));
          std::fill(t.mass.begin(), t.mass.end(), (double)(n1 / g));
          integer = true;
          return unit;
        }
      }
      if (want && s.integral && t.integral && s.total == t.total && s.total < limit) {
        integer = true;
        return 1;
      }
      if (flows == Flows::integer)
        throw std::invalid_argument("deblais: Flows::integer needs uniform or integer masses, of a total below " +
                                    std::to_string(limit));
      integer = false;
      if (s.total != t.total)
        for (double& m : t.mass) m = rescaleMass(m, s.total, t.total);
      return 1;
    }

}  // namespace deblais::detail

#endif
