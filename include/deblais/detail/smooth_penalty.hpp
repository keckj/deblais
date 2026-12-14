// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Unbalanced transport between two point clouds with a smooth penalty on the marginals,
//
//     min over P >= 0 of  <C, P> + psi_1(P 1) + psi_2(P^T 1),
//
// psi being lambda times the Kullback-Leibler divergence to the masses given, or lambda / 2
// times the squared distance to them. The forest simplex (forest_simplex.hpp) finds the exact
// plan from any forest; this file gives it a forest close to the optimal one. A divergence given
// by its function is solved through quadratic problems (solveCurves, at the end).
//
// The potentials are predicted first, without any transport:
//   - for the squared distance in dimension 3 at most, from the masses seen on a grid (a
//     screened Poisson equation, smoothGuess), in the frame where the targets are moved by the
//     mean step of the plan of a small problem (shiftedGuess), against the potentials of a
//     finer small problem carried to the points (bestGuess);
//   - for the other costs, from a small problem on cells of equal counts (coneGuess).
// The marginals that the predicted potentials ask for are then transported exactly by the
// balanced solver (balancedForest), or by its multiscale start alone when the plan is made of
// many pieces (earlyForest), and the forest of that plan starts the simplex. A plan that moves
// nothing starts from single nodes instead (coldStart).
#ifndef DEBLAIS_DETAIL_SMOOTH_PENALTY_HPP
#define DEBLAIS_DETAIL_SMOOTH_PENALTY_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../solve.hpp"
#include "forest_simplex.hpp"

namespace deblais::detail::forest {

/// A problem, node by node: the sources, then the targets.
/// 1 - exp(-s) (1 + s): the Kullback-Leibler divergence of exp(-s) from 1, what a unit of mass
/// pays at the potential s (in units of the penalty). By its series near 0, where the closed
/// form cancels: the sum over k >= 2 of (-1)^k (k - 1) s^k / k!.
inline double divergenceAt(double s) {
  if (!(s < INF)) return 1;
  if (std::abs(s) > 0.25) return 1 - std::exp(-s) * (1 + s);
  double power = s * s / 2, sum = 0;
  for (int k = 2; k < 20; ++k) {
    sum += (k % 2 ? -(k - 1) : k - 1) * power;
    power *= s / (k + 1);
  }
  return sum;
}

/// Points of the clouds of a formula moved where the formula is |x - y|^p between them.
struct Native {
  const double* x = nullptr;  // n1 points of dim coordinates
  const double* y = nullptr;  // n2 points
  int dim = 0;
  double p = 2;
};

struct Small;

/// A node of mass m and compliance c at the potential pi holds m - c pi (quadratic penalty
/// (x - m)^2 / (2 c)) or m exp(-c pi) (Kullback-Leibler penalty KL(x | m) / c).
struct Problem {
  int n1 = 0, n2 = 0, dim = 0;
  int kind = 0;  // 0: quadratic, 1: Kullback-Leibler, 2: given by its function (curve), 3: by its laws of terms
  double p = 2;
  const double* x = nullptr;  // n1 points of dim coordinates
  const double* y = nullptr;  // n2 points
  // The costs of the pairs, n1 rows of n2 (a matrix, or rows written on demand), in place of the
  // points: no geometry is then read, no start is predicted from one, and the simplex prices
  // every pair. nullptr: |x - y|^p.
  const Given* dense = nullptr;
  // A formula that is |x - y|^p between other points (SymbolicCost::power): the start is
  // that of those points, as two clouds, and the solve then prices the formula itself.
  // nullptr: none.
  const Native* native = nullptr;
  const double* m = nullptr;               // n1 + n2 masses
  const double* c = nullptr;               // n1 + n2 compliances
  const PenaltyFunction* curve = nullptr;  // kind 2: the divergence of the sources, then of the targets
  double cap = INF;                        // kind 2: no node holds more than this, whatever its divergence asks for
  // kind 2: a mass that the divergence of each node holds, where it does not hold the mass of the
  // node itself (a pole or a wall under it, a range that starts above it). nullptr: the masses.
  const double* ref = nullptr;
  // kind 3, and kind 2 if it has them: the laws of terms of the sources, then of the targets, in
  // the potentials of the nodes. Under kind 3, m is the mass of each node at the potential zero,
  // and wall the potential from which it holds nothing (INF: none).
  const TermSide* law = nullptr;
  const double* wall = nullptr;
  bool near = false;   // the laws follow the functions from near and are not theirs: a start, where it pays
  bool model = false;  // a quadratic model of a divergence given by its function (solveCurves)
  // Potentials to start from, one a node, under the squared distance in dimension 3 at most:
  // no other prediction is made. nullptr: none.
  const double* hint = nullptr;
  // The arcs of a plan to start from (Options::start_source): a source in [0, n1) and a target
  // in [n1, n) each. solveArrays starts from the forest of their support, at the potentials
  // zero, in place of any prediction; a problem of other nodes leaves them. nullptr: none.
  const int* start_u = nullptr;
  const int* start_v = nullptr;
  int start_arcs = 0;
  // With the arcs of a plan, kind 1: the same problem with one point a cell, solved
  // (coarseSmall). The forest of the plan is given up when it is far from what it predicts
  // (nearStart): the solve then returns Report::given_up. nullptr: the forest is kept.
  const Small* afar = nullptr;
  int n() const { return n1 + n2; }
};

/// Mass that a node holds at a potential, as the forest counts it (negative below zero for the
/// quadratic penalty: such a node is one that the simplex has still to take out of its tree).
inline double rawMass(int kind, double m, double c, double pot) {
  if (kind == 0) return m - c * pot;
  return m > 0 ? m * std::exp(-c * pot) : 0.0;
}

/// The same, never negative.
inline double massAt(int kind, double m, double c, double pot) {
  return std::max(rawMass(kind, m, c, pot), 0.0);
}

/// Value at the potential g of a law of terms of coefficients coef, and its slope if asked for.
inline double termValue(const TermSide& side, const double* coef, double g, double* slope = nullptr) {
  double sum = 0, d = 0;
  for (int j = 0; j < side.terms; ++j) {
    const int deg = side.degree[j];
    double value = 0, down = 0;
    for (int r = deg; r >= 0; --r) {
      down = down * g + value;
      value = value * g + coef[r];
    }
    coef += deg + 1;
    const double e = side.rate[j] != 0 ? std::exp(side.rate[j] * g) : 1.0;
    sum += value * e;
    d += (down + side.rate[j] * value) * e;
  }
  if (slope) *slope = d;
  return sum;
}

/// Integral of a law of terms from 0 to x.
inline double termIntegral(const TermSide& side, const double* coef, double x) {
  double sum = 0;
  for (int j = 0; j < side.terms; ++j) {
    const int deg = side.degree[j];
    const double rate = side.rate[j], z = rate * x;
    if (rate == 0) {
      double power = x;
      for (int r = 0; r <= deg; ++r, power *= x) sum += coef[r] * power / (r + 1);
    } else if (std::abs(z) < 1) {
      double power = x;  // x^(r + 1) times the series of the integral of g^r exp(z g) over [0, 1]
      for (int r = 0; r <= deg; ++r, power *= x) {
        double series = 0, term = 1;
        for (int k = 0; k < 24; ++k) {
          series += term / (k + r + 1);
          term *= z / (k + 1);
        }
        sum += coef[r] * power * series;
      }
    } else {
      const double e = std::exp(z);
      double part = std::expm1(z) / rate, power = 1;  // by parts, one degree after the other
      sum += coef[0] * part;
      for (int r = 1; r <= deg; ++r) {
        power *= x;
        part = (power * e - r * part) / rate;
        sum += coef[r] * part;
      }
    }
    coef += deg + 1;
  }
  return sum;
}

/// The coefficients of the law of a node (kind 3).
inline const double* termsOf(const Problem& P, int u) {
  const int s = u >= P.n1;
  return P.law[s].coef + (std::size_t)(u - (s ? P.n1 : 0)) * P.law[s].width();
}

/// Mass that a node of a problem holds at a potential, as its forest counts it.
inline double rawMass(const Problem& P, int u, double pot) {
  if (P.kind != 3) return rawMass(P.kind, P.m[u], P.c[u], pot);
  return pot < P.wall[u] ? termValue(P.law[u >= P.n1], termsOf(P, u), pot) : 0.0;
}

/// The same, never negative.
inline double massAt(const Problem& P, int u, double pot) {
  return std::max(rawMass(P, u, pot), 0.0);
}

/// Mass that a node loses per unit of potential, at the potential zero.
inline double giveOf(const Problem& P, int u) {
  if (P.kind == 0) return P.c[u];
  if (P.kind == 1) return P.c[u] * P.m[u];
  double slope = 0;
  termValue(P.law[u >= P.n1], termsOf(P, u), std::min(0.0, P.wall[u]), &slope);
  return slope < 0 ? -slope : 0.0;
}

inline bool allFinite(const std::vector<double>& values) {
  bool finite = true;
  const std::int64_t n = (std::int64_t)values.size();
  DEBLAIS_OMP(parallel for schedule(static) reduction(&& : finite) if (n >= 65536))
  for (std::int64_t k = 0; k < n; ++k) finite = finite && std::isfinite(values[k]);
  return finite;
}

/// Root of f between a and b, where it takes the values fa and fb of opposite signs (Brent).
template <class F>
double brent(F&& f, double a, double b, double fa, double fb, double xtol, double rtol) {
  double xpre = a, xcur = b, xblk = 0, fpre = fa, fcur = fb, fblk = 0, spre = 0, scur = 0;
  if (fpre == 0) return xpre;
  if (fcur == 0) return xcur;
  for (int turn = 0; turn < 200; ++turn) {
    if (fpre != 0 && fcur != 0 && std::signbit(fpre) != std::signbit(fcur)) {
      xblk = xpre;
      fblk = fpre;
      spre = scur = xcur - xpre;
    }
    if (std::abs(fblk) < std::abs(fcur)) {
      xpre = xcur;
      xcur = xblk;
      xblk = xpre;
      fpre = fcur;
      fcur = fblk;
      fblk = fpre;
    }
    const double delta = (xtol + rtol * std::abs(xcur)) / 2, sbis = (xblk - xcur) / 2;
    if (fcur == 0 || std::abs(sbis) < delta) return xcur;
    if (std::abs(spre) > delta && std::abs(fcur) < std::abs(fpre)) {
      double stry;
      if (xpre == xblk) {
        stry = -fcur * (xcur - xpre) / (fcur - fpre);
      } else {
        const double dpre = (fpre - fcur) / (xpre - xcur), dblk = (fblk - fcur) / (xblk - xcur);
        stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre));
      }
      if (2 * std::abs(stry) < std::min(std::abs(spre), 3 * std::abs(sbis) - delta)) {
        spre = scur;
        scur = stry;
      } else {
        spre = scur = sbis;
      }
    } else {
      spre = scur = sbis;
    }
    xpre = xcur;
    fpre = fcur;
    xcur += std::abs(scur) > delta ? scur : (sbis > 0 ? delta : -delta);
    fcur = f(xcur);
    if (!(fcur == fcur)) return xpre;
  }
  return xcur;
}

/// Shifts the potentials (sources down, targets up, by one number) so that both sides ask for
/// the same total. The shift keeps feasible potentials feasible, and it is the best one for
/// the dual value. Left as they are when no shift balances the sides.
inline void level(const Problem& P, double* pot) {
  const int n1 = P.n1, n = P.n();
  bool free = false;
  for (int u = 0; u < n && !free; ++u) free = P.c[u] > 0;
  if (!free) return;
  const auto excess = [&](double t) {  // targets less sources: decreasing
    double sum = 0;
    DEBLAIS_OMP(parallel for schedule(static) reduction(+ : sum) if (n >= 65536))
    for (int u = 0; u < n; ++u) sum += u < n1 ? -massAt(P, u, pot[u] - t) : massAt(P, u, pot[u] + t);
    return sum;
  };
  double lo = -1, hi = 1;
  for (int k = 0; k < 200 && !(excess(lo) >= 0); ++k) lo *= 2;
  for (int k = 0; k < 200 && !(excess(hi) <= 0); ++k) hi *= 2;
  const double at_lo = excess(lo), at_hi = excess(hi);
  if (!std::isfinite(at_lo) || !std::isfinite(at_hi) || at_lo * at_hi > 0) return;
  const double t = brent(excess, lo, hi, at_lo, at_hi, 1e-15, 1e-15);
  if (!std::isfinite(t)) return;
  DEBLAIS_OMP(parallel for schedule(static) if (n >= 65536))
  for (int u = 0; u < n; ++u) pot[u] += u < n1 ? -t : t;
}

/// Step in [0, 1] along a direction that raises the dual value the most (it is concave).
inline double bestStep(const Problem& P, const double* pot, const double* direction) {
  const int n = P.n();
  const auto slope = [&](double t) {
    double sum = 0;
    DEBLAIS_OMP(parallel for schedule(static) reduction(+ : sum) if (n >= 65536))
    for (int u = 0; u < n; ++u) sum += direction[u] * massAt(P, u, pot[u] + t * direction[u]);
    return sum;
  };
  const double at_one = slope(1.0);
  if (at_one >= 0) return 1.0;
  const double at_zero = slope(0.0);
  if (at_zero <= 0) return 0.0;
  if (!std::isfinite(at_one) || !std::isfinite(at_zero)) return 0.0;
  return brent(slope, 0.0, 1.0, at_zero, at_one, 1e-6, 4 * std::numeric_limits<double>::epsilon());
}

/// Dual value of potentials: a lower bound of the optimum when they are feasible.
inline double dualValue(const Problem& P, const double* pot) {
  const int n = P.n();
  double sum = 0;
  DEBLAIS_OMP(parallel for schedule(static) reduction(+ : sum) if (n >= 65536))
  for (int u = 0; u < n; ++u) {
    const double m = P.m[u], c = P.c[u];
    if (P.kind == 3) {  // the integral of the mass from the potential zero
      const TermSide& side = P.law[u >= P.n1];
      const double w = P.wall[u];
      sum +=
          termIntegral(side, termsOf(P, u), std::min(pot[u], w)) - (w < 0 ? termIntegral(side, termsOf(P, u), w) : 0.0);
      continue;
    }
    if (P.kind == 0)
      sum += m * pot[u] - c * pot[u] * pot[u] / 2;
    else if (m > 0)
      sum += c > 0 ? -m * std::expm1(-c * pot[u]) / c : m * pot[u];
  }
  return sum;
}

/// |x - y|^p between two points.
inline double costOf(const double* x, const double* y, int dim, double p) {
  double d2 = 0;
  for (int k = 0; k < dim; ++k) d2 += (x[k] - y[k]) * (x[k] - y[k]);
  return power(d2, p);
}

/// Cost of the pair of the source i and the target j of a problem.
inline double costOf(const Problem& P, int i, int j) {
  if (P.dense) return P.dense->at(i, j);
  return costOf(P.x + (std::size_t)i * P.dim, P.y + (std::size_t)j * P.dim, P.dim, P.p);
}

/// For nodes of the side s (0: sources, 1: targets), the least over the nodes of the other side
/// of the cost of the pair minus the value G of that node, and the node where it is found, if
/// asked for. who: the nodes, counted in their side (nullptr: all of them, in order); G: one
/// value per node of the other side. Without a node on the other side: INF, and -1.
inline void leastOf(const Problem& P, int s, int count, const int* who, const double* G, double* out,
                    int* arg = nullptr) {
  const int others = s ? P.n1 : P.n2;
  if (P.dense && P.dense->formula) {
    // A formula of the points that grows with their gaps: boxes over the other side.
    const forest::Formula& c = *P.dense->formula;
    const double* points = s ? c.y : c.x;
    std::vector<double> at;
    if (who) {
      at.resize((std::size_t)count * c.dim);
      for (int k = 0; k < count; ++k)
        for (int d = 0; d < c.dim; ++d) at[(std::size_t)k * c.dim + d] = points[(std::size_t)who[k] * c.dim + d];
      points = at.data();
    }
    forest::transformFormula(c, s == 1, count, points, others, s ? c.x : c.y, G, out, arg);
    return;
  }
  if (!P.dense) {
    const double* points = s ? P.y : P.x;
    std::vector<double> at;
    if (who) {
      at.resize((std::size_t)count * P.dim);
      for (int k = 0; k < count; ++k)
        for (int d = 0; d < P.dim; ++d) at[(std::size_t)k * P.dim + d] = points[(std::size_t)who[k] * P.dim + d];
      points = at.data();
    }
    transform(count, points, others, s ? P.x : P.y, G, P.dim, P.p, out, arg);
    return;
  }
  if (others == 0) {
    for (int k = 0; k < count; ++k) {
      out[k] = INF;
      if (arg) arg[k] = -1;
    }
    return;
  }
  const std::size_t n2 = (std::size_t)P.n2;
  if (s == 0) {  // a source reads its row
    DEBLAIS_OMP(parallel if ((std::size_t)count * n2 >= 65536))
    {
      std::vector<double> room(P.dense->dense ? 0 : n2);
      DEBLAIS_OMP(for schedule(static))
      for (int k = 0; k < count; ++k) {
        const double* row = P.dense->row(who ? who[k] : k, room.data());
        double best = INF;
        int where = 0;
        for (int j = 0; j < P.n2; ++j)
          if (row[j] - G[j] < best) best = row[j] - G[j], where = j;
        out[k] = best;
        if (arg) arg[k] = where;
      }
    }
    return;
  }
  if (!P.dense->dense) {
    // Rows written on demand: each is written once, and the threads keep the least of theirs.
    for (int k = 0; k < count; ++k) {
      out[k] = INF;
      if (arg) arg[k] = 0;
    }
    DEBLAIS_OMP(parallel if ((std::size_t)count * P.n1 >= 65536))
    {
      std::vector<double> room(n2), best(count, INF);
      std::vector<int> where(count, 0);
      DEBLAIS_OMP(for schedule(static) nowait)
      for (int i = 0; i < P.n1; ++i) {
        const double* row = P.dense->row(i, room.data());
        for (int k = 0; k < count; ++k) {
          const double v = row[who ? who[k] : k] - G[i];
          if (v < best[k]) best[k] = v, where[k] = i;
        }
      }
      DEBLAIS_OMP(critical)
      for (int k = 0; k < count; ++k)
        if (best[k] < out[k] || (best[k] == out[k] && where[k] < (arg ? arg[k] : 0))) {
          out[k] = best[k];
          if (arg) arg[k] = where[k];
        }
    }
    return;
  }
  // The targets read their columns: by blocks of them, each over the rows in order.
  const int block = 256, blocks = (count + block - 1) / block;
  DEBLAIS_OMP(parallel for schedule(static) if ((std::size_t)count * P.n1 >= 65536))
  for (int b = 0; b < blocks; ++b) {
    const int from = b * block, to = std::min(count, from + block);
    for (int k = from; k < to; ++k) {
      out[k] = INF;
      if (arg) arg[k] = 0;
    }
    for (int i = 0; i < P.n1; ++i) {
      const double* row = P.dense->dense + (std::size_t)i * n2;
      for (int k = from; k < to; ++k) {
        const double v = row[who ? who[k] : k] - G[i];
        if (v < out[k]) {
          out[k] = v;
          if (arg) arg[k] = i;
        }
      }
    }
  }
}

/// The scale of the potentials where no pair costs anything (every point in one place): what the
/// penalties ask of a node, its weight times its mass under the quadratic one, its weight under
/// the others. Their tolerances read at a scale of 1 let a start stop far from the optimum: a
/// weight of 1e-9 on 47 points in one place, from the plan of masses 1 % away, stopped on a
/// pair violated by 0.8 % of the potentials.
inline double restingScaleOf(const Problem& P) {
  double most = 0;
  if (P.c && P.m)
    for (int u = 0; u < P.n(); ++u)
      if (P.c[u] > 0) most = std::max(most, (P.kind == 0 ? std::max(P.m[u], 0.0) : 1.0) / P.c[u]);
  return most > 0 && std::isfinite(most) ? most : 1.0;
}

/// Cost of the diagonal of the box of both clouds, or the largest cost of a pair given: the
/// scale of the costs. With no cost at all, the scale of the penalties (restingScaleOf).
inline double scaleOf(const Problem& P) {
  if (P.dense && P.dense->formula) {
    // The cost grows with each gap: no pair costs more than the corners of the box of both
    // clouds apart, nor less than a point with itself.
    const forest::Formula& c = *P.dense->formula;
    std::vector<double> lo(c.dim, INF), hi(c.dim, -INF);
    for (int s = 0; s < 2; ++s) {
      const int count = s ? P.n2 : P.n1;
      const double* points = s ? c.y : c.x;
      for (int i = 0; i < count; ++i)
        for (int k = 0; k < c.dim; ++k) {
          lo[k] = std::min(lo[k], points[(std::size_t)i * c.dim + k]);
          hi[k] = std::max(hi[k], points[(std::size_t)i * c.dim + k]);
        }
    }
    if (P.n1 == 0 || P.n2 == 0) return 1.0;
    double far, near;
    c.kernel(lo.data(), hi.data(), 1, &far);
    c.kernel(lo.data(), lo.data(), 1, &near);
    const double most = std::max(std::abs(far), std::abs(near));
    return most > 0 && std::isfinite(most) ? most : restingScaleOf(P);
  }
  if (P.dense) {
    double most = 0;
    DEBLAIS_OMP(parallel reduction(max : most) if ((std::size_t)P.n1 * P.n2 >= 65536))
    {
      std::vector<double> room(P.dense->dense ? 0 : P.n2);
      DEBLAIS_OMP(for schedule(static))
      for (int i = 0; i < P.n1; ++i) {
        const double* row = P.dense->row(i, room.data());
        for (int j = 0; j < P.n2; ++j) most = std::max(most, std::abs(row[j]));
      }
    }
    return most > 0 && std::isfinite(most) ? most : restingScaleOf(P);
  }
  double d2 = 0;
  for (int k = 0; k < P.dim; ++k) {
    double lo = INF, hi = -INF;
    for (int i = 0; i < P.n1; ++i) {
      lo = std::min(lo, P.x[(std::size_t)i * P.dim + k]);
      hi = std::max(hi, P.x[(std::size_t)i * P.dim + k]);
    }
    for (int j = 0; j < P.n2; ++j) {
      lo = std::min(lo, P.y[(std::size_t)j * P.dim + k]);
      hi = std::max(hi, P.y[(std::size_t)j * P.dim + k]);
    }
    d2 += (hi - lo) * (hi - lo);
  }
  const double scale = std::pow(d2, P.p / 2);
  return scale > 0 && std::isfinite(scale) ? scale : restingScaleOf(P);
}

/// Arcs of a forest and the flows they carry at given potentials: each arc ships what the
/// subtree under it holds in excess. Negative where the forest is not yet the right one.
/// `held`, if given, is the mass of each node, instead of the one that its potential asks for.
inline void arcsOf(const Problem& P, const int* parent, const double* pot, std::vector<int>& src, std::vector<int>& tgt,
                   std::vector<double>& flow, const double* held = nullptr) {
  const int n1 = P.n1, n = P.n();
  // One signed sum per subtree, sources less targets: its partial sums stay of the order of
  // the flows of the arcs under it, where a sum per side is of the order of the whole subtree
  // and its difference loses the digits of a light point at its top. The marginal of a node
  // is then its mass within a few roundings of that mass.
  std::vector<double> E(n), zero(n, 0.0);
  std::vector<int> root(n);
  for (int u = 0; u < n; ++u) {
    const double value = held ? held[u] : rawMass(P, u, pot[u]);
    E[u] = u < n1 ? value : -value;
  }
  // What the sums of a tree leave in rounding, a few units of its heaviest flows, lands on its
  // root, which the pivots chose: a fixed target of 7.2e-7 at the root of a tree that ships
  // 3.4e7 got 0.45 % over its mass. Each tree hangs from its heaviest node whose penalty takes
  // a change of mass, else from its heaviest node, for which those units are a few digits.
  std::vector<int> hung(parent, parent + n), top(n, -1), path;
  for (int u = 0; u < n; ++u) {
    int w = u;
    while (top[w] < 0 && hung[w] >= 0 && (int)path.size() <= n) path.push_back(w), w = hung[w];
    if ((int)path.size() > n) throw std::logic_error("deblais: the forest holds a cycle");
    const int r = top[w] < 0 ? w : top[w];
    top[w] = r;
    for (int v : path) top[v] = r;
    path.clear();
  }
  std::vector<int> heaviest(n, -1);
  const auto heavier = [&](int u, int v) {
    const bool pu = P.c[u] > 0, pv = P.c[v] > 0;
    return pu != pv ? pu : std::abs(E[u]) > std::abs(E[v]);
  };
  for (int u = 0; u < n; ++u) {
    int& h = heaviest[top[u]];
    if (h < 0 || heavier(u, h)) h = u;
  }
  for (int r = 0; r < n; ++r) {
    if (top[r] != r || heaviest[r] == r) continue;
    for (int u = heaviest[r], before = -1; u >= 0;) {
      const int next = hung[u];
      hung[u] = before;
      before = u;
      u = next;
    }
  }
  parent = hung.data();
  if (treeSums(n, parent, E.data(), zero.data(), root.data()))
    throw std::logic_error("deblais: the forest holds a cycle");
  src.clear();
  tgt.clear();
  flow.clear();
  for (int u = 0; u < n; ++u) {
    if (parent[u] < 0) continue;
    src.push_back(u < n1 ? u : parent[u]);
    tgt.push_back((u < n1 ? parent[u] : u) - n1);
    flow.push_back(u < n1 ? E[u] : -E[u]);
  }
}

/// Brings each tree to balance: what it holds in excess on one side is shared between its
/// nodes in proportion to `give`, the mass that each gains or loses per unit of potential, as
/// a shift of the potentials of the tree would. The stop of solveCurves leaves a tree out of
/// balance by a share of 1e-10 of what it holds, which the arcs would bring to its root: a
/// fixed node, or a light one for which it is a lot. Where a node would lose more than it
/// holds, the node that holds the most among those that are not fixed takes it all.
inline void settle(const Problem& P, const int* parent, double* held, const double* give) {
  const int n1 = P.n1, n = P.n();
  std::vector<double> S(n), T(n, 0.0), G(give, give + n);
  std::vector<int> root(n), most(n, -1);
  if (treeSums(n, parent, G.data(), T.data(), root.data())) throw std::logic_error("deblais: the forest holds a cycle");
  // One signed sum per tree, sources less targets: two sums that round to the same double may
  // still differ by units of the rounding of the lighter one, which a fixed node then gets.
  for (int u = 0; u < n; ++u) {
    S[u] = u < n1 ? held[u] : -held[u];
    T[u] = 0.0;
  }
  treeSums(n, parent, S.data(), T.data(), root.data());
  const auto excess = [&](int u) { return u < n1 ? -S[root[u]] : S[root[u]]; };  // what u takes
  const auto share = [&](int u) { return excess(u) * (give[u] / G[root[u]]); };
  std::vector<char> whole(n, 0);
  for (int u = 0; u < n; ++u) {
    const int r = root[u];
    if (!(P.c[u] > 0)) continue;
    if (most[r] < 0 || held[u] > held[most[r]]) most[r] = u;
    if (!(G[r] > 0) || !(held[u] + share(u) >= 0)) whole[r] = 1;
  }
  for (int u = 0; u < n; ++u) {
    const int r = root[u];
    if (!(P.c[u] > 0) || S[r] == 0) continue;
    if (!whole[r]) {
      held[u] += share(u);
    } else if (most[r] == u) {
      const double moved = held[u] + excess(u);
      if (moved >= 0) held[u] = moved;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Cosine transforms
// ---------------------------------------------------------------------------------------------

/// Closest size whose only prime factors are 2, 3 and 5: the transforms below are fast on these.
inline int smoothSize(int n) {
  const auto smooth = [](int v) {
    for (int f : {2, 3, 5})
      while (v % f == 0) v /= f;
    return v == 1;
  };
  for (int d = 0;; ++d) {
    if (smooth(n + d)) return n + d;
    if (n - d >= 1 && smooth(n - d)) return n - d;
  }
}

/// Orthonormal cosine transforms of type 2 and back, of n values spaced by a stride, through
/// a complex Fourier transform of the same length (Makhoul's reordering).
class Cosine {
 public:
  using Complex = std::complex<double>;

  explicit Cosine(int n) : n_(n), roots_(n), twist_(n) {
    const double pi = std::acos(-1.0);
    for (int k = 0; k < n; ++k) {
      roots_[k] = std::polar(1.0, -2 * pi * k / n);
      twist_[k] = std::polar(1.0, -pi * k / (2.0 * n));
    }
  }
  int size() const { return n_; }

  /// work: 2 n numbers.
  void forward(double* x, std::ptrdiff_t stride, Complex* work) const {
    const int n = n_;
    Complex *v = work, *V = work + n;
    for (int k = 0; 2 * k < n; ++k) v[k] = x[(2 * k) * stride];
    for (int k = 0; 2 * k + 1 < n; ++k) v[n - 1 - k] = x[(2 * k + 1) * stride];
    fourier(v, V, n, 1);
    const double first = std::sqrt(1.0 / n), others = std::sqrt(2.0 / n);
    for (int k = 0; k < n; ++k) x[k * stride] = (k ? others : first) * (V[k] * twist_[k]).real();
  }

  void inverse(double* x, std::ptrdiff_t stride, Complex* work) const {
    const int n = n_;
    Complex *V = work, *v = work + n;
    const double first = std::sqrt((double)n), others = std::sqrt(n / 2.0);
    // The conjugate of the spectrum, so that the forward transform undoes itself.
    V[0] = first * x[0];
    for (int k = 1; k < n; ++k)
      V[k] = std::conj(Complex(others * x[k * stride], -others * x[(n - k) * stride]) * std::conj(twist_[k]));
    fourier(V, v, n, 1);
    for (int k = 0; 2 * k < n; ++k) x[(2 * k) * stride] = v[k].real() / n;
    for (int k = 0; 2 * k + 1 < n; ++k) x[(2 * k + 1) * stride] = v[n - 1 - k].real() / n;
  }

 private:
  // out[k] = sum over j of in[j stride] exp(-2 i pi j k / n), by its smallest prime factor.
  void fourier(const Complex* in, Complex* out, int n, int stride) const {
    if (n == 1) {
      out[0] = in[0];
      return;
    }
    int r = 2;
    while (n % r) ++r;
    const int m = n / r, unit = n_ / n;
    for (int q = 0; q < r; ++q) fourier(in + (std::ptrdiff_t)q * stride, out + (std::ptrdiff_t)q * m, m, stride * r);
    if (r == 2) {
      for (int k = 0; k < m; ++k) {
        const Complex even = out[k], odd = out[m + k] * roots_[(std::size_t)k * unit];
        out[k] = even + odd;
        out[m + k] = even - odd;
      }
      return;
    }
    std::vector<Complex> long_part;
    Complex short_part[8];
    Complex* part = short_part;
    if (r > 8) {
      long_part.resize(r);
      part = long_part.data();
    }
    for (int k = 0; k < m; ++k) {
      for (int q = 0; q < r; ++q) part[q] = out[(std::size_t)q * m + k] * roots_[(std::size_t)q * k * unit];
      for (int s = 0; s < r; ++s) {
        Complex sum = part[0];
        for (int q = 1; q < r; ++q) sum += part[q] * roots_[(std::size_t)((std::int64_t)s * q % r) * m * unit];
        out[(std::size_t)s * m + k] = sum;
      }
    }
  }

  int n_;
  std::vector<Complex> roots_, twist_;
};

/// A grid of side^dim values, the first coordinate the slowest.
struct Lattice {
  int side = 0, dim = 0;
  std::size_t cells = 0;
  Lattice(int side_, int dim_) : side(side_), dim(dim_), cells(1) {
    for (int k = 0; k < dim; ++k) cells *= side;
  }
  std::size_t stride(int k) const {
    std::size_t s = 1;
    for (int d = k + 1; d < dim; ++d) s *= side;
    return s;
  }
  /// Calls line(first, stride) for every line of the grid along the axis k, in parallel.
  template <class Line>
  void lines(int k, Line&& line) const {
    const std::int64_t step = (std::int64_t)stride(k), span = step * side, blocks = (std::int64_t)cells / span;
    DEBLAIS_OMP(parallel for collapse(2) schedule(static) if (cells >= 16384))
    for (std::int64_t block = 0; block < blocks; ++block)
      for (std::int64_t rest = 0; rest < step; ++rest) line((std::size_t)(block * span + rest), (std::ptrdiff_t)step);
  }
};

inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double sum = 0;
  const std::int64_t n = (std::int64_t)a.size();
  DEBLAIS_OMP(parallel for schedule(static) reduction(+ : sum) if (n >= 65536))
  for (std::int64_t k = 0; k < n; ++k) sum += a[k] * b[k];
  return sum;
}

// ---------------------------------------------------------------------------------------------
// Potentials predicted on a grid
// ---------------------------------------------------------------------------------------------

/// Potentials predicted without any transport, from the masses seen on a grid.
///
/// Between two clouds of nearly the same density the plan moves each point by a small step
/// -grad f / 2, and what one side holds in excess must leave through that step or be destroyed:
///
///     div((density / 2) grad f) - (compliance of both sides per volume) f = targets - sources
///
/// with no flux through the walls of the box of the clouds: a screened Poisson equation. The
/// grid follows the points: along each axis its lines sit at the quantiles of the coordinates
/// (mixed with even lines, so that no cell is flat), and the density and the compliance are
/// the ones seen in each cell, the density with the noise of the counts filtered out (Lee's
/// filter). Solved by conjugate gradients, preconditioned by the same equation with uniform
/// coefficients (cosine transforms). The targets take g = -f - |grad f|^2 / 4.
/// Only the smooth part of the potentials is right, and it is the part that the transports of
/// the start are slow to find. Squared distances, dimension 3 at most.
///
/// pieces: the equation has a length, beyond which an excess is destroyed rather than moved,
/// and the plan is made of pieces of about that size: how many of them the clouds hold.
/// stiff: the same count with the compliance of one side alone, the side that gives the less.
/// Returns false when the prediction is not made of numbers (flat clouds).
inline bool smoothGuess(const Problem& P, std::vector<double>& guess, double& pieces, double* stiff = nullptr) {
  const int n1 = P.n1, n = P.n(), dim = P.dim;
  const double per_cell = 8, accuracy = 1e-4;
  const int most = 300;
  const int widest = dim <= 2 ? 2048 : 256;
  const int side = smoothSize(std::clamp((int)std::lround(std::pow(n / 2.0 / per_cell, 1.0 / dim)), 4, widest));
  const Lattice grid(side, dim);
  const std::size_t cells = grid.cells;
  const auto coordinate = [&](int u, int k) {
    return u < n1 ? P.x[(std::size_t)u * dim + k] : P.y[(std::size_t)(u - n1) * dim + k];
  };

  // Lines of the grid, widths and centres of its cells, axis by axis.
  std::vector<double> lines((std::size_t)dim * (side + 1)), widths((std::size_t)dim * side),
      centres((std::size_t)dim * side);
  const std::int64_t drawn = std::min<std::int64_t>(n, 2000000);
  DEBLAIS_OMP(parallel for schedule(static) if (n >= 65536))
  for (int k = 0; k < dim; ++k) {
    double low = INF, high = -INF;
    for (int u = 0; u < n; ++u) {
      low = std::min(low, coordinate(u, k));
      high = std::max(high, coordinate(u, k));
    }
    high = std::max(high, low + 1e-300);
    std::vector<double> sample(drawn);
    for (std::int64_t s = 0; s < drawn; ++s) sample[s] = coordinate((int)(drawn == n ? s : s * n / drawn), k);
    std::sort(sample.begin(), sample.end());
    double* line = lines.data() + (std::size_t)k * (side + 1);
    for (int j = 0; j <= side; ++j) {
      const double place = (double)j / side * (double)(drawn - 1);
      const std::int64_t under = std::min<std::int64_t>((std::int64_t)place, drawn - 1),
                         over = std::min(under + 1, drawn - 1);
      const double quantile = sample[under] + (place - (double)under) * (sample[over] - sample[under]);
      line[j] = 0.75 * quantile + 0.25 * (low + j * (high - low) / side);
    }
    line[0] = low;
    line[side] = high;
    for (int j = 0; j < side; ++j) {
      widths[(std::size_t)k * side + j] = line[j + 1] - line[j];
      centres[(std::size_t)k * side + j] = (line[j + 1] + line[j]) / 2;
    }
  }

  // Cell of each point, and its place between the cell centres, where the potential is read back.
  std::vector<int> cell(n);
  std::vector<double> at((std::size_t)n * dim);
  DEBLAIS_OMP(parallel for schedule(static) if (n >= 16384))
  for (int u = 0; u < n; ++u) {
    std::size_t index = 0;
    for (int k = 0; k < dim; ++k) {
      const double* line = lines.data() + (std::size_t)k * (side + 1);
      const double* centre = centres.data() + (std::size_t)k * side;
      const double v = coordinate(u, k);
      const int j = std::clamp((int)(std::upper_bound(line, line + side + 1, v) - line) - 1, 0, side - 1);
      index = index * side + j;
      double place;
      if (v <= centre[0]) {
        place = 0;
      } else if (v >= centre[side - 1]) {
        place = side - 1;
      } else {
        const int i = v < centre[j] ? j - 1 : j;
        place = i + (v - centre[i]) / (centre[i + 1] - centre[i]);
      }
      at[(std::size_t)u * dim + k] = place;
    }
    cell[u] = (int)index;
  }

  // What each cell holds, and what it wants: the excess of a point is shared between the cell
  // centres around it, by the weights that read the potential back at the point. Dropped whole
  // in its cell it would be moved by a fraction of a cell, at random: a long wave of error in
  // the potentials, small, but the pivots remove it one piece at a time.
  std::vector<double> sources(cells, 0.0), targets(cells, 0.0), give(cells, 0.0), wanted(cells, 0.0);
  std::vector<double> give_sources(stiff ? cells : 0, 0.0);
  double mass_total = 0, mass_squares = 0;
  for (int u = 0; u < n; ++u) {
    (u < n1 ? sources : targets)[cell[u]] += P.m[u];
    const double given = giveOf(P, u);
    give[cell[u]] += given;
    if (stiff && u < n1) give_sources[cell[u]] += given;
    mass_total += P.m[u];
    mass_squares += P.m[u] * P.m[u];
    const double* place = at.data() + (std::size_t)u * dim;
    int low[3];
    double part[3];
    for (int k = 0; k < dim; ++k) {
      low[k] = std::min((int)place[k], side - 2);
      part[k] = place[k] - low[k];
    }
    for (int corner = 0; corner < (1 << dim); ++corner) {
      double weight = u < n1 ? P.m[u] : -P.m[u];
      std::size_t index = 0;
      for (int k = 0; k < dim; ++k) {
        const int high = corner >> k & 1;
        weight *= high ? part[k] : 1 - part[k];
        index = index * side + low[k] + high;
      }
      wanted[index] += weight;
    }
  }
  if (!(mass_total > 0)) return false;

  std::vector<double> volume(cells, 1.0);
  for (int k = 0; k < dim; ++k)
    grid.lines(k, [&](std::size_t first, std::ptrdiff_t stride) {
      for (int j = 0; j < side; ++j) volume[first + j * stride] *= widths[(std::size_t)k * side + j];
    });

  // A cell holds few points: its count is noisy, and a noisy conductivity conducts less than
  // its mean. The count is drawn towards the one of its neighbourhood, by as much as the
  // spread seen around is the spread of a count.
  double kernel[9], kernel_sum = 0;
  for (int k = -4; k <= 4; ++k) kernel_sum += kernel[k + 4] = std::exp(-0.5 * k * k);
  for (double& w : kernel) w /= kernel_sum;
  const auto near = [&](std::vector<double> values) {
    for (int k = 0; k < dim; ++k)
      grid.lines(k, [&](std::size_t first, std::ptrdiff_t stride) {
        double line[2048];
        for (int j = 0; j < side; ++j) line[j] = values[first + j * stride];
        for (int j = 0; j < side; ++j) {
          double sum = 0;
          for (int t = -4; t <= 4; ++t) sum += kernel[t + 4] * line[std::clamp(j + t, 0, side - 1)];
          values[first + j * stride] = sum;
        }
      });
    return values;
  };
  std::vector<double> held(cells), expected(cells), density(cells), work(cells);
  double volume_total = 0, held_total = 0;
  for (std::size_t t = 0; t < cells; ++t) {
    held[t] = (sources[t] + targets[t]) / 2;
    volume_total += volume[t];
    held_total += held[t];
  }
  {
    const std::vector<double> near_held = near(held), near_volume = near(volume);
    for (std::size_t t = 0; t < cells; ++t) {
      expected[t] = near_held[t] / near_volume[t] * volume[t];
      work[t] = (held[t] - expected[t]) * (held[t] - expected[t]);
    }
    const std::vector<double> spread = near(work), near_expected = near(expected);
    const double grain = mass_squares / mass_total / 2;
    for (std::size_t t = 0; t < cells; ++t) {
      const double keep = std::clamp(1 - near_expected[t] * grain / std::max(spread[t], 1e-300), 0.0, 1.0);
      density[t] = (expected[t] + keep * (held[t] - expected[t])) / volume[t] +
                   1e-4 * held_total / volume_total;  // empty cells still conduct
    }
  }

  // Conductivity of the faces between neighbouring cells, axis by axis (the last face of a
  // line is a wall: zero).
  std::vector<std::vector<double>> links(dim, std::vector<double>(cells, 0.0));
  std::vector<double> links_mean(dim, 0.0);
  for (int k = 0; k < dim; ++k) {
    const double* width = widths.data() + (std::size_t)k * side;
    grid.lines(k, [&](std::size_t first, std::ptrdiff_t stride) {
      for (int j = 0; j + 1 < side; ++j) {
        const std::size_t here = first + j * stride, next = here + stride;
        links[k][here] =
            (density[here] + density[next]) / 4 * (volume[here] / width[j]) / ((width[j] + width[j + 1]) / 2);
      }
    });
    double sum = 0;
    for (std::size_t t = 0; t < cells; ++t) sum += links[k][t];
    links_mean[k] = sum / ((double)cells / side * (side - 1));
  }
  const auto apply = [&](const std::vector<double>& f, std::vector<double>& out) {
    DEBLAIS_OMP(parallel for schedule(static) if (cells >= 65536))
    for (std::int64_t t = 0; t < (std::int64_t)cells; ++t) out[t] = give[t] * f[t];
    for (int k = 0; k < dim; ++k)
      grid.lines(k, [&](std::size_t first, std::ptrdiff_t stride) {
        for (int j = 0; j + 1 < side; ++j) {
          const std::size_t here = first + j * stride, next = here + stride;
          const double flux = links[k][here] * (f[next] - f[here]);
          out[here] -= flux;
          out[next] += flux;
        }
      });
  };

  // The same equation with uniform coefficients is diagonal in the cosines: the preconditioner.
  double give_mean = 0;
  bool free = true;  // no compliance at all: the level is free, and the totals must agree
  for (std::size_t t = 0; t < cells; ++t) {
    give_mean += give[t];
    free = free && give[t] == 0;
  }
  give_mean /= (double)cells;
  const double pi = std::acos(-1.0);
  std::vector<double> waves((std::size_t)dim * side);
  for (int k = 0; k < dim; ++k)
    for (int j = 0; j < side; ++j) waves[(std::size_t)k * side + j] = links_mean[k] * (2 - 2 * std::cos(pi * j / side));
  const Cosine cosine(side);
  const auto transform_all = [&](std::vector<double>& values, bool back) {
    for (int k = 0; k < dim; ++k)
      grid.lines(k, [&](std::size_t first, std::ptrdiff_t stride) {
        Cosine::Complex scratch[2 * 2048];
        if (back)
          cosine.inverse(values.data() + first, stride, scratch);
        else
          cosine.forward(values.data() + first, stride, scratch);
      });
  };
  // The uniform equation is far from the true one where the coefficients vary: between a cell
  // full of points and an empty one they differ by four orders of magnitude, and the conjugate
  // gradient then takes hundreds of turns. Seen through the diagonals of the two equations
  // (z = S M^-1 S r, S the root of the uniform diagonal over the true one), a cell that
  // conducts little weighs little in the preconditioner too: ten times fewer turns.
  std::vector<double> scale;
  if (!free) {
    scale = give;
    for (int k = 0; k < dim; ++k)
      grid.lines(k, [&](std::size_t first, std::ptrdiff_t stride) {
        for (int j = 0; j + 1 < side; ++j) {
          const std::size_t here = first + j * stride, next = here + stride;
          scale[here] += links[k][here];
          scale[next] += links[k][here];
        }
      });
    double uniform = give_mean;
    for (int k = 0; k < dim; ++k) uniform += 2 * links_mean[k];
    DEBLAIS_OMP(parallel for schedule(static) if (cells >= 65536))
    for (std::int64_t t = 0; t < (std::int64_t)cells; ++t)
      scale[t] = scale[t] > 0 ? std::sqrt(uniform / scale[t]) : 1.0;
  }
  const auto scaled = [&](std::vector<double>& z) {
    if (scale.empty()) return;
    DEBLAIS_OMP(parallel for schedule(static) if (cells >= 65536))
    for (std::int64_t t = 0; t < (std::int64_t)cells; ++t) z[t] *= scale[t];
  };
  const auto smoothed = [&](const std::vector<double>& r, std::vector<double>& z) {
    z = r;
    scaled(z);
    transform_all(z, false);
    DEBLAIS_OMP(parallel for schedule(static) if (cells >= 65536))
    for (std::int64_t t = 0; t < (std::int64_t)cells; ++t) {
      double stiffness = give_mean;
      std::size_t rest = (std::size_t)t;
      for (int k = dim - 1; k >= 0; --k) {
        stiffness += waves[(std::size_t)k * side + rest % side];
        rest /= side;
      }
      z[t] = t == 0 ? (free ? 0.0 : z[t] / give_mean) : z[t] / stiffness;
    }
    transform_all(z, true);
    scaled(z);
  };
  if (free) {
    double mean = 0;
    for (std::size_t t = 0; t < cells; ++t) mean += wanted[t];
    mean /= (double)cells;
    for (std::size_t t = 0; t < cells; ++t) wanted[t] -= mean;
  }
  std::vector<double> f(cells), r(cells), z(cells), dir(cells), q(cells);
  smoothed(wanted, f);
  apply(f, q);
  for (std::size_t t = 0; t < cells; ++t) r[t] = wanted[t] - q[t];
  smoothed(r, z);
  dir = z;
  double rz = dot(r, z);
  const double goal = accuracy * std::sqrt(dot(wanted, wanted));
  for (int turn = 0; turn < most && std::sqrt(dot(r, r)) > goal && rz > 0; ++turn) {
    apply(dir, q);
    const double step = rz / dot(dir, q);
    DEBLAIS_OMP(parallel for schedule(static) if (cells >= 65536))
    for (std::int64_t t = 0; t < (std::int64_t)cells; ++t) {
      f[t] += step * dir[t];
      r[t] -= step * q[t];
    }
    smoothed(r, z);
    const double before = rz;
    rz = dot(r, z);
    DEBLAIS_OMP(parallel for schedule(static) if (cells >= 65536))
    for (std::int64_t t = 0; t < (std::int64_t)cells; ++t) dir[t] = z[t] + rz / before * dir[t];
  }

  // Slope of f along each axis (second order inside, one sided at the walls), then f and its
  // slope read at the points, linearly between the cell centres.
  std::vector<std::vector<double>> slope(dim, std::vector<double>(cells));
  for (int k = 0; k < dim; ++k) {
    const double* centre = centres.data() + (std::size_t)k * side;
    grid.lines(k, [&](std::size_t first, std::ptrdiff_t stride) {
      const auto value = [&](int j) { return f[first + j * stride]; };
      slope[k][first] = (value(1) - value(0)) / (centre[1] - centre[0]);
      slope[k][first + (side - 1) * stride] =
          (value(side - 1) - value(side - 2)) / (centre[side - 1] - centre[side - 2]);
      for (int j = 1; j + 1 < side; ++j) {
        const double before = centre[j] - centre[j - 1], after = centre[j + 1] - centre[j];
        slope[k][first + j * stride] = -after / (before * (before + after)) * value(j - 1) +
                                       (after - before) / (before * after) * value(j) +
                                       before / (after * (before + after)) * value(j + 1);
      }
    });
  }
  const auto read = [&](const std::vector<double>& values, const double* place) {
    int low[3], high[3];
    double part[3];
    for (int k = 0; k < dim; ++k) {
      low[k] = std::min((int)place[k], side - 1);
      high[k] = std::min(low[k] + 1, side - 1);
      part[k] = place[k] - low[k];
    }
    double sum = 0;
    for (int corner = 0; corner < (1 << dim); ++corner) {
      double weight = 1;
      std::size_t index = 0;
      for (int k = 0; k < dim; ++k) {
        const int up = corner >> k & 1;
        weight *= up ? part[k] : 1 - part[k];
        index = index * side + (up ? high[k] : low[k]);
      }
      sum += weight * values[index];
    }
    return sum;
  };
  guess.resize(n);
  DEBLAIS_OMP(parallel for schedule(static) if (n >= 16384))
  for (int u = 0; u < n; ++u) {
    const double* place = at.data() + (std::size_t)u * dim;
    const double value = read(f, place);
    if (u < n1) {
      guess[u] = value;
    } else {
      double steep = 0;
      for (int k = 0; k < dim; ++k) {
        const double part = read(slope[k], place);
        steep += part * part;
      }
      guess[u] = -value - steep / 4;
    }
  }
  pieces = 0;
  for (std::size_t t = 0; t < cells; ++t)
    if (sources[t] + targets[t] > 0) pieces += volume[t] * std::pow(2 * give[t] / volume[t] / density[t], dim / 2.0);
  if (stiff) {
    double sides[2] = {0, 0};
    for (std::size_t t = 0; t < cells; ++t) {
      if (!(sources[t] + targets[t] > 0)) continue;
      const double part[2] = {give_sources[t], std::max(give[t] - give_sources[t], 0.0)};
      for (int k = 0; k < 2; ++k) sides[k] += volume[t] * std::pow(2 * part[k] / volume[t] / density[t], dim / 2.0);
    }
    *stiff = std::min(sides[0], sides[1]);
  }
  return allFinite(guess);
}

// ---------------------------------------------------------------------------------------------
// Small problems
// ---------------------------------------------------------------------------------------------

/// A solve: the forest and the potentials of the optimal plan.
struct Solved {
  std::vector<int> parent;
  std::vector<double> pot;
  Report report;
  int passes = 0;       // pricing passes of the simplex, negative when it gave up
  int models = 0;       // quadratic problems solved for a divergence given by its function
  bool direct = false;  // the potentials are those of the simplex on the laws of terms
  bool left = false;    // laws that are a start only were left: the forest is that of the start, no simplex ran
  double seconds_start = 0;
  // solveCurves: the masses of the plan, where the stop chose them itself; empty: those that
  // the potentials ask for.
  std::vector<double> held;
};

/// Solves a problem. carried: cells of the small problem whose potentials meet the smooth
/// prediction in a duel (bestGuess); negative: one for 32 points and no fewer than 16384,
/// zero: no duel.
template <int D>
Solved solveArrays(const Problem& P, int carried = -1);

/// A problem seen from afar: one point a cell on each side.
struct Small {
  int k1 = 0, k2 = 0;
  std::vector<double> xs, ys;         // points: the centres of mass of the cells
  std::vector<double> mass, give;     // their masses and compliances, the sources then the targets
  std::vector<double> pot;            // potentials of its plan
  std::vector<int> group;             // cell of each node of the problem it was made from
  std::vector<double> held;           // mass that each cell holds in its plan
  std::vector<double> step;           // mean step of its plan, sources less targets
  std::vector<double> coef[2], wall;  // kind 3: the laws of its cells
  bool moves = false;                 // its plan ships something
  int trees = 0;                      // of its plan
  double width = 0;                   // of a cell
  int points() const { return k1 + k2; }
};

/// One side of a problem gathered in cells: a cell becomes one point at its centre of mass,
/// with the masses added, and the compliances added (quadratic penalty) or averaged
/// (Kullback-Leibler). number: place of each cell among the cells that hold a point, or -1.
inline int gather(const Problem& P, bool targets, const std::vector<int>& cell, std::size_t cells,
                  std::vector<double>& centres, std::vector<double>& mass, std::vector<double>& give,
                  std::vector<int>& number) {
  const int dim = P.dim, n = targets ? P.n2 : P.n1;
  const double* points = targets ? P.y : P.x;
  const double* m = P.m + (targets ? P.n1 : 0);
  const double* c = P.c + (targets ? P.n1 : 0);
  std::vector<double> weight(cells, 0.0), heavy(cells * dim, 0.0), plain(cells * dim, 0.0), compliance(cells, 0.0);
  std::vector<int> count(cells, 0);
  for (int i = 0; i < n; ++i) {
    const std::size_t t = (std::size_t)cell[i];
    ++count[t];
    weight[t] += m[i];
    compliance[t] += c[i];
    for (int k = 0; k < dim; ++k) {
      heavy[t * dim + k] += m[i] * points[(std::size_t)i * dim + k];
      plain[t * dim + k] += points[(std::size_t)i * dim + k];
    }
  }
  number.assign(cells, -1);
  int kept = 0;
  centres.clear();
  for (std::size_t t = 0; t < cells; ++t) {
    if (!count[t]) continue;
    number[t] = kept++;
    for (int k = 0; k < dim; ++k)
      centres.push_back(weight[t] > 0 ? heavy[t * dim + k] / weight[t] : plain[t * dim + k] / count[t]);
    mass.push_back(weight[t]);
    give.push_back(P.kind == 0 ? compliance[t] : compliance[t] / count[t]);
  }
  return kept;
}

/// The laws of the cells of one side (kind 3), after gather: the coefficients of the points of
/// a cell add up, as their masses do at any potential that all of them bear. The cell lets go
/// where its own law cancels, between the first and the last wall of its points.
inline void gatherLaw(const Problem& P, bool targets, const std::vector<int>& cell, const std::vector<int>& number,
                      int kept, Small& small) {
  if (P.kind != 3) return;
  const int n = targets ? P.n2 : P.n1, first = targets ? P.n1 : 0, width = P.law[targets].width();
  std::vector<double>& coef = small.coef[targets];
  coef.assign((std::size_t)kept * width, 0.0);
  std::vector<double> lo(kept, INF), hi(kept, -INF);
  const double* mine = P.law[targets].coef;
  for (int i = 0; i < n; ++i) {
    const std::size_t t = (std::size_t)number[cell[i]];
    for (int k = 0; k < width; ++k) coef[t * width + k] += mine[(std::size_t)i * width + k];
    lo[t] = std::min(lo[t], P.wall[first + i]);
    hi[t] = std::max(hi[t], P.wall[first + i]);
  }
  for (int t = 0; t < kept; ++t) {
    double a = lo[t], b = hi[t];
    const double* own = coef.data() + (std::size_t)t * width;
    if (b < INF && b - a > 1e-12 * (std::abs(a) + std::abs(b)) && termValue(P.law[targets], own, b) < 0) {
      for (int k = 0; k < 60; ++k) {
        const double mid = (a + b) / 2;
        (termValue(P.law[targets], own, mid) < 0 ? b : a) = mid;
      }
      b = a;
    }
    small.wall.push_back(b);
  }
}

/// Solves a small problem whose cells are gathered, and reads its plan.
template <int D>
void solveSmall(const Problem& P, Small& small, int carried) {
  Problem Q = P;
  Q.near = false;  // a small problem is solved under its laws, whatever they are worth to the whole one
  Q.hint = nullptr;
  Q.start_u = Q.start_v = nullptr;
  Q.n1 = small.k1;
  Q.n2 = small.k2;
  Q.x = small.xs.data();
  Q.y = small.ys.data();
  Q.m = small.mass.data();
  Q.c = small.give.data();
  TermSide sides[2];
  if (P.kind == 3) {
    for (int s = 0; s < 2; ++s) {
      sides[s] = P.law[s];
      sides[s].coef = small.coef[s].data();
    }
    Q.law = sides;
    Q.wall = small.wall.data();
  }
  Solved out = solveArrays<D>(Q, carried);
  std::vector<int> src, tgt;
  std::vector<double> flow;
  arcsOf(Q, out.parent.data(), out.pot.data(), src, tgt, flow);
  const int dim = P.dim;
  double total = 0;
  small.step.assign(dim, 0.0);
  for (std::size_t a = 0; a < flow.size(); ++a) {
    const double shipped = std::max(flow[a], 0.0);
    total += shipped;
    for (int k = 0; k < dim; ++k)
      small.step[k] += shipped * (small.xs[(std::size_t)src[a] * dim + k] - small.ys[(std::size_t)tgt[a] * dim + k]);
  }
  small.moves = total > 0;
  if (small.moves)
    for (double& v : small.step) v /= total;
  small.trees = 0;
  for (int parent : out.parent) small.trees += parent < 0;
  small.held.resize(Q.n());
  for (int u = 0; u < Q.n(); ++u) small.held[u] = massAt(Q, u, out.pot[u]);
  small.pot = std::move(out.pot);
}

/// The problem seen from afar: both clouds on one regular grid of about `cells` cells, one
/// point a cell and a side, not solved. One grid for both sides: two clouds one on the other
/// then give twin points, and a plan that hardly moves. Dimension 3 at most.
template <int D>
Small cellsOf(const Problem& P, int cells) {
  const int dim = P.dim, n1 = P.n1, n2 = P.n2;
  const int side = std::max(2, (int)std::lround(std::pow((double)cells, 1.0 / dim)));
  double low[D] = {}, width[D] = {};
  Small small;
  for (int k = 0; k < dim; ++k) {
    double lo = INF, hi = -INF;
    for (int i = 0; i < n1; ++i) {
      lo = std::min(lo, P.x[(std::size_t)i * dim + k]);
      hi = std::max(hi, P.x[(std::size_t)i * dim + k]);
    }
    for (int j = 0; j < n2; ++j) {
      lo = std::min(lo, P.y[(std::size_t)j * dim + k]);
      hi = std::max(hi, P.y[(std::size_t)j * dim + k]);
    }
    low[k] = lo;
    width[k] = std::max(hi - lo, 1e-300) / side;
    small.width = std::max(small.width, width[k]);
  }
  std::size_t total = 1;
  for (int k = 0; k < dim; ++k) total *= side;
  small.group.resize(n1 + n2);
  std::vector<int> cell, number;
  for (int s = 0; s < 2; ++s) {
    const int n = s ? n2 : n1;
    const double* points = s ? P.y : P.x;
    cell.resize(n);
    DEBLAIS_OMP(parallel for schedule(static) if (n >= 65536))
    for (int i = 0; i < n; ++i) {
      std::size_t index = 0;
      for (int k = 0; k < dim; ++k)
        index = index * side + std::min((int)((points[(std::size_t)i * dim + k] - low[k]) / width[k]), side - 1);
      cell[i] = (int)index;
    }
    const int kept = gather(P, s, cell, total, s ? small.ys : small.xs, small.mass, small.give, number);
    gatherLaw(P, s, cell, number, kept, small);
    const int first = s ? small.k1 : 0;
    for (int i = 0; i < n; ++i) small.group[(s ? n1 : 0) + i] = first + number[cell[i]];
    (s ? small.k2 : small.k1) = kept;
  }
  return small;
}

/// The plan seen from afar: the small problem of cellsOf, solved exactly.
template <int D>
Small smallProblem(const Problem& P, int cells, int carried) {
  Small small = cellsOf<D>(P, cells);
  solveSmall<D>(P, small, carried);
  return small;
}

/// Potentials of a small problem, carried to the points: f(x) = min over J of |x - Y_J|^p - G_J,
/// and g likewise. Its potentials are exact at its points, whatever the plan (long steps,
/// clouds of unlike densities), and the least value over the points of the other side is the
/// potential that they leave to a point.
inline std::vector<double> carry(const Problem& P, const Small& small) {
  std::vector<double> guess(P.n());
  transform(P.n1, P.x, small.k2, small.ys.data(), small.pot.data() + small.k1, P.dim, P.p, guess.data());
  transform(P.n2, P.y, small.k1, small.xs.data(), small.pot.data(), P.dim, P.p, guess.data() + P.n1);
  return guess;
}

/// How far a plan given may be from the prediction of the cells (nearStart): on average over
/// the sources, its potentials, mended, differ by that share of the penalty from those that
/// the cells predict, and so the masses that they hold by about that share.
inline double start_far = 0.033;

/// The number of cells of the problem that judges a plan given (nearStart), fewer than those
/// of coarseStart: the plans kept pay for the judgement too. MEASURE: 50 000 points a side,
/// four threads: 0.04 s with 1024 cells, 0.2 s with the 4096 of coarseStart.
inline int start_judge_cells = 1024;

/// Whether the forest of a plan given is near this problem: its potentials once mended, read
/// through `at`, against those of the problem of the cells (Problem::afar, start_judge_cells
/// of them) carried to the points, on one source in every few. MEASURE: 50 000 points a side
/// in the plane under the Kullback-Leibler penalty, four threads, the plan of a problem of
/// other masses or another weight: 0.012 to 0.027 where the forest is 1.3 to 6.4 times as
/// fast as the prediction, 0.032 where it is 1.15 to 1.4 times as fast, 0.035 to 0.11 where
/// it is 1.4 to 2.9 times slower.
inline bool nearStart(const Problem& P, const Small& small, const std::function<double(int)>& at) {
  const int dim = P.dim, every = std::max(1, P.n1 / 4096), count = (P.n1 + every - 1) / every;
  std::vector<double> points((std::size_t)count * dim), carried(count);
  for (int k = 0; k < count; ++k)
    std::copy_n(P.x + (std::size_t)k * every * dim, dim, points.data() + (std::size_t)k * dim);
  transform(count, points.data(), small.k2, small.ys.data(), small.pot.data() + small.k1, dim, P.p, carried.data());
  long double off = 0;
  int seen = 0;
  for (int k = 0; k < count; ++k) {
    const int u = k * every;
    const double pot = at(u);
    if (!(P.c[u] > 0) || !std::isfinite(carried[k]) || !std::isfinite(pot)) continue;
    off += P.c[u] * std::abs(pot - carried[k]);
    ++seen;
  }
  return seen == 0 || off <= start_far * seen;
}

/// What a prediction is worth: the dual value of the potentials it becomes once feasible.
/// The sources are kept, the targets take what the sources leave them, and both sides are
/// levelled: a lower bound of the optimum, the larger the nearer. Above 2 `most` targets, one
/// target in every few stands for its neighbours in the list (its mass multiplied): the value
/// is then an estimate, on the same targets for every prediction judged.
inline double worth(const Problem& P, const std::vector<double>& guess, int most = 131072) {
  if (guess.empty()) return -INF;
  const int n1 = P.n1, dim = P.dim;
  const int every = P.n2 >= 2 * most ? P.n2 / most : 1;
  Problem Q = P;
  Q.start_u = Q.start_v = nullptr;
  std::vector<double> y, m, c, coef, walls;
  TermSide sides[2];
  if (every > 1) {
    Q.n2 = (P.n2 + every - 1) / every;
    y.resize((std::size_t)Q.n2 * dim);
    m.assign(P.m, P.m + n1);
    c.assign(P.c, P.c + n1);
    for (int j = 0; j < Q.n2; ++j) {
      for (int k = 0; k < dim; ++k) y[(std::size_t)j * dim + k] = P.y[(std::size_t)j * every * dim + k];
      m.push_back(every * P.m[n1 + j * every]);
      c.push_back((P.kind == 0 ? every : 1) * P.c[n1 + j * every]);
    }
    Q.y = y.data();
    Q.m = m.data();
    Q.c = c.data();
    if (P.kind == 3) {
      const int width = P.law[1].width();
      sides[0] = P.law[0];
      sides[1] = P.law[1];
      walls.assign(P.wall, P.wall + n1);
      for (int j = 0; j < Q.n2; ++j) {
        for (int k = 0; k < width; ++k) coef.push_back(every * P.law[1].coef[(std::size_t)j * every * width + k]);
        walls.push_back(P.wall[n1 + j * every]);
      }
      sides[1].coef = coef.data();
      Q.law = sides;
      Q.wall = walls.data();
    }
  }
  std::vector<double> pot(guess.begin(), guess.begin() + n1);
  pot.resize(n1 + Q.n2);
  transform(Q.n2, Q.y, n1, Q.x, pot.data(), dim, Q.p, pot.data() + n1);
  if (!allFinite(pot)) return -INF;
  level(Q, pot.data());
  const double value = dualValue(Q, pot.data());
  return std::isfinite(value) ? value : -INF;
}

/// The prediction to start from: the smooth one given, or the potentials of a small problem
/// carried to the points.
///
/// The smooth prediction assumes short steps and a plan close to a translation; a narrow cloud
/// spread over a wide one has no mean step and long ones everywhere, and it is then far off.
/// The carried potentials see any plan, but only as finely as the small problem does. Each is
/// judged by what it is worth. The potentials carried from the small problem already solved
/// for the shift come first, for the price of two searches; when they beat the smooth
/// prediction a finer small problem (`cells` cells) is solved and carried.
/// When they do not, the finer small problem is still tried on a large problem where few points
/// hold the mass: the smooth prediction, a linear equation, is then some way off. The carried
/// potentials are rougher than the smooth ones, and a larger value alone does not make them
/// the better start: they are taken when they are nearer to the optimum by a factor, the
/// optimum being that of the carried values extended at first order in the number of points of
/// the small problem; a small problem four times finer then follows.
template <int D>
void bestGuess(const Problem& P, std::vector<double>& guess, int cells, const Small& coarse) {
  const int fine_least = 524288, n = P.n(), n1 = P.n1;
  const double fine_share = 0.5, fine_factor = 5.0;
  struct Finer {
    int points = 0;
    std::vector<double> pot;
    double value = -INF;
  };
  const auto finer = [&](int k) {
    // The finer small problem is itself started from a smaller one, sixteen times coarser.
    const Small small = smallProblem<D>(P, k, k >= 65536 ? k / 16 : 0);
    Finer out;
    out.points = small.points();
    out.pot = carry(P, small);
    out.value = worth(P, out.pot);
    return out;
  };
  const double smooth = worth(P, guess);
  std::vector<double> first = carry(P, coarse);
  const double carried = worth(P, first);
  if (carried > smooth) {
    Finer second = finer(cells);
    guess = second.points > coarse.points() && second.value > carried ? std::move(second.pot) : std::move(first);
  } else if (P.kind == 3 && P.near) {
    // Laws that follow their functions from near bend where the smooth prediction, made at
    // the potential zero, sees a line: the finer small problem is solved under the laws
    // themselves, and is taken when it is worth more.
    Finer second = finer(cells);
    if (second.points > coarse.points() && second.value > smooth) guess = std::move(second.pot);
  } else if (n >= fine_least && std::isfinite(smooth) && std::isfinite(carried)) {
    std::vector<double> pot = guess;
    level(P, pot.data());
    double share = 1;
    for (int s = 0; s < 2; ++s) {
      double sum = 0, squares = 0;
      const int a = s ? n1 : 0, b = s ? n : n1;
      for (int u = a; u < b; ++u) {
        const double h = massAt(P, u, pot[u]);
        sum += h;
        squares += h * h;
      }
      if (sum > 0) share = std::min(share, sum * sum / ((b - a) * squares));
    }
    if (share < fine_share) {
      const int k = std::max(65536, n / 32);
      Finer second = finer(k);
      const double grown = (double)second.points / std::max(1, coarse.points());
      const double left = (second.value - carried) / std::max(grown - 1.0, 1.0);  // what the carried value still misses
      if (grown > 2 && second.value - smooth >= (fine_factor - 1.0) * left) {
        const int again = std::min(4 * k, n / 8);
        guess = std::move(second.pot);
        if (again >= 2 * k) {
          Finer third = finer(again);
          if (third.value > second.value) guess = std::move(third.pot);
        }
      }
    }
  }
}

/// The laws of a problem of kind 3 seen from other potentials: at the potential g the node u
/// holds what it held at by[u] + g. A law of terms moved is one of the same terms.
struct Moved {
  TermSide side[2];
  std::vector<double> coef[2], wall;
  void set(const Problem& P, const double* by, Problem& Q) {
    wall.resize(P.n());
    for (int s = 0; s < 2; ++s) {
      const int count = s ? P.n2 : P.n1, first = s ? P.n1 : 0, width = P.law[s].width();
      side[s] = P.law[s];
      coef[s].assign(P.law[s].coef, P.law[s].coef + (std::size_t)count * width);
      DEBLAIS_OMP(parallel for schedule(static) if (count >= 65536))
      for (int i = 0; i < count; ++i) {
        const double d = by[first + i];
        double* mine = coef[s].data() + (std::size_t)i * width;
        for (int j = 0; j < side[s].terms; ++j) {
          const int deg = side[s].degree[j];
          for (int k = 0; k < deg; ++k)
            for (int r = deg - 1; r >= k; --r) mine[r] += d * mine[r + 1];
          if (side[s].rate[j] != 0) {
            const double e = std::exp(side[s].rate[j] * d);
            for (int r = 0; r <= deg; ++r) mine[r] *= e;
          }
          mine += deg + 1;
        }
        wall[first + i] = P.wall[first + i] - d;
      }
      side[s].coef = coef[s].data();
    }
    Q.law = side;
    Q.wall = wall.data();
  }
};

/// What the prediction learnt of the plan on its way.
struct Start {
  double pieces = 0;       // of the plan, as the grid counts them (smoothGuess)
  double stiff = 0;        // the same, with the compliance of the stiffer side alone
  bool scattered = false;  // the plan is in crumbs (inCrumbs)
  bool empty = false;      // the plan of the small problem moves nothing
  bool has_small = false;  // `small` holds the small problem of the shift
  Small small;
  int cone_trees = 0;  // trees of the plan of the small problem of coneGuess
};

/// A plan in crumbs: the grid predicts a piece for ten nodes or fewer, or, when both sides
/// give, a piece for a few hundred nodes whichever side is left to give alone. No transport
/// between predicted marginals looks like such a plan, and its forest costs more pivots to undo
/// than the plan takes to build from single nodes: measured on 30 000 to 300 000 points under
/// the Kullback-Leibler, quadratic and Pearson penalties and their mixes, the cold start is 1.2
/// to 30 times faster past these counts, and slower before them. The second count is of no use
/// when one side hardly gives (a quadratic side against a heavy Kullback-Leibler one): the cold
/// start then wins from the first count only.
/// The quadratic models of a divergence given by its function keep their start: the pivots of
/// a cold start were measured to cost them more.
inline bool inCrumbs(const Problem& P, const Start& info) {
  const double all = 0.1, either = 0.003;
  return !P.model && (info.pieces >= all * P.n() || info.stiff >= either * P.n());
}

/// smoothGuess, in the frame where the targets are moved onto the sources when the plan carries
/// the mass far. The prediction is left empty when it cannot be made.
///
/// With y' = y + d, |x - y|^2 = |x - y'|^2 + 2 d.(x - y') + |d|^2: potentials f, g of the problem
/// are f' + 2 d.x and g' - 2 d.y' + |d|^2 with f', g' potentials between x and y', where the
/// points answer f' and g' from the masses they hold at the linear potentials alone. d: the mean
/// step of the plan of a small problem, so that what is left to predict is a small step, as
/// smoothGuess assumes. A wrong step does harm: the linear potentials change the masses much
/// where the compliance is large, and the equation of smoothGuess, linear, then misses by far.
/// So the shift is kept only when the masses it predicts, added cell by cell, are nearer to
/// those of the small problem than the masses predicted without it. No shift below 20 000
/// nodes, or when the step is under a tenth of a cell of the small problem.
template <int D>
void shiftedGuess(const Problem& P, std::vector<double>& guess, Start& info) {
  const int least = 20000, n1 = P.n1, n2 = P.n2, n = P.n(), dim = P.dim;
  const double finest = 0.1;
  const bool plain = smoothGuess(P, guess, info.pieces, &info.stiff);
  if (!plain) {
    guess.clear();
    info.pieces = info.stiff = 0;
  }
  // A plan in crumbs starts cold whatever its small problem says: none is solved.
  info.scattered = inCrumbs(P, info);
  if (info.scattered) return;
  if (n >= least) {
    info.small = smallProblem<D>(P, 1024, 0);
    info.has_small = true;
    info.empty = !info.small.moves;
  }
  if (!info.has_small || info.empty) return;
  const Small& small = info.small;
  double norm = 0;
  for (int k = 0; k < dim; ++k) norm += small.step[k] * small.step[k];
  if (!std::isfinite(norm) || std::sqrt(norm) < finest * small.width) return;
  const double* d = small.step.data();
  double centre[D], total = 0;
  for (int k = 0; k < dim; ++k) centre[k] = 0;
  for (int i = 0; i < n1; ++i) {
    total += P.m[i];
    for (int k = 0; k < dim; ++k) centre[k] += P.m[i] * P.x[(std::size_t)i * dim + k];
  }
  for (int k = 0; k < dim; ++k) centre[k] /= std::max(total, 1e-300);
  std::vector<double> moved((std::size_t)n2 * dim), linear(n), masses(n);
  for (int i = 0; i < n1; ++i) {
    double along = 0;
    for (int k = 0; k < dim; ++k) along += (P.x[(std::size_t)i * dim + k] - centre[k]) * d[k];
    linear[i] = 2 * along;
  }
  for (int j = 0; j < n2; ++j) {
    double along = 0;
    for (int k = 0; k < dim; ++k) {
      moved[(std::size_t)j * dim + k] = P.y[(std::size_t)j * dim + k] + d[k];
      along += (moved[(std::size_t)j * dim + k] - centre[k]) * d[k];
    }
    linear[n1 + j] = -2 * along + norm;
  }
  level(P, linear.data());
  for (int u = 0; u < n; ++u) masses[u] = massAt(P, u, linear[u]);
  Problem Q = P;
  Q.y = moved.data();
  Q.m = masses.data();
  Moved seen;
  if (P.kind == 3) seen.set(P, linear.data(), Q);
  std::vector<double> shifted;
  double shifted_pieces = 0, shifted_stiff = 0;
  if (!smoothGuess(Q, shifted, shifted_pieces, &shifted_stiff)) return;
  for (int u = 0; u < n; ++u) shifted[u] += linear[u];
  const auto miss = [&](const std::vector<double>& potentials) {
    std::vector<double> pot = potentials, sums(small.held.size(), 0.0);
    level(P, pot.data());
    for (int u = 0; u < n; ++u) sums[small.group[u]] += massAt(P, u, pot[u]);
    double sum = 0;
    for (std::size_t t = 0; t < sums.size(); ++t) sum += std::abs(sums[t] - small.held[t]);
    return std::isfinite(sum) ? sum : INF;
  };
  const double missed = plain ? miss(guess) : INF;
  if (!(miss(shifted) < missed)) return;
  guess = std::move(shifted);
  info.pieces = shifted_pieces;
  info.stiff = shifted_stiff;
  info.scattered = inCrumbs(P, info);
}

/// Cells of equal counts: each cell cut in two at the median of its widest side, `levels`
/// times. Where the points crowd (the households of a town) the cells are small, where they
/// are sparse the cells are large. Returns the number of cells.
inline int evenCells(const double* points, int n, int dim, int levels, std::vector<int>& cell) {
  std::vector<int> order(n), starts{0, n};
  std::iota(order.begin(), order.end(), 0);
  for (int level = 0; level < levels; ++level) {
    const int count = (int)starts.size() - 1;
    std::vector<int> middle(count);
    DEBLAIS_OMP(parallel for schedule(dynamic, 16) if (n >= 65536))
    for (int t = 0; t < count; ++t) {
      const int a = starts[t], b = starts[t + 1];
      middle[t] = a + (b - a) / 2;
      if (b - a < 2) continue;
      int wide = 0;
      double widest = -1;
      for (int k = 0; k < dim; ++k) {
        double lo = INF, hi = -INF;
        for (int s = a; s < b; ++s) {
          lo = std::min(lo, points[(std::size_t)order[s] * dim + k]);
          hi = std::max(hi, points[(std::size_t)order[s] * dim + k]);
        }
        if (hi - lo > widest) {
          widest = hi - lo;
          wide = k;
        }
      }
      std::nth_element(order.begin() + a, order.begin() + middle[t], order.begin() + b, [&](int u, int v) {
        const double pu = points[(std::size_t)u * dim + wide], pv = points[(std::size_t)v * dim + wide];
        return pu < pv || (pu == pv && u < v);
      });
    }
    std::vector<int> next;
    next.reserve(2 * starts.size());
    bool whole = true;  // a cell of one point cannot be cut: the points have run out
    for (int t = 0; t < count; ++t) {
      next.push_back(starts[t]);
      if (middle[t] > starts[t])
        next.push_back(middle[t]);
      else
        whole = false;
    }
    next.push_back(n);
    starts.swap(next);
    if (!whole) break;
  }
  cell.resize(n);
  const int count = (int)starts.size() - 1;
  for (int t = 0; t < count; ++t)
    for (int s = starts[t]; s < starts[t + 1]; ++s) cell[order[s]] = t;
  return count;
}

/// Potentials for a cost that is not the squared distance: those of a small problem, carried.
///
/// Each side is gathered in cells of equal counts, four points or more a cell. The small
/// problem is solved exactly (and starts itself from a smaller one when it is large enough),
/// and its potentials are carried to the points: f(x) = min over J of |x - Y_J|^p - G_J, which
/// for p = 1 is the lower envelope of one cone a cell, the prices of a spatial market. The
/// prediction is left empty when the plan of the small problem moves nothing.
template <int D>
void coneGuess(const Problem& P, std::vector<double>& guess, Start& info) {
  const int per_cell = 4;
  Small small;
  std::vector<int> cell, number;
  for (int s = 0; s < 2; ++s) {
    const int n = s ? P.n2 : P.n1;
    int levels = 0;
    while ((2 << levels) <= std::max(1, n / per_cell)) ++levels;
    const int cells = evenCells(s ? P.y : P.x, n, P.dim, levels, cell);
    (s ? small.k2 : small.k1) =
        gather(P, s, cell, (std::size_t)cells, s ? small.ys : small.xs, small.mass, small.give, number);
    gatherLaw(P, s, cell, number, s ? small.k2 : small.k1, small);
  }
  solveSmall<D>(P, small, -1);
  info.cone_trees = small.trees;
  info.empty = !small.moves;
  guess.clear();
  if (small.moves) guess = carry(P, small);
}

/// Potentials for a formula of the points (forest::Formula): those of a small problem, carried,
/// as coneGuess does for the clouds. Each side is gathered in cells of equal counts, four points
/// or more a cell, each cell a point at its centre of mass; the small problem is the formula
/// between those points, solved exactly (and started itself from a smaller one when it is
/// large enough); its potentials are carried to the points: f(x) = min over J of c(x, Y_J) - G_J,
/// by boxes of the centres. Left empty when the plan of the small problem moves nothing, or
/// when the small problem cannot be solved.
/// MEASURE: no balanced solver gives a forest for a formula: the stars on these potentials
/// (coldStart) are its start. Clouds of 30 000 points a side, |x - y| under the
/// Kullback-Leibler penalty 0.3, four threads: 12.3 s, against 21.3 s from the stars of the
/// nearest targets, and 6.9 s from the forest of the balanced plan of the clouds. The forest of
/// the balanced plan of another cost (|x - y|^2 for |x - y|, |x - y| for |x - y|^2) does no
/// better than these stars (11.4 s; 13.2 s against 0.95 s).
inline int formula_guess_least = 2048;  // points a side from which formulaGuess runs

template <int D>
void formulaGuess(const Problem& P, std::vector<double>& guess) {
  const forest::Formula& f = *P.dense->formula;
  const int per_cell = 4, dim = f.dim;
  Problem flat = P;  // the points of the formula, for the cells
  flat.dense = nullptr;
  flat.x = f.x;
  flat.y = f.y;
  flat.dim = dim;
  Small small;
  std::vector<int> cell, number;
  for (int s = 0; s < 2; ++s) {
    const int n = s ? P.n2 : P.n1;
    int levels = 0;
    while ((2 << levels) <= std::max(1, n / per_cell)) ++levels;
    const int cells = evenCells(s ? f.y : f.x, n, dim, levels, cell);
    (s ? small.k2 : small.k1) =
        gather(flat, s, cell, (std::size_t)cells, s ? small.ys : small.xs, small.mass, small.give, number);
    gatherLaw(P, s, cell, number, s ? small.k2 : small.k1, small);
  }
  forest::Formula between = f;
  between.x = small.xs.data();
  between.y = small.ys.data();
  forest::Given given;
  given.n2 = small.k2;
  given.formula = &between;
  Problem Q = P;
  Q.near = false;
  Q.hint = nullptr;
  Q.start_u = Q.start_v = nullptr;
  Q.ref = nullptr;
  Q.native = nullptr;
  Q.n1 = small.k1;
  Q.n2 = small.k2;
  Q.dense = &given;
  Q.m = small.mass.data();
  Q.c = small.give.data();
  TermSide sides[2];
  if (P.kind == 3) {
    for (int s = 0; s < 2; ++s) {
      sides[s] = P.law[s];
      sides[s].coef = small.coef[s].data();
    }
    Q.law = sides;
    Q.wall = small.wall.data();
  }
  guess.clear();
  Solved out;
  try {
    out = solveArrays<D>(Q, -1);
  } catch (const Unstable&) {
    return;
  } catch (const std::invalid_argument&) {
    return;
  } catch (const std::runtime_error&) {
    return;
  }
  if (out.parent.size() != (std::size_t)Q.n() || !allFinite(out.pot)) return;
  bool moves = false;
  for (int u = 0; u < Q.n() && !moves; ++u) moves = out.parent[u] >= 0;
  if (!moves) return;
  guess.resize(P.n());
  forest::transformFormula(f, false, P.n1, f.x, small.k2, small.ys.data(), out.pot.data() + small.k1, guess.data());
  forest::transformFormula(f, true, P.n2, f.y, small.k1, small.xs.data(), out.pot.data(), guess.data() + P.n1);
  if (!allFinite(guess)) guess.clear();
}

// ---------------------------------------------------------------------------------------------
// Forests to start from
// ---------------------------------------------------------------------------------------------

/// How crowded a cloud is on a regular grid of its box: 1 when even, the number of cells when
/// all the points sit in one.
inline double crowding(int dim, int n, const double* x) {
  const int side = dim == 2 ? 32 : 16;
  double lo[3], hi[3];
  for (int d = 0; d < dim; ++d) {
    lo[d] = INF;
    hi[d] = -INF;
  }
  for (int k = 0; k < n; ++k)
    for (int d = 0; d < dim; ++d) {
      lo[d] = std::min(lo[d], x[(std::size_t)k * dim + d]);
      hi[d] = std::max(hi[d], x[(std::size_t)k * dim + d]);
    }
  std::size_t cells = 1;
  for (int d = 0; d < dim; ++d) cells *= side;
  std::vector<double> count(cells, 0);
  for (int k = 0; k < n; ++k) {
    std::size_t c = 0;
    for (int d = 0; d < dim; ++d) {
      const double w = hi[d] - lo[d];
      const int q = w > 0 ? std::min(side - 1, (int)((x[(std::size_t)k * dim + d] - lo[d]) / w * side)) : 0;
      c = c * side + q;
    }
    count[c] += 1;
  }
  double sum = 0;
  for (double v : count) sum += v * v;
  return sum * (double)cells / ((double)n * n);
}

/// Arcs of the plan that the balanced solver starts its last simplex from: its multiscale
/// start and its domain decomposition, between balanced masses. False when the solver has no
/// such start for a problem of this size. H: the cost, Squared (p = 2) or Distance (p = 1).
template <int D, class H>
bool startArcs(int n1, int n2, const double* x, const double* a, const double* y, const double* b, bool even,
               std::vector<int>& ai, std::vector<int>& aj) {
  const Options o;
  const Recipe r = recipe(D, (std::size_t)n1, (std::size_t)n2, o);
  if (r.method == Method::simplex) return false;
  // As the solver does: each cloud around its centre of mass when the cost is the squared
  // distance (its plan does not change; that of another cost would), then along the Hilbert
  // curve of the common box. The levels of the start group consecutive points.
  const double* pts[2] = {x, y};
  const double* mass[2] = {a, b};
  const int count[2] = {n1, n2};
  std::vector<double> moved[2], weight[2];
  std::vector<int> order[2];
  double lo[D], hi[D], share = 1;
  for (int d = 0; d < D; ++d) {
    lo[d] = INF;
    hi[d] = -INF;
  }
  for (int s = 0; s < 2; ++s) {
    long double centre[D], total = 0, squares = 0;
    for (int d = 0; d < D; ++d) centre[d] = 0;
    for (int k = 0; k < count[s]; ++k) {
      total += mass[s][k];
      squares += (long double)mass[s][k] * mass[s][k];
      for (int d = 0; d < D; ++d) centre[d] += (long double)mass[s][k] * pts[s][(std::size_t)k * D + d];
    }
    moved[s].resize((std::size_t)count[s] * D);
    for (int k = 0; k < count[s]; ++k)
      for (int d = 0; d < D; ++d) {
        const double v = pts[s][(std::size_t)k * D + d] - (H::squared ? (double)(centre[d] / total) : 0.0);
        moved[s][(std::size_t)k * D + d] = v;
        lo[d] = std::min(lo[d], v);
        hi[d] = std::max(hi[d], v);
      }
    share = std::min(share, (double)(total * total / (count[s] * squares)));
  }
  double width = 0;
  for (int d = 0; d < D; ++d) width = std::max(width, hi[d] - lo[d]);
  for (int s = 0; s < 2; ++s) {
    hilbertOrder<D>(moved[s].data(), count[s], lo, width, order[s]);
    std::vector<double> sorted((std::size_t)count[s] * D);
    weight[s].resize(count[s]);
    for (int k = 0; k < count[s]; ++k) {
      for (int d = 0; d < D; ++d) sorted[(std::size_t)k * D + d] = moved[s][(std::size_t)order[s][k] * D + d];
      weight[s][k] = s ? -mass[s][order[s][k]] : mass[s][order[s][k]];
    }
    moved[s].swap(sorted);
  }
  // Cells much smaller than those of the solver: a pivot of a local problem costs as much as
  // the problem is large, and the plan refined from the coarse level needs about ten pivots a
  // source whatever the cells. Smaller still when a few points hold the mass (the share of the
  // points that would hold it evenly, (sum m)^2 / (n sum m^2), is low): each of them is then
  // tied to thousands of light points, which makes the trees of its cell large.
  SimplexOptions so;
  MultiscaleOptions mo;
  mo.sweeps = r.sweeps;
  mo.cell = std::min(r.cell, share < 0.5 ? 32 : 96);
  mo.min_size = r.min_size;
  mo.auction = false;
  mo.even_cells = even;
  mo.p = H::squared ? 2 : 1;
  MultiscaleStats ms;
  multiscaleStart<D, double, H>(moved[0].data(), weight[0].data(), n1, moved[1].data(), weight[1].data(), n2, mo, so,
                                ms, ai, aj, nullptr, false);
  for (std::size_t k = 0; k < ai.size(); ++k) {
    ai[k] = order[0][ai[k]];
    aj[k] = order[1][aj[k]];
  }
  return !ai.empty();
}

/// Marginals that potentials ask for, made fit for a balanced transport: no node below a small
/// share of its mass, and the targets scaled to the total of the sources. False when a side
/// asks for nothing.
inline bool balancedMasses(const Problem& P, const double* asked, std::vector<double>& a, std::vector<double>& b) {
  const double floor = 1e-9;
  const int n1 = P.n1, n2 = P.n2;
  a.resize(n1);
  b.resize(n2);
  double sum_a = 0, sum_b = 0;
  for (int i = 0; i < n1; ++i) sum_a += a[i] = std::max(asked[i], floor * P.m[i]);
  for (int j = 0; j < n2; ++j) sum_b += b[j] = std::max(asked[n1 + j], floor * P.m[n1 + j]);
  if (!(sum_a > 0) || !(sum_b > 0) || !std::isfinite(sum_a) || !std::isfinite(sum_b)) return false;
  for (int j = 0; j < n2; ++j) b[j] *= sum_a / sum_b;
  return true;
}

/// Forest of the plan the balanced solver starts its last simplex from, between the marginals
/// predicted.
///
/// The balanced solver builds a nearly optimal plan (coarse to fine, then local problems), and
/// a simplex on the whole problem finishes it: nearly half of its time on a million points.
/// Here that last simplex is left out, the pivots of the unbalanced problem do its work. Worth
/// it when the unbalanced plan is made of several trees: on one large tree a pivot of the
/// forest costs many times one of the balanced simplex. False when the solver has no such
/// start for the problem (small clouds, costs other than the distance or its square in
/// dimension 2 or 3). The flows of the forest may be negative: the simplex repairs them.
template <int D>
bool earlyForest(const Problem& P, const std::vector<double>& guess, std::vector<int>& parent) {
  if constexpr (D == 2 || D == 3) {
    if (P.p != 1 && P.p != 2) return false;
    const int n1 = P.n1, n2 = P.n2, n = P.n();
    std::vector<double> pot = guess.empty() ? std::vector<double>(n, 0.0) : guess, a, b;
    level(P, pot.data());
    for (int u = 0; u < n; ++u) pot[u] = massAt(P, u, pot[u]);
    if (!balancedMasses(P, pot.data(), a, b)) return false;
    // The start cuts the sources with a regular grid: a cloud that crowds a few cells gives a
    // few huge local problems. The more even cloud of the two plays the sources, and when even
    // that one is crowded the cells follow its quantiles.
    const double ex = crowding(D, n1, P.x), ey = crowding(D, n2, P.y);
    const bool turned = ex > 1.5 * ey, even = (turned ? ey : ex) > 1.5;
    std::vector<int> ai, aj;
    const auto arcs = [&](int k1, int k2, const double* x, const double* ma, const double* y, const double* mb) {
      return P.p == 2 ? startArcs<D, Squared>(k1, k2, x, ma, y, mb, even, ai, aj)
                      : startArcs<D, Distance>(k1, k2, x, ma, y, mb, even, ai, aj);
    };
    if (!(turned ? arcs(n2, n1, P.y, b.data(), P.x, a.data()) : arcs(n1, n2, P.x, a.data(), P.y, b.data())))
      return false;
    if (turned) ai.swap(aj);
    for (int& j : aj) j += n1;
    parent.resize(n);
    forestOf(n, (int)ai.size(), ai.data(), aj.data(), parent.data());
    return true;
  } else {
    (void)P;
    (void)guess;
    (void)parent;
    return false;
  }
}

/// Forest of the exact balanced transport between the marginals predicted for the unbalanced plan.
///
/// The prediction is a dual ascent with a safeguard. The potentials start at zero (or at the
/// prediction given: it need not be feasible, the safeguard then only compares transports),
/// levelled; a balanced transport of the marginals they ask for gives feasible potentials,
/// hence a direction, along which the best step is taken; and again, four transports at most.
/// It stops early when the step falls short (the transports no longer agree with one another),
/// when the marginals hardly move (the plan in hand is nearly the right one), or when another
/// transport would cost more than the pivots it spares: a first move that is large, or a move
/// that is not much smaller than the one before.
/// A prediction is judged on the first transport: when the potentials of that transport are
/// closer to it than to no prediction at all, it was good and this one transport is kept.
/// On a line a transport is a sort, far cheaper than the pivots it spares: the ascent then goes
/// on whatever the prediction and the size of the moves, short steps included, 64 transports at
/// most (a heavy penalty converges in three, a light one creeps).
/// The flows of the forest may be negative: the simplex repairs them. False when no balanced
/// transport can be made (a side that asks for nothing).
template <int D>
bool balancedForest(const Problem& P, const std::vector<double>& guess, std::vector<int>& parent) {
  const bool line = D == 1;
  const int rounds = line ? 64 : 4, n1 = P.n1, n2 = P.n2, n = P.n();
  const double least_step = line ? 1e-3 : 0.99, least_move = 0.2 / n, most_move = line ? INF : 2e-3,
               slowest = line ? INF : 0.15, trust = line ? 0.0 : 0.5;
  std::vector<double> flat(n, 0.0), pot, asked(n), a, b, target(n), direction(n), moved(n), wanted(n);
  level(P, flat.data());
  pot = flat;
  if (!guess.empty()) {
    pot = guess;
    level(P, pot.data());
  }
  for (int u = 0; u < n; ++u) asked[u] = massAt(P, u, pot[u]);
  Plan plan;
  bool have = false;
  double before = -1;
  for (int k = 0; k < rounds; ++k) {
    if (!balancedMasses(P, asked.data(), a, b)) break;
    const bool last = k + 1 == rounds;
    Options o;
    o.p = P.p;
    o.potentials = !last;
    o.auction = P.p == 2;  // a gain on squared distances (crowded clouds above all), a loss on the others
    try {
      plan = deblais::solve<D>(Cloud(P.x, (std::size_t)n1, a.data()), Cloud(P.y, (std::size_t)n2, b.data()), o);
    } catch (const std::invalid_argument&) {
      break;
    } catch (const std::runtime_error&) {
      break;
    }
    have = true;
    if (last || (int)plan.potential_source.size() != n1 || (int)plan.potential_target.size() != n2) break;
    std::copy(plan.potential_source.begin(), plan.potential_source.end(), target.begin());
    std::copy(plan.potential_target.begin(), plan.potential_target.end(), target.begin() + n1);
    level(P, target.data());
    if (k == 0 && !guess.empty()) {
      double near = 0, far = 0;
      for (int u = 0; u < n; ++u) {
        near += std::abs(target[u] - pot[u]);
        far += std::abs(target[u] - flat[u]);
      }
      if (near / std::max(far, 1e-300) < trust) break;
    }
    for (int u = 0; u < n; ++u) direction[u] = target[u] - pot[u];
    const double step = bestStep(P, pot.data(), direction.data());
    for (int u = 0; u < n; ++u) moved[u] = pot[u] + step * direction[u];
    level(P, moved.data());
    double change = 0, total = 0;
    for (int u = 0; u < n; ++u) {
      wanted[u] = massAt(P, u, moved[u]);
      change += std::abs(wanted[u] - asked[u]);
      total += asked[u];
    }
    const double move = change / total;
    if (step < least_step || move < least_move || move > (before < 0 ? most_move : slowest * before)) break;
    before = move;
    pot.swap(moved);
    asked.swap(wanted);
  }
  if (!have) return false;
  std::vector<int> src(plan.source.begin(), plan.source.end()), tgt(plan.target.begin(), plan.target.end());
  for (int& j : tgt) j += n1;
  parent.resize(n);
  forestOf(n, (int)src.size(), src.data(), tgt.data(), parent.data());
  return true;
}

/// Hangs on its closest node, by a tight arc, each node alone that has no wall: it holds mass
/// at every potential, and a law of terms has no place of rest for it. The sources first, then
/// the targets that no source took.
inline void hangLone(const Problem& P, const double* wall, std::vector<int>& parent, std::vector<double>& pot) {
  const int n1 = P.n1, n2 = P.n2, n = n1 + n2;
  for (int s = 0; s < 2; ++s) {
    std::vector<char> linked(n, 0);
    for (int u = 0; u < n; ++u)
      if (parent[u] >= 0) linked[u] = linked[parent[u]] = 1;
    std::vector<int> who, to;
    std::vector<double> value;
    for (int u = s ? n1 : 0; u < (s ? n : n1); ++u)
      if (!linked[u] && !(wall[u] < INF)) who.push_back(u - (s ? n1 : 0));
    if (who.empty() || (s ? n1 : n2) == 0) continue;
    value.resize(who.size());
    to.resize(who.size());
    leastOf(P, s, (int)who.size(), who.data(), pot.data() + (s ? 0 : n1), value.data(), to.data());
    for (std::size_t k = 0; k < who.size(); ++k) {
      const int u = (s ? n1 : 0) + who[k];
      pot[u] = value[k];
      parent[u] = (s ? 0 : n1) + to[k];
    }
  }
}

/// Hangs each fixed node alone (a mass, no compliance) on its closest node by a tight arc: it
/// holds its mass at every potential, and no arc to it may look worth entering (a source at 0
/// and two fixed targets at 0 and 1, the start holding the first arc only: the second costs 1
/// against potentials of 0, and the second target would get nothing). For every warm start.
inline void hangFixed(const Problem& P, std::vector<int>& parent, std::vector<double>& pot) {
  const int n = P.n1 + P.n2;
  if ((int)parent.size() != n || (int)pot.size() != n) return;
  std::vector<double> pin(n, 0.0);
  bool any = false;
  for (int u = 0; u < n; ++u)
    if (P.m[u] > 0 && !(P.c[u] > 0)) pin[u] = INF, any = true;
  if (any) hangLone(P, pin.data(), parent, pot);
}

/// A forest whose flows are positive, and its potentials: single nodes, or stars around the
/// closest node where a side cannot be left alone (a fixed marginal; every node under the
/// Kullback-Leibler penalty). The arcs are tight and each tree balances its masses.
inline void coldStart(const Problem& P, std::vector<int>& parent, std::vector<double>& pot,
                      const std::vector<double>& guess = {}) {
  const int n1 = P.n1, n2 = P.n2, n = P.n();
  parent.assign(n, -1);
  const bool free1 = n1 > 0 && P.c[0] > 0, free2 = n2 > 0 && P.c[n1] > 0;
  // The sides whose nodes may not stay alone: a fixed one, any under the Kullback-Leibler
  // penalty, and under laws of terms one that has a node without a wall.
  bool must1 = P.kind == 1 || !free1, must2 = P.kind == 1 || !free2;
  if (P.kind == 3) {
    for (int u = 0; u < n1 && !must1; ++u) must1 = !(P.wall[u] < INF);
    for (int u = n1; u < n && !must2; ++u) must2 = !(P.wall[u] < INF);
  }
  if ((must1 || must2) && n1 > 0 && n2 > 0) {
    std::vector<int> to_target(n1), to_source(n2);
    std::vector<double> zero(std::max(n1, n2), 0.0), out(std::max(n1, n2));
    // Each node joins the node of the other side where its potential would be least, with
    // the potentials predicted when there are (formulaGuess), else zero: its nearest.
    const bool told = guess.size() == (std::size_t)n;
    leastOf(P, 0, n1, nullptr, told ? guess.data() + n1 : zero.data(), out.data(), to_target.data());
    leastOf(P, 1, n2, nullptr, told ? guess.data() : zero.data(), out.data(), to_source.data());
    if (must2 && !must1) {  // every target takes its mass from one source
      for (int j = 0; j < n2; ++j) parent[n1 + j] = to_source[j];
    } else {
      for (int i = 0; i < n1; ++i) parent[i] = n1 + to_target[i];
      if (must1 && must2) {
        // No node may stay alone. The targets that no source chose take a source as their
        // centre, and that source leaves its own star.
        std::vector<char> chosen(n2, 0), centre(n1, 0);
        for (int i = 0; i < n1; ++i) chosen[to_target[i]] = 1;
        for (int j = 0; j < n2; ++j)
          if (!chosen[j]) {
            centre[to_source[j]] = 1;
            parent[n1 + j] = to_source[j];
          }
        std::vector<int> left(n2, 0);
        for (int i = 0; i < n1; ++i) {
          if (centre[i])
            parent[i] = -1;
          else
            ++left[to_target[i]];
        }
        for (int i = 0; i < n1; ++i) {  // a target whose sources all left becomes a leaf of one of them
          if (!centre[i] || left[to_target[i]]) continue;
          parent[n1 + to_target[i]] = i;
          left[to_target[i]] = 1;
        }
      }
    }
  }
  // Parents before children, then the arcs made tight from the roots.
  std::vector<int> first(n, -1), next(n, -1), order, root(n);
  order.reserve(n);
  for (int u = n - 1; u >= 0; --u) {
    if (parent[u] < 0) continue;
    next[u] = first[parent[u]];
    first[parent[u]] = u;
  }
  for (int u = 0; u < n; ++u)
    if (parent[u] < 0) order.push_back(u);
  pot.assign(n, 0.0);
  for (std::size_t at = 0; at < order.size(); ++at) {
    const int u = order[at], above = parent[u];
    if (above < 0) {
      root[u] = u;
    } else {
      const int i = u < n1 ? u : above, j = (u < n1 ? above : u) - n1;
      pot[u] = costOf(P, i, j) - pot[above];
      root[u] = root[above];
    }
    for (int v = first[u]; v >= 0; v = next[v]) order.push_back(v);
  }
  if (P.kind == 3) return;  // the simplex brings each tree to its level
  std::vector<double> S(n, 0.0), T(n, 0.0), give(n, 0.0);
  for (int u = 0; u < n; ++u) {
    (u < n1 ? S : T)[root[u]] += rawMass(P.kind, P.m[u], P.c[u], pot[u]);
    give[root[u]] += P.c[u];
  }
  const double both = (n1 > 0 ? P.c[0] : 0.0) + (n2 > 0 ? P.c[n1] : 0.0);
  for (int u = 0; u < n; ++u) {
    const int r = root[u];
    double shift = 0;
    if (P.kind == 0)
      shift = give[r] > 0 ? (T[r] - S[r]) / give[r] : 0.0;
    else if (S[r] > 0 && T[r] > 0 && both > 0)
      shift = std::log(T[r] / S[r]) / both;
    pot[u] += u < n1 ? -shift : shift;
  }
}

/// The start of solveArrays: a forest in out.parent, and in out.pot the potentials of a cold
/// start. G holds the geometry it is read from: P itself, or the clouds where a formula is
/// |x - y|^p (Problem::native). Returns whether the start is cold (stars).
template <int D>
bool startOf(const Problem& P, const Problem& G, int carried, Solved& out) {
  const int n1 = P.n1, n2 = P.n2, n = n1 + n2, dim = G.dim;
  std::vector<double> guess;
  Start info;
  // Off the squared distance no grid predicts the potentials: from 2048 points a side, in
  // dimension 3 at most, those of a small problem on cells of equal counts are carried.
  const bool cones = !G.dense && G.p != 2 && dim <= 3 && std::min(n1, n2) >= 2048;
  if (G.dense) {
    // Costs given pair by pair: no geometry predicts their potentials, and laws that are a
    // start only have none to follow. A formula of the points has a small problem of its own.
    out.left = P.kind == 3 && P.near;
    if (!out.left && G.dense->formula && std::min(n1, n2) >= formula_guess_least) formulaGuess<D>(G, guess);
  } else if (cones) {
    coneGuess<D>(G, guess, info);
  } else if (G.hint && G.p == 2 && dim <= 3) {
    guess.assign(G.hint, G.hint + n);
  } else if (G.p == 2 && dim <= 3) {
    if (carried < 0) carried = std::max(16384, n / 32);
    shiftedGuess<D>(G, guess, info);
    out.left = P.kind == 3 && P.near && !info.has_small;
    if (carried > 0 && info.has_small && !info.empty && !info.scattered) bestGuess<D>(G, guess, carried, info.small);
  }
  // The start without the last simplex of the balanced solver when the plan is made of many
  // pieces: 0.4 of them for 200 000 points, and fewer for more points (the last simplex of
  // the balanced solver grows faster than the rest). With the cones no count of pieces is
  // predicted: the trees of the plan of the small problem are counted, four or more.
  // Potentials given are those of a plan seen from afar, which no count of pieces describes:
  // the start without the last simplex is the faster one there (3.1 to 4.9 s, against 4.8 to
  // 7.2 s from the whole balanced plan, six problems of 100 000 points a side).
  const bool early = G.hint ? true : cones ? info.cone_trees >= 4 : info.pieces >= 0.4 * std::sqrt(2e5 / n);
  // The plan of the small problem moves nothing: most likely this one does not either (clouds
  // too far apart for what the penalty lets through), and no transport is worth its time as a
  // start. The cold start is then the plan itself, or close to it. The same for a plan in
  // crumbs.
  bool cold = G.dense || info.empty || info.scattered;
  if (!cold) {
    bool have = early && earlyForest<D>(G, guess, out.parent);
    if (!have) have = balancedForest<D>(G, guess, out.parent);
    if (have)
      out.pot.assign(n, 0.0);
    else
      cold = true;
  }
  // Stars, on the potentials predicted when there are: under the formula itself, which
  // the clouds of a native formula hold as well.
  if (cold) coldStart(P, out.parent, out.pot, P.dense ? guess : std::vector<double>{});
  return cold;
}

template <int D>
Solved solveArrays(const Problem& P, int carried) {
  const double began = now();
  const int n1 = P.n1, n2 = P.n2, n = n1 + n2, dim = P.dim;
  // A small problem gains nothing from many threads, and loses much when they wait for one
  // another on a busy machine: one thread for 4096 points.
  const ThreadScope few(std::min(maxThreads(), 1 + n / 4096));
  Solved out;
  bool cold = false;
  if (P.start_u) {
    // A plan given: the forest of its support, which the simplex mends.
    out.parent.resize(n);
    forestOf(n, P.start_arcs, P.start_u, P.start_v, out.parent.data());
    out.pot.assign(n, 0.0);
    if (P.afar) out.report.keep = [&](const std::function<double(int)>& at) { return nearStart(P, *P.afar, at); };
    out.left = P.kind == 3 && P.near;  // laws that are a start only: the quadratic problems go on from it
  } else if (P.dense && P.native && P.native->dim >= 1 && P.native->dim <= 3) {
    // A formula that is |x - y|^p between other points starts as those clouds do.
    Problem G = P;
    G.dense = nullptr;
    G.native = nullptr;
    G.hint = nullptr;
    G.x = P.native->x;
    G.y = P.native->y;
    G.dim = P.native->dim;
    G.p = P.native->p;
    cold = G.dim == 1   ? startOf<1>(P, G, carried, out)
           : G.dim == 2 ? startOf<2>(P, G, carried, out)
                        : startOf<3>(P, G, carried, out);
  } else {
    cold = startOf<D>(P, P, carried, out);
  }
  out.seconds_start = now() - began;
  if (out.left) {
    if (cold) out.parent.clear();
    return out;
  }
  if (P.kind == 3) {
    // The simplex on the laws of terms, in 3 sums a node when they fit, in 11 otherwise. Its
    // forest is mended in any case: no closed form gives the levels of the trees of a start.
    if (!cold) hangLone(P, P.wall, out.parent, out.pot);
    double most = 0;
    for (int u = 0; u < n; ++u) most = std::max(most, P.m[u]);
    bool open = true;  // no wall at all: the simplex sieves its keys by a sign
    for (int u = 0; u < n && open; ++u) open = !(P.wall[u] < INF);
    const auto run = [&](auto& law) {
      if (!law.set(n1, P.law[0], P.law[1], P.wall, most)) return false;
      law.open = open;
      out.passes = solveLaw(law, n1, n2, P.dense, P.x, P.y, dim, P.p, out.parent.data(), out.pot.data(), 16, 24, 128,
                            1.0, 0.05, 0.03, 1e-13 * scaleOf(P), 5000, 1, out.report);
      return true;
    };
    TermLaw<3> brief;
    TermLaw<11> many;
    TermLaw<16> wide;  // eight exponentials a side
    if (!run(brief) && !run(many) && !run(wide)) throw Unstable{};
    if (!allFinite(out.pot)) throw Unstable{};
    // A node without a wall holds some mass wherever it stands: alone, it has no place.
    std::vector<char> linked(n, 0);
    for (int u = 0; u < n; ++u)
      if (out.parent[u] >= 0) linked[u] = linked[out.parent[u]] = 1;
    for (int u = 0; u < n; ++u)
      if (!linked[u] && !(P.wall[u] < INF)) throw Unstable{};
    return out;
  }
  // The cold start hangs its fixed nodes; a warm one may leave some alone, under either penalty.
  if (!cold) hangFixed(P, out.parent, out.pot);
  // Under the Kullback-Leibler penalty the forest holds exponentials of the potentials over the
  // penalty: a start whose exponents are near the end of the range is not tried.
  if (P.kind == 1)
    for (int u = 0; u < n; ++u)
      if (!(P.c[u] * std::abs(out.pot[u]) <= 600)) throw Unstable{};
  out.passes = solve(n1, n2, P.kind, P.m, P.c, P.dense, P.x, P.y, dim, P.p, out.parent.data(), out.pot.data(), 16, 24,
                     128, 1.0, 0.05, 0.03, 1e-13 * scaleOf(P), 5000, cold ? 0 : 1, out.report);
  out.report.keep = nullptr;
  if (out.report.given_up) return out;
  if (P.kind == 1 && !allFinite(out.pot)) throw Unstable{};
  return out;
}

// ---------------------------------------------------------------------------------------------
// A divergence given by its function
// ---------------------------------------------------------------------------------------------

/// The Kullback-Leibler divergence as a function, for the problems where the exponentials of
/// its own forest leave the range of a double.
inline void kullbackLeibler(double r, double a, double* out, const void*) {
  out[0] = r > 0 ? r * std::log(r / a) - r + a : a;
  out[1] = std::log(r / a);
  out[2] = 1 / r;
}

/// A divergence at r = 0, by its limits: a function such as r log r has no value there, and
/// its slope is infinite.
inline void curveAtZero(const PenaltyFunction& f, double a, double at[3]) {
  f.evaluate(0.0, a, at, f.context);
  if (at[0] != at[0]) {
    double near[3];
    f.evaluate(std::max(a * 1e-200, std::numeric_limits<double>::min()), a, near, f.context);
    at[0] = near[0];
  }
  // At a point without mass, zero is the mass of the point: a formula may give there any slope
  // of the corner (|r - a| gives 0), or none (2 (1 - sqrt(a / r)) gives 0 / 0), where the one
  // that counts is the slope just above zero.
  if (a == 0 && std::isfinite(at[0])) {
    double near[3];
    f.evaluate(std::numeric_limits<double>::min(), a, near, f.context);
    if (near[1] == near[1] && !(at[1] >= near[1])) at[1] = near[1];
  }
  // No value at zero: the divergence starts above it, and whatever its formula says of a
  // slope there, every slope is above the one at zero.
  if (!(at[1] == at[1]) || !std::isfinite(at[0])) at[1] = -INF;
  if (!(at[2] > 0)) at[2] = INF;
}

/// A divergence at the marginal r of a plan. A divergence with a wall (an entropy of
/// Fermi-Dirac, that lets no point hold more than twice its mass) has marginals on the wall,
/// or past it by a rounding, where a function such as (2a - r) log(2a - r) has no value: the
/// divergence is continuous up to its wall, and its value is the one a few rounding errors
/// before, towards a. Not a number: the marginal is out of the domain of the divergence.
inline double curveValue(const PenaltyFunction& f, double r, double a) {
  double at[3];
  if (r > 0)
    f.evaluate(r, a, at, f.context);
  else
    curveAtZero(f, a, at);
  // Towards a first, then away from it: a divergence with a pole under the mass of its point
  // holds what lies on the other side of its marginals, and one that ends at that mass holds
  // one side of it only.
  for (double step = 4e-16; !std::isfinite(at[0]) && r > 0 && step < 1e-9; step *= 4) {
    const double way = r > a ? -step : step;
    f.evaluate(r * (1 + way), a, at, f.context);
    if (!std::isfinite(at[0])) f.evaluate(r * (1 - way), a, at, f.context);
  }
  return at[0];
}

/// A divergence with a ceiling has no value past it, but its formula may: r / (2a - r) is a
/// number past 2a, on another branch, and so is its slope. A mass above a where the value is
/// not a number, or where the curvature is negative, is past the ceiling: too high, whatever
/// its slope says.
inline bool pastCeiling(double r, double a, const double at[3]) {
  return r > a && (!std::isfinite(at[0]) || at[2] * r < -1e-6 * (1 + std::abs(at[1])));
}

/// Whether the values `at` of a divergence at the mass r can be those of a convex function that
/// has the values `under` at a lower mass: a slope under the lower one, or a value under the
/// tangent there, says that r is past the ceiling. Far past a pole a formula can be as flat as
/// it likes, which its curvature alone does not tell. slope: the size of the slopes looked for.
inline bool convexFrom(double below, const double under[3], double r, const double at[3], double a, double slope) {
  if (at[1] < under[1] - 1e-9 * (std::abs(under[1]) + std::abs(at[1]) + std::abs(slope))) return false;
  if (!std::isfinite(under[0]) || !std::isfinite(under[1])) return true;
  const double rise = under[1] * (r - below);
  return !(at[0] < under[0] + rise - 1e-6 * (std::abs(under[0]) + std::abs(at[0]) + std::abs(rise)) - 1e-9 * (r + a));
}

/// A mass that the divergence from a holds, with a value and a slope there, and where it does
/// not bend down (past a pole a formula still has values, on a branch that is not the
/// divergence): a itself, or the first one of a / 2, 2 a, a / 4, 4 a and so on. Not a number
/// when it holds none of them.
inline double anchorOf(const PenaltyFunction& f, double a) {
  double at[3];
  for (int k = 0; k <= 80; ++k) {
    const double r = k == 0 ? a : std::ldexp(a, k % 2 ? -(k + 1) / 2 : k / 2);
    f.evaluate(r, a, at, f.context);
    // Bending down is read over the way from a: next to zero any curvature is small.
    if (std::isfinite(at[0]) && std::isfinite(at[1]) && !(at[2] * std::max(r, a) < -1e-6 * (1 + std::abs(at[1]))))
      return r;
  }
  return std::numeric_limits<double>::quiet_NaN();
}

/// The range of masses that a divergence from a holds, around `ref`, a mass that it holds: where
/// it has a value and a slope that are those of a convex function as seen from `ref`. From 0
/// when it holds a mass a million millions of times under `ref`, and up to INF when it holds
/// one as far above.
inline void rangeOf(const PenaltyFunction& f, double a, double ref, double range[2]) {
  double at[3], here[3];
  f.evaluate(ref, a, here, f.context);
  const auto held = [&](double r) {
    f.evaluate(r, a, at, f.context);
    if (!std::isfinite(at[0]) || at[1] != at[1]) return false;
    if (r < ref) return convexFrom(r, at, ref, here, a, 0.0);
    return !(at[2] * r < -1e-6 * (1 + std::abs(at[1]))) && convexFrom(ref, here, r, at, a, 0.0);
  };
  double lo = std::ldexp(ref, -40), hi = ref;
  range[0] = 0;
  if (!held(lo)) {
    for (int k = 0; k < 64 && hi - lo > 1e-14 * hi; ++k) {
      const double mid = (lo + hi) / 2;
      (held(mid) ? hi : lo) = mid;
    }
    range[0] = hi;
  }
  lo = ref, hi = std::ldexp(ref, 40);
  range[1] = INF;
  if (held(hi)) return;
  for (double next = 2 * ref; next < hi; next *= 2) {
    if (!held(next)) {
      hi = next;
      break;
    }
    lo = next;
  }
  for (int k = 0; k < 64 && hi - lo > 1e-14 * hi; ++k) {
    const double mid = (lo + hi) / 2;
    (held(mid) ? lo : hi) = mid;
  }
  range[1] = lo;
}

/// The curvature of a divergence at the mass r, where its function gives none (not a number):
/// by its slopes at r and a millionth of the way to `ref`, a mass that the divergence holds.
inline void curvatureBySlopes(const PenaltyFunction& f, double r, double a, double ref, double at[3]) {
  if (at[2] == at[2]) return;
  double near[3];
  const double h = r != ref ? (ref - r) * 1e-6 : -r * 1e-6;
  f.evaluate(r + h, a, near, f.context);
  const double bend = (near[1] - at[1]) / h;
  at[2] = bend == bend && std::isfinite(near[0]) ? std::max(bend, 0.0) : INF;
}

/// The mass r >= 0 where the slope of the divergence from a is y: 0 where the slope is above y
/// from the start, INF where it stays below. The slope increases with r: Newton steps from
/// `guess`, between bounds that take over when a step leaves them, and that move away faster
/// and faster while one of them is missing. at: the divergence, its
/// slope and its curvature at the mass returned; at a mass of zero the slope is the one at
/// zero, or y itself when the mass is only too small to be a number.
///
/// The slope need not take the value y: it may jump over it at a corner of the divergence, or
/// stop short of it where the divergence ends, at a ceiling (a mass past which it has no value,
/// or whose value and curvature are those of another branch of its formula) or at a floor
/// above zero. The mass is then the corner or the end, by the side that the divergence holds,
/// and the curvature returned is infinite: the mass stays there over a range of slopes.
/// cap: the most that a node may hold, a ceiling as well; without one, a slope that stays below
/// y asks for a mass without bound, INF. ref: a mass that the divergence holds, which tells a
/// mass under its floor from one past its ceiling (0: a). side: if given, the slopes of the
/// divergence just below and just above the mass returned (-INF and INF past its ends).
inline double massOfSlope(const PenaltyFunction& f, double a, double y, double guess, double at[3], double cap = INF,
                          double ref = 0, double* side = nullptr) {
  if (!(ref > 0)) ref = a;
  if (side) side[0] = -INF, side[1] = INF;
  curveAtZero(f, a, at);
  if (at[1] >= y) {
    if (side) side[1] = at[1];
    return 0.0;
  }
  const double value_at_zero = at[0], least = std::max(a * 1e-290, 1e-300), most = std::min(cap, 1e300);
  // A point without mass has no scale of its own: the search starts at 1, as zero would not move.
  double lo = 0, hi = INF, r = guess > least && guess < most ? guess : std::min(ref > 0 ? ref : 1.0, most), away = 1;
  double under[3] = {at[0], at[1], at[2]}, over[3] = {INF, INF, INF};  // at lo, and at hi
  bool grounded = false, held = false;  // whether lo is a mass above zero that the divergence holds, and hi one
  // Where r stands: -1 under the mass looked for (or under the floor), 1 above it (or past the ceiling).
  const auto place = [&] {
    const double gap = at[1] - y;
    const bool none = !std::isfinite(at[0]) || at[1] != at[1];
    const bool below = none && r < ref;
    const bool past = !below && (none || pastCeiling(r, ref, at) || !convexFrom(lo, under, r, at, a, y));
    if (gap == 0 && !past && !below) return 0;
    if (below || (gap < 0 && !past)) {
      lo = r;
      grounded = !below;
      under[0] = below ? INF : at[0];
      under[1] = below ? -INF : at[1];
      under[2] = below ? INF : at[2];
      return -1;
    }
    hi = r;
    held = !past;  // a slope that is not a number counts as too high
    if (held) std::copy(at, at + 3, over);
    return past ? 2 : 1;
  };
  for (int turn = 0; turn < 300; ++turn) {
    f.evaluate(r, a, at, f.context);
    const int where = place();
    if (where == 0) {
      curvatureBySlopes(f, r, a, ref, at);
      if (side) side[0] = side[1] = at[1];
      return r;
    }
    if (where < 0 && grounded && r >= most) {
      // It asks for more than there is: all that a node may hold, or a mass without bound.
      if (!(cap < INF)) return INF;
      if (side) side[0] = at[1];
      at[2] = INF;
      return r;
    }
    const bool sound = where == 1 || (where == -1 && grounded);  // a mass that the divergence holds
    double next = sound && at[2] > 0 && std::isfinite(at[1]) ? r - (at[1] - y) / at[2] : -1.0;
    if (!(next > lo && next < hi))
      next = hi == INF     ? r * (away *= 8)
             : lo == 0     ? r / (away *= 8)
             : hi > 4 * lo ? std::sqrt(lo) * std::sqrt(hi)
                           : (lo + hi) / 2;
    else if (hi == INF && next > 8 * away * r)
      next = r * (away *= 8);  // no leap to the end of the numbers on the word of a curvature
    if (next < least) {
      f.evaluate(least, a, at, f.context);
      if (!std::isfinite(at[0])) at[0] = value_at_zero;
      at[1] = y;
      at[2] = INF;
      return 0.0;
    }
    if (next > most) next = most;
    const bool close = std::abs(next - r) <= 4e-16 * r;
    r = next;
    if (close) break;
  }
  f.evaluate(r, a, at, f.context);
  if (place() == 0) {
    curvatureBySlopes(f, r, a, ref, at);
    if (side) side[0] = side[1] = at[1];
    return r;
  }
  // The end of the bracket that the divergence holds, the closest one in slope if both are.
  const double short_of = grounded ? y - under[1] : INF, beyond = held ? over[1] - y : INF;
  if (!(short_of < INF) && !(beyond < INF)) return r;  // no mass that the divergence holds: its values say so
  const bool lower = short_of <= beyond;
  r = lower ? lo : hi;
  std::copy(lower ? under : over, (lower ? under : over) + 3, at);
  if (side) {
    side[0] = grounded ? under[1] : -INF;
    side[1] = held ? over[1] : INF;
  }
  curvatureBySlopes(f, r, a, ref, at);
  // A slope that its curvature does not bring to y within the bracket: a corner, or an end.
  // Not the steps of a slope that its formula rounds (a power close to 1, whose slope is a
  // difference of numbers close to 1 over their gap): those are far under what the curvature
  // moves the slope by over the mass.
  const double width = std::max(hi - lo, 4e-16 * r), gap = lower ? short_of : beyond;
  const double rounded = at[2] > 0 && at[2] < INF ? 1e-8 * at[2] * r : 0.0;
  if (gap > 64 * at[2] * width + 1e-12 * (std::abs(y) + std::abs(at[1])) + rounded) at[2] = INF;
  return r;
}

/// The mass that the node u of a problem of kind 2 holds at a potential: the one where the slope
/// of its divergence is minus its compliance times the potential, its own mass on a fixed side.
inline double curveMass(const Problem& P, int u, double pot, double guess, double at[3], double* side = nullptr) {
  const double c = P.c[u];
  if (!(c > 0)) {
    at[0] = at[1] = 0;
    at[2] = INF;
    if (side) side[0] = -INF, side[1] = INF;
    return P.m[u];
  }
  return massOfSlope(P.curve[u >= P.n1], P.m[u], -c * pot, guess, at, P.cap, P.ref ? P.ref[u] : 0.0, side);
}

/// Step along a direction, 1 at most, that raises the dual value the most: it is concave, and
/// its slope along the direction is the masses held, times the direction. The steps where a
/// potential leaves the reach of its divergence (a mass without bound) are left out. wall: the
/// potential from which each node holds nothing. fine: the step is found to that much of 1.
/// pinned, target: the nodes whose mass is not read from their divergence, which holds a range
/// of masses at their potential: theirs goes from `guess` to `target` along the step.
inline double curveStep(const Problem& P, const double* pot, const double* direction, const double* guess,
                        const double* wall, double fine = 1e-9, const char* pinned = nullptr,
                        const double* target = nullptr) {
  const int n = P.n();
  const auto slope = [&](double t) {
    double sum = 0;
    DEBLAIS_OMP(parallel for schedule(static) reduction(+ : sum) if (n >= 16384))
    for (int u = 0; u < n; ++u) {
      if (direction[u] == 0) continue;
      if (pinned && pinned[u]) {
        sum += direction[u] * (guess[u] + t * (target[u] - guess[u]));
        continue;
      }
      const double at_t = pot[u] + t * direction[u];
      if (at_t >= wall[u]) continue;
      double at[3];
      sum += direction[u] * curveMass(P, u, at_t, guess[u], at);
    }
    return sum;
  };
  double top = 1, at_top = slope(top);
  for (int k = 0; k < 60 && !std::isfinite(at_top); ++k) at_top = slope(top /= 2);
  if (!std::isfinite(at_top)) return 0.0;
  if (at_top >= 0) return top;
  const double at_zero = slope(0.0);
  if (!(at_zero > 0)) {
    // A dual that is flat along the whole step, to the rounding of its slope, is as good at its
    // end: the quadratic problem is taken whole. Its pinned nodes go back to their jumps there,
    // where a step of nothing would leave them off it for good.
    double spread = 0;
    DEBLAIS_OMP(parallel for schedule(static) reduction(+ : spread) if (n >= 16384))
    for (int u = 0; u < n; ++u) spread += std::abs(direction[u] * guess[u]);
    const double flat = 1e-10 * spread;
    return top == 1 && std::abs(at_zero) <= flat && std::abs(at_top) <= flat ? 1.0 : 0.0;
  }
  return brent(slope, 0.0, top, at_zero, at_top, fine * top, 4 * std::numeric_limits<double>::epsilon());
}

/// Raises the nodes that a forest leaves alone to the largest potentials that the other side
/// leaves them. Alone, a node of a quadratic problem holds nothing and sits where its mass
/// ends; the divergence it stands for may still hold some there (r log r never lets go of all
/// its mass), which the next quadratic problem ships from the potential where the node meets
/// its first arc. The sources first, then the targets against them: the potentials stay
/// feasible, and none is lowered, so the dual value does not fall.
inline void liftLone(const Problem& P, const std::vector<int>& parent, std::vector<double>& pot) {
  const int n1 = P.n1, n = P.n();
  std::vector<char> linked(n, 0);
  for (int u = 0; u < n; ++u)
    if (parent[u] >= 0) linked[u] = linked[parent[u]] = 1;
  for (int s = 0; s < 2; ++s) {
    std::vector<int> who;
    std::vector<double> value;
    for (int u = s ? n1 : 0; u < (s ? n : n1); ++u)
      if (!linked[u]) who.push_back(u - (s ? n1 : 0));
    if (who.empty()) continue;
    value.resize(who.size());
    leastOf(P, s, (int)who.size(), who.data(), pot.data() + (s ? 0 : n1), value.data());
    for (std::size_t k = 0; k < who.size(); ++k) {
      const int u = (s ? n1 : 0) + who[k];
      pot[u] = std::max(pot[u], value[k]);
    }
  }
}

/// How far the masses held are from a plan on a forest, 1 or less when they are one to
/// rounding, infinite when a mass is not a number. What a tree holds in excess on one side, and what an arc would ship
/// backwards, is nothing when it is under `least`, or a share `part` of what the tree holds, or when a shift of `slip`
/// of the potentials takes it away: `give` is how much mass each node gains or loses per unit of potential. That last
/// excuse is a guess, the mass of a node need not follow its slope over the shift: `bare` is the same measure without
/// it. S, T, G, root: scratch, one value per node; on return S and T hold the sums of the trees at their roots.
inline double unrest(const Problem& P, const int* parent, const double* held, const double* give, double least,
                     double part, double slip, std::vector<double>& S, std::vector<double>& T, std::vector<double>& G,
                     std::vector<int>& root, double* bare = nullptr) {
  const int n1 = P.n1, n = P.n();
  for (int u = 0; u < n; ++u) {
    if (!(held[u] < INF)) return INF;  // a potential out of the reach of its divergence
    S[u] = u < n1 ? held[u] : 0.0;
    T[u] = 0.0;
    G[u] = give[u];
  }
  if (treeSums(n, parent, G.data(), T.data(), root.data())) throw std::logic_error("deblais: the forest holds a cycle");
  for (int u = 0; u < n; ++u) T[u] = u < n1 ? 0.0 : held[u];
  treeSums(n, parent, S.data(), T.data(), root.data());
  double most = 0, plain = 0;
  for (int u = 0; u < n; ++u) {
    const double flow = u < n1 ? S[u] - T[u] : T[u] - S[u];
    const double off = parent[u] < 0 ? std::abs(flow) : -flow;
    if (!(off > least)) continue;
    // A compliance without bound (a curvature of zero) would excuse any imbalance: it excuses none.
    const double share = off / (part * (S[root[u]] + T[root[u]]));
    const double value = G[u] > 0 && G[u] < INF ? std::min(share, off / (slip * G[u])) : share;
    most = std::max(most, value);
    plain = std::max(plain, share);
  }
  if (bare) *bare = plain;
  return most;
}

/// Masses that a forest ships, each one between the bounds of its node: low[u] <= held[u] <=
/// high[u], no arc ships backwards and no tree is out of balance, by more than the slack of
/// the tree (one value per node, read at the roots). The flow of the arc above a node is its
/// mass less the flows of the arcs below it; from the leaves up, the bounds of the nodes give
/// those of the flows, and from the roots down a flow within its bounds is shared between the
/// node and the arcs below it, in proportion to the room that each has. held: the masses
/// wished for on entry, those found on return, the wishes where the forest ships them. False,
/// and held untouched, when the forest ships no such masses.
inline bool massesWithin(int n, const int* parent, const double* low, const double* high, const double* slack,
                         const int* root, double* held) {
  std::vector<int> start(n + 1, 0), kids(n), order;
  for (int u = 0; u < n; ++u)
    if (parent[u] >= 0) ++start[parent[u] + 1];
  for (int u = 0; u < n; ++u) start[u + 1] += start[u];
  std::vector<int> fill(start.begin(), start.end() - 1);
  order.reserve(n);
  for (int u = 0; u < n; ++u) {
    if (parent[u] >= 0)
      kids[fill[parent[u]]++] = u;
    else
      order.push_back(u);
  }
  for (std::size_t q = 0; q < order.size(); ++q)
    for (int k = start[order[q]]; k < start[order[q] + 1]; ++k) order.push_back(kids[k]);
  if ((int)order.size() != n) return false;
  // The mass wished for, within the bounds of its node.
  const auto wished = [&](int u) { return held[u] < INF ? std::min(std::max(held[u], low[u]), high[u]) : low[u]; };
  std::vector<double> lo(n), hi(n), wish(n), flow(n);
  for (int q = n - 1; q >= 0; --q) {
    const int u = order[q];
    if (!(low[u] <= high[u]) || !(low[u] < INF)) return false;
    double a = low[u], b = high[u], w = wished(u);
    for (int k = start[u]; k < start[u + 1]; ++k) {
      const int v = kids[k];
      a -= hi[v];
      b -= lo[v];
      w -= wish[v];
    }
    const double tol = slack[root[u]];
    a = std::max(a, -tol);
    if (parent[u] < 0) b = std::min(b, tol);
    if (!(a <= b)) return false;
    lo[u] = a;
    hi[u] = b;
    wish[u] = parent[u] < 0 ? std::min(std::max(0.0, a), b) : std::min(std::max(w, a), b);
  }
  for (int q = 0; q < n; ++q) {
    const int u = order[q];
    if (parent[u] < 0) flow[u] = wish[u];
    double mass = wished(u), sum = mass;
    for (int k = start[u]; k < start[u + 1]; ++k) sum -= wish[kids[k]];
    const double lack = flow[u] - sum;  // what the node and the arcs below it must add to their wishes
    if (lack > 0) {
      double room = high[u] - mass;
      for (int k = start[u]; k < start[u + 1]; ++k) room += wish[kids[k]] - lo[kids[k]];
      const double share = room < INF ? (room > 0 ? std::min(lack / room, 1.0) : 0.0) : 0.0;
      for (int k = start[u]; k < start[u + 1]; ++k)
        flow[kids[k]] = wish[kids[k]] - share * (wish[kids[k]] - lo[kids[k]]);
      mass = room < INF ? mass + share * (high[u] - mass) : mass + lack;
    } else if (lack < 0) {
      double room = mass - low[u];
      int endless = -1;
      for (int k = start[u]; k < start[u + 1]; ++k) {
        room += hi[kids[k]] - wish[kids[k]];
        if (endless < 0 && !(hi[kids[k]] < INF)) endless = kids[k];
      }
      const double share = endless < 0 && room > 0 ? std::min(-lack / room, 1.0) : 0.0;
      for (int k = start[u]; k < start[u + 1]; ++k)
        flow[kids[k]] = share > 0 ? wish[kids[k]] + share * (hi[kids[k]] - wish[kids[k]]) : wish[kids[k]];
      if (endless >= 0)
        flow[endless] = wish[endless] - lack;
      else
        mass -= share * (mass - low[u]);
    } else {
      for (int k = start[u]; k < start[u + 1]; ++k) flow[kids[k]] = wish[kids[k]];
    }
    wish[u] = mass;  // the wish of a node is read no more: its mass takes its place
  }
  for (int q = 0; q < n; ++q) held[order[q]] = wish[order[q]];
  return true;
}

/// The most that a side can hold in a plan that costs no more than the empty one, when the
/// divergences of both sides are weighed (kind 2, no side fixed): the least of the two sides,
/// and no node of either side holds more. The empty plan pays a budget over the least values of
/// all the divergences, and so does the plan at most; past a mass where its slope is positive a
/// divergence is above its tangent there, which turns the budget into a mass. A ceiling under
/// that mass bounds its node by itself. INF when no side is bounded so: a divergence without a
/// value at zero or without a minimum, or one that stays flat past its minimum.
inline double massBound(const Problem& P) {
  const int n1 = P.n1, n = P.n();
  long double budget = 0, rest0 = 0, rest1 = 0;
  double rise0 = INF, rise1 = INF;  // the least slope of a side at the masses of rest, over the compliance
  bool none = false;
  DEBLAIS_OMP(parallel for schedule(static) reduction(+ : budget, rest0, rest1) reduction(min : rise0, rise1) \
              reduction(|| : none) if (n >= 16384))
  for (int u = 0; u < n; ++u) {
    const PenaltyFunction& f = P.curve[u >= n1];
    const double a = P.m[u], c = P.c[u];
    double zero[3], least[3], at[3];
    if (!(c > 0) || !(a > 0)) {
      none = true;
      continue;
    }
    if (P.ref && P.ref[u] != a) {  // a divergence that does not hold the mass of its point
      none = true;
      continue;
    }
    curveAtZero(f, a, zero);
    const double r = massOfSlope(f, a, 0.0, a, least);
    if (!(r < INF) || !std::isfinite(zero[0]) || !std::isfinite(least[0])) {
      none = true;
      continue;
    }
    budget += (long double)(std::max(zero[0] - least[0], 0.0) / c);
    const double from = 2 * std::max(r, a);
    f.evaluate(from, a, at, f.context);
    (u < n1 ? rest0 : rest1) += from;
    if (pastCeiling(from, a, at) || at[1] != at[1]) continue;  // a ceiling under that mass
    const double rise = at[1] > 0 ? at[1] / c : 0.0;
    if (u < n1)
      rise0 = std::min(rise0, rise);
    else
      rise1 = std::min(rise1, rise);
  }
  if (none) return INF;
  const double side0 = (double)(rest0 + (rise0 < INF ? budget / rise0 : 0.0L));
  const double side1 = (double)(rest1 + (rise1 < INF ? budget / rise1 : 0.0L));
  const double bound = std::min(side0, side1);
  return bound == bound ? bound : INF;
}

/// Whether the divergence from a holds the mass r: its values there (at) are numbers, and those
/// of a convex function as seen from a / 1024, where its values are `under`.
inline bool soundAt(const PenaltyFunction& f, double r, double a, const double under[3], double at[3]) {
  f.evaluate(r, a, at, f.context);
  return std::isfinite(at[1]) && !pastCeiling(r, a, at) &&
         (r <= a / 1024 || convexFrom(a / 1024, under, r, at, a, 0.0));
}

/// The largest mass that a divergence from a holds, where its value or its slope stops being
/// a number or those of a convex function (see pastCeiling and convexFrom): INF when it has
/// none below a million millions of times a. under: its values at a / 1024.
inline double ceilingOf(const PenaltyFunction& f, double a, const double under[3]) {
  double at[3], lo = a, hi = 2 * a;  // a divergence has a value at the mass itself
  for (int k = 0; k < 40 && soundAt(f, hi, a, under, at); ++k) {
    lo = hi;
    hi *= 2;
  }
  if (soundAt(f, hi, a, under, at)) return INF;
  for (int k = 0; k < 64 && hi - lo > 1e-15 * hi; ++k) {
    const double mid = (lo + hi) / 2;
    (soundAt(f, mid, a, under, at) ? lo : hi) = mid;
  }
  return lo;
}

/// Potentials to start from when one side is fixed and the other one pays a divergence with a
/// ceiling, a mass past which it has no value: those of the limit of the problem as the weight
/// goes to zero. There the divergence is the constraint of its ceiling alone, and the problem
/// is the transport of all the fixed side into the ceilings, a partial transport. At a small
/// weight each node goes from its ceiling to nothing over a width of potential far below the
/// costs: from potentials of zero the quadratic problems swing between full and empty nodes
/// (50 of them at a weight of 1e-5 for 4,000 points, and no end at 1e-6), while around the
/// potentials of the limit the nodes that are neither full nor empty stand within their
/// widths, and 5 to 10 problems end there. At a weight where the widths compare with the
/// costs the limit tells little, and costs a transport: it is left out. scale: the one of the
/// costs. The divergence need not be the least at the mass of its node: a queue, whose cost
/// grows from an empty node up to the rate of its service, is one with a ceiling. False, and pot untouched, when the
/// problem is not of this kind.
template <int D>
bool limitStart(const Problem& P, double scale, std::vector<double>& pot) {
  const int n1 = P.n1, n2 = P.n2, n = n1 + n2;
  bool fixed[2] = {true, true};
  for (int u = 0; u < n; ++u)
    if (P.c[u] > 0) fixed[u >= n1] = false;
  if (fixed[0] == fixed[1] || P.ref) return false;
  const int s = fixed[0] ? 1 : 0, first = s ? n1 : 0, count = s ? n2 : n1;
  const PenaltyFunction& f = P.curve[s];
  // The ceilings, most often the same number of times the mass of each node, and the widths:
  // the potential that takes a node from a quarter of its ceiling to three quarters.
  std::vector<double> room(count, 0.0);
  double times = 0, all = 0, sent = 0;
  for (int k = 0; k < count; ++k) {
    const int u = first + k;
    const double a = P.m[u];
    if (!(P.c[u] > 0)) return false;
    if (!(a > 0)) continue;
    double at[3], low[3], under[3], top = INF;
    f.evaluate(a / 1024, a, under, f.context);
    const auto sound = [&](double r, double out[3]) { return soundAt(f, r, a, under, out); };
    if (times > 0 && sound(a * times * (1 - 1e-12), at) && !sound(a * times * (1 + 1e-12), at)) top = a * times;
    if (!(top < INF)) {
      top = ceilingOf(f, a, under);
      if (!(top < INF)) return false;
      times = top / a;
    }
    if (!sound(0.25 * top, low) || !sound(0.75 * top, at)) return false;
    if (!((at[1] - low[1]) / P.c[u] <= 0.25 * scale)) return false;
    room[k] = top;
    all += top;
  }
  for (int u = s ? 0 : n1; u < (s ? n1 : n); ++u) sent += P.m[u];
  if (!(sent > 0) || !(sent <= all * (1 - 1e-9))) return false;
  Options options;
  options.p = P.p;
  options.threads = maxThreads();
  options.transported_mass = sent;
  options.potentials = true;
  const Cloud sources{P.x, (std::size_t)n1, s ? P.m : room.data()},
      targets{P.y, (std::size_t)n2, s ? room.data() : P.m + n1};
  const Plan plan = ::deblais::solve<D>(sources, targets, options);
  if (plan.status != Status::optimal || !plan.potential_mass || plan.potential_source.size() != (std::size_t)n1 ||
      plan.potential_target.size() != (std::size_t)n2)
    return false;
  // f + g + h <= C in the partial transport: the multiplier of the amount goes to the fixed
  // side, whose potentials are free. A node that receives nothing has a potential of zero
  // there, and here the largest one that the other side leaves it.
  std::vector<double> start(n);
  for (int i = 0; i < n1; ++i) start[i] = plan.potential_source[i] + (s ? *plan.potential_mass : 0.0);
  for (int j = 0; j < n2; ++j) start[n1 + j] = plan.potential_target[j] + (s ? 0.0 : *plan.potential_mass);
  if (!allFinite(start)) return false;
  std::vector<int> parent(n, -1);
  for (std::size_t e = 0; e < plan.mass.size(); ++e)
    if (plan.mass[e] > 0) parent[plan.source[e]] = n1 + plan.target[e];
  liftLone(P, parent, start);
  if (!allFinite(start)) return false;
  pot = std::move(start);
  return true;
}

template <int D>
Solved solveCurves(const Problem& given);

/// Where the start of coarseStart is taken: from that many nodes on, with that many cells or
/// one for `ratio` nodes if that is more.
inline int coarse_start_least = 32768, coarse_start_cells = 4096, coarse_start_ratio = 16;

/// From that many nodes on, a problem with a penalty takes its nodes along a Hilbert curve:
/// neighbours in space are neighbours in memory, for the trees of the simplex as for the grids
/// of its start. MEASURE: a million points a side in the plane under Burg's entropy, eight
/// threads, three draws: 49.5 to 52.8 s, against 55.7 to 57.3 s in the order given; under the
/// Kullback-Leibler penalty started from the balanced plan, as it was when this was measured,
/// 372 s against 389 s. Nothing either way at 200 000 points a side
/// (8.5 to 9.7 s under Burg's entropy in both orders) nor below, nor in space at a million
/// (145 s in both orders).
inline int ordered_least = 65536;

/// The start of a large problem whose divergences are given by their functions, under the
/// squared distance and in dimension 3 at most: its own potentials seen from afar.
///
/// The first quadratic problem is the tangent of the divergences at the potentials of the
/// start. At the potential zero that is the tangent at the masses given, far from the plan
/// when the plan lets go of much of them: six or seven quadratic problems follow, each of them
/// a simplex on the whole problem (1 565 s for a million points a side under Burg's entropy,
/// clouds 0.15 apart). The same problem with one point a cell (cellsOf) is solved first, by
/// solveCurves itself, on the true functions; its potentials are carried to the points, the
/// sources keep them and the targets take what the sources leave them. They are feasible and
/// near the plan: the first quadratic problem is built there and its simplex starts from them
/// (Problem::hint), and two or three quadratic problems end it (58 s for the problem above).
///
/// From coarse_start_least nodes on, with coarse_start_cells cells or one for
/// coarse_start_ratio nodes if that is more. MEASURE: 100 000 points a side, eight threads,
/// six problems under Burg's entropy and the distance of Hellinger, clouds 0 to 0.15 apart:
/// 3.1 to 4.9 s, against 4.2 to 29.2 s from the potential zero.
template <int D>
bool coarseSmall(const Problem& P, Small& small, int cells = 0);
inline bool coarseCarry(const Problem& P, const std::vector<double>& wall, const Small& small,
                        std::vector<double>& pot);

template <int D>
bool coarseStart(const Problem& P, const std::vector<double>& wall, std::vector<double>& pot) {
  Small small;
  return coarseSmall<D>(P, small) && coarseCarry(P, wall, small, pot);
}

/// The first half of coarseStart: the problem of the cells, solved, its potentials in small.pot.
/// With that many cells, or 0 for those of coarseStart.
template <int D>
bool coarseSmall(const Problem& P, Small& small, int cells) {
  const int n = P.n();
  small = cellsOf<D>(P, cells > 0 ? cells : std::max(coarse_start_cells, n / coarse_start_ratio));
  if (4 * small.points() > n) return false;  // points that hardly share their cells: nothing is seen from afar
  Problem R = P;
  R.start_u = R.start_v = nullptr;
  R.n1 = small.k1;
  R.n2 = small.k2;
  R.x = small.xs.data();
  R.y = small.ys.data();
  R.m = small.mass.data();
  R.c = small.give.data();
  R.law = nullptr;
  R.wall = nullptr;
  R.hint = nullptr;
  R.near = false;
  std::vector<double> ref;
  if (P.ref) {
    ref.assign(small.points(), 0.0);
    for (int u = 0; u < n; ++u) ref[small.group[u]] += P.ref[u];
    R.ref = ref.data();
  }
  Solved far;
  try {
    far = solveCurves<D>(R);
  } catch (const Unstable&) {
    return false;
  } catch (const std::invalid_argument&) {
    return false;
  } catch (const std::runtime_error&) {
    return false;
  }
  if (far.passes <= 0 || !allFinite(far.pot)) return false;
  // A plan that ships nothing leaves its potentials free: they tell nothing of this one.
  bool ships = false;
  for (std::size_t u = 0; u < far.parent.size() && !ships; ++u) ships = far.parent[u] >= 0;
  if (!ships) return false;
  small.pot = std::move(far.pot);
  return true;
}

/// The second half of coarseStart: the potentials of the cells (coarseSmall) carried to the
/// points of P, feasible and inside the range of each divergence.
inline bool coarseCarry(const Problem& P, const std::vector<double>& wall, const Small& small,
                        std::vector<double>& pot) {
  const int n = P.n();
  std::vector<double> start = carry(P, small);
  transform(P.n2, P.y, P.n1, P.x, start.data(), P.dim, P.p, start.data() + P.n1);
  if (!allFinite(start)) return false;
  for (int u = 0; u < n; ++u) start[u] = std::min(start[u], wall[u]);
  // A potential past the end of its divergence (the pole of Burg's entropy) holds no mass: it
  // is brought back halfway to zero, as many times as it takes. The sources first, and the
  // targets take again what they leave; then the targets, and the sources give way to them.
  // Read without the cap of the problem, as the first quadratic problem is built: under the
  // cap a potential past the pole holds the cap, which is a number.
  Problem uncapped = P;
  uncapped.cap = INF;
  const auto outside = [&](int u) {
    double at[3];
    return P.c[u] > 0 && start[u] < wall[u] && !(curveMass(uncapped, u, start[u], P.m[u], at) < INF);
  };
  const auto pull = [&](int from, int to) {
    bool pulled = false;
    DEBLAIS_OMP(parallel for schedule(static) reduction(|| : pulled) if (n >= 16384))
    for (int u = from; u < to; ++u) {
      if (!outside(u)) continue;
      pulled = true;
      for (int k = 0; k < 64 && outside(u); ++k) start[u] *= 0.5;
    }
    return pulled;
  };
  if (pull(0, P.n1)) {
    transform(P.n2, P.y, P.n1, P.x, start.data(), P.dim, P.p, start.data() + P.n1);
    for (int u = P.n1; u < n; ++u) start[u] = std::min(start[u], wall[u]);
  }
  if (pull(P.n1, n)) {
    std::vector<double> left(P.n1);
    transform(P.n1, P.x, P.n2, P.y, start.data() + P.n1, P.dim, P.p, left.data());
    for (int u = 0; u < P.n1; ++u) start[u] = std::min(start[u], left[u]);
  }
  bool inside = allFinite(start);
  DEBLAIS_OMP(parallel for schedule(static) reduction(&& : inside) if (n >= 16384))
  for (int u = 0; u < n; ++u) inside = inside && !outside(u);
  if (!inside) return false;
  pot = std::move(start);
  return true;
}

/// Solves a problem whose penalties are divergences given by their functions (kind 2).
///
/// At potentials pot, the node u holds the mass r where the slope of its divergence is -c pot.
/// Around them it is a node of the quadratic penalty, the tangent of that mass: compliance
/// g = c / curvature and mass r + g pot. The forest simplex solves this quadratic problem
/// exactly, from the forest of the one before; the potentials move towards its own, by the step
/// that raises the true dual value the most, and the quadratic problem is built again there.
///
/// A divergence whose slope at zero is finite lets go of all its mass from a potential on, the
/// wall of the node. Past its wall a node holds nothing wherever it stands: it is kept on the
/// wall, from where any step down brings it back. No tangent tells what it holds once back (the
/// mass of a cubic divergence leaves its wall like a square root): the node is the chord from
/// the wall to a mass it may well hold, its own at first, an eighth of what it held when the
/// last step took it all.
///
/// Potentials whose masses the forest of their quadratic problem ships, every tree in balance
/// and no arc backwards, are optimal: they are feasible, their arcs are tight, and the plan has
/// the marginals that the divergences ask for. The loop stops there, to rounding (the last
/// steps square the distance left).
template <int D>
Solved solveCurves(const Problem& given) {
  Problem bounded = given;  // its cap makes room for what the nodes hold at the start
  const Problem& P = bounded;
  const int n1 = P.n1, n2 = P.n2, n = n1 + n2;
  const ThreadScope few(std::min(maxThreads(), 1 + n / 4096));  // as in solveArrays
  const double scale = scaleOf(P);
  std::vector<double> pot(n, 0.0), mass(P.m, P.m + n), m(n), c(n), move(n), next(n), bend(n), S(n), T(n), G(n);
  std::vector<double> wall(n, INF), anchor(P.ref ? P.ref : P.m, (P.ref ? P.ref : P.m) + n), was(n, 0.0);
  std::vector<double> low, high, slack, landed;  // for the stop, when it reads the masses again
  std::vector<int> root(n);
  // The nodes on a jump of their mass: where a divergence is a line between two masses, its
  // node holds any mass between them at one potential, the slope of the line, and none of
  // them elsewhere. Such a node is pinned there: its mass is then an unknown of the quadratic
  // problem, as its potential is for the others. pinned: 1 if so, 2 when found at this round.
  std::vector<char> pinned(n, 0);
  std::vector<double> jump, least_on, most_on, ahead, behind,
      fresh;  // the potential of the jump, the masses at its ends
  int pins = 0;
  bool lined[2] = {false, false};   // the sides whose divergence has shown a line
  std::vector<char> shut(n, 0);     // a point without mass pinned at its wall, holding none, its potential free
  std::vector<char> walled(n, 0);   // 1 if the divergence of the node is a line from no mass on, 2 if not, 0 if unknown
  double most = 0, whole_mass = 0;  // whole_mass: the most that any node holds at the optimum
  for (int u = 0; u < n; ++u) {
    most = std::max(most, P.m[u]);
    whole_mass += P.m[u];
    if (!(P.c[u] > 0)) continue;
    double at[3];
    // A divergence that starts above zero (the entropy of a range that does) has no value at
    // zero, and no wall: its node holds the least mass of the range from some potential on.
    curveAtZero(P.curve[u >= n1], P.m[u], at);
    if (at[1] > -INF) wall[u] = -at[1] / P.c[u];
    // What a function is at the mass of its point, or at the mass found in its place when it
    // has no value there, tells a function that is not a divergence: no value, or a curvature
    // that is negative by more than the rounding of a difference.
    if (!(P.m[u] > 0)) continue;
    const double ref = P.ref ? P.ref[u] : P.m[u];
    P.curve[u >= n1].evaluate(ref, P.m[u], at, P.curve[u >= n1].context);
    if (!std::isfinite(at[0]) || !std::isfinite(at[1]) || at[2] * ref < -1e-6 * (1 + std::abs(at[1])))
      throw std::invalid_argument(
          "deblais: a penalty function must be convex, with a value and a derivative at the mass of each point");
  }
  // The mass that sets the compliances of a node: its own, or for a point without mass the
  // mean mass of a node, as its compliance would otherwise be nothing and it could never ship.
  const double mean_mass = n > 0 ? whole_mass / n : 0.0;
  const auto sizeOf = [&](int u) { return P.m[u] > 0 ? P.m[u] : mean_mass; };
  for (int u = 0; u < n; ++u)
    if (!(anchor[u] > 0)) anchor[u] = sizeOf(u);
  // One side fixed and a ceiling on the other one: from the potentials of the limit at a
  // weight of zero, when the weight is small. A limit that cannot be solved starts from zero.
  // A large problem otherwise starts from its own potentials seen from afar (coarseStart), and
  // so does the simplex of its laws when it has some.
  bool afar = false, from_limit = false;
  if (!P.law && !P.dense) {
    try {
      from_limit = limitStart<D>(P, scale, pot);
    } catch (const std::invalid_argument&) {
    } catch (const std::runtime_error&) {
    }
    if (from_limit)
      for (int u = 0; u < n; ++u) pot[u] = std::min(pot[u], wall[u]);
  }
  if (!from_limit && !P.start_u && !P.dense && P.p == 2 && P.dim <= 3 && n >= coarse_start_least)
    afar = coarseStart<D>(P, wall, pot);
  Problem Q = P;
  Q.kind = 0;
  Q.m = m.data();
  Q.c = c.data();
  Q.curve = nullptr;
  Q.ref = nullptr;
  Q.model = true;
  Solved out;
  std::int64_t pivots = 0;
  double seconds_start = 0;
  bool done = false;
  double stride = 0;  // the last step, over the scale of the potentials
  for (int round = 0; round < 200 && !done; ++round) {
    bool reached = true;
    if (round == 0) bounded.cap = INF;
    DEBLAIS_OMP(parallel for schedule(static) reduction(&& : reached) if (n >= 16384))
    for (int u = 0; u < n; ++u) {
      if (!(P.c[u] > 0)) {
        mass[u] = m[u] = P.m[u];
        c[u] = 0;
        continue;
      }
      const double unit = P.c[u] * sizeOf(u), before = mass[u];
      const PenaltyFunction& f = P.curve[u >= n1];
      double at[3], give, end;
      if (pinned[u]) {
        // Any mass at one potential: a compliance far above those of the other nodes, which
        // lets the mass follow the balance of its tree and keeps the potential on the jump.
        c[u] = shut[u] ? 0.0 : 1e5 * std::max(sizeOf(u), mass[u]) * std::max(P.c[u], 1 / scale);
        m[u] = mass[u] + c[u] * jump[u];
        was[u] = pot[u];
        continue;
      }
      mass[u] = pot[u] >= wall[u] ? 0.0 : curveMass(P, u, pot[u], mass[u], at);
      reached = reached && mass[u] < INF;
      if (mass[u] > 0 && !(at[2] < INF)) {
        // On a corner of its divergence, or at an end of its range: the mass stays there over a
        // range of potentials, and no tangent tells when it leaves. A compliance of nothing
        // would be the tangent, and would send the potentials of a tree of such nodes that is
        // out of balance to the end of the numbers: a millionth of what the node holds, per
        // scale of the potentials, keeps them at hand, and costs a millionth of the distance
        // left at each problem where the node stays.
        give = 1e-6 * P.c[u] * mass[u] / (1 + P.c[u] * scale);
        end = pot[u];
      } else if (mass[u] > 0) {
        give = P.c[u] / at[2];
        end = pot[u];
        // Over a short step the mass that left tells the curvature as well: a curvature given
        // that is far from it (a wrong one, or a corner of the slope) gives way to it. Without
        // this a wrong curvature still ends at the same plan, one digit after the other.
        const double left = before - mass[u], along = pot[u] - was[u];
        if (round > 0 && before < INF && std::abs(left) <= 0.2 * mass[u] && std::abs(left) >= 1e-9 * mass[u]) {
          const double seen = left / along;
          if (seen > 0 && seen < INF && !(give <= 1.5 * seen && seen <= 1.5 * give)) give = seen;
        }
      } else if (wall[u] < INF) {
        if (before > 0) anchor[u] = std::max(before / 8, 1e-9 * sizeOf(u));
        f.evaluate(anchor[u], P.m[u], at, f.context);
        give = anchor[u] / (wall[u] + at[1] / P.c[u]);
        if (!(give > 0 && give < INF)) give = unit;
        end = std::min(pot[u], wall[u]);
      } else {
        give = 0;  // a mass too small to be a number: the node ends where it stands
        end = pot[u];
      }
      // A slope past a million millions of the compliance of r log r at the mass of the node
      // is as good as flat; the least compliance only keeps the node one of the forest.
      if (!(give >= 1e-30 * unit)) give = 1e-30 * unit;
      if (give > 1e12 * unit) give = 1e12 * unit;
      c[u] = give;
      m[u] = mass[u] + give * end;
      was[u] = pot[u];
    }
    if (!reached)
      throw std::invalid_argument(
          "deblais: the derivative of a penalty function must take a positive value, "
          "and the function must be convex");
    if (round == 0 && given.cap < INF) {
      // The start may hold more than the plan will: the cap is no lower than four times that.
      double top = 0;
      for (int u = 0; u < n; ++u) top = std::max(top, mass[u]);
      bounded.cap = std::max(given.cap, 4 * top);
    }
    if (round == 0) {
      // Divergences that have their laws of terms: one simplex follows their true masses, from
      // a start made for them. What it gives is judged as the potentials of a quadratic problem
      // are, by the functions, and the loop goes on from there if they refuse it.
      bool direct = false, started = false;
      if (P.law) {
        std::vector<double> held(P.m, P.m + n);
        for (int u = 0; u < n; ++u)
          if (P.c[u] > 0) held[u] = 0 < wall[u] ? std::max(termValue(P.law[u >= n1], termsOf(P, u), 0.0), 0.0) : 0.0;
        Problem L = P;
        L.kind = 3;
        L.curve = nullptr;
        L.m = held.data();
        L.wall = wall.data();
        if (afar) L.hint = pot.data();
        try {
          Solved first = solveArrays<D>(L);
          if (first.passes > 0) {
            seconds_start = first.seconds_start;
            out = std::move(first);
            direct = true;
          } else if (first.left && !first.parent.empty()) {
            // Laws that are a start only, and a plan near the masses of the potential zero: the
            // quadratic problems get there sooner. The start is the one they would have made.
            seconds_start = first.seconds_start;
            out = std::move(first);
            out.passes = solve(n1, n2, 0, m.data(), c.data(), P.dense, P.x, P.y, P.dim, P.p, out.parent.data(),
                               out.pot.data(), 16, 24, 128, 1.0, 0.05, 0.03, 1e-13 * scale, 5000, 1, out.report);
            started = true;
          }
        } catch (const Unstable&) {
        }
      }
      if (!direct && !started) {
        if (afar) Q.hint = pot.data();
        Solved first = solveArrays<D>(Q);
        Q.hint = nullptr;
        seconds_start = first.seconds_start;
        out = std::move(first);
      }
      out.direct = direct;
    } else {
      Q.start_u = Q.start_v = nullptr;  // the plan given starts the first model only
      // A long step may leave a forest that the new problem has little use for: its pivots are
      // local, where a start from nothing goes through the scales (at 80,000 nodes, after the
      // first step of the distance of Hellinger: 33 s from the forest, 4 s from nothing). It may
      // as well leave a good one (a side that is fixed: 0.5 s against 5 s). So the forest is
      // tried first, for 16 passes: after a long step it ends in 10 or 11 where it serves, in
      // 41 to 218 where it does not (eight cases, two and three dimensions, weights from 0.003
      // to 0.5).
      const bool tried = stride > 0.05;
      Report report;
      out.passes = solve(n1, n2, 0, m.data(), c.data(), P.dense, P.x, P.y, P.dim, P.p, out.parent.data(),
                         out.pot.data(), 16, 24, 128, 1.0, 0.05, 0.03, 1e-13 * scale, tried ? 16 : 5000, 1, report);
      out.report = report;
      if (tried && out.passes <= 0) {
        pivots += report.pivots;
        Solved again = solveArrays<D>(Q);
        if (again.passes > 0) {
          again.models = out.models;
          again.direct = out.direct;
          seconds_start += again.seconds_start;
          out = std::move(again);
        } else {
          Report rest;
          out.passes = solve(n1, n2, 0, m.data(), c.data(), P.dense, P.x, P.y, P.dim, P.p, out.parent.data(),
                             out.pot.data(), 16, 24, 128, 1.0, 0.05, 0.03, 1e-13 * scale, 5000, 1, rest);
          out.report = rest;
        }
      }
    }
    pivots += out.report.pivots;
    ++out.models;
    if (out.passes <= 0) break;
    // The masses that the potentials of the quadratic problem ask for, against its forest.
    // verdict: 0, they are no plan; 1, a plan at the potentials `landed`; 2, the masses `next`
    // are one at the potentials of the forest.
    double far = 0, whole = 0, largest = 0, slip = 0, off = INF, shifted = 0;
    int verdict = 0;
    auto judge = [&] {
      liftLone(P, out.parent, out.pot);
      double reach = 0, top = 0, wide = 0;
      bool full =
          false;  // a node that holds all that a node may: the cap bounds what a plan ships, and is no mass of one
      DEBLAIS_OMP(parallel for schedule(static) reduction(max : reach, top, wide) reduction(|| : full) if (n >= 16384))
      for (int u = 0; u < n; ++u) {
        const double to = std::min(out.pot[u], wall[u]);
        double at[3];
        // The whole way to the potentials of the quadratic problem, past the walls: the dual
        // value rises along it from the start, which the way cut at the walls does not promise
        // when the problem sends a tree far (nodes that hold their mass over a range of
        // potentials, and give nothing to its balance).
        move[u] = out.pot[u] - pot[u];
        at[2] = INF;
        next[u] = !(P.c[u] > 0) ? P.m[u] : to >= wall[u] ? 0.0 : curveMass(P, u, to, mass[u], at);
        bend[u] =
            next[u] > 0 && at[2] > 0 ? P.c[u] / at[2] : 0.0;  // nothing from a node that holds nothing, or all its mass
        if (pinned[u]) {  // the mass that the quadratic problem gives it, a wish that the bounds below judge
          next[u] = std::min(std::max(m[u] - c[u] * out.pot[u], least_on[u]), most_on[u]);
          bend[u] = 0;
        }
        full = full || (P.c[u] > 0 && next[u] >= P.cap);
        reach = std::max(reach, std::abs(to - pot[u]));
        wide = std::max(wide, std::abs(move[u]));
        top = std::max(top, std::abs(out.pot[u]));
      }
      far = reach;
      whole = wide;
      largest = top;
      slip = 1e-12 * (scale + largest);
      const double least = 1e-12 * most, part = 1e-10;
      double bare = INF;
      off =
          full ? INF : unrest(P, out.parent.data(), next.data(), bend.data(), least, part, slip, S, T, G, root, &bare);
      verdict = 0;
      shifted = 0;
      if (!(off < INF)) return;
      low.resize(n);
      high.resize(n);
      // A pinned node holds its mass over the shift of the potentials only: the bounds say so.
      if (off <= 1 && pins == 0) {
        // In balance, or a shift of the potentials within their rounding would put it there, by
        // the slopes at the masses held: each tree moves to its balance, its sources one way and
        // its targets the other, which keeps its arcs tight. The shift is worth what the masses
        // at the shifted potentials make of it: a slope may have a corner there, and promise
        // more than the shift gives.
        landed = out.pot;
        for (int u = 0; u < n; ++u) {
          const int r = root[u];
          if (!(G[r] > 0)) continue;
          const double shift = std::max(-slip, std::min((S[r] - T[r]) / G[r], slip));
          landed[u] += u < n1 ? shift : -shift;
          shifted = std::max(shifted, std::abs(shift));
        }
        DEBLAIS_OMP(parallel for schedule(static) if (n >= 16384))
        for (int u = 0; u < n; ++u) {
          double at[3];
          low[u] = !(P.c[u] > 0) ? P.m[u] : landed[u] >= wall[u] ? 0.0 : curveMass(P, u, landed[u], next[u], at);
          high[u] = 0;
        }
        double plain = INF;
        unrest(P, out.parent.data(), low.data(), high.data(), least, part, slip, S, T, G, root, &plain);
        if (plain <= 1) {
          verdict = 1;
          return;
        }
        shifted = 0;
        if (bare <= 1) {
          verdict = 2;
          return;
        }
        unrest(P, out.parent.data(), next.data(), bend.data(), least, part, slip, S, T, G,
               root);  // the sums of the trees
      }
      // The slopes at the masses held do not tell what a shift within the rounding of the
      // potentials allows: past a corner they promise too much, and on a flat piece of a slope
      // nothing, when every mass of the piece is as good at the same potential. So each node is
      // asked what it holds at both ends of the shift, and the forest for masses between those:
      // each one is then what its node holds at a potential no further than the shift.
      slack.resize(n);
      bool in_range = true;
      DEBLAIS_OMP(parallel for schedule(static) reduction(&& : in_range) if (n >= 16384))
      for (int u = 0; u < n; ++u) {
        slack[u] = std::max(least, part * (S[u] + T[u]));  // read at the roots
        if (!(P.c[u] > 0)) {
          low[u] = high[u] = P.m[u];
          continue;
        }
        // At the potential of the forest, where its arcs are tight: a node past its wall by
        // more than the shift holds nothing, whatever it holds on the wall.
        const double to = out.pot[u];
        double at[3];
        low[u] = to + slip >= wall[u] ? 0.0 : curveMass(P, u, to + slip, next[u], at);
        high[u] = to - slip >= wall[u] ? 0.0 : curveMass(P, u, to - slip, next[u], at);
        in_range = in_range && low[u] < INF;
      }
      // All that a node may hold is a bound of its masses and none of them: a line that goes on
      // without end lets its node hold any mass at its slope, and the plan holds less.
      if (in_range &&
          massesWithin(n, out.parent.data(), low.data(), high.data(), slack.data(), root.data(), next.data())) {
        for (int u = 0; u < n && in_range; ++u) in_range = !(P.c[u] > 0) || next[u] < P.cap;
      } else {
        in_range = false;
      }
      if (in_range) {
        verdict = 2;
        shifted = slip;
        off = 0;
      } else {
        off = std::max(off, bare);
      }
    };
    judge();
    if (round == 0 && out.direct && !verdict && !P.near) {
      // The functions refuse the plan of their own laws: sums that the rounding took out of
      // the range of the numbers (the exponentials of a penalty that is light for the costs),
      // whose potentials are no start. The quadratic problems start over, as without laws.
      const double spent = seconds_start;
      const int models = out.models;
      out = solveArrays<D>(Q);
      seconds_start = spent + out.seconds_start;
      pivots += out.report.pivots;
      out.models = models + 1;
      if (out.passes <= 0) break;
      judge();
    } else if (round == 0 && out.direct && !verdict) {
      // The functions refuse the plan of the laws: laws that are not theirs. Laws that follow
      // them from near (a sum of exponentials in the place of a power, say) leave little to
      // do: the quadratic problems go on from their potentials and their forest. A law has
      // not the poles of its function, though, and may leave a node where the function holds
      // no mass that is a number: its potentials are then a direction, as those of a quadratic
      // problem are, and the step below stops short of the poles.
      bool inside = true;
      DEBLAIS_OMP(parallel for schedule(static) reduction(&& : inside) if (n >= 16384))
      for (int u = 0; u < n; ++u) {
        double at[3];
        inside = inside && (!(P.c[u] > 0) || out.pot[u] >= wall[u] || curveMass(P, u, out.pot[u], mass[u], at) < INF);
      }
      out.direct = false;
      if (inside) {
        for (int u = 0; u < n; ++u) pot[u] = std::min(out.pot[u], wall[u]);
        continue;
      }
    }
    if (round == 0) out.direct = out.direct && verdict;
    if (verdict) {
      // Two trees may come closer by twice the shift, which adds to the violation reported.
      if (verdict == 1) {
        // The masses judged at the potentials landed on, a node past its wall holding none:
        // read again from the potentials alone, the wall would not be seen.
        pot = landed;
        out.held = low;
      } else {
        pot = out.pot;
        out.held = next;
      }
      out.report.violation = std::max(out.report.violation, 0.0) + 2 * shifted;
      done = true;
      break;
    }
    // The search reads the slope of the dual along the step, a sum that the rounding of the
    // potentials blurs once the step is a hundred-millionth of them: from there the quadratic
    // problem is trusted, which is what Newton's method does near its end.
    // So is it once the masses it asks for balance on its forest with nodes pinned: what is
    // left to settle is the mass of those nodes, which no slope of the dual reads.
    const bool trusted = (far <= 1e-8 * (scale + largest) && off < INF) || (pins > 0 && off <= 1);
    const double fine = 1e-9 * scale / (scale + whole);  // the step is found to a billionth of the scale
    const double step = trusted ? 1.0
                                : curveStep(P, pot.data(), move.data(), mass.data(), wall.data(), fine,
                                            pins ? pinned.data() : nullptr, next.data());
    // Pins the node if its divergence is a line between two of the masses lo..hi, at a slope
    // that its potential meets between `from` and `to`.
    // bound: the mass that ends a line without end (0: none), as a node never holds more.
    const auto pin = [&](int u, double lo, double hi, double from, double to, double held, double bound = 0) {
      if (!(hi < INF) && bound > lo) hi = bound;
      if (!(hi < INF) || !(hi - lo > 1e-6 * std::max(P.m[u], lo))) return 0;
      const PenaltyFunction& f = P.curve[u >= n1];
      double at[3], slope[3];
      for (int k = 0; k < 3; ++k) {
        f.evaluate(lo + (hi - lo) * (k + 1) / 4, P.m[u], at, f.context);
        if (!std::isfinite(at[0]) || !std::isfinite(at[1])) return 0;
        slope[k] = at[1];
      }
      const bool start = std::abs(slope[0] - slope[1]) <= 1e-13 * (1 + std::abs(slope[1]));
      const bool end = std::abs(slope[2] - slope[1]) <= 1e-13 * (1 + std::abs(slope[1]));
      if (!start && !end) return 0;
      const double on = std::min(-slope[1] / P.c[u], wall[u]);
      const double near = 1e-9 * (scale + std::abs(on));
      if (!(on >= std::min(from, to) - near && on <= std::max(from, to) + near)) return 0;
      const double edge = 1e-10 * (scale + std::abs(on));
      const double low_end = on + edge >= wall[u] ? 0.0 : curveMass(P, u, on + edge, lo, at);
      double high_end = curveMass(P, u, on - edge, hi, at);
      if (!(high_end < INF) && bound > 0) high_end = bound;
      if (!(high_end < INF) || !(high_end - low_end > 1e-6 * std::max(P.m[u], low_end))) return 0;
      if (jump.empty()) {
        jump.assign(n, 0.0);
        least_on.assign(n, 0.0);
        most_on.assign(n, 0.0);
        fresh.assign(n, 0.0);
      }
      pinned[u] = 2;
      shut[u] = 0;
      jump[u] = on;
      least_on[u] = low_end;
      most_on[u] = high_end;
      fresh[u] = std::min(std::max(held, low_end), high_end);
      return 1;
    };
    // A search that stops short may have stopped on a jump of the mass of a node, where the
    // slope of the dual changes sign without being zero: the masses on both sides of the step
    // tell. A mass that differs there by more than a curvature allows, between two masses that
    // the divergence joins by a line, is a jump: its node is pinned at the slope of the line,
    // with the mass between the two that puts the slope of the dual at zero. This is looked
    // for at every such stop, and not only where the slope is seen to jump: a jump that the
    // search steps over without a trace is one that two pinned nodes may leave and meet again
    // for ever. Once a side has shown a jump, the nodes that the rest of the step would take down across one are pinned
    // with it, on the jump and at the mass they hold: one node a round is too slow when most
    // of them end on a line. Down only: a potential may always be lowered, the others stay
    // feasible, and a node is pinned where it stands, never from afar.
    int found = 0;
    if (!trusted && step < 1) {
      const double span = 4 * fine, before = std::max(0.0, step - span), after = std::min(1.0, step + span);
      ahead.resize(n);
      behind.resize(n);
      double rising = 0, falling = 0;
      DEBLAIS_OMP(parallel for schedule(static) reduction(+ : rising, falling) if (n >= 16384))
      for (int u = 0; u < n; ++u) {
        behind[u] = ahead[u] = mass[u];
        if (move[u] == 0) continue;
        if (pinned[u]) {
          behind[u] = mass[u] + before * (next[u] - mass[u]);
          ahead[u] = mass[u] + after * (next[u] - mass[u]);
        } else if (P.c[u] > 0) {
          const double here = pot[u] + before * move[u], there = pot[u] + after * move[u];
          double at[3];
          behind[u] = here >= wall[u] ? 0.0 : curveMass(P, u, here, mass[u], at);
          ahead[u] = there >= wall[u] ? 0.0 : curveMass(P, u, there, mass[u], at);
        } else {
          behind[u] = ahead[u] = P.m[u];
        }
        rising += move[u] * behind[u];
        falling += move[u] * ahead[u];
      }
      const double share = rising > 0 && falling < 0 ? rising / (rising - falling) : 0.5;
      for (int u = 0; u < n; ++u) {
        if (!(P.c[u] > 0) || move[u] == 0 || pinned[u]) continue;
        const double here = pot[u] + before * move[u], there = pot[u] + after * move[u];
        const int now = pin(u, std::min(behind[u], ahead[u]), std::max(behind[u], ahead[u]), here, there,
                            behind[u] + share * (ahead[u] - behind[u]), whole_mass);
        found += now;
        lined[u >= n1] = lined[u >= n1] || now;
      }
      for (int u = 0; u < n; ++u) {
        if (!(P.c[u] > 0) || !(move[u] < 0) || pinned[u] || !lined[u >= n1]) continue;
        if (pin(u, std::min(ahead[u], next[u]), std::max(ahead[u], next[u]), pot[u] + after * move[u], out.pot[u],
                ahead[u], whole_mass)) {
          pinned[u] = 3;
          ++found;
        }
      }
    }
    // The step is measured by what the potentials move, against what they are then, not
    // against those of the quadratic problem: one far from its divergences may send them anywhere.
    double size = 0, gone = 0;
    for (int u = 0; u < n; ++u) {
      double to = std::min(pot[u] + step * move[u], wall[u]);
      // A node that reaches the potential where it holds nothing, on a divergence that is a line
      // from no mass on, stands on a jump with none of its masses: pinned there, the quadratic
      // problem gives it back the mass it needs at once, where a chord would ask for a long way.
      if (!pinned[u] && P.c[u] > 0 && to >= wall[u] && walled[u] != 2) {
        double at[3];
        const double edge = 1e-10 * (scale + std::abs(wall[u]));
        // A line without end (the total variation at a point without mass) is held up to the
        // whole mass of the problem, more than any node holds at the optimum.
        double above = walled[u] == 1 ? most_on[u] : curveMass(P, u, wall[u] - edge, P.m[u], at);
        if (!(above < INF) && whole_mass > 0) above = whole_mass;
        walled[u] = above < INF && pin(u, 0.0, above, wall[u], wall[u], 0.0, whole_mass) ? 1 : 2;
        lined[u >= n1] = lined[u >= n1] || walled[u] == 1;
        found += walled[u] == 1;
      }
      if (pinned[u] >= 2) {
        if (pinned[u] == 3 || jump[u] < to) to = std::min(to, jump[u]);
        pinned[u] = 1;
        mass[u] = fresh[u];
        ++pins;
      } else if (pinned[u]) {
        // The mass that the quadratic problem gives the node, as far as the step goes: out of
        // the masses of the jump, the node leaves it by that end.
        const double held = mass[u];
        // A point shut holds no mass until the quadratic problem puts it below its jump, where
        // its tree would have it take some.
        if (shut[u] && out.pot[u] < jump[u] - 1e-12 * (scale + std::abs(jump[u]))) {
          shut[u] = 0;
          ++found;
        }
        const double wish = mass[u] + step * (m[u] - c[u] * out.pot[u] - mass[u]);
        const double room = 1e-9 * std::max(P.m[u], least_on[u]), edge = 1e-12 * (scale + std::abs(jump[u]));
        if (wish > most_on[u] + room) {
          pinned[u] = 0;
          mass[u] = most_on[u];
          to = std::min(to, jump[u] - edge);
        } else if (wish < least_on[u] - room && least_on[u] == 0 && jump[u] >= wall[u]) {
          mass[u] = 0;  // no mass is one of the masses of the jump, and what the quadratic problem gives a node that
                        // asks for less
          // A point without mass holds none then, its potential free in the next quadratic
          // problem: pinned with a compliance, the mass below nothing that it would be given
          // there is one its tree would pay for.
          if (!(P.m[u] > 0)) shut[u] = 1;
        } else if (wish < least_on[u] - room) {
          pinned[u] = 0;
          mass[u] = least_on[u];
          to = std::min(std::max(to, jump[u] + edge), wall[u]);
        } else {
          mass[u] = std::min(std::max(wish, least_on[u]), most_on[u]);
        }
        if (!pinned[u]) --pins;
        // A mass that moves is a step too, where the potentials stand still.
        found += !pinned[u] || std::abs(mass[u] - held) > 1e-12 * std::max(P.m[u], held);
      }
      gone = std::max(gone, std::abs(to - pot[u]));
      pot[u] = to;
      size = std::max(size, std::abs(pot[u]));
    }
    if (!(gone > 1e-14 * (scale + size)) && found == 0) break;
    stride = gone / (scale + size);
  }
  out.pot = std::move(pot);
  if (!done && out.passes > 0) out.passes = -out.passes;
  out.report.pivots = pivots;
  out.seconds_start = seconds_start;
  return out;
}

}  // namespace deblais::detail::forest

namespace deblais::detail {

/// What the solve of the penalties other than the total variation reads of its ground: here
/// two clouds under |x - y|^p. A side is 0 for the sources, 1 for the targets.
template <int D>
struct CloudGround {
  const Cloud* clouds[2] = {nullptr, nullptr};
  double p = 2;
  std::vector<double> points[2];             // the nodes kept, where they are not the points given
  const double* at[2] = {nullptr, nullptr};  // the nodes kept

  std::size_t size(int s) const { return clouds[s]->size; }
  const double* masses(int s) const { return clouds[s]->masses; }
  double exponent() const { return p; }
  void check() const {
    checkPoints(*clouds[0], D, "source");
    checkPoints(*clouds[1], D, "target");
  }
  /// A large problem takes the nodes of each side along a Hilbert curve of the box of the two
  /// clouds: what is read of a node (its mass, its potential, its place in the forest) is then
  /// next to what is read of its neighbours, and stays in the caches when the clouds are given
  /// in any order. index: the points kept, and m their masses, both moved. True if they were.
  bool order(std::vector<int> index[2], std::vector<double>& m) const {
    if (index[0].size() + index[1].size() < (std::size_t)forest::ordered_least) return false;
    double lo[D], hi[D], width = 0;
    for (int d = 0; d < D; ++d) lo[d] = forest::INF, hi[d] = -forest::INF;
    for (int s = 0; s < 2; ++s)
      for (int i : index[s])
        for (int d = 0; d < D; ++d) {
          const double v = clouds[s]->points[(std::size_t)i * D + d];
          lo[d] = std::min(lo[d], v);
          hi[d] = std::max(hi[d], v);
        }
    for (int d = 0; d < D; ++d) width = std::max(width, hi[d] - lo[d]);
    std::size_t from = 0;
    // A box whose width is no number has no curve: its points keep their order.
    for (int s = 0; s < 2 && width < forest::INF; ++s) {
      const std::size_t count = index[s].size();
      std::vector<double> kept(count * D), mass(count);
      for (std::size_t k = 0; k < count; ++k)
        for (int d = 0; d < D; ++d) kept[k * D + d] = clouds[s]->points[(std::size_t)index[s][k] * D + d];
      std::vector<int> ranks, moved(count);
      hilbertOrder<D>(kept.data(), (int)count, lo, width, ranks);
      for (std::size_t k = 0; k < count; ++k) {
        moved[k] = index[s][ranks[k]];
        mass[k] = m[from + ranks[k]];
      }
      index[s].swap(moved);
      std::copy(mass.begin(), mass.end(), m.begin() + from);
      from += count;
    }
    return true;
  }
  /// Holds the nodes kept, in their order.
  void keep(const std::vector<int> index[2], bool moved) {
    for (int s = 0; s < 2; ++s) {
      const Cloud& cloud = *clouds[s];
      at[s] = cloud.points;
      if (!moved && index[s].size() == cloud.size) continue;
      points[s].resize(index[s].size() * D);
      for (std::size_t k = 0; k < index[s].size(); ++k)
        for (int d = 0; d < D; ++d) points[s][k * D + d] = cloud.points[(std::size_t)index[s][k] * D + d];
      at[s] = points[s].data();
    }
  }
  void set(forest::Problem& P) const {
    P.dim = D;
    P.p = p;
    P.x = at[0];
    P.y = at[1];
  }
  /// For points of the side s, the least over points of the other side of the cost of the pair
  /// minus the value G of that point. who, others: the points of each, as given (nullptr: all
  /// of them); G: one value per point of `others`, in its order.
  void least(int s, const std::vector<int>* who, const std::vector<int>* others, const double* G, double* out) const {
    std::vector<double> held[2];
    const double* from[2];
    std::size_t count[2];
    const std::vector<int>* list[2] = {who, others};
    for (int k = 0; k < 2; ++k) {
      const Cloud& cloud = *clouds[k ? 1 - s : s];
      from[k] = cloud.points;
      count[k] = cloud.size;
      if (!list[k]) continue;
      count[k] = list[k]->size();
      held[k].resize(count[k] * D);
      for (std::size_t i = 0; i < count[k]; ++i)
        for (int d = 0; d < D; ++d) held[k][i * D + d] = cloud.points[(std::size_t)(*list[k])[i] * D + d];
      from[k] = held[k].data();
    }
    forest::transform((int)count[0], from[0], (int)count[1], from[1], G, D, p, out);
  }
};

/// Unbalanced transport under a penalty other than the total variation, on a ground: two
/// clouds (CloudGround) or a matrix of costs (matrix.hpp). D: the dimension of the clouds.
template <int D, class Ground>
Plan smoothPenaltyPlan(Ground& ground, const Options& options) {
  const auto t0 = Clock::now();
  if (!(options.p > 0) || !std::isfinite(options.p))
    throw std::invalid_argument("deblais: the exponent p of the cost must be positive and finite");
  if (options.transported_mass) throw std::invalid_argument("deblais: unbalanced transport takes no transported mass");
  // The penalty of each side. Infinite, it fixes the marginal to the masses; at zero, or so
  // close that its inverse is not a number, the marginal is free of charge.
  const double sources = options.unbalanced.value_or(0.0);
  const double weight[2] = {sources, options.unbalanced_target.value_or(sources)};
  for (double w : weight)
    if (!(w >= 0))
      throw std::invalid_argument(
          "deblais: an unbalanced penalty must be nonnegative, or infinite to fix the masses of its side");
  const bool fixed[2] = {std::isinf(weight[0]), std::isinf(weight[1])};
  if (fixed[0] && fixed[1])
    throw std::invalid_argument(
        "deblais: one unbalanced penalty at least must be finite: with both sides fixed the "
        "transport is balanced");
  const bool free[2] = {!std::isfinite(1 / weight[0]), !std::isfinite(1 / weight[1])};
  const double give[2] = {fixed[0] || free[0] ? 0.0 : 1 / weight[0], fixed[1] || free[1] ? 0.0 : 1 / weight[1]};
  if (options.flows == Flows::integer)
    throw std::invalid_argument(
        "deblais: the penalties other than the total variation give real flows, not integer ones");
  if (options.method != Method::automatic)
    throw std::invalid_argument(
        "deblais: the penalties other than the total variation have one method: leave it automatic");
  ground.check();
  const int kind = options.penalty == Penalty::quadratic ? 0 : options.penalty == Penalty::custom ? 2 : 1;
  // The divergence of each side, for a penalty given by its function.
  const PenaltyFunction curve[2] = {options.penalty_function, options.penalty_function_target.evaluate
                                                                  ? options.penalty_function_target
                                                                  : options.penalty_function};
  if (kind == 2 && !curve[0].evaluate)
    throw std::invalid_argument("deblais: the custom penalty needs its function (penalty_function)");
  const std::size_t sizes[2] = {ground.size(0), ground.size(1)};
  const double* const given[2] = {ground.masses(0), ground.masses(1)};
  const char* names[2] = {"source", "target"};
  // The nodes of the problem. A point without mass takes no part under the Kullback-Leibler
  // penalty, nor on a fixed side; under the quadratic penalty it creates mass, and under a
  // divergence given by its function when that divergence is finite there (D(1 | 0) is a number,
  // as for the total variation).
  bool zero_part[2] = {kind == 0, kind == 0};
  if (kind == 2)
    for (int s = 0; s < 2; ++s) {
      double at[3] = {std::numeric_limits<double>::quiet_NaN(), 0, 0};
      curve[s].evaluate(1.0, 0.0, at, curve[s].context);
      zero_part[s] = std::isfinite(at[0]);
    }
  std::vector<int> index[2];
  std::vector<double> points[2], m, c;
  long double totals[2] = {0, 0}, squares[2] = {0, 0};
  for (int s = 0; s < 2; ++s) {
    for (std::size_t i = 0; i < sizes[s]; ++i) {
      const double mass = given[s] ? given[s][i] : 1.0 / (double)sizes[s];
      if (!(mass >= 0) || !std::isfinite(mass))
        throw std::invalid_argument(std::string("deblais: the ") + names[s] +
                                    " masses must be finite and non negative");
      totals[s] += mass;
      squares[s] += (long double)mass * mass;
      if (mass == 0 && (!zero_part[s] || fixed[s])) continue;
      index[s].push_back((int)i);
      m.push_back(mass);
      c.push_back(give[s]);
    }
    if (!std::isfinite((double)totals[s]))
      throw std::invalid_argument(std::string("deblais: the ") + names[s] + " total mass exceeds the numeric range");
  }
  // The nodes in the order of the solve (CloudGround::order). The plan and the potentials are
  // returned in the order given (index).
  const bool along = ground.order(index, m);
  ground.keep(index, along);
  const int n1 = (int)index[0].size(), n2 = (int)index[1].size();
  // A plan to start from, in the nodes of the solve: its arcs between two points that take part.
  std::vector<int> start_u, start_v;
  if (options.start_source.size() != options.start_target.size())
    throw std::invalid_argument("deblais: a plan to start from needs as many targets as sources, one for each arc");
  if (!options.start_source.empty()) {
    std::vector<int> node[2];
    for (int s = 0; s < 2; ++s) {
      node[s].assign(sizes[s], -1);
      for (std::size_t k = 0; k < index[s].size(); ++k) node[s][(std::size_t)index[s][k]] = (int)k;
    }
    for (std::size_t k = 0; k < options.start_source.size(); ++k) {
      const std::int32_t i = options.start_source[k], j = options.start_target[k];
      if (i < 0 || (std::size_t)i >= sizes[0] || j < 0 || (std::size_t)j >= sizes[1])
        throw std::invalid_argument(
            "deblais: the arcs of a plan to start from join a source and a target of the problem, by their index");
      if (node[0][(std::size_t)i] < 0 || node[1][(std::size_t)j] < 0) continue;
      start_u.push_back(node[0][(std::size_t)i]);
      start_v.push_back(n1 + node[1][(std::size_t)j]);
    }
  }

  Plan plan;
  plan.method = Method::simplex;
  plan.p = ground.exponent();
  plan.stats.threads = maxThreads();
  plan.transported_mass = 0.0;
  if (options.potentials) {
    plan.potential_source.assign(sizes[0], 0.0);
    plan.potential_target.assign(sizes[1], 0.0);
  }
  if (free[0] && free[1]) {  // nothing is worth its transport: the empty plan, at no cost
    plan.stats.seconds = seconds(t0);
    return plan;
  }
  if (n1 == 0 || n2 == 0) {
    // A side takes no part: nothing is shipped, and the other side pays for all of its masses.
    long double cost = 0;
    bool held_back = false;  // a divergence whose slope at zero is infinite: no price destroys the mass
    for (int s = 0; s < 2; ++s) {
      if (!(totals[s] > 0) || free[s]) continue;
      if (fixed[s])
        throw std::invalid_argument(std::string("deblais: the ") + names[s] +
                                    " masses are fixed and cannot be shipped: the other side has no mass");
      if (kind == 2) {
        long double sum = 0;
        for (std::size_t k = (s ? (std::size_t)n1 : 0); k < (s ? m.size() : (std::size_t)n1); ++k) {
          double at[3];
          forest::curveAtZero(curve[s], m[k], at);
          sum += at[0];
          held_back = held_back || !std::isfinite(at[1]);
        }
        cost += weight[s] * sum;
      } else {
        cost += weight[s] * (kind == 1 ? totals[s] : squares[s] / 2);
      }
    }
    plan.cost = (double)cost;
    if (options.potentials && n1 + n2 > 0) {
      const int s = n1 ? 0 : 1;  // the side that has mass
      std::vector<double>& mine = s ? plan.potential_target : plan.potential_source;
      std::vector<double>& other = s ? plan.potential_source : plan.potential_target;
      if ((kind == 1 || held_back) && !free[s]) {
        // Under the Kullback-Leibler penalty no finite potential destroys a mass: the limit is returned.
        mine.assign(mine.size(), forest::INF);
        other.assign(other.size(), -forest::INF);
      } else {
        // Under the quadratic one a mass is destroyed from the price penalty times mass, and
        // under a divergence given by its function from the penalty times its slope at zero.
        if (!free[s])
          for (std::size_t i = 0; i < sizes[s]; ++i) {
            const double mass = given[s] ? given[s][i] : 1.0 / (double)sizes[s];
            mine[i] = weight[s] * mass;
            if (kind == 2 && mass > 0) {
              double at[3];
              forest::curveAtZero(curve[s], mass, at);
              mine[i] = -weight[s] * at[1];
            } else if (kind == 2) {
              mine[i] = 0;
            }
          }
        // The largest potential that this side with its potentials leaves to each point of the other one.
        ground.least(1 - s, nullptr, nullptr, mine.data(), other.data());
      }
    }
    plan.stats.seconds = seconds(t0);
    return plan;
  }

  // The forest and its potentials, then its arcs with their flows.
  std::vector<int> src, tgt;
  std::vector<double> flow, pot;
  std::vector<double> certified;  // kind 2: the masses that the certificate of the plan holds, one per node
  int passes = 1;
  forest::Problem P;
  P.n1 = n1;
  P.n2 = n2;
  P.kind = kind;
  P.m = m.data();
  P.c = c.data();
  P.curve = curve;
  if (!options.start_source.empty()) {
    P.start_u = start_u.data();
    P.start_v = start_v.data();
    P.start_arcs = (int)start_u.size();
  }
  ground.set(P);
  // A divergence that has no value at the mass of its point (a pole or a wall under it, a
  // range that starts above it) is followed from a mass that it holds, close to that one.
  std::vector<double> anchors;
  if (kind == 2) {
    bool away = false;
    anchors.assign(m.begin(), m.end());
    for (int u = 0; u < n1 + n2; ++u) {
      if (!(c[u] > 0) || !(m[u] > 0)) continue;
      anchors[u] = forest::anchorOf(curve[u >= n1], m[u]);
      if (anchors[u] != anchors[u])
        throw std::invalid_argument(std::string("deblais: the ") + names[u >= n1] +
                                    " penalty has no value with a derivative near the mass of a point: it must "
                                    "be convex, with a range of masses that the mass of each point is in or close to");
      away = away || anchors[u] != m[u];
    }
    if (away) P.ref = anchors.data();
    // The totals that each side can hold: a fixed side its own, another one from the floors
    // of its divergence to its ceilings. Two sides without a total in common have no plan.
    if (!free[0] && !free[1]) {
      long double least[2] = {0, 0}, most[2] = {0, 0};
      for (int s = 0; s < 2; ++s) {
        const int from = s ? n1 : 0, to = s ? n1 + n2 : n1;
        long double low = 0, high = 0;
        DEBLAIS_OMP(parallel for schedule(static) reduction(+ : low, high) if (to - from >= 16384))
        for (int u = from; u < to; ++u) {
          double range[2] = {m[u], m[u]};
          if (c[u] > 0 && !(m[u] > 0)) range[0] = 0, range[1] = forest::INF;
          if (c[u] > 0 && m[u] > 0) forest::rangeOf(curve[s], m[u], anchors[u], range);
          low += range[0];
          high += range[1];
        }
        least[s] = low;
        most[s] = high;
      }
      for (int s = 0; s < 2; ++s)
        if (most[s] < least[1 - s] * (1 - 1e-9L)) {
          char held[96];
          std::snprintf(held, sizeof held, "%.9g at most, the %s side %.9g at least", (double)most[s], names[1 - s],
                        (double)least[1 - s]);
          throw std::invalid_argument(std::string("deblais: the penalties leave the two sides no total mass in "
                                                  "common, and no plan: the ") +
                                      names[s] + " side holds " + held);
        }
    }
  }
  // A fixed side ships its mass and no more: no node of the other side holds more than all of
  // it. A divergence that grows like a line far away (a slope that has a limit) asks, at a
  // potential that is the limit to rounding, for a mass that is a number and means nothing:
  // twice the mass of the fixed side is out of the reach of the node, as a mass without bound is.
  for (int s = 0; s < 2; ++s)
    if (fixed[s]) {
      long double all = 0;
      for (int u = s ? n1 : 0; u < (s ? n1 + n2 : n1); ++u) all += m[u];
      P.cap = 2 * (double)all;
    }
  // No side fixed: the plan costs no more than the empty one, which bounds the mass that the
  // divergences let a side hold when they grow past their minimum. A side that a heavy weight
  // all but fixes then has the bound of a fixed one, to a factor.
  if (kind == 2 && !fixed[0] && !fixed[1] && !free[0] && !free[1]) P.cap = 2 * forest::massBound(P);
  // The laws of terms of the divergences, in the potentials of the nodes kept: a price is a
  // potential over the weight of its side. A fixed side holds its masses at every potential.
  forest::TermSide terms[2];
  std::vector<double> coefficients[2];
  bool lawful = kind == 2 && !free[0] && !free[1];
  bool near = false;  // a law that follows its function from near, and is not its law
  for (int s = 0; s < 2 && lawful; ++s) {
    const std::size_t count = index[s].size(), from = s ? (std::size_t)n1 : 0;
    const PenaltyLaw* chosen = s ? &options.penalty_law_target : &options.penalty_law;
    PenaltyLaw own;  // the law of a divergence given by its law, for the masses of its side
    if (!fixed[s] && chosen->rates.empty() && curve[s].evaluate == &ExpSumDivergence::kernel) {
      const ExpSumDivergence& divergence = *static_cast<const ExpSumDivergence*>(curve[s].context);
      divergence.check();
      std::vector<double> masses(sizes[s], 0.0);
      for (std::size_t k = 0; k < count; ++k) masses[(std::size_t)index[s][k]] = m[from + k];
      own = divergence.law(masses.data(), masses.size());
      chosen = &own;
    }
    const PenaltyLaw& law = *chosen;
    near = near || (!fixed[s] && law.approximate);
    if (fixed[s]) {
      terms[s].terms = 1;
      coefficients[s].assign(m.begin() + from, m.begin() + from + count);
    } else if (law.rates.empty()) {
      lawful = false;
    } else {
      std::size_t width = 0;
      bool sound = law.rates.size() == law.degrees.size() && law.rates.size() <= (std::size_t)forest::TermSide::most;
      for (std::size_t j = 0; j < law.degrees.size() && sound; ++j) {
        sound = law.degrees[j] >= 0 && law.degrees[j] <= 10 && std::isfinite(law.rates[j]);
        width += (std::size_t)law.degrees[j] + 1;
      }
      if (!sound || law.coefficients.size() != width * sizes[s])
        throw std::invalid_argument(std::string("deblais: the law of the ") + names[s] +
                                    " penalty needs one rate and one degree per term, 8 terms at most, and the "
                                    "coefficients of its polynomials for every point");
      terms[s].terms = (int)law.rates.size();
      coefficients[s].resize(count * width);
      std::size_t at = 0;
      for (int j = 0; j < terms[s].terms; ++j) {
        terms[s].rate[j] = law.rates[j] * give[s];
        terms[s].degree[j] = law.degrees[j];
        double power = 1;
        for (int r = 0; r <= law.degrees[j]; ++r, ++at, power *= give[s])
          for (std::size_t k = 0; k < count; ++k) {
            const double value = law.coefficients[(std::size_t)index[s][k] * width + at] * power;
            if (!std::isfinite(value)) lawful = false;  // too light a penalty for its law
            coefficients[s][k * width + at] = value;
          }
      }
    }
    terms[s].coef = coefficients[s].data();
  }
  if (lawful) {
    // Laws that the simplex has no room for (16 sums a node, an exponential of the sources and
    // one of the targets apart) are no laws: the functions go alone.
    forest::TermLaw<16> room;
    lawful = room.set(n1, terms[0], terms[1], nullptr, 1.0);
  }
  if (lawful) P.law = terms;
  P.near = lawful && near;
  // The mass that a node holds at a potential, and its divergence there if asked for.
  auto massOf = [&](int u, double potential, double* value = nullptr) {
    if (kind != 2) return forest::massAt(kind, m[u], c[u], potential);
    double at[3];
    const double mass = forest::curveMass(P, u, potential, m[u], at);
    if (value) *value = at[0];
    return mass;
  };
  // The functions that give the penalties of the plan from its marginals, if any does.
  const PenaltyFunction logs[2] = {{&forest::kullbackLeibler, nullptr}, {&forest::kullbackLeibler, nullptr}};
  const PenaltyFunction* priced = kind == 2 ? curve : nullptr;
  if (free[0] || free[1]) {
    // One marginal is free of charge: each point of the other side deals with the closest
    // point of the free one, at the price of their cost, for what its own penalty asks there.
    const int s = free[0] ? 1 : 0, count = s ? n2 : n1, others = s ? n1 : n2;
    std::vector<double> zero(others, 0.0), price(count);
    std::vector<int> closest(count);
    forest::leastOf(P, s, count, nullptr, zero.data(), price.data(), closest.data());
    pot.assign(n1 + n2, 0.0);
    for (int k = 0; k < count; ++k) {
      const int u = s ? n1 + k : k;
      pot[u] = price[k];
      const double sent = massOf(u, price[k]);
      if (!(sent > 0)) continue;
      if (!(sent < forest::INF))
        throw std::invalid_argument(
            "deblais: the derivative of a penalty function must take a positive value, "
            "and the function must be convex");
      src.push_back(s ? closest[k] : k);
      tgt.push_back(s ? k : closest[k]);
      flow.push_back(sent);
    }
  } else {
    // A Kullback-Leibler penalty so light for the costs that the exponentials of its forest are
    // not numbers is solved as the same divergence given by its function, which only reads masses.
    forest::Problem Q = P;
    forest::Solved out;
    bool curves = kind == 2;
    if (!curves) {
      // A large problem under the Kullback-Leibler penalty in the plane starts from afar as
      // well (forest::coarseStart): the forest of its simplex is that of the potentials of the
      // same problem with one point a cell, solved on the divergence given by its function,
      // and not that of the balanced plan, which is far from the plan when the penalty lets
      // go of much mass. The simplex is the same and its plan is exact. MEASURE: eight threads,
      // clouds 0.05 apart, three draws: 3.3 to 3.5 s against 9.0 to 9.1 s at 100 000 points a
      // side; 7.7 to 8.5 s against 22.6 to 23.0 s at 200 000 (38 000 pivots against 922 000);
      // 52 to 55 s at a million, against 372 s for the one draw that was measured. Where
      // the balanced plan is a good start it loses a little (clouds one on the other: 7.3 to
      // 7.6 s against 6.4 to 6.7 s; 0.3 apart: 12.6 to 13.0 s against 11.0 to 11.7 s). In
      // dimension 3 it gains or loses with the clouds (15.3 s against 17.8 s, 16.6 s against
      // 12.2 s): the plane only.
      //
      // A plan given is the start in its place, unless its forest is far from this problem
      // (forest::nearStart): the potentials of fewer cells judge it once it is mended, and when
      // it is given up the solve starts again as it would have alone. MEASURE: 50 000 points a
      // side, four threads, three draws, clouds 0.3 apart, from the plan of a weight 1.2 or 1.5
      // times smaller: 2.0 to 2.4 s, against 3.8 to 6.3 s without the judgement and 1.9 to
      // 2.3 s alone; a plan kept loses 0.04 s to it.
      forest::Problem H = P;
      std::vector<double> afar;
      forest::Small cells;
      forest::Problem C = P;
      C.kind = 2;
      C.curve = logs;
      const bool seen = kind == 1 && D == 2 && !P.dense && options.p == 2 && !fixed[0] && !fixed[1] &&
                        n1 + n2 >= forest::coarse_start_least;
      const auto predict = [&] {
        afar.assign(n1 + n2, 0.0);
        if (forest::coarseSmall<D>(C, cells) &&
            forest::coarseCarry(C, std::vector<double>(n1 + n2, forest::INF), cells, afar))
          H.hint = afar.data();
      };
      forest::Small judge;
      if (seen && P.start_u && forest::coarseSmall<D>(C, judge, forest::start_judge_cells)) H.afar = &judge;
      if (seen && !P.start_u) predict();
      try {
        out = forest::solveArrays<D>(H);
        if (out.report.given_up) {
          H.start_u = H.start_v = nullptr;
          H.start_arcs = 0;
          H.afar = nullptr;
          predict();
          out = forest::solveArrays<D>(H);
        }
        // A forest whose passes run out with arcs still violated far beyond the tolerance has
        // exponentials that its pivots no longer move: points on a line, under a light
        // penalty for their costs, left 5000 passes at the same violation, 0.46 against
        // 8e-12. The divergence given by its function reads masses, and ends there.
        if (kind == 1 && out.passes <= 0 && !(out.report.violation <= 1e-6 * scaleOf(P))) throw forest::Unstable{};
        if (fixed[0] || fixed[1]) {
          // A mass far above what its node ships, as a heavy point that sends little to a
          // light fixed side, leaves in the difference m - c f the rounding of m: summed over a
          // tree it would land on its root, a fixed node, for which it may be a lot. The nodes
          // that are not fixed share it, as a shift of the potentials of the tree would.
          std::vector<double> held(n1 + n2), share(n1 + n2);
          for (int u = 0; u < n1 + n2; ++u) {
            held[u] = forest::rawMass(P, u, out.pot[u]);
            share[u] = !(P.c[u] > 0) ? 0.0 : kind == 0 ? P.c[u] : P.c[u] * std::max(held[u], 0.0);
          }
          forest::settle(P, out.parent.data(), held.data(), share.data());
          forest::arcsOf(P, out.parent.data(), out.pot.data(), src, tgt, flow, held.data());
        } else {
          forest::arcsOf(P, out.parent.data(), out.pot.data(), src, tgt, flow);
        }
        // The last word of the certificate, which the pivots give when their sums are numbers:
        // the arcs bring each point the mass that its potential asks for, none backwards and
        // every tree in balance, to the rounding of the masses. Exponentials near the ends of
        // the range lose it.
        if (kind == 1) {
          std::vector<double> got(n1 + n2, 0.0);
          bool sound = true;
          for (std::size_t k = 0; k < flow.size(); ++k) {
            if (!(flow[k] > 0)) continue;
            got[src[k]] += flow[k];
            got[n1 + tgt[k]] += flow[k];
          }
          double most = 0, total = 0;
          for (double v : m) {
            most = std::max(most, v);
            total += v;
          }
          const double slack = std::max(1e-8 * most, 1e-11 * total);
          for (int u = 0; u < n1 + n2 && sound; ++u) {
            const double want = forest::massAt(1, m[u], c[u], out.pot[u]);
            sound = std::abs(got[u] - want) <= slack + 1e-10 * want;
          }
          if (!sound) throw forest::Unstable{};
        }
      } catch (const forest::Unstable&) {
        if (kind != 1) throw std::runtime_error("deblais: the sums of the forest are not numbers");
        curves = true;
        Q.kind = 2;
        Q.curve = priced = logs;
        if (!free[0] && !free[1]) {
          // Its law of terms, a exp(-q): the simplex on the laws needs no exponential of a
          // potential that is far from the level of its tree.
          for (int s = 0; s < 2; ++s) {
            const std::size_t from = s ? (std::size_t)n1 : 0, count = s ? (std::size_t)n2 : (std::size_t)n1;
            terms[s] = forest::TermSide{};
            terms[s].terms = 1;
            terms[s].rate[0] = fixed[s] ? 0.0 : -give[s];
            coefficients[s].assign(m.begin() + from, m.begin() + from + count);
            terms[s].coef = coefficients[s].data();
          }
          Q.law = terms;
        }
      }
    }
    if (curves) {
      out = forest::solveCurves<D>(Q);
      std::vector<double> asked = std::move(out.held);
      if (asked.empty()) {
        std::vector<double> bend(n1 + n2);
        asked.resize(n1 + n2);
        DEBLAIS_OMP(parallel for schedule(static) if (n1 + n2 >= 16384))
        for (int u = 0; u < n1 + n2; ++u) {
          double at[3];
          at[2] = forest::INF;
          asked[u] = forest::curveMass(Q, u, out.pot[u], m[u], at);
          bend[u] = asked[u] > 0 && at[2] > 0 ? c[u] / at[2] : 0.0;
        }
        forest::settle(Q, out.parent.data(), asked.data(), bend.data());
      } else {
        // Masses judged at both ends of the shift of the potentials: a tree may still be out
        // of balance by the share that the judge lets through, which the arcs would bring to
        // its root, a light node for which it is a lot. Its nodes share it in proportion to
        // what each holds: no slope is asked, a mass on a corner or on a flat piece has none
        // that tells.
        std::vector<double> part(n1 + n2);
        for (int u = 0; u < n1 + n2; ++u) part[u] = c[u] > 0 && asked[u] < forest::INF ? asked[u] : 0.0;
        forest::settle(Q, out.parent.data(), asked.data(), part.data());
      }
      forest::arcsOf(Q, out.parent.data(), out.pot.data(), src, tgt, flow, asked.data());
      certified = std::move(asked);
    }
    pot = std::move(out.pot);
    passes = out.passes;
    plan.stats.pivots = (std::size_t)out.report.pivots;
    plan.stats.max_violation = std::max(out.report.violation, 0.0);
    plan.stats.seconds_start = out.seconds_start;
    plan.stats.local_problems = (std::size_t)out.models;
    plan.stats.penalty_law = out.direct;
  }

  // A fixed side keeps its masses. The plan has no arc that ships backwards: a forest that the
  // stop of its simplex leaves near the optimum may carry one, of a few digits of the masses,
  // which the arcs around it make up for. Left out of the plan, it leaves its excess on a fixed
  // node: a target of 6.14 under 750 sources, past the tolerance of its tree, was 1.1e-8 over
  // (1.8e-9 of its mass). Each fixed node has the arcs it keeps scaled to its mass. Its
  // neighbours are not fixed, and move by the same share of what they ship to it, which their
  // penalty takes as the change of mass it is. Only a gap of a few digits is so closed: a wider
  // one, or a fixed node that holds mass and gets none, is a plan the solve did not end.
  bool lost = false;
  if (fixed[0] != fixed[1]) {
    const int s = fixed[0] ? 0 : 1;
    const std::vector<int>& end = s ? tgt : src;
    std::vector<long double> got(s ? n2 : n1, 0.0L);
    for (std::size_t a = 0; a < flow.size(); ++a)
      if (flow[a] > 0) got[end[a]] += flow[a];
    for (std::size_t a = 0; a < flow.size(); ++a) {
      if (!(flow[a] > 0)) continue;
      const int u = end[a];
      const long double want = m[s ? n1 + u : u];
      if (got[u] > 0 && want >= 0 && got[u] != want && std::abs(got[u] - want) <= 1e-6L * want)
        flow[a] = (double)(flow[a] * (want / got[u]));
    }
    for (std::size_t u = 0; u < got.size(); ++u) {
      const long double want = m[s ? n1 + u : u];
      if (want > 0 && !(got[u] > 0 && std::abs(got[u] - want) <= 1e-6L * want)) lost = true;
    }
  }

  // The plan: the arcs that ship something, by source then by target.
  std::vector<int> order;
  for (std::size_t a = 0; a < flow.size(); ++a)
    if (flow[a] > 0) order.push_back((int)a);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    const int i = index[0][src[a]], j = index[0][src[b]];
    return i != j ? i < j : index[1][tgt[a]] < index[1][tgt[b]];
  });
  std::vector<double> held(n1 + n2, 0.0);
  long double shipped = 0, cost = 0;
  plan.source.reserve(order.size());
  plan.target.reserve(order.size());
  plan.mass.reserve(order.size());
  for (int a : order) {
    plan.source.push_back(index[0][src[a]]);
    plan.target.push_back(index[1][tgt[a]]);
    plan.mass.push_back(flow[a]);
    held[src[a]] += flow[a];
    held[n1 + tgt[a]] += flow[a];
    shipped += flow[a];
    cost += (long double)flow[a] * forest::costOf(P, src[a], tgt[a]);
  }
  // The penalties of the marginals of the plan; a fixed side and a free one pay none, and the
  // points left out hold no mass. Under a heavy penalty a marginal differs from its mass in
  // its last digits only, and the penalty read from the two is rounding: the potential, which
  // holds their difference to full precision, gives it wherever the marginal is the one it
  // asks for, as it is at the optimum.
  for (int s = 0; s < 2; ++s) {
    if (fixed[s] || free[s]) continue;
    long double penalty = 0;
    for (int u = s ? n1 : 0; u < (s ? n1 + n2 : n1); ++u) {
      const double r = held[u], mass = m[u], lean = give[s] * pot[u];
      if (priced) {
        // The divergence at the marginal of the plan, by its function.
        double value = forest::curveValue(priced[s], r, mass);
        // The marginal of a plan is the mass that its certificate holds to the tolerance of
        // the balance of its tree, which is more than a rounding: past the end of a
        // divergence by that much, it is priced as that mass.
        if (!std::isfinite(value) && passes > 0 && !certified.empty())
          value = forest::curveValue(priced[s], certified[u], mass);
        // A plan that the solve did not end has marginals that the divergence may not hold:
        // its cost is then not a number, and its status says why.
        if (value != value && passes > 0) {
          char where[96];
          std::snprintf(where, sizeof where, "r = %.9g, a = %.9g", r, mass);
          throw std::invalid_argument(
              std::string("deblais: the ") + names[s] + " penalty is not a number at " + where +
              ", a marginal of the plan: it must be one for every r > 0 below its wall, if it has one");
        }
        penalty += value;
        continue;
      }
      const bool asked = std::abs(r - forest::massAt(kind, mass, give[s], pot[u])) <= 1e-9 * std::max(r, mass);
      if (kind == 0) {
        const double left = asked ? std::min(lean, mass) : mass - r;
        penalty += (long double)left * left / 2;
      } else if (asked) {
        penalty += (long double)mass * forest::divergenceAt(lean);
      } else {
        penalty += (r > 0 ? (long double)r * std::log(r / mass) : 0.0L) - r + mass;
      }
    }
    cost += weight[s] * penalty;
  }
  plan.cost = (double)cost;
  plan.transported_mass = (double)shipped;
  if (options.potentials) {
    for (int i = 0; i < n1; ++i) plan.potential_source[index[0][i]] = pot[i];
    for (int j = 0; j < n2; ++j) plan.potential_target[index[1][j]] = pot[n1 + j];
    // The points left out take the largest potential that the others leave them: the sources
    // against the targets of the problem, then the targets against every source, those sources
    // included, so that a pair of points left out is feasible too.
    for (int s = 0; s < 2; ++s) {
      if (index[s].size() == sizes[s]) continue;
      std::vector<double> value;
      std::vector<int> where;
      for (std::size_t i = 0; i < sizes[s]; ++i)
        if (given[s][i] == 0) where.push_back((int)i);
      value.resize(where.size());
      if (s)
        ground.least(1, &where, nullptr, plan.potential_source.data(), value.data());
      else
        ground.least(0, &where, &index[1], pot.data() + n1, value.data());
      std::vector<double>& potential = s ? plan.potential_target : plan.potential_source;
      for (std::size_t k = 0; k < where.size(); ++k) potential[where[k]] = value[k];
    }
  }
  // A plan whose cost is not a number is not one that the solve ended, nor is one whose
  // potentials are not all numbers: they are its certificate.
  plan.status =
      passes > 0 && !lost && std::isfinite(plan.cost) && forest::allFinite(pot) ? Status::optimal : Status::stalled;
  plan.stats.passes = (std::size_t)std::abs(passes);
  plan.stats.seconds = seconds(t0);
  return plan;
}

/// solve() with a penalty other than the total variation.
template <int D>
Plan solveSmoothPenalty(const Cloud& source, const Cloud& target, const Options& options) {
  CloudGround<D> ground;
  ground.clouds[0] = &source;
  ground.clouds[1] = &target;
  ground.p = options.p;
  return smoothPenaltyPlan<D>(ground, options);
}

}  // namespace deblais::detail

// The same solve on a matrix of costs: it reads what is above, and comes last.
#include "matrix_penalty.hpp"

#endif
