// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Forest simplex for unbalanced transport with L2 or KL penalties on the
// marginals, after G. Agazzotti, A. Chambolle and C. W. Royer, "A Network
// Simplex Framework for Discrete Unbalanced Optimal Transport" (2026),
// arXiv:2610.13847. A pivot only touches the paths to the roots and the
// smaller of the trees it cuts or joins.
//
//   min_{P >= 0}  <C, P> + psi1(P 1) + psi2(P^T 1)
//
// Every tree has a level t: the potential of a node is base + s * level, with
// s = -1 on the sources and +1 on the targets. Raising the level of a tree
// makes its sources send more and its targets receive less. The signed mass of
// a subtree (sources minus targets) is then an increasing function of the
// level, known from two sums over the subtree:
//
//   L2: Q(t) = a + b t                      a = sum -s (m - c base), b = sum c
//   KL: Q(t) = a exp(tau1 t) - b exp(-tau2 t)   a, b = masses of the sources, of the targets at t = 0
//
// The arc above a node carries -s Q(t): it cancels where Q does, at a level
// that does not move while the subtree is left alone. A tree at rest sits at
// the zero of the function of its root. Shifting a tree is one addition, and
// the arc that cancels first is the top of a heap of these zeros.
//
// A pivot on the arc (a, b), a in the tree A and b in the tree B: A rises by
// x, B falls by y, x + y is the violation, and the mass that A exports is the
// mass that B imports. On the path from a to its root the subtree holds the
// exporting node, so the arc sees the function of the rest of the tree: these
// arcs are tested one by one. If a and b are in one tree, the arc of the cycle
// that cancels first is cut before, which leaves two trees.
#ifndef DEBLAIS_DETAIL_FOREST_SIMPLEX_HPP
#define DEBLAIS_DETAIL_FOREST_SIMPLEX_HPP
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include "parallel.hpp"

namespace deblais::detail::forest {

constexpr double INF = std::numeric_limits<double>::infinity();

/// Thrown where the sums of a tree are no longer numbers. Under a Kullback-Leibler penalty the
/// sums are masses times exponentials of potentials over the penalty: with a penalty that is
/// very light for the costs, between clouds apart, they leave the range of a double.
struct Unstable {};

// The cost of a squared distance: its power p / 2, with the square root itself for p = 1 (as
// the library does) and nothing to compute for p = 2. One function for the solver, the
// transforms and the check, so that all three see the same numbers.
inline double power(double d2, double p) {
  return p == 2 ? d2 : p == 1 ? std::sqrt(d2) : std::pow(d2, p / 2);
}

inline double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/// A cost written by a formula of two points, c(x, y) = H(|x_1 - y_1|, ..., |x_d - y_d|) with H
/// nondecreasing in each of its arguments: what the caller has proven of the formula (the
/// symbolic costs of the Python module do it on their expression tree). Over a box of points the
/// least cost to x is then the cost to the point of the box nearest to x, its projection, and
/// the solver prices boxes of targets as it does for |x - y|^p.
struct Formula {
  /// Writes c(x, y + k dim) to out[k] for k < count. Safe to call from several threads at once.
  using Kernel = void (*)(const double* x, const double* y, int count, double* out) noexcept;
  Kernel kernel = nullptr;
  int dim = 0;
  const double *x = nullptr, *y = nullptr;  // the points of the sources and of the targets, dim numbers each
  double slack = 0;  // the least values are lowered by this and by 1e-12 of themselves: the rounding of the formula

  double at(int i, int j) const {
    double value;
    kernel(x + (std::size_t)i * dim, y + (std::size_t)j * dim, 1, &value);
    return value;
  }
  /// No more than the cost between the point p and any point of the box [low, high]: the cost
  /// to its projection, lowered for the rounding. p is the source (`target` false) or the
  /// target. A value that is not a number stays one, and prunes nothing.
  double least(const double* p, const double* low, const double* high, bool target, double* room) const {
    for (int k = 0; k < dim; ++k) room[k] = std::min(std::max(p[k], low[k]), high[k]);
    double value;
    if (target)
      kernel(room, p, 1, &value);
    else
      kernel(p, room, 1, &value);
    return value - (slack + 1e-12 * std::abs(value));
  }
};

/// Costs given pair by pair rather than read off two clouds: a dense matrix, rows that a
/// function writes on demand (a cost of one's own, which no matrix holds), or a formula of the
/// points that grows with their gaps.
struct Given {
  int n2 = 0;
  const double* dense = nullptr;  // n1 rows of n2, or nullptr: the function or the formula writes them
  // Writes the costs of the source i and the targets j to j + count - 1 to out.
  void (*fill)(const void* self, int i, int j, int count, double* out) = nullptr;
  const void* self = nullptr;
  const Formula* formula = nullptr;  // the solver then searches boxes of targets, as between two clouds

  double at(int i, int j) const {
    if (dense) return dense[(std::size_t)i * n2 + j];
    if (formula) return formula->at(i, j);
    double value;
    fill(self, i, j, 1, &value);
    return value;
  }
  /// The row of the source i: that of the matrix, or `room` written, n2 values.
  const double* row(int i, double* room) const {
    if (dense) return dense + (std::size_t)i * n2;
    if (formula)
      formula->kernel(formula->x + (std::size_t)i * formula->dim, formula->y, n2, room);
    else
      fill(self, i, 0, n2, room);
    return room;
  }
};

struct Cost {
  int n1 = 0, n2 = 0, dim = 0;
  const Given* dense = nullptr;        // the costs given, or nullptr: |x - y|^p between two clouds
  const Formula* formula = nullptr;    // or the formula of the two clouds, in place of |x - y|^p
  const double* x = nullptr;           // n1 x dim
  const double* points = nullptr;      // the targets, n2 x dim, for the formula
  std::vector<std::vector<double>> y;  // one array per coordinate
  double p = 2;

  double operator()(int i, int j) const {
    if (dense) return dense->at(i, j);
    if (formula) {
      double value;
      formula->kernel(x + (std::size_t)i * dim, points + (std::size_t)j * dim, 1, &value);
      return value;
    }
    double d2 = 0;
    for (int k = 0; k < dim; ++k) {
      const double d = x[(std::size_t)i * dim + k] - y[k][j];
      d2 += d * d;
    }
    return power(d2, p);
  }
  // out[j] = f + g[j] - C(i, j)
  void violations(int i, double f, const double* g, double* out) const {
    if (dense) {
      // The row may be written to out itself: each value is read before its place is.
      const double* row = dense->row(i, out);
      for (int j = 0; j < n2; ++j) out[j] = f + g[j] - row[j];
      return;
    }
    if (formula) {
      formula->kernel(x + (std::size_t)i * dim, points, n2, out);
      for (int j = 0; j < n2; ++j) out[j] = f + g[j] - out[j];
      return;
    }
    if (p == 2) {
      for (int j = 0; j < n2; ++j) out[j] = f + g[j];
      for (int k = 0; k < dim; ++k) {
        const double xk = x[(std::size_t)i * dim + k];
        const double* yk = y[k].data();
        for (int j = 0; j < n2; ++j) out[j] -= (xk - yk[j]) * (xk - yk[j]);
      }
      return;
    }
    for (int j = 0; j < n2; ++j) out[j] = 0;
    for (int k = 0; k < dim; ++k) {
      const double xk = x[(std::size_t)i * dim + k];
      const double* yk = y[k].data();
      for (int j = 0; j < n2; ++j) out[j] += (xk - yk[j]) * (xk - yk[j]);
    }
    for (int j = 0; j < n2; ++j) out[j] = f + g[j] - power(out[j], p);
  }
};

struct Entry {
  double key;
  int node;
  unsigned ver;
};
inline bool above(const Entry& a, const Entry& b) {
  return a.key > b.key;
}
inline bool below(const Entry& a, const Entry& b) {
  return a.key < b.key;
}

// All of a node on one line of cache (two under a law of more than three sums).
template <class Sums>
struct alignas(64) NodeOf {
  Sums q;       // sums of the subtree, as a function of the level of its block
  double base;  // own potential at level 0
  int parent, first, next, prev, id, cnt;
  unsigned mark, ver;
};

// A law gives the mass a node holds at a potential. The forest only sees the signed mass of a
// subtree as a function of the level: a law names its sums (those of a subtree are the sums of
// those of its nodes), moves them with the level, and finds where the function cancels.

/// L2 or KL on both sides: two sums.
struct PairLaw {
  static constexpr bool walls = false;
  static constexpr bool sieves = false;  // its zeros are closed forms: nothing to spare
  struct Sums {
    double A, B;
    void operator+=(const Sums& o) {
      A += o.A;
      B += o.B;
    }
    void operator-=(const Sums& o) {
      A -= o.A;
      B -= o.B;
    }
  };
  struct Shift {
    double d = 0, e1 = 1, e2 = 1;
  };
  int n1 = 0, kind = 0;  // kind 0: L2, 1: KL
  double tau1 = 0, tau2 = 0;
  const double *m = nullptr, *c = nullptr;

  PairLaw() = default;
  PairLaw(int n1_, int kind_, const double* m_, const double* c_) : n1(n1_), kind(kind_), m(m_), c(c_) {
    if (kind == 1) {
      tau1 = c[0];
      tau2 = c[n1];
    }
  }
  double scale(int n) const {
    double s = 0;
    for (int u = 0; u < n; ++u) s = std::max(s, std::abs(m[u]));
    return s;
  }
  void own(int v, double base, Sums& q) const {
    if (kind == 0) {
      q.A = -(v < n1 ? -1 : 1) * (m[v] - c[v] * base);
      q.B = c[v];
    } else if (v < n1) {
      q.A = m[v] * std::exp(-tau1 * base);
      q.B = 0;
    } else {
      q.A = 0;
      q.B = m[v] * std::exp(-tau2 * base);
    }
  }
  // Level at which the function cancels. It increases: +INF if it stays negative.
  double zero(const Sums& q) const {
    if (kind == 0) return q.B > 0 ? -q.A / q.B : (q.A > 0 ? -INF : INF);
    if (q.A > 0 && q.B > 0) return (std::log(q.B) - std::log(q.A)) / (tau1 + tau2);
    return q.A > 0 ? -INF : INF;
  }
  double key(const Sums& q, bool, int, double, double) const { return zero(q); }
  double rest(const Sums& q, double, double) const { return zero(q); }
  bool beyond(int, double) const { return false; }
  // A fixed node under L2 holds its mass at every potential: alone, its level has no end.
  bool endless(int v) const { return kind == 0 && !(c[v] > 0) && m[v] != 0; }
  // What moving the level by d does to the sums: the same function, of t + d.
  Shift shift(double d) const {
    Shift g;
    g.d = d;
    if (kind == 1) {
      g.e1 = std::exp(tau1 * d);
      g.e2 = std::exp(-tau2 * d);
    }
    return g;
  }
  void move(Sums& q, const Shift& g) const {
    if (kind == 0)
      q.A += q.B * g.d;
    else {
      q.A *= g.e1;
      q.B *= g.e2;
    }
  }
  // The function at the level of a shift.
  double at(const Sums& q, const Shift& g) const { return kind == 0 ? q.A + q.B * g.d : q.A * g.e1 - q.B * g.e2; }
  double value(const Sums& q, double t) const {
    return kind == 0 ? q.A + q.B * t : q.A * std::exp(tau1 * t) - q.B * std::exp(-tau2 * t);
  }
  // The same law over the nodes in another order: from[new] = old.
  PairLaw reordered(const int* from, int n, std::vector<double>& store) const {
    store.resize(2 * (std::size_t)n);
    double* m2 = store.data();
    double* c2 = m2 + n;
    DEBLAIS_OMP(parallel for schedule(static))
    for (int k = 0; k < n; ++k) {
      m2[k] = m[from[k]];
      c2[k] = c[from[k]];
    }
    PairLaw out = *this;
    out.m = m2;
    out.c = c2;
    return out;
  }
};

/// The masses of the nodes of one side under a law of terms. At the potential g a node holds
///
///   h(g) = sum over the terms j of P_j(g) exp(rate_j g),   P_j a polynomial of degree degree_j,
///
/// as long as g is under its wall, and nothing beyond. The rates and the degrees are those of
/// the side, the coefficients of the polynomials are those of the node.
struct TermSide {
  static constexpr int most = 8;
  int terms = 0;
  double rate[most] = {};
  int degree[most] = {};
  const double* coef = nullptr;  // width() values a node: term after term, lowest degree first
  int width() const {
    int w = 0;
    for (int j = 0; j < terms; ++j) w += degree[j] + 1;
    return w;
  }
};

/// A law of terms on each side. The function of a subtree is, in the level t,
///
///   Q(t) = sum over the blocks b of R_b(t) exp(rho_b t)
///
/// with rho = -rate for a term of the sources (their potential is base - t) and +rate for one
/// of the targets; terms of the same rho share a block. K sums: the coefficients of the R_b.
/// The function is the true one as long as every node of the subtree is under its wall. The
/// arcs of a basis carry flows that are not negative, so a node of a tree holds a mass that is
/// not negative, and the first arc of a node to cancel does so before the node meets its wall:
/// the walls never have to be watched, a node alone apart, which rests at its own.
template <int K>
struct TermLaw {
  static constexpr bool walls = true;
  struct Sums {
    double q[K];
    void operator+=(const Sums& o) {
      for (int i = 0; i < K; ++i) q[i] += o.q[i];
    }
    void operator-=(const Sums& o) {
      for (int i = 0; i < K; ++i) q[i] -= o.q[i];
    }
  };
  struct Shift {
    double d = 0, e[K];
  };
  static constexpr bool sieves = true;
  int n1 = 0, blocks = 0, used = 0;
  int form = 0;  // 1: one line, 2: one parabola, 3: two exponentials, 0: anything else
  double rho[K] = {};
  int start[K] = {}, deg[K] = {};
  bool open = false;  // no node has a wall: the function of a subtree increases at every level
  bool flat = false;  // three blocks or more, each of them one exponential (or a constant: a fixed side)
  // A flat law whose rates of each sign (the negative ones are those of the sources, the
  // positive ones those of the targets) are whole multiples of one of them, unit[sign]: the
  // exponential of the block b is the power[b] of exp(unit t), and one exponential a sign gives
  // them all. The two units are free of each other, as the weights of the two sides are.
  bool chain = false;
  double unit[2] = {};  // of the negative rates, of the positive ones
  int bits[2] = {};     // the squares of exp(unit t) that the powers take
  int power[K] = {};
  TermSide side[2];
  int width[2] = {0, 0};
  int slot[2][TermSide::most] = {};
  const double* wall = nullptr;  // per node: the potential at which its mass cancels, +INF for none
  double mass = 0;               // scale of the masses

  /// false: the terms of the two sides do not fit in K sums.
  bool set(int n1_, const TermSide& sources, const TermSide& targets, const double* wall_, double mass_) {
    n1 = n1_;
    side[0] = sources;
    side[1] = targets;
    wall = wall_;
    mass = mass_;
    blocks = 0;
    for (int s = 0; s < 2; ++s) {
      width[s] = side[s].width();
      for (int j = 0; j < side[s].terms; ++j) {
        const double r = s ? side[s].rate[j] : -side[s].rate[j];
        int b = 0;
        while (b < blocks && rho[b] != r) ++b;
        if (b == blocks) {
          if (blocks == K) return false;
          rho[b] = r;
          deg[b] = 0;
          ++blocks;
        }
        deg[b] = std::max(deg[b], side[s].degree[j]);
        slot[s][j] = b;
      }
    }
    if (blocks == 2 && rho[0] < rho[1]) {  // the larger rate first, as the closed form has it
      std::swap(rho[0], rho[1]);
      std::swap(deg[0], deg[1]);
      for (int s = 0; s < 2; ++s)
        for (int j = 0; j < side[s].terms; ++j) slot[s][j] = 1 - slot[s][j];
    }
    used = 0;
    for (int b = 0; b < blocks; ++b) {
      start[b] = used;
      used += deg[b] + 1;
    }
    if (used > K || blocks == 0) return false;
    flat = blocks > 2;
    for (int b = 0; b < blocks; ++b) flat = flat && deg[b] == 0;
    chain = flat;
    for (int sign = 0; sign < 2 && chain; ++sign) {
      double least = INF;
      for (int b = 0; b < blocks; ++b) {
        if (rho[b] == 0) power[b] = 0;
        if (rho[b] != 0 && (rho[b] > 0) == (sign == 1)) least = std::min(least, std::abs(rho[b]));
      }
      unit[sign] = 0;
      bits[sign] = 0;
      if (!(least < INF)) continue;  // no rate of this sign
      bool found = false;
      for (int part = 1; part <= 8 && !found; ++part) {  // the unit is the least rate, or a small part of it
        int top = 1;
        found = true;
        for (int b = 0; b < blocks && found; ++b) {
          if (rho[b] == 0 || (rho[b] > 0) != (sign == 1)) continue;
          const double m = part * std::abs(rho[b]) / least, whole = std::nearbyint(m);
          found = whole >= 1 && whole <= 1023 && std::abs(m - whole) <= 1e-12 * whole;
          if (!found) break;  // a ratio that no int may hold is not cast
          power[b] = (int)whole;
          top = std::max(top, (int)whole);
        }
        if (found) {
          unit[sign] = (sign ? least : -least) / part;
          while ((2 << bits[sign]) <= top) ++bits[sign];
        }
      }
      chain = found;
    }
    form = 0;
    if (blocks == 1 && rho[0] == 0 && deg[0] == 1) form = 1;
    if (blocks == 1 && rho[0] == 0 && deg[0] == 2) form = 2;
    if (blocks == 2 && deg[0] == 0 && deg[1] == 0) form = 3;
    return true;
  }
  double scale(int) const { return mass; }
  void own(int v, double base, Sums& out) const {
    for (int i = 0; i < K; ++i) out.q[i] = 0;
    const int s = v >= n1;
    const TermSide& S = side[s];
    const double* c = S.coef + (std::size_t)(s ? v - n1 : v) * width[s];
    for (int j = 0; j < S.terms; ++j) {
      const int d = S.degree[j];
      double p[K];
      for (int r = 0; r <= d; ++r) p[r] = c[r];
      for (int i = 0; i < d; ++i)  // the polynomial of g - base
        for (int r = d - 1; r >= i; --r) p[r] += base * p[r + 1];
      // sources minus targets; g - base is -t on a source: its odd powers change sign
      double e = S.rate[j] != 0 ? std::exp(S.rate[j] * base) : 1.;
      if (s) e = -e;
      double* q = out.q + start[slot[s][j]];
      for (int r = 0; r <= d; ++r) {
        q[r] += e * p[r];
        if (!s) e = -e;
      }
      c += d + 1;
    }
  }
  // The function and its slope at the level t.
  void eval(const double* q, double t, double& f, double& df) const {
    f = df = 0;
    for (int b = 0; b < blocks; ++b) {
      const double* c = q + start[b];
      double p = c[deg[b]], dp = 0;
      for (int r = deg[b] - 1; r >= 0; --r) {
        dp = dp * t + p;
        p = p * t + c[r];
      }
      if (rho[b] != 0) {
        const double e = std::exp(rho[b] * t);
        f += e * p;
        df += e * (dp + rho[b] * p);
      } else {
        f += p;
        df += dp;
      }
    }
  }
  // The zero between lo, where the function is negative, and hi, where it is positive: Newton
  // from t, a bisection whenever it leaves the bracket or stalls.
  double between(const double* q, double lo, double hi, double t) const {
    double f, df, last = hi - lo, step = last;
    eval(q, t, f, df);
    for (int it = 0; it < 200; ++it) {
      if (f == 0) return t;
      if (f < 0)
        lo = t;
      else
        hi = t;
      double u = t - f / df;
      const bool newton = df > 0 && u > lo && u < hi && std::abs(2 * f) <= std::abs(last * df);
      if (!newton) u = lo + 0.5 * (hi - lo);
      last = step;
      step = u - t;
      if (u == t || u <= lo || u >= hi) return u;
      t = u;
      eval(q, t, f, df);
      if (std::abs(step) <= 2e-16 * (std::abs(lo) + std::abs(hi))) return t;
    }
    return t;
  }
  // The zero of a flat law. The function is P - N, the sums of its positive and of its negative
  // terms, and h = log P - log N has the same zero: a line when each part is one exponential,
  // and close to one otherwise, where the function itself bends as its exponentials do. So the
  // zero is sought on h, by Halley's method (Newton's where h bends too much for it). The step
  // taken at a small h leaves an error below the rounding, the cube of h (its square for a step
  // of Newton): the zero is then named without another evaluation, and two or three of them are
  // the usual cost. Not a number: the search is left to the one below.
  double seekFlat(const double* q, double near) const {
    bool up = false, down = false;  // the sign of a term is the one of its sum, at every level
    for (int b = 0; b < blocks; ++b) {
      up = up || q[b] > 0;
      down = down || q[b] < 0;
    }
    if (up != down) return up ? -INF : INF;
    double t = near, last = INF;
    for (int it = 0; it < 40; ++it) {
      double e[K], P = 0, P1 = 0, P2 = 0, N = 0, N1 = 0, N2 = 0;
      exps(t, e);
      for (int b = 0; b < blocks; ++b) {
        const double v = q[b] * e[b], r = rho[b];
        const double p = std::max(v, 0.0), m = std::max(-v, 0.0);
        P += p;
        P1 += r * p;
        P2 += r * r * p;
        N += m;
        N1 += r * m;
        N2 += r * r * m;
      }
      if (!(P > 0) || !(N > 0) || !std::isfinite(P) || !std::isfinite(N)) return NAN;
      const double a = P1 / P, c = N1 / N, h1 = a - c;
      if (!(h1 > 0)) return NAN;
      // log(P / N) by its series in (P - N) / (P + N) near the zero: no logarithm there
      const double r = (P - N) / (P + N), r2 = r * r;
      const double h = std::abs(r) < 0.25
                           ? 2 * r * (1 + r2 * (1. / 3 + r2 * (1. / 5 + r2 * (1. / 7 + r2 * (1. / 9 + r2 / 11)))))
                           : std::log(P / N);
      if (h == 0) return t;
      const double h2 = P2 / P - a * a - (N2 / N - c * c);
      const double turn = 1 - 0.5 * h * h2 / (h1 * h1);  // what Halley makes of the step of Newton
      const bool halley = turn > 0.5 && turn < 2;
      const double step = halley ? -h / (h1 * turn) : -h / h1;
      if (!std::isfinite(step)) return NAN;
      if (std::abs(h) <= (halley ? 2e-6 : 1e-8)) return t + step;
      if (it > 2 && std::abs(step) >= last) return std::abs(h) <= 1e-10 ? t : std::numeric_limits<double>::quiet_NaN();
      last = std::abs(step);
      t += step;
    }
    return NAN;
  }
  // The zero nearest to `near`, on the side where the function, which increases, leads: Newton,
  // until it converges or steps over the zero. Beyond the level where a node of the subtree
  // meets its wall the function is no longer the true one, and may not increase: no zero is
  // named there. An arc under it cancels first, and the sums of this one are then made again.
  double seek(const double* q, double near) const {
    if (flat) {
      const double t = seekFlat(q, near);
      if (t == t) return t;
    }
    double t = near, f, df;
    eval(q, t, f, df);
    if (f == 0) return t;
    if (f != f) return INF;
    const double far = f < 0 ? INF : -INF;
    for (int it = 0; it < 100; ++it) {
      if (!(df > 0)) return far;
      double step = -f / df, u = t + step, g, dg;
      eval(q, u, g, dg);
      for (int k = 0; k < 64 && !std::isfinite(g); ++k) {  // stepped where the exponentials overflow
        step *= 0.5;
        u = t + step;
        eval(q, u, g, dg);
      }
      if (!std::isfinite(g)) return far;
      if (g == 0 || u == t) return u;
      if ((g < 0) != (f < 0)) return f < 0 ? between(q, t, u, u) : between(q, u, t, u);
      if (!(std::abs(g) < std::abs(f))) return std::abs(step) <= 1e-9 * (std::abs(t) + std::abs(u)) ? u : far;
      t = u;
      f = g;
      df = dg;
    }
    return t;
  }
  double zero(const Sums& s, double near) const {
    const double* q = s.q;
    if (form == 1) return q[1] > 0 ? -q[0] / q[1] : (q[0] > 0 ? -INF : INF);
    if (form == 2) {
      // the root where the parabola increases
      if (q[2] == 0) return q[1] > 0 ? -q[0] / q[1] : (q[0] > 0 ? -INF : INF);
      const double disc = q[1] * q[1] - 4 * q[2] * q[0];
      if (!(disc >= 0)) return disc != disc || q[2] < 0 ? INF : -INF;
      const double root = std::sqrt(disc);
      if (q[1] < 0) return (root - q[1]) / (2 * q[2]);
      return q[1] + root > 0 ? -2 * q[0] / (q[1] + root) : 0.;
    }
    if (form == 3) {
      if (q[0] > 0 && q[1] < 0) return (std::log(-q[1]) - std::log(q[0])) / (rho[0] - rho[1]);
      if (q[0] != q[0] || q[1] != q[1]) return INF;
      return q[0] > 0 || (q[0] == 0 && q[1] > 0) ? -INF : INF;
    }
    return seek(q, near);
  }
  // The zero of a subtree, near the level `near` of its block. A node alone cancels at its wall.
  double key(const Sums& s, bool lone, int v, double base, double near) const {
    if (lone) return v < n1 ? base - wall[v] : wall[v] - base;
    return zero(s, near);
  }
  // The zero of a function negative at lo and positive at hi.
  double rest(const Sums& s, double lo, double hi) const {
    if (form) return zero(s, lo);
    double f, df, g, dg;
    eval(s.q, lo, f, df);
    eval(s.q, hi, g, dg);
    if (f < 0 && g > 0) return between(s.q, lo, hi, df > 0 && lo - f / df < hi ? lo - f / df : lo + 0.5 * (hi - lo));
    return seek(s.q, lo);
  }
  // The node is past its wall, where the terms are not its mass any more.
  bool beyond(int v, double pot) const { return pot - wall[v] > 1e-9 * (1 + std::abs(wall[v])); }
  // A node without a wall never lets go of all its mass: it cannot rest alone.
  bool endless(int v) const { return !(wall[v] < INF); }
  // The exponentials of the blocks at the level t.
  void exps(double t, double* e) const {
    if (!chain) {
      for (int b = 0; b < blocks; ++b) e[b] = rho[b] != 0 ? std::exp(rho[b] * t) : 1.;
      return;
    }
    double squared[2][10];
    for (int sign = 0; sign < 2; ++sign) {
      double* z = squared[sign];
      z[0] = unit[sign] != 0 ? std::exp(unit[sign] * t) : 1.;
      for (int j = 1; j <= bits[sign]; ++j) z[j] = z[j - 1] * z[j - 1];
    }
    for (int b = 0; b < blocks; ++b) {
      const double* z = squared[rho[b] > 0];
      double v = 1;
      for (int m = power[b], j = 0; m; ++j, m >>= 1)
        if (m & 1) v *= z[j];
      e[b] = v;
    }
  }
  Shift shift(double d) const {
    Shift g;
    g.d = d;
    exps(d, g.e);
    return g;
  }
  void move(Sums& s, const Shift& g) const {
    for (int b = 0; b < blocks; ++b) {
      double* c = s.q + start[b];
      const int d = deg[b];
      for (int i = 0; i < d; ++i)
        for (int r = d - 1; r >= i; --r) c[r] += g.d * c[r + 1];
      if (rho[b] != 0)
        for (int r = 0; r <= d; ++r) c[r] *= g.e[b];
    }
  }
  double at(const Sums& s, const Shift& g) const {
    double f = 0;
    for (int b = 0; b < blocks; ++b) {
      const double* c = s.q + start[b];
      double p = c[deg[b]];
      for (int r = deg[b] - 1; r >= 0; --r) p = p * g.d + c[r];
      f += g.e[b] * p;
    }
    return f;
  }
  double value(const Sums& s, double t) const { return at(s, shift(t)); }
  // Without walls the function of a subtree increases at every level, and its sign at a level
  // tells on which side of it the zero is, at the cost of no search: a key that the simplex
  // would only compare with a bound and drop is not sought at all.
  bool sieve() const { return open && form == 0; }
  // +1: the zero is below the level of the shift, -1: above, 0: the rounding of the sum hides
  // its sign, and the zero has to be sought.
  int sign(const Sums& s, const Shift& g) const {
    double f = 0, size = 0;
    for (int b = 0; b < blocks; ++b) {
      const double* c = s.q + start[b];
      double p = c[deg[b]];
      for (int r = deg[b] - 1; r >= 0; --r) p = p * g.d + c[r];
      const double v = g.e[b] * p;
      f += v;
      size += std::abs(v);
    }
    return f > 1e-12 * size ? 1 : f < -1e-12 * size ? -1 : 0;
  }
  TermLaw reordered(const int* from, int n, std::vector<double>& store) const {
    const int n2 = n - n1;
    store.resize((std::size_t)n1 * width[0] + (std::size_t)n2 * width[1] + n);
    double* c0 = store.data();
    double* c1 = c0 + (std::size_t)n1 * width[0];
    double* w = c1 + (std::size_t)n2 * width[1];
    DEBLAIS_OMP(parallel for schedule(static))
    for (int k = 0; k < n; ++k) {
      const int u = from[k], s = k >= n1;
      const double* in = side[s].coef + (std::size_t)(s ? u - n1 : u) * width[s];
      double* out = (s ? c1 : c0) + (std::size_t)(s ? k - n1 : k) * width[s];
      for (int r = 0; r < width[s]; ++r) out[r] = in[r];
      w[k] = wall[u];
    }
    TermLaw out = *this;
    out.side[0].coef = c0;
    out.side[1].coef = c1;
    out.wall = w;
    return out;
  }
};

template <class Law>
struct ForestOf {
  using Sums = typename Law::Sums;
  using Shift = typename Law::Shift;
  using Node = NodeOf<Sums>;
  Law law;
  int n1, n2, n;
  std::vector<Node> nd;  // `id` is the block of the node
  // A tree is made of blocks: connected pieces, each with its own level, its own heaps, and
  // sums written for its own level (those of a node cover all that hangs under it, the other
  // blocks included). A pivot moves a whole side of a tree: the nodes of its blocks are left
  // alone, the levels of the blocks alone change.
  // per block
  std::vector<double>
      off;  // level of a block = its offset + the height of its tree: a tree moves as one, no block drifts
  std::vector<double> baseOf;  // copies of the bases and of the blocks of the nodes, for the sweeps
  std::vector<int> idOf;
  std::vector<int> topOf, size, group, freeIds;  // its top node, its number of nodes, its tree
  std::vector<std::vector<Entry>> up, down;      // zeros of the targets (least first), of the sources (largest first)
  std::vector<char> hasHeap, unseen;  // unseen: the block was never searched, a heap may not be worth building
  // A heap holds the zeros nearest to the level only: all those of the targets up to top, all
  // those of the sources down to bot. The arcs of a large tree carry flows far from zero, most
  // of all the ones near the root, whose sums change at every pivot.
  std::vector<double> top, bot;
  // The shifts of the last bounds that a sign was read at (see Law::sieve): a bound serves many
  // keys in a row, and its exponentials are made once.
  typename Law::Shift sieveUp[256], sieveDown[256], probe;
  // per tree
  std::vector<std::vector<int>> blocks;
  std::vector<int> rootOf, freeTrees;
  std::vector<double> height;
  int share = 8, least = 128;  // one zero in `share` is kept, `least` of them at least
  int merge = 256;             // a block of fewer nodes melts into the one it hangs under
  bool sift = true;            // dead entries are sifted out of the heaps (false: the heaps are built again)
  int held = -1;               // block whose nodes `order` lists, if any
  // scratch
  std::vector<int> order, pathA, pathB, pathE, chain, some;
  std::vector<unsigned> seenAt;
  std::vector<char> isUnder;
  unsigned stamp = 0, epoch = 0;
  int small = 48;
  // counters
  std::int64_t pivots = 0, cycles = 0, events = 0, steps = 0, work = 0, pushes = 0, pops = 0, scans = 0, builds = 0;

  int sgn(int u) const { return u < n1 ? -1 : 1; }
  double lev(int s) const { return off[s] + height[group[s]]; }
  double pot(int u) const { return nd[u].base + sgn(u) * lev(nd[u].id); }
  /// The arc (a, b) is in the forest.
  bool linked(int a, int b) const { return nd[a].parent == b || nd[b].parent == a; }
  // The same from the copies of the bases and of the blocks: 12 bytes a node to read instead of 64.
  double potOf(int u) const { return baseOf[u] + sgn(u) * lev(idOf[u]); }
  int tree(int u) const { return group[nd[u].id]; }

  void own(int v, Sums& q) const { law.own(v, nd[v].base, q); }
  // Level of its block at which the function of the subtree of v cancels. It increases: +INF
  // if it stays negative.
  double zeroOf(int v, const Node& x) const { return law.key(x.q, x.cnt == 1, v, x.base, lev(x.id)); }
  // The sums of a node, written for the level of the block `to`.
  struct Lens {
    int from = -1, to = -1;
    Shift g;
  };
  void seen(Lens& l, const Node& x, int to, Sums& q) const {
    if (x.id != l.from || to != l.to) {
      l.from = x.id;
      l.to = to;
      l.g = law.shift(off[x.id] - off[to]);
    }
    q = x.q;
    law.move(q, l.g);
  }
  // Sums carried up a path, written for the block `in`: now for the block `to`.
  void carry(Sums& q, int& in, int to) const {
    if (in == to) return;
    law.move(q, law.shift(off[in] - off[to]));
    in = to;
  }

  void detach(int u) {
    Node& x = nd[u];
    const int p = x.parent;
    if (p < 0) return;
    if (x.prev >= 0)
      nd[x.prev].next = x.next;
    else
      nd[p].first = x.next;
    if (x.next >= 0) nd[x.next].prev = x.prev;
    x.parent = x.next = x.prev = -1;
  }
  void attach(int u, int p) {
    Node& x = nd[u];
    Node& y = nd[p];
    x.parent = p;
    x.prev = -1;
    x.next = y.first;
    if (y.first >= 0) nd[y.first].prev = u;
    y.first = u;
  }
  // v becomes the root of its tree. The sums follow: above the path they are those of the
  // whole tree less those of the node that was below. The top of each block crossed is the
  // node by which the path came in.
  void evert(int v) {
    pathE.clear();
    for (int u = v; u >= 0; u = nd[u].parent) pathE.push_back(u);
    const int k = (int)pathE.size();
    if (k == 1) return;
    const Node whole = nd[pathE[k - 1]];
    Lens above, below;
    Sums t, u;
    for (int i = k - 1; i >= 1; --i) {
      Node& x = nd[pathE[i]];
      const Node& under = nd[pathE[i - 1]];
      x.cnt = whole.cnt - under.cnt;
      if (x.cnt == 1)
        own(pathE[i], x.q);
      else {
        seen(above, whole, x.id, t);
        seen(below, under, x.id, u);
        t -= u;
        x.q = t;
      }
    }
    seen(above, whole, nd[v].id, t);
    nd[v].q = t;
    nd[v].cnt = whole.cnt;
    for (int i = 0; i < k; ++i)
      if (i == 0 || nd[pathE[i - 1]].id != nd[pathE[i]].id) topOf[nd[pathE[i]].id] = pathE[i];
    int last = v, cur = nd[v].parent;
    detach(v);
    while (cur >= 0) {
      const int next = nd[cur].parent;
      detach(cur);
      attach(cur, last);
      last = cur;
      cur = next;
      ++steps;
    }
  }
  // All that hangs under r, r first, whatever the blocks.
  void collectAll(int r) {
    held = -1;
    order.clear();
    order.push_back(r);
    for (std::size_t k = 0; k < order.size(); ++k) {
      if (k + 4 < order.size()) {  // the children of the nodes to come are on their way to the cache
        const int ahead = nd[order[k + 4]].first;
        if (ahead >= 0) __builtin_prefetch(&nd[ahead]);
      }
      for (int v = nd[order[k]].first; v >= 0; v = nd[v].next) order.push_back(v);
    }
    work += (std::int64_t)order.size();
  }
  // The nodes of the block of r that hang under r, r first. false: more than `limit` of them.
  bool collect(int r, std::size_t limit = SIZE_MAX) {
    held = -1;
    const int s = nd[r].id;
    order.clear();
    order.push_back(r);
    for (std::size_t k = 0; k < order.size(); ++k) {
      if (k + 4 < order.size()) {
        const int ahead = nd[order[k + 4]].first;
        if (ahead >= 0) __builtin_prefetch(&nd[ahead]);
      }
      for (int v = nd[order[k]].first; v >= 0; v = nd[v].next)
        if (nd[v].id == s) order.push_back(v);
      if (order.size() > limit) {
        work += (std::int64_t)order.size();
        return false;
      }
    }
    work += (std::int64_t)order.size();
    return true;
  }
  // The nodes of the block s, in `order`: kept from the last walk when it was this block.
  void nodesOf(int s) {
    if (held == s) return;
    collect(topOf[s]);
    held = s;
  }

  int newId() {
    const int t = freeIds.back();
    freeIds.pop_back();
    unseen[t] = 1;
    return t;
  }
  void drop(int t) {
    if (up[t].capacity() > 4096)
      std::vector<Entry>().swap(up[t]);
    else
      up[t].clear();
    if (down[t].capacity() > 4096)
      std::vector<Entry>().swap(down[t]);
    else
      down[t].clear();
    hasHeap[t] = 0;
  }
  void release(int t) {
    drop(t);
    freeIds.push_back(t);
  }
  void push(int v) {
    const Node& x = nd[v];
    if constexpr (Law::sieves)
      if (law.sieve() && x.cnt != 1) {
        // A zero outside the window of its block has no entry: the sign at the bound tells.
        const bool source = v < n1;
        const double bound = source ? bot[x.id] : top[x.id];
        if (std::isfinite(bound)) {
          auto& g = (source ? sieveDown : sieveUp)[x.id & 255];
          if (!(g.d == bound)) g = law.shift(bound);
          if (law.sign(x.q, g) == (source ? 1 : -1)) return;
        }
      }
    const double k = zeroOf(v, x);
    if (k != k) throw Unstable{};  // see build
    if (v < n1) {
      if (k == -INF || k < bot[x.id]) return;
      auto& h = down[x.id];
      h.push_back({k, v, x.ver});
      std::push_heap(h.begin(), h.end(), below);
    } else {
      if (k == INF || k > top[x.id]) return;
      auto& h = up[x.id];
      h.push_back({k, v, x.ver});
      std::push_heap(h.begin(), h.end(), above);
    }
    ++pushes;
  }
  // The sums of v changed.
  void changed(int v) {
    Node& x = nd[v];
    ++x.ver;
    if (x.parent >= 0 && hasHeap[x.id] && x.mark != stamp) push(v);
  }
  // The heaps of the block s, complete up to `high` and down to `low` at least.
  void build(int s, double high, double low) {
    auto& u = up[s];
    auto& d = down[s];
    u.clear();
    d.clear();
    nodesOf(s);
    if constexpr (Law::sieves)
      if (law.sieve() && order.size() >= 1024) {
        sievedBuild(s, high, low);
        return;
      }
    for (const int v : order) {
      const Node& x = nd[v];
      if (x.parent < 0) continue;
      const double key = zeroOf(v, x);
      // Sums that are not numbers (exponentials at both ends of the range) give a zero that is
      // none: it has no place in a heap, and as the bound of a window it never lets a search end.
      if (key != key) throw Unstable{};
      if (v < n1) {
        if (key != -INF) d.push_back({key, v, x.ver});
      } else if (key != INF)
        u.push_back({key, v, x.ver});
    }
    top[s] = INF;
    bot[s] = -INF;
    if (u.size() > (std::size_t)least) {
      const std::size_t k = std::max((std::size_t)least, u.size() / share);
      std::nth_element(u.begin(), u.begin() + k, u.end(), below);
      const double bound = top[s] = std::max(u[k].key, high);
      u.erase(std::partition(u.begin(), u.end(), [bound](const Entry& e) { return e.key <= bound; }), u.end());
    }
    if (d.size() > (std::size_t)least) {
      const std::size_t k = std::max((std::size_t)least, d.size() / share);
      std::nth_element(d.begin(), d.begin() + k, d.end(), above);
      const double bound = bot[s] = std::min(d[k].key, low);
      d.erase(std::partition(d.begin(), d.end(), [bound](const Entry& e) { return e.key >= bound; }), d.end());
    }
    std::make_heap(u.begin(), u.end(), above);
    std::make_heap(d.begin(), d.end(), below);
    hasHeap[s] = 1;
    builds += (std::int64_t)order.size();
  }
  // The same heaps at the cost of fewer zeros: those of one node in eight give the bounds of the
  // windows (wider than those of all the nodes would be, by little), a sign at these bounds
  // tells which of the other nodes are inside, and only these get their zero.
  void sievedBuild(int s, double high, double low) {
    auto& u = up[s];
    auto& d = down[s];
    std::size_t targets = 0, sources = 0;
    const std::size_t count = order.size();
    for (std::size_t i = 0; i < count; ++i) {
      const int v = order[i];
      const Node& x = nd[v];
      if (x.parent < 0) continue;
      ++(v < n1 ? sources : targets);
      if (i % 8) continue;
      const double key = zeroOf(v, x);
      if (key != key) throw Unstable{};  // see build
      if (v < n1) {
        if (key != -INF) d.push_back({key, v, x.ver});
      } else if (key != INF) {
        u.push_back({key, v, x.ver});
      }
    }
    double high_bound = INF, low_bound = -INF;
    if (targets > (std::size_t)least) {
      const std::size_t k = std::max((std::size_t)least, targets / share) / 8;
      if (u.size() > k) {
        std::nth_element(u.begin(), u.begin() + k, u.end(), below);
        high_bound = std::max(u[k].key, high);
      }
    }
    if (sources > (std::size_t)least) {
      const std::size_t k = std::max((std::size_t)least, sources / share) / 8;
      if (d.size() > k) {
        std::nth_element(d.begin(), d.begin() + k, d.end(), above);
        low_bound = std::min(d[k].key, low);
      }
    }
    typename Law::Shift at_high, at_low;
    if (high_bound < INF) at_high = law.shift(high_bound);
    if (low_bound > -INF) at_low = law.shift(low_bound);
    for (std::size_t i = 0; i < count; ++i) {
      if (i % 8 == 0) continue;
      const int v = order[i];
      const Node& x = nd[v];
      if (x.parent < 0) continue;
      if (v < n1) {
        if (low_bound > -INF && x.cnt != 1 && law.sign(x.q, at_low) > 0) continue;
        const double key = zeroOf(v, x);
        if (key != key) throw Unstable{};
        if (key != -INF && key >= low_bound) d.push_back({key, v, x.ver});
      } else {
        if (high_bound < INF && x.cnt != 1 && law.sign(x.q, at_high) < 0) continue;
        const double key = zeroOf(v, x);
        if (key != key) throw Unstable{};
        if (key != INF && key <= high_bound) u.push_back({key, v, x.ver});
      }
    }
    top[s] = high_bound;
    bot[s] = low_bound;
    if (high_bound < INF)
      u.erase(std::partition(u.begin(), u.end(), [high_bound](const Entry& e) { return e.key <= high_bound; }),
              u.end());
    if (low_bound > -INF)
      d.erase(std::partition(d.begin(), d.end(), [low_bound](const Entry& e) { return e.key >= low_bound; }), d.end());
    std::make_heap(u.begin(), u.end(), above);
    std::make_heap(d.begin(), d.end(), below);
    hasHeap[s] = 1;
    builds += (std::int64_t)order.size();
  }
  // Too many dead entries in the heaps of the block s: the live ones stay, and the windows with
  // them (every node inside a window still has its entry). No zero is computed again.
  void compact(int s) {
    for (auto* h : {&up[s], &down[s]}) {
      std::size_t keep = 0;
      for (const Entry& e : *h) {
        const Node& x = nd[e.node];
        if (e.ver == x.ver && x.id == s && x.parent >= 0) (*h)[keep++] = e;
      }
      h->resize(keep);
    }
    std::make_heap(up[s].begin(), up[s].end(), above);
    std::make_heap(down[s].begin(), down[s].end(), below);
  }
  // false: walk the block, it is small, or it was never searched and may melt soon.
  bool ready(int s, double high, double low) {
    if (size[s] <= small) {
      if (hasHeap[s]) drop(s);
      return false;
    }
    if (hasHeap[s]) {
      if (up[s].size() + down[s].size() > (std::size_t)size[s] + 1024) {
        if (sift) compact(s);
        // windows grown too wide for the block: new ones
        if (up[s].size() + down[s].size() > (std::size_t)size[s] / 2 + 512) build(s, high, low);
      }
      return true;
    }
    if (unseen[s]) {
      unseen[s] = 0;
      if (size[s] <= merge) return false;
    }
    build(s, high, low);
    return true;
  }
  // Target of the block, off the path, whose arc cancels first when the block rises. Exact up
  // to the level `limit` of the block: a zero beyond it may be missed.
  void blockUp(int s, double limit, int& node, double& key) {
    node = -1;
    key = INF;
    if (!ready(s, limit, lev(s))) {
      nodesOf(s);
      scans += (std::int64_t)order.size();
      for (const int v : order) {
        const Node& x = nd[v];
        if (v < n1 || x.parent < 0 || x.mark == stamp) continue;
        if constexpr (Law::sieves)
          if (law.sieve() && x.cnt != 1) {  // a zero past the best one, or past the limit, is of no use
            const double bound = std::min(key, limit);
            if (std::isfinite(bound)) {
              if (!(probe.d == bound)) probe = law.shift(bound);
              if (law.sign(x.q, probe) < 0) continue;
            }
          }
        const double z = zeroOf(v, x);
        if (z < key) {
          key = z;
          node = v;
        }
      }
      return;
    }
    for (;;) {
      auto& h = up[s];
      while (!h.empty()) {
        const Entry e = h.front();
        if (e.ver == nd[e.node].ver && nd[e.node].mark != stamp) {
          if (e.key <= top[s] || limit <= top[s]) {
            node = e.node;
            key = e.key;
            return;
          }
          break;
        }
        std::pop_heap(h.begin(), h.end(), above);
        h.pop_back();
        ++pops;
      }
      if (limit <= top[s]) return;
      build(s, limit, lev(s));  // the heap ran dry before the level wanted
    }
  }
  // Source of the block, off the path, whose arc cancels first when the block falls. Exact down to `limit`.
  void blockDown(int s, double limit, int& node, double& key) {
    node = -1;
    key = -INF;
    if (!ready(s, lev(s), limit)) {
      nodesOf(s);
      scans += (std::int64_t)order.size();
      for (const int v : order) {
        const Node& x = nd[v];
        if (v >= n1 || x.parent < 0 || x.mark == stamp) continue;
        if constexpr (Law::sieves)
          if (law.sieve() && x.cnt != 1) {
            const double bound = std::max(key, limit);
            if (std::isfinite(bound)) {
              if (!(probe.d == bound)) probe = law.shift(bound);
              if (law.sign(x.q, probe) > 0) continue;
            }
          }
        const double z = zeroOf(v, x);
        if (z > key) {
          key = z;
          node = v;
        }
      }
      return;
    }
    for (;;) {
      auto& h = down[s];
      while (!h.empty()) {
        const Entry e = h.front();
        if (e.ver == nd[e.node].ver && nd[e.node].mark != stamp) {
          if (e.key >= bot[s] || limit >= bot[s]) {
            node = e.node;
            key = e.key;
            return;
          }
          break;
        }
        std::pop_heap(h.begin(), h.end(), below);
        h.pop_back();
        ++pops;
      }
      if (limit >= bot[s]) return;
      build(s, lev(s), limit);
    }
  }
  // The same over the blocks of the tree k, levels being those of its root block.
  void nextUp(int k, double limit, int& node, double& key) {
    node = -1;
    key = INF;
    const double base = off[nd[rootOf[k]].id];
    for (const int s : blocks[k]) {
      const double shift = base - off[s];
      int v;
      double z;
      blockUp(s, std::min(limit, key) - shift, v, z);
      if (v >= 0 && z + shift < key) {
        key = z + shift;
        node = v;
      }
    }
  }
  void nextDown(int k, double limit, int& node, double& key) {
    node = -1;
    key = -INF;
    const double base = off[nd[rootOf[k]].id];
    for (const int s : blocks[k]) {
      const double shift = base - off[s];
      int v;
      double z;
      blockDown(s, std::max(limit, key) - shift, v, z);
      if (v >= 0 && z + shift > key) {
        key = z + shift;
        node = v;
      }
    }
  }
  void raise(int k, double by) { height[k] += by; }

  // The block s loses the arc above u, already detached: the smaller of its two parts takes
  // a new block. alone: the tree has no other block, the counts tell which part is smaller.
  void split(int s, int u, bool alone) {
    const int fresh = newId();
    off[fresh] = off[s];
    top[fresh] = INF;
    bot[fresh] = -INF;
    bool lower;
    if (alone) {
      lower = 2 * nd[u].cnt <= size[s];
      collect(lower ? u : topOf[s]);
    } else {
      lower = collect(u, (std::size_t)size[s] / 2);
      if (!lower) collect(topOf[s]);
    }
    for (const int v : order) {
      nd[v].id = idOf[v] = fresh;
      ++nd[v].ver;
    }
    size[fresh] = (int)order.size();
    size[s] -= size[fresh];
    if (lower)
      topOf[fresh] = u;
    else {
      topOf[fresh] = topOf[s];
      topOf[s] = u;
    }
    group[fresh] = group[s];
    blocks[group[s]].push_back(fresh);
    held = fresh;
  }
  // The blocks of the tree k that hang under u, the top of its block, make a tree of their own.
  void divide(int k, int u) {
    const int fresh = freeTrees.back();
    freeTrees.pop_back();
    auto& all = blocks[k];
    auto& under = blocks[fresh];
    under.clear();
    ++epoch;
    seenAt[nd[u].id] = epoch;
    isUnder[nd[u].id] = 1;
    std::size_t keep = 0;
    for (std::size_t q = 0; q < all.size(); ++q) {
      const int s = all[q];
      chain.clear();
      bool in = false;
      for (int cur = s;;) {
        if (seenAt[cur] == epoch) {
          in = isUnder[cur];
          break;
        }
        chain.push_back(cur);
        const int above = nd[topOf[cur]].parent;
        if (above < 0) break;
        cur = nd[above].id;
      }
      for (const int b : chain) {
        seenAt[b] = epoch;
        isUnder[b] = in;
      }
      if (in) {
        under.push_back(s);
        group[s] = fresh;
      } else
        all[keep++] = s;
    }
    all.resize(keep);
    rootOf[fresh] = u;
    height[fresh] = height[k];
  }
  // Removes the arc above u: what hangs under u is a tree of its own.
  void cutAt(int u) {
    const int s = nd[u].id, p = nd[u].parent, k = group[s], under = nd[u].cnt;
    Sums q = nd[u].q;
    int in = s;
    detach(u);
    ++nd[u].ver;
    if (nd[p].id == s) split(s, u, blocks[k].size() == 1);
    in = nd[u].id;  // same level as s: the sums of u read the same
    for (int v = p; v >= 0; v = nd[v].parent) {
      Node& x = nd[v];
      carry(q, in, x.id);
      x.cnt -= under;
      if (x.cnt == 1)
        own(v, x.q);
      else
        x.q -= q;
      changed(v);
      ++steps;
    }
    divide(k, u);
  }
  // The block s melts into the one it hangs under: the potentials stay, so the functions are
  // those of the level of that block + the gap between the two.
  void absorb(int s) {
    const int to = nd[nd[topOf[s]].parent].id, k = group[s];
    nodesOf(s);
    const double d = off[s] - off[to];
    const Shift g = law.shift(d);
    const bool heap = hasHeap[to];
    for (const int v : order) {
      Node& x = nd[v];
      x.id = idOf[v] = to;
      x.base += sgn(v) * d;
      baseOf[v] = x.base;
      law.move(x.q, g);
      ++x.ver;
      if (heap && x.mark != stamp) push(v);
    }
    size[to] += size[s];
    auto& all = blocks[k];
    all.erase(std::find(all.begin(), all.end(), s));
    release(s);
    held = -1;
  }
  // The small blocks of the tree k melt, its root block apart.
  void tidy(int k) {
    if (blocks[k].size() < 2) return;
    const int first = nd[rootOf[k]].id;
    some.assign(blocks[k].begin(), blocks[k].end());
    for (const int s : some)
      if (s != first && size[s] <= merge) absorb(s);
  }
  // Both ends in one tree: the arc of the cycle that cancels first leaves.
  void cycle(int a, int b) {
    ++cycles;
    int u = a, v = b, ku = 0, kv = 0, cut = -1, at = -1;
    double first = INF;
    Shift g;
    while (u != v) {
      const bool left = nd[u].cnt < nd[v].cnt;
      int& w = left ? u : v;
      int& k = left ? ku : kv;
      const Node& x = nd[w];
      if (k % 2 == 0) {
        if (x.id != at) {
          at = x.id;
          g = law.shift(lev(at));
        }
        const double q = law.at(x.q, g);
        const double flow = -sgn(w) * q;
        if (flow < first) {
          first = flow;
          cut = w;
        }
      }
      w = x.parent;
      ++k;
      ++steps;
    }
    if (cut < 0) throw Unstable{};  // no flow of the cycle is a number
    cutAt(cut);
  }

  // The arc (a, b) of cost `cost` enters: f_a + g_b > cost.
  void pivot(int a, int b, double cost) {
    ++pivots;
    ++stamp;
    double gap = pot(a) + pot(b) - cost;
    if (tree(a) == tree(b)) cycle(a, b);
    tidy(tree(a));
    tidy(tree(b));
    pathA.clear();
    pathB.clear();
    for (int u = a; u >= 0; u = nd[u].parent) {
      nd[u].mark = stamp;
      pathA.push_back(u);
      ++steps;
    }
    for (int u = b; u >= 0; u = nd[u].parent) {
      nd[u].mark = stamp;
      pathB.push_back(u);
      ++steps;
    }
    for (;;) {
      const int ta = tree(a), tb = tree(b), ra = rootOf[ta], rb = rootOf[tb], sa = nd[ra].id, sb = nd[rb].id;
      const double la = lev(sa), lb = lev(sb);
      int ua, ub;
      double ka, kb;
      // Rest level of the union, B seen from the level of A: between la, where A exports
      // nothing yet, and la + gap, where B imports nothing any more.
      Sums q = nd[rb].q, part;
      law.move(q, law.shift(lb - la - gap));
      q += nd[ra].q;
      const double rest = law.rest(q, la, la + gap);
      const double x = std::min(gap, std::max(0., rest - la)), y = gap - x;
      const double margin = 1e-9 * (std::abs(la) + std::abs(lb) + gap);
      Lens lens;
      nextUp(ta, la + x + margin, ua, ka);
      for (int u = a; nd[u].parent >= 0; u = nd[u].parent)
        if (u < n1) {
          const bool lone = nd[ra].cnt - nd[u].cnt == 1;
          if (lone)
            own(ra, q);
          else {
            seen(lens, nd[u], sa, part);
            q = nd[ra].q;
            q -= part;
          }
          if constexpr (Law::sieves)
            if (law.sieve() && !lone) {  // a zero past the best one, or past the level of rest, is of no use
              const double bound = std::min(ka, la + x + margin);
              if (!(probe.d == bound)) probe = law.shift(bound);
              if (law.sign(q, probe) < 0) continue;
            }
          const double z = law.key(q, lone, ra, nd[ra].base, la);
          if (z < ka) {
            ka = z;
            ua = u;
          }
        }
      const double xa = ua >= 0 ? std::max(0., ka - la) : INF;
      nextDown(tb, lb - y - margin, ub, kb);
      for (int u = b; nd[u].parent >= 0; u = nd[u].parent)
        if (u >= n1) {
          const bool lone = nd[rb].cnt - nd[u].cnt == 1;
          if (lone)
            own(rb, q);
          else {
            seen(lens, nd[u], sb, part);
            q = nd[rb].q;
            q -= part;
          }
          if constexpr (Law::sieves)
            if (law.sieve() && !lone) {
              const double bound = std::max(kb, lb - y - margin);
              if (!(probe.d == bound)) probe = law.shift(bound);
              if (law.sign(q, probe) > 0) continue;
            }
          const double z = law.key(q, lone, rb, nd[rb].base, lb);
          if (z > kb) {
            kb = z;
            ub = u;
          }
        }
      const double yb = ub >= 0 ? std::max(0., lb - kb) : INF;
      const double ea = xa < x ? law.value(nd[ra].q, la + xa) : INF;
      const double eb = yb < y ? -law.value(nd[rb].q, lb - yb) : INF;
      if (ea == INF && eb == INF) {
        raise(ta, x);
        raise(tb, -y);
        break;
      }
      if ((ea <= eb ? ua : ub) < 0) throw Unstable{};  // sums that are not numbers name no arc
      if (ea <= eb) {
        raise(ta, xa);
        gap -= xa;
        cutAt(ua);
      } else {
        raise(tb, -yb);
        gap -= yb;
        cutAt(ub);
      }
      ++events;
    }
    // The smaller tree hangs under the other by the new arc: its blocks stay as they are.
    int lo = b, hi = a;
    if (nd[rootOf[tree(a)]].cnt < nd[rootOf[tree(b)]].cnt) std::swap(lo, hi);
    const int ts = tree(lo), tg = tree(hi);
    const double lift = height[ts] - height[tg];
    for (const int s : blocks[ts]) {
      off[s] += lift;
      group[s] = tg;
      blocks[tg].push_back(s);
    }
    blocks[ts].clear();
    freeTrees.push_back(ts);
    evert(lo);
    attach(lo, hi);
    Sums add = nd[lo].q;
    int in = nd[lo].id;
    const int count = nd[lo].cnt;
    for (int v = hi; v >= 0; v = nd[v].parent) {
      Node& x = nd[v];
      carry(add, in, x.id);
      x.q += add;
      x.cnt += count;
      ++steps;
    }
    if (size[nd[lo].id] <= merge) absorb(nd[lo].id);
    for (const auto* path : {&pathA, &pathB})
      for (int v : *path) {
        Node& x = nd[v];
        ++x.ver;
        if (x.parent >= 0 && hasHeap[x.id]) push(v);
      }
  }

  void init(const Law& law_, int n1_, int n2_, const int* parent_, const double* pot_) {
    law = law_;
    n1 = n1_;
    n2 = n2_;
    n = n1 + n2;
    Node blank{};
    blank.parent = blank.first = blank.next = blank.prev = blank.id = -1;
    blank.cnt = 1;
    nd.assign(n, blank);
    baseOf.assign(pot_, pot_ + n);
    idOf.assign(n, -1);
    for (int u = 0; u < n; ++u) nd[u].base = pot_[u];
    off.assign(n, 0);
    height.assign(n, 0);
    rootOf.assign(n, -1);
    up.resize(n);
    down.resize(n);
    hasHeap.assign(n, 0);
    unseen.assign(n, 1);
    top.assign(n, INF);
    bot.assign(n, -INF);
    if constexpr (Law::sieves) {
      probe.d = NAN;
      for (auto& g : sieveUp) g.d = NAN;
      for (auto& g : sieveDown) g.d = NAN;
    }
    topOf.assign(n, -1);
    size.assign(n, 0);
    group.assign(n, -1);
    blocks.resize(n);
    seenAt.assign(n, 0);
    isUnder.assign(n, 0);
    for (int u = 0; u < n; ++u)
      if (parent_[u] >= 0) attach(u, parent_[u]);
    // One block and one tree per root: `refresh`, which always comes next, labels the other
    // nodes and computes the sums.
    freeIds.clear();
    freeTrees.clear();
    int trees = 0;
    for (int u = 0; u < n; ++u)
      if (nd[u].parent < 0) {
        nd[u].id = idOf[u] = trees;
        rootOf[trees] = topOf[trees] = u;
        group[trees] = trees;
        blocks[trees].push_back(trees);
        ++trees;
      }
    for (int t = n - 1; t >= trees; --t) {
      freeIds.push_back(t);
      freeTrees.push_back(t);
    }
  }
  // Makes a basis of any forest: the arcs of negative flow are cut, the pieces
  // find their rest, until no flow is negative. A node loses one arc per round
  // at most, so that no piece is left with one side only, leaves apart: a leaf of negative flow
  // asks for a negative mass (L2 only), it is cut whatever else its parent loses, and rests alone
  // at zero mass. (One arc per round there too: a node holding thousands of such leaves, as the
  // balanced plans do around what the unbalanced one destroys, took as many rounds, each one
  // a walk of the whole forest.)
  void repair(const Cost& cost, int& rounds, std::int64_t& removed) {
    const double scale = law.scale(n);
    std::vector<int> cut, arcs;
    std::vector<char> picked;
    // The rounding of the flow of an arc is that of the sum of its subtree: of the values of its
    // nodes, not of the largest mass of the problem. A light subtree beside a node a million times
    // heavier kept a flow of -8e-7 out of 0.03, which a light fixed node then went without.
    std::vector<double> weight(n);
    bool fine = false;
    // A node that holds mass at every potential (under walls, one that has none; under L2, a
    // fixed one) keeps its last arc whatever the nodes around it do: alone it would rest nowhere,
    // and no arc to it would ever look worth entering (a fixed target of mass 91,074 whose
    // leaves all asked for negative masses was left alone, and the plan shipped it nothing).
    // The arc from u to its parent may go if it is the last of neither.
    const auto may = [&](int u) {
      const int p = nd[u].parent;
      if ((law.endless(u) && arcs[u] == 1) || (law.endless(p) && arcs[p] == 1)) return false;
      --arcs[u];
      --arcs[p];
      return true;
    };
    for (rounds = 0;; ++rounds) {
      refresh(cost);
      ++stamp;
      cut.clear();
      arcs.assign(n, 0);
      for (int u = 0; u < n; ++u)
        if (nd[u].parent >= 0) {
          ++arcs[u];
          ++arcs[nd[u].parent];
        }
      if (Law::walls) {
        // A node past its wall holds nothing, whatever its terms say: it leaves its tree, and
        // will rest alone at its wall.
        picked.assign(n, 0);
        for (int u = 0; u < n; ++u) {
          if ((nd[u].parent < 0 && nd[u].first < 0) || !law.beyond(u, pot(u))) continue;
          if (nd[u].parent >= 0 && !picked[u] && may(u)) {
            picked[u] = 1;
            cut.push_back(u);
          }
          for (int v = nd[u].first; v >= 0; v = nd[v].next)
            if (!picked[v] && may(v)) {
              picked[v] = 1;
              cut.push_back(v);
            }
        }
      }
      // The weights cost an evaluation of the law at each node: they are read once the flows are
      // all clear to the rounding of the largest mass, and in the rounds that this starts.
      const auto weigh = [&] {
        for (int r = 0; r < n; ++r) {
          if (nd[r].parent >= 0) continue;
          collectAll(r);
          for (const int v : order) {
            Sums q;
            own(v, q);
            weight[v] = std::abs(law.value(q, lev(nd[v].id)));
          }
          for (std::size_t k = order.size(); k-- > 1;) weight[nd[order[k]].parent] += weight[order[k]];
        }
      };
      const auto scan = [&] {
        for (int u = 0; u < n; ++u) {
          const int p = nd[u].parent;
          if (p < 0 || (Law::walls && picked[u])) continue;
          const bool leaf = nd[u].first < 0;
          if (!leaf && (nd[u].mark == stamp || nd[p].mark == stamp)) continue;
          const double allowed = fine ? std::min(scale, weight[u]) : scale;
          if (-sgn(u) * law.value(nd[u].q, lev(nd[u].id)) < -1e-12 * allowed) {
            if (!may(u)) continue;
            if (!leaf) nd[u].mark = nd[p].mark = stamp;
            cut.push_back(u);
          }
        }
      };
      if (fine) weigh();
      scan();
      if (cut.empty() && !fine) {
        fine = true;
        weigh();
        scan();
      }
      if (cut.empty()) return;
      // Each piece cut off gets a block and a tree of its own, at the potential of its top:
      // read first, while the blocks they leave still give the levels. `refresh` does the rest.
      for (int u : cut) nd[u].base = baseOf[u] = pot(u);
      for (int u : cut) {
        detach(u);
        const int s = newId(), k = freeTrees.back();
        freeTrees.pop_back();
        nd[u].id = idOf[u] = s;
        off[s] = height[k] = 0;
        group[s] = k;
        blocks[k].assign(1, s);
        rootOf[k] = topOf[s] = u;
      }
      removed += (std::int64_t)cut.size();
    }
  }
  // Potentials from the arcs of the forest, sums from scratch, trees at rest, one block per tree.
  void refresh(const Cost& cost) {
    for (int t = 0; t < n; ++t)
      if (hasHeap[t]) drop(t);
    for (int r = 0; r < n; ++r) {
      if (nd[r].parent >= 0) continue;
      const int s = nd[r].id, k = group[s];
      nd[r].base = baseOf[r] = pot(r);
      for (const int other : blocks[k])
        if (other != s) freeIds.push_back(other);
      blocks[k].assign(1, s);
      rootOf[k] = topOf[s] = r;
      off[s] = height[k] = 0;
      collectAll(r);
      size[s] = (int)order.size();
      for (std::size_t q = 1; q < order.size(); ++q) {
        const int v = order[q], p = nd[v].parent;
        nd[v].base = baseOf[v] = (v < n1 ? cost(v, p - n1) : cost(p, v - n1)) - nd[p].base;
      }
      for (int v : order) {
        nd[v].id = idOf[v] = s;
        own(v, nd[v].q);
        nd[v].cnt = 1;
        ++nd[v].ver;
      }
      for (std::size_t q = order.size(); q-- > 1;) {
        const Node& x = nd[order[q]];
        Node& y = nd[x.parent];
        y.q += x.q;
        y.cnt += x.cnt;
      }
      const double rest = zeroOf(r, nd[r]);
      if (std::isfinite(rest)) height[k] = rest;
    }
  }
};

using Forest = ForestOf<PairLaw>;

struct Candidate {
  int i, j;
  double c;
};

struct Pool {
  int cap;
  std::vector<int> j, size;
  std::vector<double> c;
};

// Boxes over a cloud, halved along their widest side down to `leaf` points.
// The points of a box are consecutive slots. With the potentials of the points
// loaded, a box knows its largest one: no point of the box can do better than
// f + top - dist(x, box)^p against a source x of potential f.
//
// Where the plan has a mean step d (clouds apart), g falls like -2 d.y across the targets and the
// largest g of a box is far above the g of its points near x: nothing is pruned. But
//     f + g - |x - y|^2 = (f - 2 d.x + |d|^2) + (g + 2 d.y) - |x - d - y|^2,
// so a box may as well know its largest g + 2 d.y and be reached from x - d. The identity holds
// whatever d: a poor d costs time, never an arc. The values themselves are computed as before.
//
// The step d for which g + 2 d.y is flattest over the targets, in the sense of least squares.
inline void flattest(const double* y, const double* g, int n, int dim, double* d) {
  for (int k = 0; k < dim; ++k) d[k] = 0;
  if (n < 2 || dim > 3) return;
  double centre[3] = {0, 0, 0}, mean = 0, a[3][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  for (int j = 0; j < n; ++j) {
    mean += g[j];
    for (int k = 0; k < dim; ++k) centre[k] += y[(std::size_t)j * dim + k];
  }
  mean /= n;
  for (int k = 0; k < dim; ++k) centre[k] /= n;
  for (int j = 0; j < n; ++j) {
    double dy[3];
    for (int k = 0; k < dim; ++k) dy[k] = y[(std::size_t)j * dim + k] - centre[k];
    for (int k = 0; k < dim; ++k) {
      for (int l = 0; l < dim; ++l) a[k][l] += dy[k] * dy[l];
      a[k][3] += dy[k] * (g[j] - mean);
    }
  }
  double trace = 0;
  for (int k = 0; k < dim; ++k) trace += a[k][k];
  for (int col = 0; col < dim; ++col) {
    int best = col;
    for (int r = col + 1; r < dim; ++r)
      if (std::abs(a[r][col]) > std::abs(a[best][col])) best = r;
    if (!(std::abs(a[best][col]) > 1e-9 * trace)) return;  // a flat cloud, or numbers that are not: no step
    std::swap(a[col], a[best]);
    for (int r = 0; r < dim; ++r) {
      if (r == col) continue;
      const double ratio = a[r][col] / a[col][col];
      for (int l = col; l < 4; ++l) a[r][l] -= ratio * a[col][l];
    }
  }
  double step[3];
  for (int k = 0; k < dim; ++k) {
    step[k] = -a[k][3] / a[k][k] / 2;
    if (!(std::abs(step[k]) < INF)) return;
  }
  for (int k = 0; k < dim; ++k) d[k] = step[k];
}

struct Boxes {
  int dim = 0, n = 0, leaf = 32;
  std::vector<int> perm;               // slot -> point
  std::vector<std::vector<double>> y;  // coordinate k of the slots
  std::vector<int> lo, hi, kid;        // slots [lo, hi) of a box; its two boxes are kid and kid + 1, -1 for a leaf
  std::vector<double> corner;          // 2 dim per box: lower corner, upper corner
  std::vector<double> top, g;          // largest g + 2 d.y of a box, potential g of a slot
  std::vector<double> tilt, lift;      // per box: its step d (3 numbers), and what its bound is raised by
  std::vector<double> at;              // the points of the slots, dim numbers each: for a formula only

  // The boxes are numbered breadth first, the two halves of a box side by side and after it:
  // the numbering depends on the number of points alone and comes first. The halving itself
  // then goes by tasks, each on its own stretch of the permutation.
  void number(int n_, int dim_) {
    n = n_;
    dim = dim_;
    perm.resize(n);
    for (int j = 0; j < n; ++j) perm[j] = j;
    lo.assign(1, 0);
    hi.assign(1, n);
    kid.assign(1, -1);
    for (std::size_t b = 0; b < lo.size(); ++b) {
      if (hi[b] - lo[b] <= leaf) continue;
      const int l = lo[b], h = hi[b], mid = (l + h) / 2;
      kid[b] = (int)lo.size();
      lo.push_back(l);
      hi.push_back(mid);
      kid.push_back(-1);
      lo.push_back(mid);
      hi.push_back(h);
      kid.push_back(-1);
    }
    corner.resize(2 * (std::size_t)dim * lo.size());
  }
  // To be called inside a parallel region, by one thread.
  void halve(const double* pts, int b) {
    double* low = corner.data() + 2 * (std::size_t)dim * b;
    double* high = low + dim;
    for (int k = 0; k < dim; ++k) {
      low[k] = INF;
      high[k] = -INF;
    }
    for (int s = lo[b]; s < hi[b]; ++s)
      for (int k = 0; k < dim; ++k) {
        const double v = pts[(std::size_t)perm[s] * dim + k];
        low[k] = std::min(low[k], v);
        high[k] = std::max(high[k], v);
      }
    if (kid[b] < 0) return;
    int wide = 0;
    for (int k = 1; k < dim; ++k)
      if (high[k] - low[k] > high[wide] - low[wide]) wide = k;
    const int mid = hi[kid[b]];
    std::nth_element(perm.begin() + lo[b], perm.begin() + mid, perm.begin() + hi[b],
                     [&](int p, int q) { return pts[(std::size_t)p * dim + wide] < pts[(std::size_t)q * dim + wide]; });
    const int left = kid[b];
    // A task of its own for a large half only.
    DEBLAIS_OMP(task if (hi[b] - lo[b] > 32768))
    halve(pts, left);
    halve(pts, left + 1);
  }
  // The coordinates of the slots, for the searches: not needed when the order alone is wanted.
  void settle(const double* pts) {
    y.assign(dim, std::vector<double>(n));
    DEBLAIS_OMP(parallel for schedule(static))
    for (int s = 0; s < n; ++s)
      for (int k = 0; k < dim; ++k) y[k][s] = pts[(std::size_t)perm[s] * dim + k];
    g.assign(n, 0);
    top.assign(lo.size(), 0);
    tilt.assign(3 * lo.size(), 0);
    lift.assign(lo.size(), 0);
  }
  /// The points of the slots one after the other, as a formula reads them.
  void interleave(const double* pts) {
    at.resize((std::size_t)n * dim);
    DEBLAIS_OMP(parallel for schedule(static))
    for (int s = 0; s < n; ++s)
      for (int k = 0; k < dim; ++k) at[(std::size_t)s * dim + k] = pts[(std::size_t)perm[s] * dim + k];
  }
  void build(const double* pts, int n_, int dim_) {
    number(n_, dim_);
    DEBLAIS_OMP(parallel)
    DEBLAIS_OMP(single)
    halve(pts, 0);
    settle(pts);
  }
  // Each box has a step d of its own (see `flattest`): the slope of g over its own points, by
  // least squares, so that what is left of g + 2 d.y in a box is the curvature of g alone, which
  // falls like the square of the width of the box where a slope falls like the width. `tilting`:
  // 0 for no step, 1 for the step of the whole cloud in every box, 2 for one step per box.
  // `largest`: the largest potential of either side, `reach`: the largest coordinate; the bound
  // of a box is raised by |d|^2 and by far more than the rounding of the shifted numbers.
  void load(const double* potential, int tilting = 0, double largest = 0, double reach = 0) {
    const std::size_t count = lo.size();
    DEBLAIS_OMP(parallel for schedule(static))
    for (int s = 0; s < n; ++s) g[s] = potential[perm[s]];
    tilt.assign(3 * count, 0);
    lift.assign(count, 0);
    if (tilting > 0 && dim <= 3 && n >= 2) {
      // Moments about the middle of the cloud, of the leaves then of their unions:
      // number, sums of y, of g, of y y', of y g.
      const int width = 17;
      std::vector<double> moment(width * count, 0);
      double centre[3] = {0, 0, 0};
      for (int k = 0; k < dim; ++k) centre[k] = (corner[k] + corner[dim + k]) / 2;
      DEBLAIS_OMP(parallel for schedule(dynamic, 64))
      for (std::size_t b = 0; b < count; ++b) {
        if (kid[b] >= 0) continue;
        double* m = moment.data() + width * b;
        for (int s = lo[b]; s < hi[b]; ++s) {
          double z[3] = {0, 0, 0};
          for (int k = 0; k < dim; ++k) z[k] = y[k][s] - centre[k];
          m[0] += 1;
          m[4] += g[s];
          for (int k = 0; k < 3; ++k) {
            m[1 + k] += z[k];
            m[14 + k] += z[k] * g[s];
            for (int l = 0; l < 3; ++l) m[5 + 3 * k + l] += z[k] * z[l];
          }
        }
      }
      for (std::size_t b = count; b-- > 0;) {
        double* m = moment.data() + width * b;
        if (kid[b] >= 0)
          for (int t = 0; t < width; ++t)
            m[t] = moment[width * (std::size_t)kid[b] + t] + moment[width * (std::size_t)(kid[b] + 1) + t];
        if (tilting == 1 && b > 0) continue;
        if (m[0] < 2 * (dim + 1)) continue;
        double a[3][4], trace = 0;
        for (int k = 0; k < dim; ++k) {
          for (int l = 0; l < dim; ++l) a[k][l] = m[5 + 3 * k + l] - m[1 + k] * m[1 + l] / m[0];
          a[k][3] = m[14 + k] - m[1 + k] * m[4] / m[0];
          trace += a[k][k];
        }
        bool sound = true;
        for (int col = 0; col < dim && sound; ++col) {
          int best = col;
          for (int r = col + 1; r < dim; ++r)
            if (std::abs(a[r][col]) > std::abs(a[best][col])) best = r;
          if (!(std::abs(a[best][col]) > 1e-9 * trace)) {
            sound = false;
            break;
          }
          std::swap(a[col], a[best]);
          for (int r = 0; r < dim; ++r) {
            if (r == col) continue;
            const double ratio = a[r][col] / a[col][col];
            for (int l = col; l < 4; ++l) a[r][l] -= ratio * a[col][l];
          }
        }
        double step[3] = {0, 0, 0}, d2 = 0;
        for (int k = 0; k < dim && sound; ++k) {
          step[k] = -a[k][3] / a[k][k] / 2;
          d2 += step[k] * step[k];
        }
        const double raised =
            d2 + 1e-13 * (2 * largest + d2 + 8 * dim * std::sqrt(d2) * reach + 4 * dim * reach * reach);
        if (!sound || !(d2 > 0) || !(raised < INF)) continue;
        for (int k = 0; k < dim; ++k) tilt[3 * b + k] = step[k];
        lift[b] = raised;
      }
      if (tilting == 1)
        for (std::size_t b = 1; b < count; ++b) {
          for (int k = 0; k < 3; ++k) tilt[3 * b + k] = tilt[k];
          lift[b] = lift[0];
        }
    }
    DEBLAIS_OMP(parallel for schedule(dynamic, 16))
    for (std::size_t b = 0; b < count; ++b) {
      const double* d = tilt.data() + 3 * b;
      double best = -INF;
      if (dim == 2) {
        const double *y0 = y[0].data(), *y1 = y[1].data();
        for (int s = lo[b]; s < hi[b]; ++s) best = std::max(best, g[s] + 2 * (d[0] * y0[s] + d[1] * y1[s]));
      } else {
        for (int s = lo[b]; s < hi[b]; ++s) {
          double along = 0;
          for (int k = 0; k < dim && k < 3; ++k) along += d[k] * y[k][s];
          best = std::max(best, g[s] + 2 * along);
        }
      }
      top[b] = best;
    }
  }
  // What no point of the box b can exceed against the source x of potential f, less the cost:
  // f - 2 d.x + |d|^2 + top, and the squared distance of x - d to the box. The distance is never
  // more than to a point of the box, rounding included, the sum being taken in the order of the
  // coordinates. No step: the numbers of always, to the bit.
  void reached(const double* x, double f, int b, double& head, double& d2) const {
    const double* low = corner.data() + 2 * (std::size_t)dim * b;
    const double* high = low + dim;
    const double* d = tilt.data() + 3 * (std::size_t)b;
    head = f + lift[b];
    d2 = 0;
    for (int k = 0; k < dim; ++k) {
      const double step = k < 3 ? d[k] : 0, xk = x[k] - step;
      head -= 2 * step * x[k];
      const double e = std::max(0., std::max(low[k] - xk, xk - high[k]));
      d2 += e * e;
    }
    head += top[b];
  }
  // Squared distance of x to the box b: never more than to a point of the box,
  // rounding included, the sum being taken in the order of the coordinates.
  double dist2(const double* x, int b) const {
    const double* low = corner.data() + 2 * (std::size_t)dim * b;
    const double* high = low + dim;
    double d2 = 0;
    for (int k = 0; k < dim; ++k) {
      const double d = std::max(0., std::max(low[k] - x[k], x[k] - high[k]));
      d2 += d * d;
    }
    return d2;
  }
};

// The `width` best values seen, and the arcs that give them.
struct Best {
  int width, filled = 0, weakest = 0;
  double* v;
  int* j;
  double floor, top = -INF;  // only a value above the floor is of interest
  bool all = false;          // keeps all that is above the floor, whatever the values, and stops once full
  Best(int width_, double* v_, int* j_, double floor_) : width(width_), v(v_), j(j_), floor(floor_) {}
  void offer(double value, int target) {
    top = std::max(top, value);
    if (filled < width) {
      v[filled] = value;
      j[filled] = target;
      if (++filled < width) return;
      if (all) {
        floor = INF;
        return;
      }
    } else {
      v[weakest] = value;
      j[weakest] = target;
    }
    weakest = 0;
    for (int k = 1; k < width; ++k)
      if (v[k] < v[weakest]) weakest = k;
    floor = std::max(floor, v[weakest]);
  }
};

// The best values f + g - c(x, y) of the point x of potential f, among the points y of the
// boxes, under a formula (`interleave` called): each box is bounded by the cost to its point
// nearest to x. `target`: x is a target and the boxes hold sources. Without a box: nothing offered.
inline void searchFormula(const Boxes& t, const Formula& c, bool target, const double* x, double f, Best& best,
                          std::vector<std::pair<double, int>>& stack, std::int64_t& priced) {
  if (t.n == 0) return;
  thread_local std::vector<double> room;
  room.resize(t.dim);
  const auto bound = [&](int b) {
    const double* low = t.corner.data() + 2 * (std::size_t)t.dim * b;
    return f + t.top[b] - c.least(x, low, low + t.dim, target, room.data());
  };
  double value[64];
  stack.clear();
  stack.push_back({bound(0), 0});
  while (!stack.empty()) {
    const auto [limit, b] = stack.back();
    stack.pop_back();
    if (limit <= best.floor) continue;
    if (t.kid[b] < 0) {
      const int lo = t.lo[b], count = t.hi[b] - lo;
      const double* pts = t.at.data() + (std::size_t)lo * t.dim;
      if (target)
        for (int s = 0; s < count; ++s) c.kernel(pts + (std::size_t)s * t.dim, x, 1, value + s);
      else
        c.kernel(x, pts, count, value);
      const double* g = t.g.data() + lo;
      for (int s = 0; s < count; ++s) value[s] = (f + g[s]) - value[s];
      for (int s = 0; s < count; ++s)
        if (value[s] > best.floor) best.offer(value[s], t.perm[lo + s]);
      priced += count;
      continue;
    }
    const int l = t.kid[b], r = l + 1;
    const double bl = bound(l), br = bound(r);
    if (bl >= br) {
      stack.push_back({br, r});
      stack.push_back({bl, l});
    } else {
      stack.push_back({bl, l});
      stack.push_back({br, r});
    }
  }
}

// Best arcs of the source x of potential f, among the targets of the boxes.
inline void search(const Boxes& t, const double* x, double f, double p, Best& best,
                   std::vector<std::pair<double, int>>& stack, std::int64_t& priced, const Formula* formula = nullptr) {
  if (formula) {
    searchFormula(t, *formula, false, x, f, best, stack, priced);
    return;
  }
  const auto bound = [&](int b) {
    double head, d2;
    t.reached(x, f, b, head, d2);
    return head - power(d2, p);
  };
  double value[64];
  stack.clear();
  stack.push_back({bound(0), 0});
  while (!stack.empty()) {
    const auto [limit, b] = stack.back();
    stack.pop_back();
    if (limit <= best.floor) continue;
    if (t.kid[b] < 0) {
      const int lo = t.lo[b], count = t.hi[b] - lo;
      for (int s = 0; s < count; ++s) value[s] = 0;
      for (int k = 0; k < t.dim; ++k) {
        const double xk = x[k];
        const double* yk = t.y[k].data() + lo;
        for (int s = 0; s < count; ++s) value[s] += (xk - yk[s]) * (xk - yk[s]);
      }
      const double* g = t.g.data() + lo;
      if (p == 2)
        for (int s = 0; s < count; ++s) value[s] = (f + g[s]) - value[s];
      else if (p == 1)
        for (int s = 0; s < count; ++s) value[s] = (f + g[s]) - std::sqrt(value[s]);
      else
        for (int s = 0; s < count; ++s) value[s] = (f + g[s]) - std::pow(value[s], p / 2);
      for (int s = 0; s < count; ++s)
        if (value[s] > best.floor) best.offer(value[s], t.perm[lo + s]);
      priced += count;
      continue;
    }
    const int l = t.kid[b], r = l + 1;
    const double bl = bound(l), br = bound(r);
    if (bl >= br) {
      stack.push_back({br, r});
      stack.push_back({bl, l});
    } else {
      stack.push_back({bl, l});
      stack.push_back({br, r});
    }
  }
}

// Solves from the forest `parent` and the potentials `pot`, both overwritten.
// A full pass prices the arcs and feeds a pool of at most `cap` arcs per
// source: the `per_row` best arcs of the source among those violated or within
// `slack` mean violations of it (the mean of the pass before). Between two
// clouds the pass descends boxes over the targets and leaves out those that
// hold no such arc. The pivots run on the pool, by blocks of `block` sources,
// until it holds no arc violated by more than `theta` times the worst
// violation of the pass, tol / 2 at least.
// Returns the number of full passes, negative if max_passes was reached.
// With `mend`, the forest given may carry negative flows: it is repaired first.
struct Report {
  double violation = 0;                     // largest f_i + g_j - C_ij of the last full pass
  int passes = 0, largest = 0, rounds = 0;  // full passes, nodes of the largest tree, rounds of the repair
  std::int64_t pivots = 0, cycles = 0, events = 0, steps = 0, work = 0, pushes = 0, pops = 0, scans = 0, builds = 0;
  std::int64_t pool = 0, cut = 0, sweeps = 0, priced = 0, scanned = 0, listed = 0;  // cut: arcs removed by the repair
  double seconds_setup = 0, seconds_pass = 0, seconds_pool = 0, seconds_refresh = 0, seconds_sweep = 0;
  // Asked once the forest given is mended, with the potential of each node in the order given:
  // false gives that forest up, and the solve returns at once with given_up.
  std::function<bool(const std::function<double(int)>&)> keep;
  bool given_up = false;
};
template <class Law>
int solveOrdered(const Law& law, int n1, int n2, const Given* dense, const double* x, const double* y, int dim,
                 double p, int* parent, double* pot, int per_row, int cap, int block, double slack, double theta,
                 double fade, double asked, int max_passes, int mend, Report& report, Boxes* given = nullptr) {
  const double began = now();
  // The tolerance asked for is on the scale of the costs. The potentials can be far larger (a
  // heavy penalty between unequal masses): their sums are then rounded beyond it, and pivots on
  // that rounding never end. The tolerance follows the potentials from there on.
  double tol = asked;
  Cost cost;
  cost.n1 = n1;
  cost.n2 = n2;
  cost.dim = dim;
  // A formula of the points is priced by boxes, as two clouds are.
  const Formula* formula = dense ? dense->formula : nullptr;
  if (formula) dense = nullptr;
  cost.dense = dense;
  cost.formula = formula;
  cost.points = y;
  cost.x = x;
  cost.p = p;
  Boxes boxes;
  std::vector<int> rows(n1);
  for (int i = 0; i < n1; ++i) rows[i] = i;
  if (!dense) {
    cost.y.assign(dim, std::vector<double>(n2));
    for (int j = 0; j < n2; ++j)
      for (int k = 0; k < dim; ++k) cost.y[k][j] = y[(std::size_t)j * dim + k];
    // The caller gives the points in the order of their boxes: the sources are priced in
    // their order, neighbours descending the same boxes, and the boxes of the targets are its own.
    if (given)
      boxes = std::move(*given);
    else
      boxes.build(y, n2, dim);
    if (formula) boxes.interleave(y);
  }
  ForestOf<Law> f;
  f.init(law, n1, n2, parent, pot);
  Pool pool;
  per_row = std::max(1, std::min(per_row, n2));
  block = std::max(1, block);
  cap = std::max(cap, per_row);
  pool.cap = cap;
  pool.j.assign((std::size_t)n1 * cap, -1);
  pool.c.assign((std::size_t)n1 * cap, 0);
  pool.size.assign(n1, 0);
  std::vector<double> absolute(n1 + n2), current(n1 + n2);
  double worst = INF, t_full = 0, t_pool = 0, t_refresh = 0, margin = INF, t_sweep = 0;
  std::int64_t priced = 0, scanned = 0, listed = 0, sweeps = 0, arcs_in_pool = 0;
  std::vector<Candidate> list, watch;
  const int tilting = 2;  // the boxes follow the slope of the potentials, as a plane then as a paraboloid
  double reach = 0;       // largest coordinate
  if (!dense) {
    for (std::size_t t = 0; t < (std::size_t)n1 * dim; ++t) reach = std::max(reach, std::abs(x[t]));
    for (std::size_t t = 0; t < (std::size_t)n2 * dim; ++t) reach = std::max(reach, std::abs(y[t]));
  }
  const int watching = 2;  // looks at the watch between two sweeps, at most
  std::int64_t looks = 0;
  std::vector<std::vector<Candidate>> found(omp_get_max_threads());
  // Wide rows. A source that serves thousands of targets (the plans that destroy most of the
  // mass are stars) has as many arcs a hair under zero: those to the targets of the star next
  // to it. Its row of the pool holds `cap` of them: each pass would swap a handful, which
  // moves its whole star by the violation removed and leaves as much to its neighbour, a pass
  // later. Once few rows are violated, a source with many arcs in the tree keeps here all its
  // arcs within the worst violation of zero: the size of the moves that the pivots can make.
  struct Wide {
    std::vector<int> row, j;
    std::vector<std::size_t> first;
    std::vector<double> c;
    void clear() {
      row.clear();
      j.clear();
      first.clear();
      c.clear();
    }
  };
  std::vector<Wide> wide(omp_get_max_threads());
  const int widening = 1;
  const int wide_width = 1 << 17;
  const int hub = 16;  // arcs of the tree at a source for it to be a star
  bool tailing = false;
  std::vector<char> isStar(widening > 0 ? n1 : 0, 0);
  double wide_margin = 0;
  std::int64_t wide_rows = 0, wide_arcs = 0;
  // One sweep of the pool: lists its arcs violated by more than `bar`, returns the worst violation.
  auto sweep = [&](double bar) {
    const double s0 = now();
    double top = -INF;
    for (auto& part : found) part.clear();  // all of them: the team may be smaller than last time
    DEBLAIS_OMP(parallel reduction(max : top))
    {
      // small shares handed out on demand: a thread held up by another job of the machine delays one share only
      DEBLAIS_OMP(for schedule(dynamic, 4096))
      for (int u = 0; u < n1 + n2; ++u) current[u] = f.potOf(u);
      const double* gj = current.data() + n1;
      std::vector<Candidate>& mine = found[omp_get_thread_num()];
      DEBLAIS_OMP(for schedule(dynamic, 512))
      for (int r = 0; r < n1; ++r) {
        const int i = rows[r];
        const double fi = current[i];
        const int* pj = pool.j.data() + (std::size_t)i * cap;
        const double* pc = pool.c.data() + (std::size_t)i * cap;
        for (int k = 0; k < pool.size[i]; ++k) {
          const double value = fi + gj[pj[k]] - pc[k];
          if (value > bar) {
            mine.push_back({i, pj[k], pc[k]});
            top = std::max(top, value);
          }
        }
      }
      DEBLAIS_OMP(for schedule(dynamic, 1))
      for (int part = 0; part < (int)wide.size(); ++part) {
        const Wide& w = wide[part];
        for (std::size_t r = 0; r < w.row.size(); ++r) {
          const int i = w.row[r];
          const double fi = current[i];
          const std::size_t end = r + 1 < w.row.size() ? w.first[r + 1] : w.j.size();
          for (std::size_t k = w.first[r]; k < end; ++k) {
            const double value = fi + gj[w.j[k]] - w.c[k];
            if (value > bar) {
              mine.push_back({i, w.j[k], w.c[k]});
              top = std::max(top, value);
            }
          }
        }
      }
    }
    scanned += arcs_in_pool;
    ++sweeps;
    list.clear();
    for (const auto& part : found) list.insert(list.end(), part.begin(), part.end());
    t_sweep += now() - s0;
    return top;
  };
  // The pivots on the pool: a sweep lists the violated arcs; the pivots run on the list, by
  // blocks, the arcs that stopped being violated leaving it, until it is empty; then the pool is
  // swept again, until a sweep lists few arcs. Returns the worst violation of the last sweep.
  // An arc that left the list can be violated again a few pivots later, and a sweep of the
  // whole pool to find it again is dear: the arcs listed since the start of the phase are kept
  // on watch, in the order of their rows, and looked at again whenever the list is empty. The
  // pool is swept again only once none of them is violated.
  auto phase = [&](double bar) {
    std::size_t initial = 0;
    const auto before = [](const Candidate& a, const Candidate& b) { return a.i != b.i ? a.i < b.i : a.j < b.j; };
    watch.clear();
    for (int turn = 0;; ++turn) {
      const double top = sweep(bar);
      if (turn == 0) initial = list.size();
      std::size_t known = 0;
      if (watching) {
        const std::size_t had = watch.size();
        for (const Candidate& e : list) {
          if (std::binary_search(watch.begin(), watch.begin() + had, e, before))
            ++known;
          else
            watch.push_back(e);
        }
        std::sort(watch.begin() + had, watch.end(), before);
        std::inplace_merge(watch.begin(), watch.begin() + had, watch.end(), before);
      }
      if (list.empty() || (double)list.size() < fade * (double)initial) return top;
      const std::int64_t pivoted = f.pivots;
      for (int look = 0;; ++look) {
        while (!list.empty()) {
          std::size_t keep = 0;
          for (std::size_t start = 0; start < list.size(); start += block) {
            const std::size_t end = std::min(list.size(), start + (std::size_t)block);
            double most = bar;
            Candidate best{-1, -1, 0};
            for (std::size_t k = start; k < end; ++k) {
              const Candidate e = list[k];
              const double value = f.pot(e.i) + f.pot(n1 + e.j) - e.c;
              // An arc of the forest is tight: what it shows is rounding, no pivot takes it away.
              if (value <= bar || f.linked(e.i, n1 + e.j)) continue;
              list[keep++] = e;
              if (value > most) {
                most = value;
                best = e;
              }
            }
            listed += (std::int64_t)(end - start);
            if (best.i >= 0) f.pivot(best.i, n1 + best.j, best.c);
          }
          list.resize(keep);
        }
        if (look >= watching) break;
        ++looks;
        for (const Candidate& e : watch)
          if (f.pot(e.i) + f.pot(n1 + e.j) - e.c > bar && !f.linked(e.i, n1 + e.j)) list.push_back(e);
        listed += (std::int64_t)watch.size();
        if (list.empty()) break;
      }
      if (f.pivots == pivoted) return top;  // the arcs listed were all of the forest
    }
  };
  // Sixteen units of rounding of the largest potential under the lowest bar of the pivots, tol / 128.
  auto settle = [&] {
    double largest = 0;
    for (int u = 0; u < n1 + n2; ++u) largest = std::max(largest, std::abs(f.pot(u)));
    if (largest < INF) tol = std::max(asked, 4e-13 * largest);
  };
  int rounds = 0;
  std::int64_t removed = 0;
  if (mend) {
    // The arcs of the forest given enter the pool; the repair cuts those whose flow is negative
    // and leaves each piece at its own level, some far from where they belong (a pair of nodes
    // of unequal masses, say). Pivots on these arcs alone bring the pieces back before any arc
    // is priced: otherwise the odd pieces draw every source and fill the pool with their arcs.
    for (int u = 0; u < n1 + n2; ++u) {
      const int v = parent[u];
      if (v < 0) continue;
      const int i = u < n1 ? u : v, j = (u < n1 ? v : u) - n1;
      if (pool.size[i] == cap) continue;
      const std::size_t slot = (std::size_t)i * cap + pool.size[i]++;
      pool.j[slot] = j;
      pool.c[slot] = cost(i, j);
    }
    for (int i = 0; i < n1; ++i) arcs_in_pool += pool.size[i];
    f.repair(cost, rounds, removed);
    settle();
    if (report.keep && !report.keep([&](int u) { return f.pot(u); })) {
      report.given_up = true;
      return 0;
    }
    const double depth = 1e-6;
    double top = sweep(tol), first = top;
    for (int k = 0; k < 400 && top > std::max(tol, depth * first); ++k) {
      top = phase(std::max(tol / 2, theta * top));
      top = sweep(tol);
    }
  }
  const double t_setup = now() - began;
  int passes = 0, extra = 0;
  bool done = false;
  for (;;) {
    ++passes;
    double t0 = now();
    f.refresh(cost);
    settle();
    for (int u = 0; u < n1 + n2; ++u) absolute[u] = f.pot(u);
    const double* g = absolute.data() + n1;
    if (!dense) {
      double largest = 0;
      if (tilting > 0)
        for (int u = 0; u < n1 + n2; ++u) largest = std::max(largest, std::abs(absolute[u]));
      boxes.load(g, p == 2 && !formula ? tilting : 0, largest, reach);
    }
    double t1 = now();
    t_refresh += t1 - t0;
    double sum = 0;
    int violated = 0;
    worst = -INF;
    for (Wide& w : wide) w.clear();
    wide_rows = wide_arcs = 0;
    // The stars share the room: each keeps its arcs nearest to zero.
    std::int64_t stars = 0;
    if (tailing) {
      DEBLAIS_OMP(parallel for schedule(static) reduction(+ : stars))
      for (int i = 0; i < n1; ++i) {
        int degree = f.nd[i].parent >= 0;
        for (int k = f.nd[i].first; k >= 0 && degree < hub; k = f.nd[k].next) ++degree;
        isStar[i] = degree >= hub;
        stars += isStar[i];
      }
    }
    const double wide_room = 1.0;
    const std::int64_t wide_most = std::max<std::int64_t>(1 << 20, (std::int64_t)(wide_room * n1 * cap));
    const int wide_each = (int)std::min<std::int64_t>(wide_width, wide_most / std::max<std::int64_t>(1, stars));
    DEBLAIS_OMP(parallel reduction(max : worst) reduction(+ : sum, violated, priced, wide_rows, wide_arcs))
    {
      std::vector<double> v(dense ? n2 : 0), found_v(per_row), wide_v(tailing ? wide_width : 0);
      std::vector<int> found_j(per_row), wide_j(tailing ? wide_width : 0);
      Wide& mine = wide[omp_get_thread_num()];
      std::vector<std::pair<double, int>> order_w;
      std::vector<std::pair<double, int>> stack;
      DEBLAIS_OMP(for schedule(dynamic, 32))
      for (int r = 0; r < n1; ++r) {
        const int i = rows[r];
        const double fi = absolute[i];
        Best best(per_row, found_v.data(), found_j.data(), -margin);
        if (dense) {
          cost.violations(i, fi, g, v.data());
          for (int j = 0; j < n2; ++j)
            if (v[j] > best.floor) best.offer(v[j], j);
          priced += n2;
        } else {
          search(boxes, x + (std::size_t)i * dim, fi, p, best, stack, priced, formula);
        }
        worst = std::max(worst, best.top);
        if (best.top > tol) {
          sum += best.top;
          ++violated;
        }
        // Feed the pool: a full row gives up its arc of least reduced cost.
        int* pj = pool.j.data() + (std::size_t)i * cap;
        double* pc = pool.c.data() + (std::size_t)i * cap;
        int& size = pool.size[i];
        for (int k = 0; k < best.filled; ++k) {
          const int j = found_j[k];
          const double value = found_v[k];
          bool present = false;
          for (int q = 0; q < size; ++q) present |= pj[q] == j;
          if (present) continue;
          int slot = size;
          if (size == cap) {
            double least = value;
            slot = -1;
            for (int q = 0; q < size; ++q) {
              const double w = fi + g[pj[q]] - pc[q];
              if (w < least) {
                least = w;
                slot = q;
              }
            }
            if (slot < 0) continue;
          } else {
            ++size;
          }
          pj[slot] = j;
          pc[slot] = cost(i, j);
        }
        if (tailing && isStar[i]) {
          Best every(wide_width, wide_v.data(), wide_j.data(), -std::max(margin, wide_margin));
          every.all = true;
          search(boxes, x + (std::size_t)i * dim, fi, p, every, stack, priced, formula);
          int kept = every.filled;
          if (kept > wide_each) {
            order_w.resize(kept);
            for (int k = 0; k < kept; ++k) order_w[k] = {wide_v[k], wide_j[k]};
            std::nth_element(
                order_w.begin(), order_w.begin() + wide_each, order_w.end(),
                [](const std::pair<double, int>& a, const std::pair<double, int>& b) { return a.first > b.first; });
            kept = wide_each;
            for (int k = 0; k < kept; ++k) wide_j[k] = order_w[k].second;
          }
          mine.row.push_back(i);
          mine.first.push_back(mine.j.size());
          for (int k = 0; k < kept; ++k) {
            const int j = wide_j[k];
            bool present = false;
            for (int q = 0; q < size; ++q) present |= pj[q] == j;
            if (present) continue;
            mine.j.push_back(j);
            mine.c.push_back(cost(i, j));
            ++wide_arcs;
          }
          ++wide_rows;
        }
      }
    }
    const int tail_share = 16;
    tailing = widening > 0 && !dense && (std::int64_t)violated * tail_share < n1;
    margin = slack * sum / std::max(1, violated);
    wide_margin = worst * widening;
    arcs_in_pool = 0;
    for (int i = 0; i < n1; ++i) arcs_in_pool += pool.size[i];
    t0 = now();
    t_full += t0 - t1;
    // Under the tolerance, the arcs still violated beyond the rounding are few: they are
    // removed too (the bound of the certificate is the worst of them times the whole mass),
    // in two more passes at most.
    const double rounding = tol / 64;
    if (worst <= rounding || (worst <= tol && ++extra > 2)) {
      done = true;
      break;
    }
    if (passes >= max_passes) break;
    // The bar follows the mean violation of the rows, not the worst one: a few far outliers
    // (small trees left at odd levels by the repair) would otherwise cost one pass per notch.
    const double lift = 1.0;
    const double bar =
        worst <= tol ? rounding / 2 : std::max(tol / 2, theta * std::min(worst, lift * sum / std::max(1, violated)));
    phase(bar);  // what the pool misses, the next pass finds
    t_pool += now() - t0;
  }
  // The potentials returned are those of the last pass: the ones that were priced.
  std::int64_t arcs = 0;
  int largest = 0;
  for (int i = 0; i < n1; ++i) arcs += pool.size[i];
  for (int u = 0; u < n1 + n2; ++u) {
    parent[u] = f.nd[u].parent;
    pot[u] = absolute[u];
    if (f.nd[u].parent < 0) largest = std::max(largest, f.nd[u].cnt);
  }
  report.violation = worst;
  report.passes = passes;
  report.largest = largest;
  report.rounds = rounds;
  report.pivots = f.pivots;
  report.cycles = f.cycles;
  report.events = f.events;
  report.steps = f.steps;
  report.work = f.work;
  report.pushes = f.pushes;
  report.pops = f.pops;
  report.scans = f.scans;
  report.builds = f.builds;
  report.pool = arcs;
  report.cut = removed;
  report.sweeps = sweeps;
  report.priced = priced;
  report.scanned = scanned;
  report.listed = listed;
  report.seconds_setup = t_setup;
  report.seconds_pass = t_full;
  report.seconds_pool = t_pool;
  report.seconds_refresh = t_refresh;
  report.seconds_sweep = t_sweep;
  return done ? passes : -passes;
}

// The same, the points of two clouds being first put in the order of their
// boxes: neighbours in space, hence in the trees, are then neighbours in memory.
template <class Law>
int solveLaw(const Law& law, int n1, int n2, const Given* dense, const double* x, const double* y, int dim, double p,
             int* parent, double* pot, int per_row, int cap, int block, double slack, double theta, double fade,
             double tol, int max_passes, int mend, Report& report) {
  const double began = now();
  if (dense && dense->formula) {
    // A formula holds its points: they are ordered as two clouds are.
    x = dense->formula->x;
    y = dense->formula->y;
    dim = dense->formula->dim;
  }
  if (dense && !dense->formula)
    return solveOrdered(law, n1, n2, dense, x, y, dim, p, parent, pot, per_row, cap, block, slack, theta, fade, tol,
                        max_passes, mend, report);
  const int n = n1 + n2;
  std::vector<int> from(n), to(n);  // from[new] = old, to[old] = new
  Boxes targets;
  {
    Boxes sources;
    sources.number(n1, dim);
    targets.number(n2, dim);
    DEBLAIS_OMP(parallel)
    DEBLAIS_OMP(single)
    {
      DEBLAIS_OMP(task)
      sources.halve(x, 0);
      targets.halve(y, 0);
    }
    targets.settle(y);
    DEBLAIS_OMP(parallel for schedule(static))
    for (int k = 0; k < n; ++k) from[k] = k < n1 ? sources.perm[k] : n1 + targets.perm[k - n1];
    // the boxes of the targets go to the solver, over the targets in their new order
    for (int k = 0; k < n2; ++k) targets.perm[k] = k;
  }
  DEBLAIS_OMP(parallel for schedule(static))
  for (int k = 0; k < n; ++k) to[from[k]] = k;
  std::vector<double> store, pot2(n), x2((std::size_t)n1 * dim), y2((std::size_t)n2 * dim);
  std::vector<int> parent2(n);
  const Law ordered = law.reordered(from.data(), n, store);
  DEBLAIS_OMP(parallel for schedule(static))
  for (int k = 0; k < n; ++k) {
    const int u = from[k];
    pot2[k] = pot[u];
    parent2[k] = parent[u] < 0 ? -1 : to[parent[u]];
    const double* point = u < n1 ? x + (std::size_t)u * dim : y + (std::size_t)(u - n1) * dim;
    double* slot = k < n1 ? x2.data() + (std::size_t)k * dim : y2.data() + (std::size_t)(k - n1) * dim;
    for (int d = 0; d < dim; ++d) slot[d] = point[d];
  }
  const double t_order = now() - began;
  // The question of a forest given is asked in the order given.
  const auto keep = std::move(report.keep);
  if (keep) report.keep = [&](const std::function<double(int)>& at) { return keep([&](int u) { return at(to[u]); }); };
  const int passes = solveOrdered(ordered, n1, n2, dense, x2.data(), y2.data(), dim, p, parent2.data(), pot2.data(),
                                  per_row, cap, block, slack, theta, fade, tol, max_passes, mend, report, &targets);
  report.keep = keep;
  if (report.given_up) return 0;
  report.seconds_setup += t_order;
  DEBLAIS_OMP(parallel for schedule(static))
  for (int k = 0; k < n; ++k) {
    const int u = from[k];
    pot[u] = pot2[k];
    parent[u] = parent2[k] < 0 ? -1 : from[parent2[k]];
  }
  return passes;
}

// L2 (kind 0) or KL (kind 1) on both sides, from the masses m and the compliances c of the nodes.
inline int solve(int n1, int n2, int kind, const double* m, const double* c, const Given* dense, const double* x,
                 const double* y, int dim, double p, int* parent, double* pot, int per_row, int cap, int block,
                 double slack, double theta, double fade, double tol, int max_passes, int mend, Report& report) {
  return solveLaw(PairLaw(n1, kind, m, c), n1, n2, dense, x, y, dim, p, parent, pot, per_row, cap, block, slack, theta,
                  fade, tol, max_passes, mend, report);
}

// Sums over the subtrees of a forest given by its parents (-1 at a root): s and t hold one
// value per node on entry, the sum over its subtree on return; root[u] is the root above u.
// For the certificate: reads the parents alone. Returns 0, or -1 when the parents hold a cycle.
inline int treeSums(int n, const int* parent, double* s, double* t, int* root) {
  std::vector<int> start(n + 1, 0), kids(n), order;
  for (int u = 0; u < n; ++u)
    if (parent[u] >= 0) ++start[parent[u] + 1];
  for (int u = 0; u < n; ++u) start[u + 1] += start[u];
  std::vector<int> fill(start.begin(), start.end() - 1);
  order.reserve(n);
  for (int u = 0; u < n; ++u) {
    if (parent[u] >= 0)
      kids[fill[parent[u]]++] = u;
    else {
      root[u] = u;
      order.push_back(u);
    }
  }
  for (std::size_t q = 0; q < order.size(); ++q) {
    const int u = order[q];
    for (int k = start[u]; k < start[u + 1]; ++k) {
      root[kids[k]] = root[u];
      order.push_back(kids[k]);
    }
  }
  if ((int)order.size() != n) return -1;
  // Each sum is carried with its rounding (Neumaier, in long doubles): what a tree that ships
  // 3.4e7 leaves in the rounding of its sums in doubles would be 0.45 % of a fixed node of 7e-7
  // under it, and its sign can tell the arc that ships it.
  struct Careful {
    long double sum = 0, carry = 0;
    void add(long double x) {
      const long double t = sum + x;
      if (std::isfinite(t)) carry += std::abs(sum) >= std::abs(x) ? (sum - t) + x : (x - t) + sum;
      sum = t;
    }
  };
  std::vector<Careful> cs(n), ct(n);
  for (int u = 0; u < n; ++u) {
    cs[u].sum = s[u];
    ct[u].sum = t[u];
  }
  for (int q = n - 1; q >= 0; --q) {
    const int u = order[q], p = parent[u];
    s[u] = (double)(cs[u].sum + cs[u].carry);
    t[u] = (double)(ct[u].sum + ct[u].carry);
    if (p >= 0) {
      cs[p].add(cs[u].sum);
      cs[p].add(cs[u].carry);
      ct[p].add(ct[u].sum);
      ct[p].add(ct[u].carry);
    }
  }
  return 0;
}

// Parents of a forest spanning the arcs (u[k], v[k]) between n nodes. An arc
// that closes a cycle is left out.
inline void forestOf(int n, int arcs, const int* u, const int* v, int* parent) {
  std::vector<int> start(n + 1, 0), to(2 * (std::size_t)arcs), queue;
  for (int k = 0; k < arcs; ++k) {
    ++start[u[k] + 1];
    ++start[v[k] + 1];
  }
  for (int i = 0; i < n; ++i) start[i + 1] += start[i];
  std::vector<int> fill(start.begin(), start.end() - 1);
  for (int k = 0; k < arcs; ++k) {
    to[fill[u[k]]++] = v[k];
    to[fill[v[k]]++] = u[k];
  }
  std::vector<char> seen(n, 0);
  for (int r = 0; r < n; ++r) {
    if (seen[r]) continue;
    seen[r] = 1;
    parent[r] = -1;
    queue.assign(1, r);
    for (std::size_t q = 0; q < queue.size(); ++q) {
      const int w = queue[q];
      for (int k = start[w]; k < start[w + 1]; ++k)
        if (!seen[to[k]]) {
          seen[to[k]] = 1;
          parent[to[k]] = w;
          queue.push_back(to[k]);
        }
    }
  }
}

// Largest f_i + g_j - C_ij over all the arcs, by plain loops of its own: the
// check of the certificate shares no code with the solver.
inline double violation(int n1, int n2, const Given* dense, const double* x, const double* y, int dim, double p,
                        const double* pot) {
  double worst = -INF;
  DEBLAIS_OMP(parallel reduction(max : worst))
  {
    std::vector<double> room(dense ? n2 : 0);
    DEBLAIS_OMP(for schedule(static))
    for (int i = 0; i < n1; ++i) {
      double mine = -INF;
      const double* row = dense ? dense->row(i, room.data()) : nullptr;
      for (int j = 0; j < n2; ++j) {
        double cij;
        if (dense) {
          cij = row[j];
        } else {
          double d2 = 0;
          for (int k = 0; k < dim; ++k) {
            const double d = x[(std::size_t)i * dim + k] - y[(std::size_t)j * dim + k];
            d2 += d * d;
          }
          cij = power(d2, p);
        }
        mine = std::max(mine, pot[i] + pot[n1 + j] - cij);
      }
      worst = std::max(worst, mine);
    }
  }
  return worst;
}

// The same number for two clouds, without reading all the arcs. Written apart from the
// pricing of the solver, and sharing nothing with it, so that a fault of one is not in the other.
//
// Boxes over the targets, each with the largest potential inside. For a source x of potential f,
// no arc into a box is above f + top - (distance from x to the box)^p; the distance is shortened
// by one part in 1e9, far more than its rounding, and sums and differences of floating numbers
// keep the order: a box whose bound is not above the largest value found holds nothing larger.
// The arcs of the boxes left are priced with the very expression of `violation`.
//
// With a step d (see `flattest`: any d will do, the identity does not depend on it) a box knows
// its largest g + 2 d.y, and is reached from x - d with f - 2 d.x + |d|^2, to which is added a
// thousand times the rounding of all these numbers. Only the bounds are shifted: the values
// found are those of the arcs themselves, in the frame of the problem.
namespace verify {

struct Tree {
  int dim = 0;
  double p = 2;
  std::vector<int> index;           // targets, box after box
  std::vector<double> point, g;     // their coordinates and potentials, in that order
  std::vector<double> lo, hi, top;  // of each box
  std::vector<int> left, right, begin, end;
  double tilt[3] = {0, 0, 0};  // the step d

  int build(int a, int b) {
    const int id = (int)top.size();
    top.push_back(-INF);
    left.push_back(-1);
    right.push_back(-1);
    begin.push_back(a);
    end.push_back(b);
    lo.resize(lo.size() + dim, INF);
    hi.resize(hi.size() + dim, -INF);
    for (int t = a; t < b; ++t) {
      double along = 0;
      for (int k = 0; k < dim && k < 3; ++k) along += tilt[k] * point[(std::size_t)t * dim + k];
      top[id] = std::max(top[id], g[t] + 2 * along);
      for (int k = 0; k < dim; ++k) {
        const double v = point[(std::size_t)t * dim + k];
        lo[(std::size_t)id * dim + k] = std::min(lo[(std::size_t)id * dim + k], v);
        hi[(std::size_t)id * dim + k] = std::max(hi[(std::size_t)id * dim + k], v);
      }
    }
    if (b - a <= 16) return id;
    int wide = 0;
    for (int k = 1; k < dim; ++k)
      if (hi[(std::size_t)id * dim + k] - lo[(std::size_t)id * dim + k] >
          hi[(std::size_t)id * dim + wide] - lo[(std::size_t)id * dim + wide])
        wide = k;
    // the slots a..b hold whole records (index, point, g): sort the slots through a list of them
    std::vector<int> slot(b - a);
    for (int t = a; t < b; ++t) slot[t - a] = t;
    const int half = (b - a) / 2;
    std::nth_element(slot.begin(), slot.begin() + half, slot.end(), [&](int u, int v) {
      return point[(std::size_t)u * dim + wide] < point[(std::size_t)v * dim + wide];
    });
    std::vector<int> index2(b - a);
    std::vector<double> g2(b - a), point2((std::size_t)(b - a) * dim);
    for (int t = 0; t < b - a; ++t) {
      index2[t] = index[slot[t]];
      g2[t] = g[slot[t]];
      for (int k = 0; k < dim; ++k) point2[(std::size_t)t * dim + k] = point[(std::size_t)slot[t] * dim + k];
    }
    std::copy(index2.begin(), index2.end(), index.begin() + a);
    std::copy(g2.begin(), g2.end(), g.begin() + a);
    std::copy(point2.begin(), point2.end(), point.begin() + (std::size_t)a * dim);
    const int l = build(a, a + half);
    const int r = build(a + half, b);
    left[id] = l;
    right[id] = r;
    return id;
  }

  double bound(int id, const double* x, double f) const {
    double d2 = 0;
    for (int k = 0; k < dim; ++k) {
      const double under = lo[(std::size_t)id * dim + k] - x[k], over = x[k] - hi[(std::size_t)id * dim + k];
      const double d = std::max(0.0, std::max(under, over));
      d2 += d * d;
    }
    const double least = power(d2, p) * (1 - 1e-9);
    return f + top[id] - least;
  }

  void visit(int id, double mine, const double* x, double f, const double* xb, double fb, double& best,
             std::int64_t& priced) const {
    if (!(mine > best)) return;
    if (left[id] < 0) {
      for (int t = begin[id]; t < end[id]; ++t) {
        double d2 = 0;
        for (int k = 0; k < dim; ++k) {
          const double d = x[k] - point[(std::size_t)t * dim + k];
          d2 += d * d;
        }
        const double cij = power(d2, p);
        best = std::max(best, f + g[t] - cij);
      }
      priced += end[id] - begin[id];
      return;
    }
    const double a = bound(left[id], xb, fb), b = bound(right[id], xb, fb);
    if (a >= b) {
      visit(left[id], a, x, f, xb, fb, best, priced);
      visit(right[id], b, x, f, xb, fb, best, priced);
    } else {
      visit(right[id], b, x, f, xb, fb, best, priced);
      visit(left[id], a, x, f, xb, fb, best, priced);
    }
  }
};

}  // namespace verify

// out[i] = min_j c(x_i, Y_j) - G_j under a formula: the boxes over Y are bounded by the cost to
// their point nearest to x_i. `target`: the points x are targets, those of Y sources.
inline void transformFormula(const Formula& c, bool target, int n, const double* x, int count, const double* Y,
                             const double* G, double* out, int* arg = nullptr) {
  if (count == 0) {
    for (int i = 0; i < n; ++i) {
      out[i] = INF;
      if (arg) arg[i] = -1;
    }
    return;
  }
  Boxes boxes;
  boxes.build(Y, count, c.dim);
  boxes.interleave(Y);
  boxes.load(G);
  DEBLAIS_OMP(parallel)
  {
    std::vector<std::pair<double, int>> stack;
    std::int64_t priced = 0;
    DEBLAIS_OMP(for schedule(dynamic, 256))
    for (int i = 0; i < n; ++i) {
      double value = -INF;
      int j = -1;
      Best best(1, &value, &j, -INF);
      searchFormula(boxes, c, target, x + (std::size_t)i * c.dim, 0.0, best, stack, priced);
      out[i] = -best.top;
      if (arg) arg[i] = j;
    }
  }
}

// out[i] = min_j |x_i - Y_j|^p - G_j: the potential that the points Y, with potentials G, leave
// to x_i. `arg`, if given, receives the j of the least value. For p = 2 the boxes are tilted (the
// bound of a box follows the slope of G); for another power they are not, the tilt belongs to
// the squared distance.
inline void transform(int n, const double* x, int count, const double* Y, const double* G, int dim, double p,
                      double* out, int* arg = nullptr) {
  if (count == 0) {
    for (int i = 0; i < n; ++i) {
      out[i] = INF;
      if (arg) arg[i] = -1;
    }
    return;
  }
  Boxes boxes;
  boxes.build(Y, count, dim);
  double largest = 0, reach = 0;
  for (int j = 0; j < count; ++j) largest = std::max(largest, std::abs(G[j]));
  for (std::size_t t = 0; t < (std::size_t)n * dim; ++t) reach = std::max(reach, std::abs(x[t]));
  for (std::size_t t = 0; t < (std::size_t)count * dim; ++t) reach = std::max(reach, std::abs(Y[t]));
  boxes.load(G, p == 2 ? 2 : 0, largest, reach);
  DEBLAIS_OMP(parallel)
  {
    std::vector<std::pair<double, int>> stack;
    std::int64_t priced = 0;
    DEBLAIS_OMP(for schedule(dynamic, 256))
    for (int i = 0; i < n; ++i) {
      double value = -INF;
      int j = -1;
      Best best(1, &value, &j, -INF);
      search(boxes, x + (std::size_t)i * dim, 0.0, p, best, stack, priced);
      out[i] = -best.top;
      if (arg) arg[i] = j;
    }
  }
}

inline double violationTree(int n1, int n2, const double* x, const double* y, int dim, double p, const double* pot,
                            double* priced = nullptr) {
  verify::Tree tree;
  tree.dim = dim;
  tree.p = p;
  tree.index.resize(n2);
  tree.g.assign(pot + n1, pot + n1 + n2);
  tree.point.assign(y, y + (std::size_t)n2 * dim);
  for (int j = 0; j < n2; ++j) tree.index[j] = j;
  double lifted = 0;
  if (p == 2 && dim <= 3 && n2 > 0) {
    flattest(y, pot + n1, n2, dim, tree.tilt);
    double d2 = 0, largest = 0, reach = 0;
    for (int k = 0; k < dim; ++k) d2 += tree.tilt[k] * tree.tilt[k];
    if (d2 > 0) {
      for (int u = 0; u < n1 + n2; ++u) largest = std::max(largest, std::abs(pot[u]));
      for (std::size_t t = 0; t < (std::size_t)n1 * dim; ++t) reach = std::max(reach, std::abs(x[t]));
      for (std::size_t t = 0; t < (std::size_t)n2 * dim; ++t) reach = std::max(reach, std::abs(y[t]));
      lifted = d2 + 1e-13 * (2 * largest + d2 + 8 * dim * std::sqrt(d2) * reach + 4 * dim * reach * reach);
      if (!(lifted < INF)) {
        lifted = 0;
        for (int k = 0; k < 3; ++k) tree.tilt[k] = 0;
      }
    }
  }
  if (n2 > 0) tree.build(0, n2);
  std::atomic<double> shared(-INF);
  std::int64_t count = 0;
  bool bad = false;
  DEBLAIS_OMP(parallel reduction(+ : count) reduction(|| : bad))
  {
    double best = -INF;
    std::vector<double> xb(dim);
    DEBLAIS_OMP(for schedule(dynamic, 256))
    for (int i = 0; i < n1; ++i) {
      if (n2 == 0) continue;
      const double seen = shared.load(std::memory_order_relaxed);
      if (seen > best) best = seen;
      const double f = pot[i];
      const double* xi = x + (std::size_t)i * dim;
      double fb = f + lifted;
      for (int k = 0; k < dim; ++k) {
        const double d = k < 3 ? tree.tilt[k] : 0;
        xb[k] = xi[k] - d;
        fb -= 2 * d * xi[k];
      }
      const double mine = tree.bound(0, xb.data(), fb);
      if (!(mine == mine) || !(f == f)) bad = true;  // a number that is not one: nothing can be said
      tree.visit(0, mine, xi, f, xb.data(), fb, best, count);
      double old = shared.load(std::memory_order_relaxed);
      while (best > old && !shared.compare_exchange_weak(old, best, std::memory_order_relaxed)) {
      }
    }
  }
  if (priced) *priced = (double)count;
  return bad ? std::numeric_limits<double>::quiet_NaN() : shared.load();
}

}  // namespace deblais::detail::forest

#endif
