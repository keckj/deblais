// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file options.hpp
 * @brief Options, status and statistics of a solve.
 */
#ifndef DEBLAIS_OPTIONS_HPP
#define DEBLAIS_OPTIONS_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace deblais {

/**
 * @brief Algorithm used by solve().
 *
 * Every method returns an exact optimal plan: they only differ in speed.
 *
 * @see recipe() for the choice made by Method::automatic.
 */
enum class Method {
  /** @brief Chosen from the dimension and the sizes of the clouds, see recipe(). */
  automatic,
  /**
   * @brief Dimension 1: monotone rearrangement when balanced, Monge pricing for partial and unbalanced transport.
   *
   * The partial and unbalanced plans start from scratch: fast when the mass
   * stays where it is, slow when it has to travel. Method::automatic takes
   * Method::multiscale for them.
   */
  line,
  /** @brief Network simplex with column generation, started from scratch. */
  simplex,
  /** @brief Simplex warm started by a multiscale solve of clustered problems. */
  multiscale,
  /**
   * @brief Multiscale start whose levels are improved by parallel sweeps of
   *        a domain decomposition before the final simplex.
   *
   * The fastest method on large problems, and the one that benefits the
   * most from several threads.
   */
  decomposition,
};

/**
 * @brief Choice of flow units and arithmetic.
 *
 * The masses of the returned Plan are always doubles, in the units of the
 * caller.
 */
enum class Flows {
  /** @brief Exact integer units when eligible. The simplex may perturb nonuniform integers and recover the flows. */
  automatic,
  /** @brief Double precision flows. */
  real,
  /**
   * @brief Integer flows: exact, without rounding tolerances.
   *
   * The masses must be integers, or uniform on each side; solve() throws
   * `std::invalid_argument` otherwise.
   */
  integer,
};

/**
 * @brief Which cloud the solver treats as the sources.
 *
 * The optimal plan of the swapped problem, transposed, is an optimal plan
 * of the problem: the choice only changes the speed. The plan, the cost and
 * the potentials are always returned for the problem as given.
 */
enum class Orientation {
  /**
   * @brief Swapped when the sources are the more concentrated cloud, on
   *        assignment problems only.
   *
   * Assignment problems (same number of points, uniform masses, auctions
   * on) in dimension 2 and above, from AutoThresholds::orientation points:
   * the clouds are swapped when the typical distance between neighbouring
   * sources is below AutoThresholds::orientation_ratio times that of the
   * targets (measured on a sample of 2048 points of each cloud). The
   * auctions then bid from the spread out cloud, which avoids the price
   * wars of many sources competing for few targets: 500 000 Gaussian
   * points against a uniform cube are solved 6 times faster. Other
   * problems are solved as given.
   */
  automatic,
  /** @brief The sources are the sources. */
  as_given,
  /** @brief The targets are the sources. Valid for every problem. */
  swapped,
};

/** @brief Penalty of unbalanced transport on the marginals of the plan: Options::unbalanced times one of these. */
enum class Penalty {
  /**
   * @brief Total variation: @f$\lambda\,\|P1 - a\|_1@f$.
   *
   * A unit is shipped where it costs less than @f$2\lambda@f$, and left where
   * it is otherwise: the marginals of the plan never exceed the masses given.
   */
  total_variation,
  /**
   * @brief Kullback-Leibler divergence: @f$\lambda\,\mathrm{KL}(P1 \mid a)@f$, with
   *        @f$\mathrm{KL}(r \mid a) = \sum_i r_i \log(r_i / a_i) - r_i + a_i@f$.
   *
   * At the optimum @f$P1 = a\,e^{-f/\lambda}@f$, @f$f@f$ the potential: every point
   * that has mass ships some, and a point may ship more than it has.
   */
  kullback_leibler,
  /**
   * @brief Squared distance: @f$\tfrac{\lambda}{2}\,\|P1 - a\|_2^2@f$.
   *
   * At the optimum @f$P1 = \max(a - f/\lambda, 0)@f$, @f$f@f$ the potential: a
   * point may ship more than it has, a point without mass included.
   */
  quadratic,
  /**
   * @brief A divergence of the user's: @f$\lambda \sum_i D(P1_i \mid a_i)@f$, with
   *        @f$D@f$ given by Options::penalty_function.
   *
   * At the optimum @f$\lambda\,D'(P1_i \mid a_i) = -f_i@f$, @f$f@f$ the potential, wherever a
   * point ships something. A point without mass takes no part, unless @f$D(r \mid 0)@f$ is
   * finite (the total variation, a power of @f$r - a@f$): it may then receive mass.
   */
  custom,
};

/**
 * @brief A divergence @f$D(r \mid a)@f$ of a marginal @f$r \ge 0@f$ from the mass @f$a \ge 0@f$ of
 *        its point, for Penalty::custom.
 *
 * For every @f$a@f$ it must be convex and differentiable in @f$r > 0@f$, with a derivative
 * that increases strictly and takes a positive value: a marginal costs more and more as it
 * grows. The derivative may be infinite at zero (every point then ships something) or stay
 * below a bound (the potentials then stay above its opposite).
 */
struct PenaltyFunction {
  /** @brief Writes @f$D(r \mid a)@f$ in out[0], its derivative in @f$r@f$ in out[1] and its second
   * derivative in out[2]. The second one need not be exact: it sets the speed of the solve,
   * not its result. Called from several threads at once, and at @f$r = 0@f$, where a value
   * that is not a number is replaced by its limit. */
  void (*evaluate)(double r, double a, double* out, const void* context) = nullptr;
  /** @brief Passed as is to evaluate. */
  const void* context = nullptr;

  /** @brief The total variation @f$|r - a|@f$ as the function of one side, to put a penalty of
   * the package on one side and another divergence on the other one (penalty_function_target).
   * certify() reads it, and the two below, as the penalty it is, with no trust in a function.
   * @return The penalty, evaluated by totalVariationAt(). */
  static PenaltyFunction total_variation() { return {&totalVariationAt, nullptr}; }
  /** @brief The Kullback-Leibler divergence @f$r\log(r/a) - r + a@f$ as the function of one side.
   * @return The penalty, evaluated by kullbackLeiblerAt(). */
  static PenaltyFunction kullback_leibler() { return {&kullbackLeiblerAt, nullptr}; }
  /** @brief The quadratic penalty @f$(r - a)^2/2@f$ as the function of one side.
   * @return The penalty, evaluated by quadraticAt(). */
  static PenaltyFunction quadratic() { return {&quadraticAt, nullptr}; }

  /** @brief The function of total_variation(): any slope of [-1, 1] at the corner.
   * @param r The mass the side receives.
   * @param a The mass it asks for.
   * @param out The value, the derivative in @f$r@f$ and the second derivative.
   * Its last parameter, the context, is not read. */
  static void totalVariationAt(double r, double a, double* out, const void*) {
    out[0] = r > a ? r - a : a - r;
    out[1] = r > a ? 1 : r < a ? -1 : 0;
    out[2] = 0;
  }
  /** @brief The function of kullback_leibler().
   * @param r The mass the side receives.
   * @param a The mass it asks for.
   * @param out The value, the derivative in @f$r@f$ and the second derivative.
   * Its last parameter, the context, is not read. */
  static void kullbackLeiblerAt(double r, double a, double* out, const void*) {
    out[0] = r > 0 ? r * std::log(r / a) - r + a : a;
    out[1] = std::log(r / a);
    out[2] = 1 / r;
  }
  /** @brief The function of quadratic().
   * @param r The mass the side receives.
   * @param a The mass it asks for.
   * @param out The value, the derivative in @f$r@f$ and the second derivative.
   * Its last parameter, the context, is not read. */
  static void quadraticAt(double r, double a, double* out, const void*) {
    out[0] = (r - a) * (r - a) / 2;
    out[1] = r - a;
    out[2] = 1;
  }
};

/**
 * @brief The marginal that a divergence leaves on its points at a price, when it is a sum of
 *        polynomials times exponentials.
 *
 * Not part of the released interface: kept for measurements, it may change or go in any
 * version. The solver does without, and was the faster of the two on every case measured.
 *
 * With @f$D'@f$ the derivative of the divergence in @f$r@f$, the marginal of a point of mass
 * @f$a@f$ at the price @f$q@f$ solves @f$D'(r \mid a) + q = 0@f$ (@f$q@f$ is the potential over
 * the weight of the side). A law writes it
 * @f[ r = \sum_j P_j(q)\, e^{\mu_j q}, @f]
 * with rates @f$\mu_j@f$ that are those of the side and polynomials @f$P_j@f$ whose
 * coefficients are those of the point, as long as it is positive, and nothing beyond.
 * @f$r\log(r/a) - r + a@f$ gives @f$a e^{-q}@f$ (one term of rate -1 and degree 0, of
 * coefficient @f$a@f$), @f$(r - a)^2/2@f$ gives @f$a - q@f$ (one term of rate 0 and degree 1,
 * of coefficients @f$a@f$ and -1).
 *
 * A law does not replace the function of the divergence, which still gives the cost and the
 * last word on the plan: it lets one simplex follow the true marginals, where the function
 * alone is followed through a sequence of quadratic problems. A law that is not the one of
 * the function costs time, not the plan: the quadratic problems go on from what its simplex
 * leaves, a few of them when the law follows the marginal from near, and start over when it
 * does not.
 *
 * A divergence that has no law may so be given one that follows its marginal from near: a
 * few exponentials follow @f$a/(1 + q)@f$ to a part in ten thousand, and their simplex leaves
 * little to the quadratic problems (PenaltyLaw::inverse_power, PenaltyLaw::approximate). The
 * solver does without: it starts a large problem from the same problem seen from afar, one
 * point a cell, solved on the function itself, which was the faster start on every case
 * measured (100 000 points a side in the plane, clouds 0 to 0.15 apart: 3.1 to 4.9 s, against
 * 5.4 to 9.6 s from the four exponentials). Such a law is used when it is given, and no other
 * time.
 */
struct PenaltyLaw {
  /** @brief The rates @f$\mu_j@f$, 8 terms at most. Empty: no law. */
  std::vector<double> rates;
  /** @brief The degrees of the polynomials, one per term; 16 coefficients at most for the two
   * sides together, the terms of the same exponential counted once at their highest degree.
   * An exponential of the sources and one of the targets are the same when their rates are
   * opposite: two sides under one law of 8 exponentials fill the 16. Laws that ask for more
   * are left aside, and the penalty functions solve the problem. */
  std::vector<int> degrees;
  /** @brief The coefficients of the polynomials: for each point, term after term, the lowest
   * degree first. */
  std::vector<double> coefficients;
  /** @brief The law follows the marginal from near and is not it. Such a law is a start for
   * the quadratic problems and no more: its simplex is not asked to end the solve, and what
   * it leaves is finished on the function. */
  bool approximate = false;

  /**
   * @brief A law of four exponentials that follows @f$r = a\,(1 + \kappa q)^{-s}@f$ from near,
   *        for @f$s@f$ = 1 or 2.
   *
   * These marginals are those of the divergences of powers that have no law of their own:
   * @f$s = 1@f$ for the entropy of Burg, @f$a\log(a/r) + r - a@f$ (@f$\kappa = 1@f$), which is
   * the divergence of Kullback and Leibler read the other way; @f$s = 2@f$ for the squared
   * distance of Hellinger, @f$(\sqrt r - \sqrt a)^2@f$ (@f$\kappa = 1@f$; @f$\kappa = 1/2@f$
   * for twice that). The rates are whole multiples of one rate (half the first one for
   * @f$s = 1@f$), which lets one exponential give the four. For @f$1 + \kappa q@f$ between 1/2
   * and 2 the law is within 0.01 % of the marginal and its slope within 0.05 % for @f$s = 1@f$
   * (0.04 % and 0.2 % for @f$s = 2@f$); between 0.3 and 3 the law is within 0.6 % (4 %), and
   * it falls short of the marginal near its pole, @f$1 + \kappa q = 0@f$. The law is marked
   * PenaltyLaw::approximate.
   *
   * @param power  @f$s@f$, 1 or 2.
   * @param scale  @f$\kappa > 0@f$.
   * @param masses The masses @f$a@f$ of the points of the side.
   * @param count  Their number.
   * @return The law, with one row of coefficients for each point of the side.
   */
  static PenaltyLaw inverse_power(int power, double scale, const double* masses, std::size_t count) {
    // Fitted with the weights that sum to one (the law is the marginal at the price zero).
    // Four exponentials leave half as many pivots to the quadratic problems as three do; five
    // fit no better with rates that are multiples of one.
    static constexpr int terms = 4;
    static constexpr double first[2] = {0.26686450316421484, 0.24643725436593072};
    static constexpr double multiple[2][terms] = {{1, 5.5, 15, 35}, {1, 6, 17, 40}};
    static constexpr double weight[2][terms] = {
        {0.5292864587875213, 0.40580369428954, 0.06421025530499606, 0.000699591617942679},
        {0.13427433650324908, 0.6201891202242643, 0.2412719966045468, 0.004264546667939789}};
    if ((power != 1 && power != 2) || !(scale > 0) || !(scale < std::numeric_limits<double>::infinity()))
      throw std::invalid_argument("deblais: an inverse power law takes the power 1 or 2 and a positive scale");
    PenaltyLaw law;
    law.approximate = true;
    for (int k = 0; k < terms; ++k) {
      law.rates.push_back(-scale * first[power - 1] * multiple[power - 1][k]);
      law.degrees.push_back(0);
    }
    law.coefficients.resize(terms * count);
    for (std::size_t i = 0; i < count; ++i)
      for (int k = 0; k < terms; ++k) law.coefficients[terms * i + k] = masses[i] * weight[power - 1][k];
    return law;
  }
};

/**
 * @brief A divergence given by its law: the marginal that a point holds at a price, a sum of
 *        polynomials times exponentials, from which the divergence follows.
 *
 * A point of mass @f$a@f$ holds at the price @f$q@f$ (the potential over the weight of its side)
 * @f[ r(q) = a\,S(q) + F(q), \qquad S(q) = \sum_j P_j(q)\, e^{\mu_j q}, \quad
 *     F(q) = \sum_j Q_j(q)\, e^{\mu_j q}, @f]
 * as long as this is positive, and nothing beyond. @f$S@f$ is worth 1 at @f$q = 0@f$ and
 * @f$F@f$ is worth 0 there, so that a point holds its mass at the price zero, and @f$r@f$
 * decreases in @f$q@f$ while it is positive, for every mass. The divergence is then
 * @f[ D(r \mid a) = \int_0^{q} \big(r(t) - r\big)\, dt @f]
 * at the price @f$q@f$ where the point holds @f$r@f$: it is convex, zero at @f$r = a@f$, and
 * its derivative in @f$r@f$ is @f$-q@f$. @f$a e^{-q}@f$ gives the divergence of Kullback and
 * Leibler, @f$a - q@f$ the quadratic one (@f$S = 1@f$, @f$F = -q@f$), ExpSumDivergence::kl_mixture
 * the mixtures of Kullback-Leibler divergences.
 *
 * Solved exactly: the simplex on forests follows the true marginals, and the function that
 * the law gives has the last word, as for any Penalty::custom. Give it with
 * ExpSumDivergence::function, which checks the law; the law must live until the solve returns.
 */
struct ExpSumDivergence {
  /** @brief The rates @f$\mu_j@f$, 8 at most, all different. */
  std::vector<double> rates;
  /** @brief The degree of @f$P_j@f$ and @f$Q_j@f$, 10 at most, one per rate. */
  std::vector<int> degrees;
  /** @brief The coefficients of the @f$P_j@f$: rate after rate, the lowest degree first. */
  std::vector<double> scaled;
  /** @brief The coefficients of the @f$Q_j@f$, laid out as ExpSumDivergence::scaled; empty when
   * @f$F = 0@f$. */
  std::vector<double> fixed;

  /**
   * @brief A mixture of Kullback-Leibler divergences, shifted by @f$\delta@f$:
   *        @f$r(q) = (a + \delta) \sum_k w_k e^{-c_k q} - \delta@f$.
   *
   * With @f$\delta = 0@f$ the divergence is
   * @f$\min \sum_k \mathrm{KL}(r_k \mid a w_k) / c_k@f$ over the @f$r_k@f$ that add up to
   * @f$r@f$: the mass is split between divergences of different stiffness. One rate is the
   * divergence of Kullback and Leibler over @f$c@f$. @f$\delta > 0@f$ makes it
   * @f$\mathrm{KL}(r + \delta \mid a + \delta)@f$ for one rate: a divergence of finite slope at
   * zero, which a point leaves for a price @f$\log(1 + a/\delta)@f$ (the weight of its side
   * times this, in the potentials).
   *
   * @param shares The shares @f$w_k@f$, positive; they are divided by their sum.
   * @param rates  The rates @f$c_k@f$, positive, one per share: 8 at most, 7 with a shift. Two
   *               equal rates are one, with the sum of their shares.
   * @param shift  @f$\delta \geq 0@f$.
   * @return The law of the mixture.
   */
  static ExpSumDivergence kl_mixture(const std::vector<double>& shares, const std::vector<double>& rates,
                                     double shift = 0) {
    if (shares.size() != rates.size() || shares.empty())
      throw std::invalid_argument("deblais: a mixture of Kullback-Leibler divergences takes one rate per share");
    if (!(shift >= 0) || !std::isfinite(shift))
      throw std::invalid_argument(
          "deblais: the shift of a mixture of Kullback-Leibler divergences is finite and "
          "nonnegative");
    double total = 0;
    ExpSumDivergence law;
    for (std::size_t k = 0; k < shares.size(); ++k) {
      if (!(shares[k] > 0) || !std::isfinite(shares[k]) || !(rates[k] > 0) || !std::isfinite(rates[k]))
        throw std::invalid_argument(
            "deblais: the shares and rates of a mixture of Kullback-Leibler divergences "
            "are positive and finite");
      total += shares[k];
      const auto same = std::find(law.rates.begin(), law.rates.end(), -rates[k]);
      if (same != law.rates.end()) {
        law.scaled[(std::size_t)(same - law.rates.begin())] += shares[k];
        continue;
      }
      law.rates.push_back(-rates[k]);
      law.degrees.push_back(0);
      law.scaled.push_back(shares[k]);
    }
    if (law.rates.size() + (shift > 0) > 8)
      throw std::invalid_argument(
          "deblais: a mixture of Kullback-Leibler divergences takes 8 rates at most, 7 with a "
          "shift");
    for (double& share : law.scaled) share /= total;
    if (shift > 0) {
      for (double share : law.scaled) law.fixed.push_back(shift * share);
      law.rates.push_back(0);
      law.degrees.push_back(0);
      law.scaled.push_back(0);
      law.fixed.push_back(-shift);
    }
    return law;
  }

  /** @brief Throws std::invalid_argument if the law is not one: a term or a coefficient missing
   * or not finite, more than 8 rates or a degree above 10, two rates equal, @f$S(0) \neq 1@f$ or
   * @f$F(0) \neq 0@f$, or a marginal that grows with the price where it is positive (looked for
   * on a grid of prices and masses). */
  void check() const {
    const char* what =
        "deblais: a divergence law takes 1 to 8 different finite rates, one degree from 0 to 10 for each, "
        "and the coefficients of its polynomials, finite";
    std::size_t width = 0;
    bool sound = !rates.empty() && rates.size() <= 8 && degrees.size() == rates.size();
    for (std::size_t j = 0; j < rates.size() && sound; ++j) {
      sound =
          std::isfinite(rates[j]) && degrees[j] >= 0 && degrees[j] <= 10 &&
          std::find(rates.begin(), rates.begin() + (std::ptrdiff_t)j, rates[j]) == rates.begin() + (std::ptrdiff_t)j;
      width += (std::size_t)degrees[j] + 1;
    }
    sound = sound && scaled.size() == width && (fixed.empty() || fixed.size() == width);
    for (double c : scaled) sound = sound && std::isfinite(c);
    for (double c : fixed) sound = sound && std::isfinite(c);
    if (!sound) throw std::invalid_argument(what);
    double s0 = 0, s1 = 0, f0 = 0, f1 = 0, most = 0;
    for (std::size_t j = 0, at = 0; j < rates.size(); at += (std::size_t)degrees[j] + 1, ++j) {
      s0 += scaled[at], s1 += std::abs(scaled[at]);
      if (!fixed.empty()) f0 += fixed[at], f1 += std::abs(fixed[at]);
      most = std::max(most, std::abs(rates[j]));
    }
    if (!(std::abs(s0 - 1) <= 1e-12 * std::max(1.0, s1)) || !(std::abs(f0) <= 1e-12 * f1))
      throw std::invalid_argument(
          "deblais: a divergence law leaves its mass to a point at the price zero: the "
          "constant terms of the polynomials of the mass add up to 1, the others to 0");
    // A marginal that grows with the price is no law; the grid catches a sign or a term put wrong.
    const double reach = 40 / std::max(most, 1e-3);
    for (double a : {1e-6, 1e-3, 1.0, 1e3, 1e6})
      for (int i = 0; i <= 400; ++i) {
        double value, slope;
        terms(a).at(reach * (i / 200.0 - 1), value, slope);
        if (value > 0 && std::isfinite(value) && !(slope < 0))
          throw std::invalid_argument(
              "deblais: the marginal of a divergence law must decrease as the price grows, "
              "while it is positive, for every mass");
      }
  }

  /**
   * @brief The divergence as a penalty function, after ExpSumDivergence::check.
   *
   * @return A function that reads this law: the law must live as long as the function is in use.
   */
  PenaltyFunction function() const {
    check();
    return {&ExpSumDivergence::kernel, this};
  }

  /**
   * @brief The divergence at @f$(r, a)@f$, @f$r \geq 0@f$ and @f$a \geq 0@f$.
   *
   * Writes @f$D(r \mid a)@f$, its derivatives @f$D'@f$ and @f$D''@f$ in @f$r@f$ and its
   * derivative in @f$a@f$, @f$\int_0^q S@f$, in out[0] to out[3]. A marginal beyond the reach of
   * the law (above the masses it can hold) costs an infinite value. At a point without mass the
   * law is @f$F@f$ alone: a law whose @f$F@f$ decreases there, as a shifted Kullback-Leibler
   * divergence, lets the point create mass, and one without @f$F@f$ gives NaN, as the
   * divergence of Kullback and Leibler, which keeps such a point out of the problem.
   *
   * @param r   The marginal @f$r \geq 0@f$.
   * @param a   The mass @f$a \geq 0@f$.
   * @param out Four values: @f$D@f$, @f$D'@f$, @f$D''@f$ and the derivative in @f$a@f$.
   */
  void evaluate(double r, double a, double* out) const {
    constexpr double inf = std::numeric_limits<double>::infinity();
    const Terms L = terms(a);
    double q = 0, value, slope;
    L.at(0, value, slope);
    out[0] = out[1] = out[2] = out[3] = std::numeric_limits<double>::quiet_NaN();
    if (!(slope < 0) || !(r >= 0) || !(a >= 0)) return;
    // The price where the point holds r: the law decreases, and r = 0 is either a wall, the
    // price where the marginal crosses zero, or the end of the exponentials, where it is lost.
    double lo = -inf, hi = inf, width = std::abs(value - r) / -slope;
    if (!(width > 0) || !std::isfinite(width)) width = 1;
    if (r <= value) lo = 0;
    if (r >= value) hi = 0;
    bool lost = false, found = r == value;
    double last = inf, older = inf;  // the last two steps
    // The rounds count from the first finite bracket: a far wall may take hundreds of doublings
    // to reach, and must still leave Newton its 300 rounds and bisection its 64.
    for (int round = 0, closing = 0; round < 1200 && closing < 400 && !found; ++round) {
      const bool bracketed = std::isfinite(lo) && std::isfinite(hi), newton = !bracketed || closing < 300;
      const int phase = closing;
      closing += bracketed;
      double next = std::numeric_limits<double>::quiet_NaN();
      const bool falls = slope < 0 && std::isfinite(slope);  // an infinite slope makes Newton stay
      if (newton && value > 0 && r > 0 && falls)
        next = q - std::log(value / r) * value / slope;  // Newton on the logarithm: exponentials are lines there
      else if (newton && falls && (r > 0 || std::isfinite(hi)))
        next = q - (value - r) / slope;  // r = 0 with no wall in sight: the steps double, Newton would crawl
      if (next == q) {                   // Newton stays: q is the price, to its last digit
        found = true;
        break;
      }
      // Newton may bounce between the two ends of the bracket and stay inside it: near the wall a
      // step from the far side lands next to the near end and the logarithm throws it back, for
      // 400 rounds. A step that is not half the one before the last gives way to bisection, and
      // after 300 rounds bisection alone, in the order of the doubles, ends in 64 more.
      if (bracketed && std::isfinite(older) && !(2 * std::abs(next - q) <= std::abs(older)))
        next = std::numeric_limits<double>::quiet_NaN();
      if (!(next > lo && next < hi)) {
        if (bracketed) {
          next = phase < 300 || (lo < 0 && hi > 0) ? lo + (hi - lo) / 2 : orderMiddle(lo, hi);
        } else {
          next = std::isfinite(lo) ? lo + width : hi - width;
          width *= 2;
        }
      }
      if (!std::isfinite(next)) break;
      const double step = next - q;
      older = last;
      last = step;
      q = next;
      L.at(q, value, slope);
      if (value > r || (value == r && r > 0)) {
        lo = q;
      } else if (r == 0 && value == 0 && slope == 0) {
        lost = true;  // the marginal underflows before it ever crosses zero: no wall
        hi = q;
      } else {
        hi = q;
      }
      if (value > 0 && slope > 0 && !lost) return;  // a marginal that grows with the price: no law
      // A plateau short of r, while one end is open: out of reach on that side. Between two ends,
      // a slope that underflows is no plateau: r lies inside, and bisection finds it.
      if (!lost && value != r && !(slope < 0) && !(std::isfinite(lo) && std::isfinite(hi))) break;
      found = lost || value == r || std::abs(step) <= 4e-16 * std::abs(q) ||
              (std::isfinite(hi - lo) && hi - lo <= 4e-16 * std::max(std::abs(lo), std::abs(hi))) ||
              (r > 0 && std::isfinite(hi - lo) && std::abs(value - r) <= 4e-16 * r) ||
              (std::isfinite(hi - lo) && std::nextafter(lo, hi) >= hi);
    }
    if (!found && !std::isfinite(lo)) {  // the law holds less than r at every price
      out[0] = out[1] = inf;
      out[2] = 0;
      out[3] = -inf;
      return;
    }
    if (!found && !std::isfinite(hi)) {  // and here more than r at every price
      out[0] = out[3] = inf;
      out[1] = -inf;
      out[2] = 0;
      return;
    }
    if (!found) return;  // never seen: NaN rather than a price that is not the one of r
    if (lost) {
      q = std::isfinite(hi) ? hi : lo;
      L.at(q, value, slope);
    }
    out[0] = L.integral(q) - r * q;
    out[1] = lost ? -inf : -q;
    out[2] = lost || !(slope < 0) ? inf : -1 / slope;
    out[3] = terms(a, true).integral(q);
  }

  /**
   * @brief ExpSumDivergence::evaluate as PenaltyFunction::evaluate.
   *
   * @param r   The marginal.
   * @param a   The mass.
   * @param out Three values: @f$D@f$, @f$D'@f$ and @f$D''@f$.
   * @param law The ExpSumDivergence.
   */
  static void kernel(double r, double a, double* out, const void* law) {
    double all[4];
    static_cast<const ExpSumDivergence*>(law)->evaluate(r, a, all);
    out[0] = all[0], out[1] = all[1], out[2] = all[2];
  }

  /**
   * @brief The marginal of every point at a price, as PenaltyLaw takes it.
   *
   * @param masses The masses of the points.
   * @param count  The number of points.
   * @return The law of each point, one after the other.
   */
  PenaltyLaw law(const double* masses, std::size_t count) const {
    PenaltyLaw given;
    given.rates = rates;
    given.degrees = degrees;
    given.coefficients.resize(scaled.size() * count);
    for (std::size_t i = 0; i < count; ++i)
      for (std::size_t k = 0; k < scaled.size(); ++k)
        given.coefficients[i * scaled.size() + k] = scaled[k] * masses[i] + (fixed.empty() ? 0 : fixed[k]);
    return given;
  }

 private:
  /// The middle of [lo, hi], two finite ends of one sign, in the order of the doubles: 64
  /// halvings close any such bracket, whatever the scales it spans.
  static double orderMiddle(double lo, double hi) {
    const bool negative = hi <= 0;
    // abs, not a minus sign: an end may be -0 or +0 on the wrong side, whose sign bit would wrap
    const double near = std::abs(negative ? hi : lo), far = std::abs(negative ? lo : hi);  // 0 <= near < far
    std::uint64_t x, y;
    std::memcpy(&x, &near, sizeof x);
    std::memcpy(&y, &far, sizeof y);
    const std::uint64_t m = x + (y - x) / 2;
    double middle;
    std::memcpy(&middle, &m, sizeof middle);
    return negative ? -middle : middle;
  }

  /// The law of one point, r(q) = sum_j P_j(q) exp(mu_j q).
  struct Terms {
    int count = 0;
    double rate[8] = {};
    int degree[8] = {};
    double coef[8][11] = {};

    /// The marginal at q, and its derivative. Near q = 0 the terms are read as
    /// P_j(q) (e^{mu_j q} - 1) plus the sum of the P_j, whose constant terms cancel at a point
    /// without mass (shift (e^{-q} - 1) for a shifted Kullback-Leibler divergence): the
    /// marginal keeps its digits down to the least masses, where the exponentials alone would
    /// leave the rounding of their sum.
    void at(double q, double& value, double& slope) const {
      value = slope = 0;
      bool near = std::isfinite(q);
      for (int j = 0; j < count && near; ++j) near = std::abs(rate[j] * q) <= 0.5;
      if (near) {
        double sum[11] = {};
        int top = 0;
        for (int j = 0; j < count; ++j) {
          double p = coef[j][degree[j]], dp = 0;
          for (int d = degree[j] - 1; d >= 0; --d) dp = dp * q + p, p = p * q + coef[j][d];
          for (int d = 0; d <= degree[j]; ++d) sum[d] += coef[j][d];
          top = std::max(top, degree[j]);
          if (p == 0 && dp == 0) continue;
          const double m1 = rate[j] == 0 ? 0 : std::expm1(rate[j] * q);
          value += p * m1;
          slope += (dp + rate[j] * p) * (1 + m1);
        }
        double base = sum[top];
        for (int d = top - 1; d >= 0; --d) base = base * q + sum[d];
        value += base;
        return;
      }
      for (int j = 0; j < count; ++j) {
        double p = coef[j][degree[j]], dp = 0;
        for (int d = degree[j] - 1; d >= 0; --d) dp = dp * q + p, p = p * q + coef[j][d];
        if (p == 0 && dp == 0) continue;
        const double e = rate[j] == 0 ? 1 : std::exp(rate[j] * q);
        if (e == 0) continue;
        value += p * e;
        slope += (dp + rate[j] * p) * e;
      }
    }

    /// The integral of the marginal from 0 to q: e^{mu t} G(t) with G' + mu G = P, read with
    /// expm1 near q = 0, where the divergence is small.
    double integral(double q) const {
      double sum = 0;
      for (int j = 0; j < count; ++j) {
        const int n = degree[j];
        if (rate[j] == 0) {
          double p = 0;
          for (int d = n; d >= 0; --d) p = p * q + coef[j][d] / (d + 1);
          sum += p * q;
          continue;
        }
        double g[11];
        g[n] = coef[j][n] / rate[j];
        for (int d = n - 1; d >= 0; --d) g[d] = (coef[j][d] - (d + 1) * g[d + 1]) / rate[j];
        double tail = 0;  // (G(q) - G(0)) / q
        for (int d = n; d >= 1; --d) tail = tail * q + g[d];
        const double e = std::exp(rate[j] * q);
        if (e == 0) {
          sum -= g[0];
          continue;
        }
        sum += std::expm1(rate[j] * q) * (g[0] + q * tail) + q * tail;
      }
      return sum;
    }
  };

  /// The law of a point of mass a, or S alone, the part that a multiplies.
  Terms terms(double a, bool alone = false) const {
    Terms L;
    L.count = (int)rates.size();
    for (std::size_t j = 0, at = 0; j < rates.size(); ++j) {
      L.rate[j] = rates[j];
      L.degree[j] = degrees[j];
      for (int d = 0; d <= degrees[j]; ++d, ++at)
        L.coef[j][d] = alone ? scaled[at] : scaled[at] * a + (fixed.empty() ? 0 : fixed[at]);
    }
    return L;
  }
};

/** @brief Outcome of a solve. */
enum class Status {
  /**
   * @brief The plan is optimal.
   *
   * The last pricing pass over all the arcs found no arc with a negative
   * reduced cost.
   */
  optimal,
  /**
   * @brief The plan is feasible. Its optimality could not be confirmed.
   *
   * Pricing or the subsequent numerical checks could not establish optimality
   * at the available precision.
   */
  stalled,
};

/**
 * @brief Options of solve().
 *
 * The defaults select the automatic mode: an `Options()` is the right
 * choice unless a measurement says otherwise. The tuning fields keep their
 * automatic value when left at their default.
 */
struct Options {
  /** @brief Algorithm of the solve. */
  Method method = Method::automatic;
  /** @brief Arithmetic of the flows. */
  Flows flows = Flows::automatic;
  /**
   * @brief Exponent of the cost @f$|x - y|^p@f$, positive.
   *
   * The default, 2, is the squared Euclidean cost of the Wasserstein-2
   * distance: the automatic mode was tuned on it, and it alone keeps the
   * float32 filter of the pricing. Every exponent gives an exact plan, but
   * for the others the automatic mode is not always the fastest choice:
   * tune() finds a better one. Method::line needs @f$p \ge 1@f$ (a convex
   * cost).
   */
  double p = 2;
  /** @brief Number of threads. 0: the OpenMP default (`OMP_NUM_THREADS`). */
  int threads = 0;
  /**
   * @brief Compute the Kantorovich potentials.
   *
   * They come for free with every method except Method::line, where
   * disabling them saves a pass over the points.
   */
  bool potentials = true;
  /**
   * @brief Largest accepted relative difference between the two total masses.
   *
   * Within this tolerance, the target masses are rescaled to the total of
   * the sources. Beyond it, solve() throws `std::invalid_argument`.
   */
  double mass_tolerance = 1e-6;

  /** @brief Fixed mass for partial transport, in [0, min(sum(a), sum(b))].
   * Marginals are capacities and are not normalized. All methods apply;
   * the line path prices sorted Monge costs and the multiscale/decomposition
   * paths retain unused capacity in reservoirs throughout the hierarchy. */
  std::optional<double> transported_mass;
  /** @brief Precision of a rounded marginal total supplied as transported_mass.
   * Near the smaller total, summation roundoff is snapped to the exact
   * capacity sum. Individual capacities are never increased. */
  double mass_sum_epsilon = std::numeric_limits<double>::epsilon();

  /** @brief Unbalanced transport: penalty @f$\lambda@f$ of the total variation of both marginals.
   * The plan minimizes @f$\langle C, P\rangle + \lambda\,(\|P1 - a\|_1 + \|P^T1 - b\|_1)@f$:
   * the masses are not normalized, and a unit is shipped where it costs less
   * than @f$2\lambda@f$. Finite and nonnegative; excludes transported_mass.
   * Options::unbalanced_target gives the targets a penalty of their own.
   * The methods of partial transport apply, multiscale and decomposition
   * included: their levels and cells carry the same penalty. */
  std::optional<double> unbalanced;

  /** @brief Penalty of the targets, when it is not the one of the sources: Options::unbalanced
   * is then the penalty of the sources alone. Either one may be infinite: the marginal of
   * that side is then fixed to its masses, and the other side alone gains or loses mass.
   *
   * With the total variation, the plan minimizes
   * @f$\langle C, P\rangle + \lambda_s\,\|P1 - a\|_1 + \lambda_t\,\|P^T1 - b\|_1@f$. The side that
   * pays more never holds more than its masses. The side that pays less may: a unit that the
   * other side would leave is shipped to or from its nearest point, when the cost to it plus
   * the smaller penalty is less than the larger one. Every point of that side may hold such
   * mass, the ones without mass included. */
  std::optional<double> unbalanced_target;

  /** @brief Penalty that Options::unbalanced multiplies on each marginal.
   * The Kullback-Leibler and quadratic penalties are solved exactly by a simplex on forests,
   * for point clouds (solve()), with real flows and the automatic method. */
  Penalty penalty = Penalty::total_variation;

  /** @brief The divergence of Penalty::custom,
   * for the sources, and for the targets unless Options::penalty_function_target gives theirs. Options::unbalanced and
   * Options::unbalanced_target weigh it as they do the other penalties, an infinite weight
   * fixing its side. */
  PenaltyFunction penalty_function;

  /** @brief The divergence of the targets under Penalty::custom, when it is not the one of the sources. */
  PenaltyFunction penalty_function_target;

  /** @brief Not part of the released interface, may change or go in any version. The law of
   * the divergence of the sources under Penalty::custom, if it has one. Used when each side has
   * its law, or is fixed. */
  PenaltyLaw penalty_law;

  /** @brief Not part of the released interface. The law of the divergence of the targets (its
   * own coefficients, even when the function is the one of the sources). */
  PenaltyLaw penalty_law_target;

  /** @brief Unbalanced transport under a penalty other than the total variation: the arcs of a
   * plan to start from, as Plan::source and Plan::target give them, usually those of a near
   * problem (another weight, masses or points that moved a little). The simplex starts from the
   * forest of their support in place of its own prediction, and the plan is the same exact one.
   * Arcs to a point left out of the solve (a point without mass, see unbalanced) are dropped.
   * Empty: no start given. Other solves refuse it.
   * @code{.cpp}
   * options.start_source = previous.source;
   * options.start_target = previous.target;
   * @endcode */
  std::vector<std::int32_t> start_source;

  /** @brief The targets of the arcs of Options::start_source, one for each. */
  std::vector<std::int32_t> start_target;

  /**
   * @name Tuning
   * Left at their default, these fields are set by the automatic mode.
   * @{
   */

  /** @brief Sweeps of the domain decomposition per level (Method::decomposition). Negative: automatic. */
  int sweeps = -1;
  /** @brief Sources per basic cell of the domain decomposition. 0: automatic. */
  int cell = 0;
  /**
   * @brief Run auctions on assignment problems.
   *
   * When both clouds have the same number of points and uniform masses,
   * the levels of the multiscale start are solved by an auction instead of
   * the simplex. The final simplex still certifies the optimum.
   */
  bool auction = true;
  /**
   * @brief Alternate forward and reverse bids in the auctions.
   *
   * The targets bid for the sources too (forward / reverse auction,
   * Bertsekas and Castañon 1992). It ends the price wars of a cloud
   * concentrated against a spread out one: a million points drawn from a
   * Gaussian against a million uniform points in the plane take 20 s
   * instead of 300 s on 16 threads. On clouds in clusters the failing
   * auctions last longer and the solve can take two to three times longer:
   * off by default, tried by tune().
   */
  bool reverse_bids = false;
  /** @brief Which cloud the solver treats as the sources, see Orientation. */
  Orientation orientation = Orientation::automatic;
  /** @brief Arcs kept per source in the pool of the simplex. 0: automatic. */
  int pool = 0;
  /** @brief Threads that price ahead of the simplex on large problems. Negative: automatic. */
  int helpers = -1;
  /**
   * @brief Size of the coarsest level of the multiscale start. 0: automatic.
   *
   * The clouds are clustered until the larger one has at most this number
   * of points; that level is solved by the simplex from scratch.
   */
  int min_size = 0;
  /** @brief Split the thread budget between two assignment solves, with and without auctions.
   * The first optimal plan wins. Applies to decomposition with auctions enabled. */
  bool race_auction = false;

  /** @} */
};

/** @brief Counters and timings of a solve, returned in Plan::stats. */
struct Stats {
  /** @brief Wall time of the solve, in seconds. */
  double seconds = 0;
  /** @brief Part of Stats::seconds spent ordering the points and in the multiscale start. */
  double seconds_start = 0;
  /** @brief Pivots of the final simplex. */
  std::size_t pivots = 0;
  /** @brief Pricing passes over all the arcs made by the final simplex. */
  std::size_t passes = 0;
  /** @brief Levels of the multiscale start. */
  int levels = 0;
  /** @brief Local problems solved by the domain decomposition; under Penalty::custom, the
   * quadratic problems solved (the pivots are those of all of them). */
  std::size_t local_problems = 0;
  /** @brief True when the plan comes from the simplex on the laws of the divergences
   * (Options::penalty_law): Stats::local_problems is then one. */
  bool penalty_law = false;
  /** @brief Bids of the auctions (assignment problems). */
  std::size_t auction_bids = 0;
  /** @brief Threads used. */
  int threads = 1;
  /** @brief True when the plan was computed in exact integer units, including by recovery. */
  bool integer_flows = false;
  /** @brief True when the solver ran on the swapped problem (see Orientation). */
  bool swapped = false;
  /** @brief Pricing residual in unit-cost units. The final geometric price check
   * bounds positive dual violations on all routes and absolute slack on occupied
   * routes. The line solver also bounds both residuals. Infinity denotes an
   * unresolved bound. Other paths record residuals encountered during pricing.
   * Check the status for optimality. */
  double max_violation = 0;
  /** @brief Winning auction setting, empty when only one solve ran. */
  std::optional<bool> auction_won;
};

namespace detail {
/// A plan to start from is for the penalties other than the total variation: other solves
/// refuse it rather than leave it unread.
template <class Settings>
void refuseStart(const Settings& options) {
  if (!options.start_source.empty() || !options.start_target.empty())
    throw std::invalid_argument(
        "deblais: a plan to start from (start_source, start_target) is for the unbalanced penalties other than the "
        "total variation");
}
}  // namespace detail

}  // namespace deblais

#endif
