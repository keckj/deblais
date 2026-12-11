// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file options.hpp
 * @brief Options, status and statistics of a solve.
 */
#ifndef DEBLAIS_OPTIONS_HPP
#define DEBLAIS_OPTIONS_HPP

#include <cstddef>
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
   *        @f$D@f$ given by Options::penalty_function. Experimental, may change in a later version.
   *
   * At the optimum @f$\lambda\,D'(P1_i \mid a_i) = -f_i@f$, @f$f@f$ the potential, wherever a
   * point ships something. A point without mass takes no part.
   */
  custom,
};

/**
 * @brief A divergence @f$D(r \mid a)@f$ of a marginal @f$r \ge 0@f$ from the mass @f$a > 0@f$ of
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

  /** @brief Experimental, may change in a later version. The divergence of Penalty::custom,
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

}  // namespace deblais

#endif
