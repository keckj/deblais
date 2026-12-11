// SPDX-License-Identifier: MIT OR Apache-2.0
// Unbalanced transport with a penalty given by its function alone: the start from the problem
// seen from afar leads to the plan of the start from the potential zero, and so do the four
// exponentials that follow the marginals of Burg's entropy and of the Hellinger distance.
// The Kullback-Leibler penalty in the plane starts from afar as well, for the same plan.
// Under every penalty but the total variation, the nodes of a large problem taken along a
// Hilbert curve give the plan and the potentials of the order given.
#include <deblais/deblais.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using deblais::Penalty;
using deblais::PenaltyFunction;
using deblais::PenaltyLaw;
const double INF = std::numeric_limits<double>::infinity();

void check(bool pass, const std::string& message) {
  if (!pass) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}
template <class Call>
bool rejects(Call&& call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

// a log(a / r) + r - a: the mass at the price q is a / (1 + q), with a pole at q = -1
void burg(double r, double a, double* out, const void*) {
  out[0] = r > 0 ? r - a - a * std::log(r / a) : INF;
  out[1] = 1 - a / r;
  out[2] = a / (r * r);
}
// scale (sqrt r - sqrt a)^2, the scale in the context: the mass at the price q is a / (1 + q / scale)^2
void hellinger(double r, double a, double* out, const void* context) {
  const double scale = *static_cast<const double*>(context), root = std::sqrt(r / a);
  out[0] = scale * a * (root - 1) * (root - 1);
  out[1] = scale * (1 - 1 / root);
  out[2] = scale * 0.5 / (a * root * root * root);
}
void kullback(double r, double a, double* out, const void*) {
  out[0] = r > 0 ? r * std::log(r / a) - r + a : a;
  out[1] = std::log(r / a);
  out[2] = 1 / r;
}
// A divergence that lets go of all its mass at the price a: its nodes have walls.
void quadratic(double r, double a, double* out, const void*) {
  out[0] = (r - a) * (r - a) / 2;
  out[1] = r - a;
  out[2] = 1;
}
// Half of each of the two above: no law of terms.
void mixed(double r, double a, double* out, const void*) {
  double one[3], two[3];
  kullback(r, a, one, nullptr);
  quadratic(r, a, two, nullptr);
  for (int k = 0; k < 3; ++k) out[k] = (one[k] + two[k]) / 2;
}

struct Problem {
  int dim = 2;
  std::vector<double> x, y, a, b;
};

// shape 0: two clouds in the same cube; 1: one moved by 0.15 along each axis; 2: by 0.4, where
// the plan leaves much of the masses; 3: a narrow cloud on a wide one.
Problem cloud(std::mt19937_64& gen, int dim, std::size_t n1, std::size_t n2, int shape) {
  std::uniform_real_distribution<double> U(0, 1);
  std::normal_distribution<double> N(0, 1);
  const double shift = shape == 1 ? 0.15 : shape == 2 ? 0.4 : 0.0;
  Problem P;
  P.dim = dim;
  P.x.resize(n1 * dim);
  P.y.resize(n2 * dim);
  P.a.resize(n1);
  P.b.resize(n2);
  for (double& v : P.x) v = shape == 3 ? 0.5 + 0.05 * N(gen) : U(gen);
  for (double& v : P.y) v = shift + U(gen);
  for (double& v : P.a) v = (0.2 + U(gen)) / (double)n1;
  for (double& v : P.b) v = 1.3 * (0.2 + U(gen)) / (double)n2;
  return P;
}

deblais::Plan solve(const Problem& P, const deblais::Options& o, const std::string& name) {
  try {
    return deblais::solve(P.dim, {P.x.data(), P.a.size(), P.a.data()}, {P.y.data(), P.b.size(), P.b.data()}, o);
  } catch (const std::exception& error) {
    check(false, name + ": " + error.what());
  }
  return {};
}

// Two optimal plans of one problem: the same cost and the same amount shipped.
void same(const deblais::Plan& got, const deblais::Plan& expected, const std::string& name) {
  check(got.status == deblais::Status::optimal && expected.status == deblais::Status::optimal, name + ": status");
  check(std::abs(got.cost - expected.cost) <= 1e-10 * std::max(std::abs(expected.cost), 1e-300),
        name + ": cost " + std::to_string(got.cost / expected.cost - 1));
  check(std::abs(*got.transported_mass - *expected.transported_mass) <=
            1e-9 * std::max(*expected.transported_mass, 1e-300),
        name + ": transported mass " + std::to_string(*got.transported_mass / *expected.transported_mass - 1));
}

// The start seen from afar, for problems of the size of a test: from 1000 nodes on, 128 cells
// at least. `off` starts every problem from the potential zero.
struct Start {
  int least = deblais::detail::forest::coarse_start_least, cells = deblais::detail::forest::coarse_start_cells;
  void small() const { set(1000, 128); }
  void off() const { set(std::numeric_limits<int>::max(), cells); }
  void restore() const { set(least, cells); }
  static void set(int least_now, int cells_now) {
    deblais::detail::forest::coarse_start_least = least_now;
    deblais::detail::forest::coarse_start_cells = cells_now;
  }
};
}  // namespace

int main() {
  std::mt19937_64 gen(2026);
  static const double one = 1.0, two = 2.0;
  struct Divergence {
    std::string name;
    PenaltyFunction function;
  };
  const std::vector<Divergence> all = {{"Burg", {&burg, nullptr}},
                                       {"Hellinger", {&hellinger, &one}},
                                       {"KL", {&kullback, nullptr}},
                                       {"L2", {&quadratic, nullptr}},
                                       {"KL + L2", {&mixed, nullptr}}};
  const Start start;

  // The two starts end on the same plan: every divergence, every shape, weights light and
  // heavy, a side fixed. The start seen from afar is the one that asks for fewer problems.
  std::size_t from_zero = 0, from_afar = 0;
  for (int dim = 1; dim <= 3; ++dim)
    for (int shape = 0; shape < 4; ++shape) {
      const Problem P = cloud(gen, dim, 2000, 2300, shape);
      for (const Divergence& d : all) {
        std::vector<std::pair<double, double>> weights = {{0.05, 0.08}, {0.5, 0.3}};
        if (shape == 1) {
          weights.push_back({0.2, INF});
          weights.push_back({INF, 0.2});
        }
        for (const auto& w : weights) {
          deblais::Options o;
          o.unbalanced = w.first;
          o.unbalanced_target = w.second;
          o.penalty = Penalty::custom;
          o.penalty_function = d.function;
          const std::string name = d.name + ", dimension " + std::to_string(dim) + ", shape " + std::to_string(shape) +
                                   ", weights " + std::to_string(w.first) + " and " + std::to_string(w.second);
          start.off();
          const deblais::Plan expected = solve(P, o, name + ", from zero");
          start.small();
          const deblais::Plan got = solve(P, o, name + ", from afar");
          same(got, expected, name);
          from_zero += expected.stats.local_problems;
          from_afar += got.stats.local_problems;
        }
      }
    }
  start.restore();
  check(from_afar < from_zero, "the start seen from afar asks for as many problems as the one from zero: " +
                                   std::to_string(from_afar) + " against " + std::to_string(from_zero));

  // Under the Kullback-Leibler penalty in the plane the forest of the simplex starts from afar
  // as well, and its plan is that of the start from the balanced plan: every shape, weights
  // light and heavy, equal or not, some sources without mass.
  for (int shape = 0; shape < 4; ++shape) {
    Problem P = cloud(gen, 2, 2000, 2300, shape);
    for (std::size_t i = 0; i < P.a.size(); i += 11) P.a[i] = 0;
    for (const auto& w : std::vector<std::pair<double, double>>{{0.05, 0.08}, {0.5, 0.3}, {0.01, 0.01}, {3.0, 3.0}}) {
      deblais::Options o;
      o.unbalanced = w.first;
      o.unbalanced_target = w.second;
      o.penalty = Penalty::kullback_leibler;
      const std::string name = "Kullback-Leibler, shape " + std::to_string(shape) + ", weights " +
                               std::to_string(w.first) + " and " + std::to_string(w.second);
      start.off();
      const deblais::Plan expected = solve(P, o, name + ", from the balanced plan");
      start.small();
      const deblais::Plan got = solve(P, o, name + ", from afar");
      same(got, expected, name);
    }
  }
  start.restore();

  // The four exponentials of an inverse power: the marginal at the price zero, and within
  // 0.02 % (power 1) and 0.05 % (power 2) of it for 1 + scale q between 1/2 and 2.
  for (int power : {1, 2})
    for (double scale : {0.5, 1.0, 3.0}) {
      const std::vector<double> masses = {0.3, 1.0, 2.5};
      const PenaltyLaw law = PenaltyLaw::inverse_power(power, scale, masses.data(), masses.size());
      check(law.approximate && law.rates.size() == 4 && law.degrees == std::vector<int>(4, 0) &&
                law.coefficients.size() == 12,
            "inverse power: the shape of the law");
      for (std::size_t i = 0; i < masses.size(); ++i)
        for (int k = 0; k <= 60; ++k) {
          const double q = (0.5 + 1.5 * k / 60.0 - 1) / scale;
          double value = 0;
          for (int j = 0; j < 4; ++j) value += law.coefficients[4 * i + j] * std::exp(law.rates[j] * q);
          const double exact = masses[i] / std::pow(1 + scale * q, power);
          check(std::abs(value - exact) <= (power == 1 ? 2e-4 : 5e-4) * exact,
                "inverse power: the law is off its marginal");
          if (k == 20)
            check(std::abs(value - masses[i]) <= 1e-12 * masses[i], "inverse power: the law at the price zero");
        }
    }
  check(rejects([] {
          const double a = 1;
          PenaltyLaw::inverse_power(3, 1.0, &a, 1);
        }),
        "inverse power: power 3 accepted");
  check(rejects([] {
          const double a = 1;
          PenaltyLaw::inverse_power(1, 0.0, &a, 1);
        }),
        "inverse power: scale 0 accepted");
  check(rejects([] {
          const double a = 1;
          PenaltyLaw::inverse_power(2, INF, &a, 1);
        }),
        "inverse power: infinite scale accepted");

  // Given to the solver, these laws change the time and not the plan: Burg's entropy, the
  // Hellinger distance, and twice that distance, whose scale is 1/2.
  struct Near {
    std::string name;
    PenaltyFunction function;
    int power;
    double scale;
  };
  const std::vector<Near> nears = {{"Burg", {&burg, nullptr}, 1, 1.0},
                                   {"Hellinger", {&hellinger, &one}, 2, 1.0},
                                   {"twice Hellinger", {&hellinger, &two}, 2, 0.5}};
  for (int dim = 2; dim <= 3; ++dim)
    for (int shape = 0; shape < 4; ++shape) {
      const Problem P = cloud(gen, dim, 1500, 1700, shape);
      for (const Near& d : nears)
        for (double lambda : {0.05, 0.4}) {
          deblais::Options o;
          o.unbalanced = lambda;
          o.unbalanced_target = 1.7 * lambda;
          o.penalty = Penalty::custom;
          o.penalty_function = d.function;
          const std::string name = d.name + " and its four exponentials, dimension " + std::to_string(dim) +
                                   ", shape " + std::to_string(shape) + ", weight " + std::to_string(lambda);
          const deblais::Plan expected = solve(P, o, name + ", without");
          o.penalty_law = PenaltyLaw::inverse_power(d.power, d.scale, P.a.data(), P.a.size());
          o.penalty_law_target = PenaltyLaw::inverse_power(d.power, d.scale, P.b.data(), P.b.size());
          const deblais::Plan got = solve(P, o, name + ", with");
          same(got, expected, name);
          check(!got.stats.penalty_law, d.name + ": a law that follows from near said followed");
        }
    }

  // Laws of many exponentials, Burg's entropy by the rule of Gauss and Laguerre (1 / (1 + q) is
  // the integral of exp(-t) exp(-t q)). Six a side fit in the simplex, which has 16 sums a node
  // for the two sides. The same six with polynomials of degree one do not: such a law is left
  // aside before the solve, which then starts from afar as it does without a law.
  {
    const double node[6] = {0.222846604179, 1.188932101673, 2.992736326059,
                            5.775143569105, 9.837467418383, 15.982073980602};
    const double weight[6] = {0.458964673950,  0.417000830772,    0.113373382074,
                              0.0103991974531, 0.000261017202815, 8.98547906430e-7};
    const auto six = [&](const std::vector<double>& masses, int degree) {
      PenaltyLaw law;
      law.approximate = true;
      for (double t : node) law.rates.push_back(-t);
      law.degrees.assign(6, degree);
      for (double a : masses)
        for (double w : weight) {
          law.coefficients.push_back(w * a);
          for (int r = 0; r < degree; ++r) law.coefficients.push_back(0.0);
        }
      return law;
    };
    const Start six_start;
    long long alone = 0, aside = 0, six_from_zero = 0;
    for (int shape = 0; shape < 3; ++shape) {
      const Problem P = cloud(gen, 2, 3000, 3400, shape);
      deblais::Options o;
      o.unbalanced = 0.1;
      o.unbalanced_target = 0.17;
      o.penalty = Penalty::custom;
      o.penalty_function = {&burg, nullptr};
      const std::string name = "Burg and six exponentials, shape " + std::to_string(shape);
      six_start.off();
      const deblais::Plan zero = solve(P, o, name + ", from zero");
      six_start.small();
      const deblais::Plan expected = solve(P, o, name + ", without");
      six_from_zero += zero.stats.local_problems;
      alone += expected.stats.local_problems;
      for (int degree = 0; degree < 2; ++degree) {
        o.penalty_law = six(P.a, degree);
        o.penalty_law_target = six(P.b, degree);
        const deblais::Plan got = solve(P, o, name + ", degree " + std::to_string(degree));
        same(got, expected, name + ", degree " + std::to_string(degree));
        check(!got.stats.penalty_law, name + ": a law that follows from near said followed");
        if (degree == 1) aside += got.stats.local_problems;
      }
    }
    six_start.restore();
    check(aside == alone, "a law without room in the simplex changes the start: " + std::to_string(aside) +
                              " problems against " + std::to_string(alone));
    check(alone < six_from_zero,
          "six exponentials: the start from afar asks for as many problems as the one from zero");
  }

  // A large problem takes its nodes along a Hilbert curve and returns its plan and its
  // potentials in the order given: here from the first node on, with points without mass, under
  // each penalty. The arcs come by source then by target, between points that have mass; the
  // potentials are feasible on every pair of points, and tight on the arcs.
  const int ordered = deblais::detail::forest::ordered_least;
  for (int dim = 1; dim <= 3; ++dim) {
    Problem P = cloud(gen, dim, 900, 1100, 1);
    for (std::size_t i = 0; i < P.a.size(); i += 7) P.a[i] = 0;
    for (std::size_t j = 3; j < P.b.size(); j += 5) P.b[j] = 0;
    const std::vector<std::string> names = {"quadratic", "Kullback-Leibler", "Burg by its function",
                                            "KL + L2 by its function", "Kullback-Leibler, targets fixed"};
    for (std::size_t which = 0; which < names.size(); ++which) {
      deblais::Options o;
      o.unbalanced = 0.3;
      o.unbalanced_target = which == 4 ? INF : 0.2;
      o.potentials = true;
      o.penalty = which == 0                 ? Penalty::quadratic
                  : which == 2 || which == 3 ? Penalty::custom
                                             : Penalty::kullback_leibler;
      if (which == 2) o.penalty_function = all[0].function;
      if (which == 3) o.penalty_function = all[4].function;
      const std::string name = names[which] + ", dimension " + std::to_string(dim) + ", along the curve";
      deblais::detail::forest::ordered_least = std::numeric_limits<int>::max();
      const deblais::Plan expected = solve(P, o, name + ", without");
      deblais::detail::forest::ordered_least = 0;
      const deblais::Plan got = solve(P, o, name);
      same(got, expected, name);
      const std::size_t n1 = P.a.size(), n2 = P.b.size();
      check(got.potential_source.size() == n1 && got.potential_target.size() == n2,
            name + ": the potentials are not one per point");
      const auto cost = [&](std::size_t i, std::size_t j) {
        double d2 = 0;
        for (int d = 0; d < dim; ++d)
          d2 += (P.x[i * dim + d] - P.y[j * dim + d]) * (P.x[i * dim + d] - P.y[j * dim + d]);
        return d2;
      };
      for (std::size_t k = 0; k < got.mass.size(); ++k) {
        const std::size_t i = (std::size_t)got.source[k], j = (std::size_t)got.target[k];
        check(k == 0 || got.source[k - 1] < got.source[k] ||
                  (got.source[k - 1] == got.source[k] && got.target[k - 1] < got.target[k]),
              name + ": the arcs do not come by source then by target");
        check(got.mass[k] > 0 && (which == 0 || (P.a[i] > 0 && P.b[j] > 0)), name + ": an arc at a point without mass");
        check(std::abs(got.potential_source[i] + got.potential_target[j] - cost(i, j)) <= 1e-9 * (1 + cost(i, j)),
              name + ": an arc of the plan is not tight");
      }
      for (std::size_t i = 0; i < n1; ++i)
        for (std::size_t j = 0; j < n2; ++j)
          check(got.potential_source[i] + got.potential_target[j] <= cost(i, j) + 1e-9 * (1 + cost(i, j)),
                name + ": the potentials are not feasible");
      if (which == 2) {
        // Each point holds the mass that its potential asks of its divergence, the lightest
        // ones too: a tree out of balance within the rounding leaves it to none of them.
        std::vector<double> row(n1, 0.0), column(n2, 0.0);
        for (std::size_t k = 0; k < got.mass.size(); ++k) {
          row[(std::size_t)got.source[k]] += got.mass[k];
          column[(std::size_t)got.target[k]] += got.mass[k];
        }
        for (std::size_t i = 0; i < n1; ++i)
          check(std::abs(row[i] - P.a[i] / (1 + got.potential_source[i] / 0.3)) <= 1e-8 * P.a[i],
                name + ": a source does not hold the mass of its potential");
        for (std::size_t j = 0; j < n2; ++j)
          check(std::abs(column[j] - P.b[j] / (1 + got.potential_target[j] / 0.2)) <= 1e-8 * P.b[j],
                name + ": a target does not hold the mass of its potential");
      }
    }
  }
  deblais::detail::forest::ordered_least = ordered;
  std::cout << "coarse start: " << from_afar << " problems against " << from_zero << " from zero\n";
  return 0;
}
