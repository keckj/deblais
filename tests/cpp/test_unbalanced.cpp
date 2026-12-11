// SPDX-License-Identifier: MIT OR Apache-2.0
#include <deblais/custom_cost.hpp>
#include <deblais/deblais.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void check(bool pass, const char* message) {
  if (!pass) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}
// The penalized objective of a plan, and its dual: potentials within the
// penalty whose weighted sum is the cost.
void unbalancedPlan(const deblais::Plan& p, const double* C, const double* a, const double* b, double penalty,
                    double amount, double expected) {
  check(p.status == deblais::Status::optimal, "unbalanced optimum not certified");
  check(p.transported_mass == amount && !p.potential_mass, "unbalanced metadata");
  check(p.potential_source.size() == 2 && p.potential_target.size() == 2, "reservoir potentials leaked");
  double out[2] = {0, 0}, in[2] = {0, 0}, linear = 0;
  for (std::size_t k = 0; k < p.size(); ++k) {
    check(p.source[k] < 2 && p.target[k] < 2, "reservoir shipments leaked");
    out[p.source[k]] += p.mass[k];
    in[p.target[k]] += p.mass[k];
    linear += p.mass[k] * C[2 * p.source[k] + p.target[k]];
  }
  double left = 0, dual = 0;
  for (int k = 0; k < 2; ++k) {
    left += std::abs(out[k] - a[k]) + std::abs(in[k] - b[k]);
    dual += a[k] * p.potential_source[k] + b[k] * p.potential_target[k];
    check(std::abs(p.potential_source[k]) <= penalty && std::abs(p.potential_target[k]) <= penalty,
          "unbalanced potential beyond the penalty");
  }
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      check(p.potential_source[i] + p.potential_target[j] <= C[2 * i + j], "unbalanced dual inequality");
  check(p.cost == expected && linear + penalty * left == expected, "unbalanced objective");
  check(dual == expected, "unbalanced dual objective");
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
}  // namespace

int main() {
  const double C[] = {0, 5, 2, 1}, a[] = {3, 1}, b[] = {2, 4};
  const std::int64_t offsets[] = {0, 2, 4}, indices[] = {0, 1, 0, 1};
  deblais::MatrixOptions o;
  o.threads = 1;
  // A unit ships while it costs less than twice the penalty: the units of
  // this problem cost 0, 0, 1 and 5.
  const double cases[][3] = {{.25, 2, 1.5}, {1, 3, 5}, {3, 4, 12}, {64, 4, 134}};
  for (const auto& [penalty, amount, expected] : cases) {
    o.unbalanced = penalty;
    unbalancedPlan(deblais::solveMatrix(deblais::DenseMatrix{C, 2, 2}, a, b, o), C, a, b, penalty, amount, expected);
    unbalancedPlan(deblais::solveMatrix(deblais::CsrMatrix{C, offsets, indices, 4, 2, 2}, a, b, o), C, a, b, penalty,
                   amount, expected);
    unbalancedPlan(deblais::solveCost(
                       2, 2, [&](int i, int j) { return C[2 * i + j]; }, a, b, o),
                   C, a, b, penalty, amount, expected);
  }
  // Without a penalty nothing has to move, and nothing is owed.
  o.unbalanced = 0;
  const auto free = deblais::solveMatrix(deblais::DenseMatrix{C, 2, 2}, a, b, o);
  check(free.status == deblais::Status::optimal && free.cost == 0, "zero penalty");

  // A stored route that is missing only leaves its mass where it is.
  const double route[] = {7.}, one[] = {1, 1};
  const std::int64_t route_offsets[] = {0, 1, 1}, route_indices[] = {1};
  o.unbalanced = 2;
  const auto sparse =
      deblais::solveMatrix(deblais::CsrMatrix{route, route_offsets, route_indices, 1, 2, 2}, one, one, o);
  check(sparse.status == deblais::Status::optimal && sparse.size() == 0 && sparse.cost == 8 &&
            sparse.transported_mass == 0,
        "missing routes stay");
  o.unbalanced = 4;
  const auto routed =
      deblais::solveMatrix(deblais::CsrMatrix{route, route_offsets, route_indices, 1, 2, 2}, one, one, o);
  check(routed.status == deblais::Status::optimal && routed.size() == 1 && routed.cost == 15 &&
            routed.transported_mass == 1,
        "stored route ships below the threshold");

  // The amount and the penalty exclude each other; the penalty and the costs have a sign.
  o.transported_mass = 1;
  check(rejects([&] {
          deblais::solveMatrix(deblais::DenseMatrix{C, 2, 2}, a, b, o);
        }),
        "amount with a penalty accepted");
  o.transported_mass.reset();
  for (double bad : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN(),
                     std::numeric_limits<double>::max()}) {
    o.unbalanced = bad;
    check(rejects([&] { deblais::solveMatrix(deblais::DenseMatrix{C, 2, 2}, a, b, o); }), "bad penalty accepted");
  }
  const double negative[] = {0, 5, -2, 1};
  o.unbalanced = 1;
  check(rejects([&] {
          deblais::solveMatrix(deblais::DenseMatrix{negative, 2, 2}, a, b, o);
        }),
        "negative cost accepted");

  // Point clouds: squared costs 81 and 10000 from the first source, 1 and 8100 from the second.
  const double x[] = {0, 10}, y[] = {9, 100}, xa[] = {2, 1}, yb[] = {1, 1};
  const double x2[] = {0, 0, 10, 0}, y2[] = {9, 0, 100, 0};
  const double clouds[][3] = {{1, 1, 4}, {50, 1, 151}, {4100, 2, 12281}};
  for (auto method : {deblais::Method::automatic, deblais::Method::simplex, deblais::Method::multiscale,
                      deblais::Method::decomposition})
    for (auto orientation : {deblais::Orientation::as_given, deblais::Orientation::swapped})
      for (const auto& [penalty, amount, expected] : clouds) {
        deblais::Options g;
        g.threads = 1;
        g.method = method;
        g.orientation = orientation;
        g.unbalanced = penalty;
        const auto line = deblais::solve<1>({x, 2, xa}, {y, 2, yb}, g);
        const auto plane = deblais::solve<2>({x2, 2, xa}, {y2, 2, yb}, g);
        for (const auto* plan : {&line, &plane}) {
          check(plan->status == deblais::Status::optimal && plan->cost == expected &&
                    plan->transported_mass == amount && !plan->potential_mass,
                "unbalanced point clouds");
          const auto chosen = method != deblais::Method::automatic ? method : deblais::Method::multiscale;
          check(plan->method == chosen, "unbalanced method");
          check(plan->size() == (std::size_t)amount, "unbalanced shipments");
          for (std::size_t k = 0; k < plan->size(); ++k)
            check(amount == 1 ? plan->source[k] == 1 && plan->target[k] == 0 : plan->source[k] == plan->target[k],
                  "unbalanced selection or transposition");
          const double dual = 2 * plan->potential_source[0] + plan->potential_source[1] + plan->potential_target[0] +
                              plan->potential_target[1];
          check(dual == expected, "unbalanced dual objective of point clouds");
        }
      }
  deblais::Options g;
  g.unbalanced = 1;
  g.transported_mass = 1;
  check(rejects([&] { deblais::solve<1>({x, 2, xa}, {y, 2, yb}, g); }), "amount with a penalty accepted for clouds");
  return 0;
}
