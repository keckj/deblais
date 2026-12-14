// SPDX-License-Identifier: MIT OR Apache-2.0
#include <deblais/custom_cost.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {
void check(bool pass, const char* message) {
  if (!pass) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}
void partialPlan(const deblais::Plan& p, double amount, double expected) {
  check(p.status == deblais::Status::optimal, "partial optimum not certified");
  check(p.transported_mass == amount && p.potential_mass.has_value(), "partial metadata");
  check(p.potential_source.size() == 2 && p.potential_target.size() == 2, "reservoir potentials leaked");
  double mass = 0;
  for (std::size_t k = 0; k < p.size(); ++k) {
    check(p.source[k] < 2 && p.target[k] < 2, "reservoir shipments leaked");
    mass += p.mass[k];
  }
  check(mass == amount && p.cost == expected, "partial mass or objective");
  const double dual = 3 * p.potential_source[0] + p.potential_source[1] + 2 * p.potential_target[0] +
                      4 * p.potential_target[1] + amount * *p.potential_mass;
  check(dual == expected, "partial dual objective");
}
}  // namespace

int main() {
  const double C[] = {0, 5, 2, 1}, a[] = {3, 1}, b[] = {2, 4};
  const std::int64_t offsets[] = {0, 2, 4}, indices[] = {0, 1, 0, 1};
  deblais::MatrixOptions o;
  o.threads = 1;
  for (double mass : {0., 1.5, 3., 4.}) {
    o.transported_mass = mass;
    const double expected = mass <= 2 ? 0 : mass <= 3 ? mass - 2 : 1 + 5 * (mass - 3);
    partialPlan(deblais::solveMatrix(deblais::DenseMatrix{C, 2, 2}, a, b, o), mass, expected);
    partialPlan(deblais::solveMatrix(deblais::CsrMatrix{C, offsets, indices, 4, 2, 2}, a, b, o), mass, expected);
    partialPlan(deblais::solveCost(
                    2, 2, [&](int i, int j) { return C[2 * i + j]; }, a, b, o),
                mass, expected);
  }
  // The reservoir differences must not round away the entire requested flow.
  for (int exponent : {100, 600}) {
    const double capacity = std::ldexp(1., exponent), amount = std::ldexp(1., -exponent);
    o.transported_mass = amount;
    const auto p = deblais::solveMatrix(deblais::DenseMatrix{&capacity, 1, 1}, &capacity, &capacity, o);
    check(p.status == deblais::Status::optimal && p.size() == 1 && p.mass[0] == amount && p.cost == 1,
          "small transported mass against large reservoirs");
  }
  // A requested amount just beyond the exact total must be rejected.
  const double unit = 1;
  o.transported_mass = std::nextafter(unit, 2.);
  bool rejected = false;
  try {
    deblais::solveMatrix(deblais::DenseMatrix{&unit, 1, 1}, &unit, &unit, o);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  check(rejected, "mass above capacity accepted");
  // A total summed in a loop is off by up to one rounding per mass: on a thousand sources, a
  // hundred roundings above the total is that total, two thousand are beyond it.
  {
    const int n = 1000;
    const std::vector<double> ones(n, 1.0), costs(n, 1.0);
    const double eps = std::numeric_limits<double>::epsilon(), big = 2 * n;
    o.transported_mass = n * (1 + 100 * eps);
    const auto p = deblais::solveMatrix(deblais::DenseMatrix{costs.data(), n, 1}, ones.data(), &big, o);
    check(p.status == deblais::Status::optimal && p.transported_mass == n && p.cost == n,
          "total summed in a loop refused");
    o.transported_mass = n * (1 + 2000 * eps);
    rejected = false;
    try {
      deblais::solveMatrix(deblais::DenseMatrix{costs.data(), n, 1}, ones.data(), &big, o);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    check(rejected, "mass far above the total accepted");
  }

  const double zeros[] = {0, 0};
  o.transported_mass = 0;
  o.potentials = false;
  const auto empty = deblais::solveMatrix(deblais::DenseMatrix{C, 2, 2}, zeros, zeros, o);
  check(empty.size() == 0 && empty.cost == 0 && empty.transported_mass == 0 && !empty.potential_mass &&
            empty.potential_source.empty(),
        "empty partial transport");
  return 0;
}
