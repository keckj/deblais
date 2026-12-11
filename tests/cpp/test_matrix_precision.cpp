// SPDX-License-Identifier: MIT OR Apache-2.0
#include <deblais/custom_cost.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(bool pass, const char* message) {
  if (!pass) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
  }
}

double flow(const deblais::Plan& p, int i, int j) {
  for (std::size_t k = 0; k < p.size(); ++k)
    if (p.source[k] == i && p.target[k] == j) return p.mass[k];
  return 0;
}

void massToleranceRange() {
  const double zeros[4] = {};
  const auto accepts = [&](const double* a, int n, const double* b, int m, double tolerance) {
    deblais::MatrixOptions o;
    o.mass_tolerance = tolerance;
    o.flows = deblais::Flows::real;
    o.threads = 1;
    try {
      deblais::solveMatrix(deblais::DenseMatrix{zeros, n, m}, a, b, o);
      return true;
    } catch (const std::invalid_argument& e) {
      if (std::string(e.what()).find("total masses differ") == std::string::npos) throw;
      return false;
    }
  };

  const double u = std::numeric_limits<double>::denorm_min(), twice = 2 * u;
  const double third = 1. / 3., t = 0x1p-54;
  const double extra[] = {1, t}, one[] = {.75, .25};
  for (bool reverse : {false, true}) {
    const auto test = [&](const double* a, int n, const double* b, int m, double tol) {
      return reverse ? accepts(b, m, a, n, tol) : accepts(a, n, b, m, tol);
    };
    check(!test(&u, 1, &twice, 1, .3) && test(&u, 1, &twice, 1, .5),
          "subnormal mass difference at a relative tolerance");
    for (double unit : {u, std::numeric_limits<double>::min(), 1.}) {
      const double a = 2 * unit, b = 3 * unit;
      check(!test(&a, 1, &b, 1, third) && test(&a, 1, &b, 1, std::nextafter(third, 1.)),
            "mass tolerance bracket around one third");
    }
    check(!test(nullptr, 1, extra, 2, 0) && !test(nullptr, 1, extra, 2, std::nextafter(t, 0.)) &&
              test(nullptr, 1, extra, 2, t) && test(nullptr, 1, one, 2, 0),
          "implicit unit mass and explicit total with a rounding tail");
  }
}

// The potentials of an optimal plan can be far above its cost: the roundoff of the dual then has
// their scale, and the plan is optimal all the same.
void potentialsAboveTheCost() {
  deblais::MatrixOptions o;
  o.flows = deblais::Flows::real;
  o.threads = 1;
  // Dear arcs that carry little: the potentials have their prices, 550 and 1000, for a cost of 0.004.
  const double e = 0x1p-20, big = 500, small = 0.001;
  const double chain[] = {small, 2 * big, 2 * big, big, 0.7 * small, 2 * big, 2 * big, 1.1 * big, 1.3 * small};
  const double a[] = {1, 1, 1}, b[] = {1 + e, 1 + e, 1 - 2 * e};
  const auto dear = deblais::solveMatrix(deblais::DenseMatrix{chain, 3, 3}, a, b, o);
  check(dear.status == deblais::Status::optimal && dear.size() == 5 && flow(dear, 2, 0) == e && flow(dear, 2, 1) == e &&
            dear.potential_target[0] - dear.potential_target[2] > big,
        "a dear arc of small flow leaves the plan optimal");

  // Two blocks that only arcs of price 1e8 join: the simplex leaves this price between their
  // potentials.
  const int rows[] = {2, 98}, cols[] = {3, 147}, n = 100, m = 150;
  std::vector<double> prices((std::size_t)n * m, 1e8), supply(n), demand(m);
  for (int block = 0, i0 = 0, j0 = 0; block < 2; i0 += rows[block], j0 += cols[block], ++block) {
    for (int i = i0; i < i0 + rows[block]; ++i) {
      supply[i] = 0.375 * cols[block];
      for (int j = j0; j < j0 + cols[block]; ++j) prices[(std::size_t)i * m + j] = ((i * 7 + j * 13) % 17 + 1) / 17.;
    }
    for (int j = j0; j < j0 + cols[block]; ++j) demand[j] = 0.375 * rows[block];
  }
  const auto blocks = deblais::solveMatrix(deblais::DenseMatrix{prices.data(), n, m}, supply.data(), demand.data(), o);
  double dual = 0;
  for (int i = 0; i < n; ++i) dual += supply[i] * blocks.potential_source[i];
  for (int j = 0; j < m; ++j) dual += demand[j] * blocks.potential_target[j];
  check(blocks.status == deblais::Status::optimal && blocks.cost < 400 && std::abs(dual - blocks.cost) < 1e-3,
        "two blocks apart leave the plan optimal");
}
}  // namespace

int main() {
  massToleranceRange();
  potentialsAboveTheCost();
  deblais::MatrixOptions o;
  o.mass_tolerance = 1;
  o.threads = 1;
  const std::int64_t offsets[] = {0, 2, 4}, indices[] = {0, 1, 0, 1};
  const std::int64_t diag_offsets[] = {0, 1, 2}, diag_indices[] = {0, 1};
  const double C[] = {0, 0x1p60, 0x1p60, 0}, zero[] = {0, 0};
  for (int exponent : {-600, 600}) {
    const double s = std::ldexp(1., exponent);
    const double a[] = {s, s}, b[] = {s, std::nextafter(s, 2 * s)};
    for (bool implicit_source : {false, true}) {
      const auto* source = implicit_source ? nullptr : a;
      const double unit = implicit_source ? 0.5 : s;
      const double cross = std::nextafter(unit * 0x1p-53, 0.);
      for (const auto& p : {deblais::solveMatrix(deblais::DenseMatrix{C, 2, 2}, source, b, o),
                            deblais::solveMatrix(deblais::CsrMatrix{C, offsets, indices, 4, 2, 2}, source, b, o),
                            deblais::solveCost(
                                2, 2, [&](int i, int j) { return C[2 * i + j]; }, source, b, o)}) {
        check(p.status == deblais::Status::optimal && p.cost == cross * C[1], "normalized matrix objective");
        check(p.size() == 3 && flow(p, 0, 0) == std::nextafter(unit, 0.) && flow(p, 0, 1) == cross &&
                  flow(p, 1, 1) == unit,
              "normalized matrix cut shipments");
      }
      bool rejected = false;
      try {
        deblais::solveMatrix(deblais::CsrMatrix{zero, diag_offsets, diag_indices, 2, 2, 2}, source, b, o);
      } catch (const std::invalid_argument& e) {
        rejected = std::string(e.what()).find("infeasible") != std::string::npos;
      }
      check(rejected, "deficient diagonal support");
    }
    const auto implicit_target = deblais::solveMatrix(deblais::DenseMatrix{C, 2, 2}, b, nullptr, o);
    check(flow(implicit_target, 1, 0) == s * 0x1p-53 && implicit_target.cost == 128 * s, "implicit target cut");
  }

  // Large affine offsets preserve the optimizer. The one-unit cycle price
  // is smaller than the absolute tolerance on either row's public duals.
  const double K = 0x1p52, shifted[] = {K, K + 1, -K, -K};
  const double supply[] = {2, 4}, demand[] = {3, 3};
  for (int sign : {-1, 1})
    for (bool transposed : {false, true}) {
      double prices[4];
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) prices[2 * i + j] = sign * shifted[transposed ? 2 * j + i : 2 * i + j];
      const auto* a = transposed ? demand : supply;
      const auto* b = transposed ? supply : demand;
      for (const auto& p : {deblais::solveMatrix(deblais::DenseMatrix{prices, 2, 2}, a, b, o),
                            deblais::solveMatrix(deblais::CsrMatrix{prices, offsets, indices, 4, 2, 2}, a, b, o),
                            deblais::solveCost(
                                2, 2, [&](int i, int j) { return prices[2 * i + j]; }, a, b, o)}) {
        check(p.status == deblais::Status::optimal && p.stats.max_violation == 0, "offset price certificate");
        check(flow(p, 0, 0) == (sign > 0 ? 2 : 0) && p.cost == (sign > 0 ? -2 * K : 2 * K - 2),
              "signed one-unit cycle selects the correct basis");
      }
    }

  const double large[] = {0x1p600, 0x1p600}, small[] = {0x1p-600, 0x1p-600};
  const double signed_prices[] = {-0x1p600, 0x1p600};
  const auto cancel =
      deblais::solveMatrix(deblais::CsrMatrix{signed_prices, diag_offsets, diag_indices, 2, 2, 2}, large, small, o);
  check(cancel.status == deblais::Status::optimal && cancel.size() == 2 && cancel.cost == 0 &&
            flow(cancel, 0, 0) == large[0] && flow(cancel, 1, 1) == large[1],
        "large signed products cancel");
  const double tiny_prices[] = {0x1p-475, 0x1p-475};
  const auto tiny =
      deblais::solveMatrix(deblais::CsrMatrix{tiny_prices, diag_offsets, diag_indices, 2, 2, 2}, small, small, o);
  check(tiny.status == deblais::Status::optimal && tiny.cost == std::numeric_limits<double>::denorm_min(),
        "two half-subnormal shipments sum to a representable cost");
  const double denorm = std::numeric_limits<double>::denorm_min(), raw[] = {denorm, denorm};
  const auto normalized = deblais::solveMatrix(deblais::DenseMatrix{C, 2, 2}, nullptr, raw, o);
  check(normalized.status == deblais::Status::optimal && flow(normalized, 0, 0) == 0.5 && flow(normalized, 1, 1) == 0.5,
        "subnormal target normalization");
  return 0;
}
