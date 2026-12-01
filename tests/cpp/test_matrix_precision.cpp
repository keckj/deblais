// SPDX-License-Identifier: MIT OR Apache-2.0
#include <deblais/custom_cost.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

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
}  // namespace

int main() {
  deblais::MatrixOptions o;
  o.mass_tolerance = 1;
  o.threads = 1;
  const std::int64_t offsets[] = {0, 2, 4}, indices[] = {0, 1, 0, 1};
  const std::int64_t diag_offsets[] = {0, 1, 2}, diag_indices[] = {0, 1};
  const double C[] = {0, 0x1p60, 0x1p60, 0}, zero[] = {0, 0};
  for (int exponent : {-600, 600}) {
    const double s = std::ldexp(1., exponent);
    const double a[] = {s, s}, b[] = {s, std::nextafter(s, 2*s)};
    for (bool implicit_source : {false, true}) {
      const auto* source = implicit_source ? nullptr : a;
      const double unit = implicit_source ? 0.5 : s;
      const double cross = std::nextafter(unit * 0x1p-53, 0.);
      for (const auto& p : {deblais::solveMatrix(deblais::DenseMatrix{C, 2, 2}, source, b, o),
                            deblais::solveMatrix(deblais::CsrMatrix{C, offsets, indices, 4, 2, 2}, source, b, o),
                            deblais::solveCost(2, 2, [&](int i, int j) { return C[2*i+j]; }, source, b, o)}) {
        check(p.status == deblais::Status::optimal && p.cost == cross * C[1], "normalized matrix objective");
        check(p.size() == 3 && flow(p, 0, 0) == std::nextafter(unit, 0.) &&
              flow(p, 0, 1) == cross && flow(p, 1, 1) == unit, "normalized matrix cut shipments");
      }
      bool rejected = false;
      try { deblais::solveMatrix(deblais::CsrMatrix{zero, diag_offsets, diag_indices, 2, 2, 2}, source, b, o); }
      catch (const std::invalid_argument& e) { rejected = std::string(e.what()).find("infeasible") != std::string::npos; }
      check(rejected, "deficient diagonal support");
    }
    const auto implicit_target = deblais::solveMatrix(deblais::DenseMatrix{C, 2, 2}, b, nullptr, o);
    check(flow(implicit_target, 1, 0) == s * 0x1p-53 && implicit_target.cost == 128*s, "implicit target cut");
  }

  const double large[] = {0x1p600, 0x1p600}, small[] = {0x1p-600, 0x1p-600};
  const double signed_prices[] = {-0x1p600, 0x1p600};
  const auto cancel = deblais::solveMatrix(deblais::CsrMatrix{signed_prices, diag_offsets, diag_indices, 2, 2, 2},
                                          large, small, o);
  check(cancel.status == deblais::Status::optimal && cancel.size() == 2 && cancel.cost == 0 &&
        flow(cancel, 0, 0) == large[0] && flow(cancel, 1, 1) == large[1], "large signed products cancel");
  const double tiny_prices[] = {0x1p-475, 0x1p-475};
  const auto tiny = deblais::solveMatrix(deblais::CsrMatrix{tiny_prices, diag_offsets, diag_indices, 2, 2, 2},
                                        small, small, o);
  check(tiny.status == deblais::Status::optimal && tiny.cost == std::numeric_limits<double>::denorm_min(),
        "two half-subnormal shipments sum to a representable cost");
  const double denorm = std::numeric_limits<double>::denorm_min(), raw[] = {denorm, denorm};
  const auto normalized = deblais::solveMatrix(deblais::DenseMatrix{C, 2, 2}, nullptr, raw, o);
  check(normalized.status == deblais::Status::optimal && flow(normalized, 0, 0) == 0.5 &&
        flow(normalized, 1, 1) == 0.5, "subnormal target normalization");
}
