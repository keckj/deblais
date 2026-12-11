// SPDX-License-Identifier: MIT OR Apache-2.0
#include <deblais/deblais.hpp>

double costB();  // called from odr_a.cpp

double costB() {
  const std::vector<double> x = {0, 0, 1, 0}, y = {0, 1, 1, 1};
  return deblais::solve(2, x, y).cost;
}
