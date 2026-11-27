// SPDX-License-Identifier: MIT OR Apache-2.0
// Two translation units include the whole library: every definition of the
// headers must be inline or a template.
#include <deblais/deblais.hpp>

double costB();

int main() {
  const std::vector<double> x = {0, 0, 1, 0}, y = {0, 1, 1, 1};
  return deblais::solve(2, x, y).cost == costB() ? 0 : 1;
}
