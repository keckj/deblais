// A small marginal error can force one unit of additional transport cost.
#include <deblais/certificate.hpp>
#include <deblais/version.hpp>
#include <cstdio>

int main() {
  constexpr double length = 0x1p16, epsilon = 0x1p-32;
  const double x[] = {0, 0, length, 0}, y[] = {0, 1, length, 1};
  const double a[] = {1, 1}, b[] = {1 + epsilon, 1 - epsilon};
  const deblais::Cloud source{x, 2, a}, target{y, 2, b};
  std::puts("version,plan,primal,dual,gap,marginal_error,local_marginal_error,dual_violation,feasible_gap,marginal_cost_bound,accept_default,accept_zero");
  for (bool repaired : {false, true}) {
    deblais::Plan p;
    if (repaired) {
      p.source = {0, 1, 1}; p.target = {0, 0, 1}; p.mass = {1, epsilon, 1 - epsilon};
      p.potential_source = {1 - length * length, 1}; p.potential_target = {length * length, 0};
    } else {
      p.source = {0, 1}; p.target = {0, 1}; p.mass = {1, 1};
      p.potential_source = {1, 1}; p.potential_target = {0, 0};
    }
    const auto c = deblais::certify<2>(source, target, p);
    std::printf("%s,%s,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%d\n",
                DEBLAIS_VERSION_STRING, repaired ? "repaired" : "diagonal", c.primal, c.dual, c.gap,
                c.marginal_error, c.local_marginal_error, c.dual_violation, c.feasible_gap,
                c.marginal_cost_bound, c.optimal(), c.optimal(0));
    const double optimum = 2 + epsilon * length * length;
    if (c.primal != (repaired ? optimum : 2) || c.primal != c.dual ||
        c.gap != 0 || c.dual_violation != 0 || c.feasible_gap != 0 ||
        c.marginal_error != (repaired ? 0 : epsilon / 2) ||
        c.local_marginal_error != (repaired ? 0 : epsilon / (1 - epsilon)) ||
        c.marginal_cost_bound != (repaired ? 0 : epsilon * (length * length + 1) / 2) ||
        c.optimal() != repaired || c.optimal(0) != repaired) return 1;
  }
}
