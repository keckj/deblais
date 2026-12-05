// deblais on an instance of instance.h. The time is that of the complete
// solve() call, from the coordinates and masses to the plan.
//   deblais N SEED shared|distinct
#include <chrono>

#include <deblais/deblais.hpp>

#include "instance.h"

int main(int argc, char **argv) {
  const Instance I = instanceFromArguments(argc, argv);
  const auto t0 = std::chrono::steady_clock::now();
  const deblais::Plan plan =
      deblais::solve(2, deblais::Cloud(I.x.data(), I.n, I.a.data()), deblais::Cloud(I.y.data(), I.n, I.b.data()));
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const bool optimal = plan.status == deblais::Status::optimal;
  std::printf("deblais version=%s family=%s n=%d seed=%u threads=%d instance=%016llx method=%d support=%zu time=%.9fs cost=%.17g "
              "maxrss_kb=%ld %s\n",
              deblais::version, I.distinct ? "distinct" : "shared", I.n, I.seed, plan.stats.threads,
              (unsigned long long)fingerprint(I), (int)plan.method, plan.source.size(), wall, plan.cost, peakResidentKilobytes(),
              optimal ? "optimal" : "stalled");
  return optimal ? 0 : 1;
}
