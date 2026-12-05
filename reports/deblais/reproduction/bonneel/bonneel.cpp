// Bonneel's network simplex (network_simplex_simple.h) on an instance of
// instance.h, used as in the example program of its repository: full
// bipartite graph, binary64 supplies and costs, 64-bit arc identifiers, arc
// mixing on, squared Euclidean costs stored arc by arc, negative supplies
// on the targets. The time of run() and the time of the set-up before it
// (graph, cost of every arc, supplies) are reported separately.
//   bonneel N SEED shared|distinct
#include <chrono>

#include "instance.h"
#include "network_simplex_simple.h"

int main(int argc, char **argv) {
  using namespace lemon;
  typedef FullBipartiteDigraph Digraph;
  const Instance I = instanceFromArguments(argc, argv);
  const int64_t n = I.n;
  const auto now = [] { return std::chrono::steady_clock::now(); };
  const auto seconds = [](std::chrono::steady_clock::duration d) { return std::chrono::duration<double>(d).count(); };

  const auto t0 = now();
  Digraph di(I.n, I.n);
  NetworkSimplexSimple<Digraph, double, double, int64_t> net(di, true, 2 * I.n, n * n);
  int64_t arc = 0;
  for (int i = 0; i < I.n; ++i)
    for (int j = 0; j < I.n; ++j) {
      const double dx = I.x[2 * i] - I.y[2 * j], dy = I.x[2 * i + 1] - I.y[2 * j + 1];
      net.setCost(di.arcFromId(arc++), dx * dx + dy * dy);
    }
  std::vector<double> demand(I.n);
  for (int j = 0; j < I.n; ++j) demand[j] = -I.b[j];
  net.supplyMap(I.a.data(), I.n, demand.data(), I.n);
  const auto t1 = now();
  const int status = net.run();
  const auto t2 = now();
  const double cost = net.totalCost();
  const char *name = status == net.OPTIMAL ? "optimal" : status == net.INFEASIBLE ? "infeasible" : "unbounded";
  std::printf("bonneel family=%s n=%d seed=%u threads=%d instance=%016llx setup=%.9fs time=%.9fs cost=%.17g maxrss_kb=%ld %s\n",
              I.distinct ? "distinct" : "shared", I.n, I.seed, omp_get_max_threads(), (unsigned long long)fingerprint(I),
              seconds(t1 - t0), seconds(t2 - t1), cost, peakResidentKilobytes(), name);
  return status == net.OPTIMAL ? 0 : 1;
}
