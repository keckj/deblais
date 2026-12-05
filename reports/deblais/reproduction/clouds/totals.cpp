// Replays the integer-mass generator of bench.cpp (seed 1, one run) without
// solving and prints the common total of the two clouds. The total depends on
// the standard library's distributions; the campaign was compiled with g++ 14.2.
//   g++ -std=c++17 -O2 totals.cpp -o /tmp/totals && /tmp/totals 2 100000000
#include <cstdio>
#include <cstdlib>
#include <random>
int main(int argc, char** argv) {
  if (argc != 3) return std::fprintf(stderr, "usage: totals DIM N\n"), 2;
  const int dim = std::atoi(argv[1]);
  const std::size_t n = std::strtoull(argv[2], nullptr, 10);
  std::mt19937_64 rng(1);
  std::uniform_real_distribution<double> uniform(0, 1);
  for (std::size_t k = 0; k < 2 * n * dim; ++k) (void)uniform(rng);  // coordinates of both clouds
  std::uniform_int_distribution<int> draw(1, 10);
  long long total = 0;
  for (std::size_t k = 0; k < n; ++k) total += draw(rng);  // source masses; bench.cpp balances the target to them
  std::printf("dim %d  n %zu  total %lld\n", dim, n, total);
}
