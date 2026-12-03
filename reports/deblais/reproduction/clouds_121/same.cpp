// deblais on the very instance of network_simplex/bench.cpp (makeInstance,
// then hilbertSort when asked): same rand() sequence, same points in
// [0, 100]^2, same random masses normalized to 1.
//   deblais_same N SEED same|distinct hilbert|raw [random|uniform]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include <deblais/deblais.hpp>

static uint32_t hilbertIndex(double fx, double fy) {
  uint32_t x = (uint32_t)std::min(65535., std::max(0., fx * 65536.));
  uint32_t y = (uint32_t)std::min(65535., std::max(0., fy * 65536.));
  uint32_t d = 0;
  for (uint32_t s = 32768; s > 0; s >>= 1) {
    const uint32_t rx = (x & s) ? 1 : 0, ry = (y & s) ? 1 : 0;
    d += s * s * ((3 * rx) ^ ry);
    if (!ry) {
      if (rx) {
        x = s - 1 - x;
        y = s - 1 - y;
      }
      std::swap(x, y);
    }
  }
  return d;
}

static void hilbertSort(std::vector<double> &pts, std::vector<double> &mass, double lo, double hi) {
  const int n = (int)mass.size();
  std::vector<std::pair<uint32_t, int> > key(n);
  for (int i = 0; i < n; ++i)
    key[i] = std::make_pair(hilbertIndex((pts[2 * i] - lo) / (hi - lo), (pts[2 * i + 1] - lo) / (hi - lo)), i);
  std::sort(key.begin(), key.end());
  std::vector<double> p(pts.size()), m(n);
  for (int i = 0; i < n; ++i) {
    p[2 * i] = pts[2 * key[i].second];
    p[2 * i + 1] = pts[2 * key[i].second + 1];
    m[i] = mass[key[i].second];
  }
  pts.swap(p);
  mass.swap(m);
}

int main(int argc, char **argv) {
  if (argc < 5) return std::fprintf(stderr, "usage: %s N SEED same|distinct hilbert|raw\n", argv[0]), 2;
  const int n = (int)std::atof(argv[1]);
  const unsigned seed = (unsigned)std::atoi(argv[2]);
  const bool distinct = !std::strcmp(argv[3], "distinct"), hilbert = !std::strcmp(argv[4], "hilbert");
  const bool uniform = argc > 5 && !std::strcmp(argv[5], "uniform");

  // makeInstance(n, n, seed, distinct, uniform = false)
  srand(seed);
  std::vector<double> x((size_t)n * 2), y, a(n), b(n);
  for (double &v : x) v = rand() * 100. / (double)RAND_MAX;
  if (distinct) {
    y.resize((size_t)n * 2);
    for (double &v : y) v = rand() * 100. / (double)RAND_MAX;
  } else {
    y = x;
  }
  double s = 0;
  for (double &v : a) s += v = uniform ? 1. : rand() / (double)RAND_MAX;
  for (double &v : a) v /= s;
  s = 0;
  for (double &v : b) s += v = uniform ? 1. : rand() / (double)RAND_MAX;  // bench.cpp stores -b
  for (double &v : b) v /= s;
  if (hilbert) {
    hilbertSort(x, a, 0, 100.0001);
    hilbertSort(y, b, 0, 100.0001);
  }

  const auto t0 = std::chrono::steady_clock::now();
  const deblais::Plan plan = deblais::solve(2, deblais::Cloud(x.data(), n, a.data()), deblais::Cloud(y.data(), n, b.data()));
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("deblais n=%d seed=%u %s %s %s threads=%d method=%d time=%.9fs solver=%.9fs cost=%.15g %s\n", n, seed,
              argv[3], argv[4], uniform ? "uniform" : "random", plan.stats.threads, (int)plan.method, wall, plan.stats.seconds, plan.cost,
              plan.status == deblais::Status::optimal ? "optimal" : "stalled");
  return 0;
}
