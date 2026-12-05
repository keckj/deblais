// The instances of the comparison with Bonneel's network simplex, shared by
// bonneel.cpp and deblais.cpp.
//
// Sites are drawn in [0, 100)^2 from std::mt19937_64, whose output sequence
// is fixed by the C++ standard. The masses of a cloud are positive integers
// that add up to 2^40, scaled by 2^-40: every partial sum is a binary64
// number, so both clouds have total mass one exactly, in any summation
// order, and the flows of a simplex method are computed without rounding.
#ifndef BONNEEL_COMPARISON_INSTANCE_H
#define BONNEEL_COMPARISON_INSTANCE_H

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <sys/resource.h>

struct Instance {
  int n = 0;
  bool distinct = false;
  unsigned seed = 0;
  std::vector<double> x, y;  // 2 n coordinates each, site after site
  std::vector<double> a, b;  // n positive masses each, both with sum one
};

inline std::vector<double> exactMasses(std::mt19937_64 &rng, int n) {
  const uint64_t total = uint64_t(1) << 40;
  std::vector<uint64_t> weight(n), units(n);
  uint64_t sum = 0, used = 0;
  for (uint64_t &w : weight) sum += w = (rng() >> 44) + 1;  // 1 to 2^20
  for (int i = 0; i < n; ++i) used += units[i] = weight[i] * total / sum;  // at most 2^60
  for (int i = 0; used < total; ++i, ++used) ++units[i];  // fewer than n units are left
  std::vector<double> mass(n);
  for (int i = 0; i < n; ++i) mass[i] = std::ldexp((double)units[i], -40);
  return mass;
}

// family "shared": both measures on the same sites; "distinct": two clouds.
inline Instance makeInstance(int n, unsigned seed, bool distinct) {
  Instance I;
  I.n = n;
  I.distinct = distinct;
  I.seed = seed;
  std::mt19937_64 rng(seed);
  const auto coordinate = [&rng] { return (double)(rng() >> 11) * 0x1p-53 * 100.; };
  I.x.resize((size_t)n * 2);
  for (double &v : I.x) v = coordinate();
  if (distinct) {
    I.y.resize((size_t)n * 2);
    for (double &v : I.y) v = coordinate();
  } else {
    I.y = I.x;
  }
  I.a = exactMasses(rng, n);
  I.b = exactMasses(rng, n);
  double sa = 0, sb = 0;
  for (int i = 0; i < n; ++i) {
    sa += I.a[i];
    sb += I.b[i];
    if (!(I.a[i] > 0 && I.b[i] > 0)) std::abort();
  }
  if (sa != 1. || sb != 1.) std::abort();
  return I;
}

// FNV-1a over the bytes of the instance: both programs print it.
inline uint64_t fingerprint(const Instance &I) {
  uint64_t h = 1469598103934665603ull;
  const auto mix = [&h](const std::vector<double> &v) {
    const unsigned char *p = (const unsigned char *)v.data();
    for (size_t k = 0; k < v.size() * sizeof(double); ++k) h = (h ^ p[k]) * 1099511628211ull;
  };
  mix(I.x);
  mix(I.y);
  mix(I.a);
  mix(I.b);
  return h;
}

inline long peakResidentKilobytes() {
  struct rusage r;
  getrusage(RUSAGE_SELF, &r);
  return r.ru_maxrss;
}

// program N SEED shared|distinct
inline Instance instanceFromArguments(int argc, char **argv) {
  if (argc != 4 || (std::strcmp(argv[3], "shared") && std::strcmp(argv[3], "distinct"))) {
    std::fprintf(stderr, "usage: %s N SEED shared|distinct\n", argv[0]);
    std::exit(2);
  }
  return makeInstance(std::atoi(argv[1]), (unsigned)std::atoi(argv[2]), !std::strcmp(argv[3], "distinct"));
}

#endif
