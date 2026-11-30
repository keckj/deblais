// SPDX-License-Identifier: MIT OR Apache-2.0
#include <deblais/matrix.hpp>
#include <cblas.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const int n = std::stoi(argv[1]), seed = std::stoi(argv[3]), dim = 10000;
  const std::string family = argv[2];
  deblais::MatrixOptions opts;
  opts.threads = 16;
  if (family == "csr") {
    const auto t0 = Clock::now();
    std::vector<std::int64_t> indptr(n + 1), cols(n);
    std::vector<double> cost(n, 0);
    std::iota(indptr.begin(), indptr.end(), 0);
    for (int i = 0; i < n; ++i) cols[i] = (i + 7 * seed) % n;
    const auto t1 = Clock::now();
    auto p = deblais::solveMatrix(deblais::CsrMatrix{cost.data(), indptr.data(), cols.data(), cost.size(), n, n},
                                  nullptr, nullptr, opts);
    const auto t2 = Clock::now();
    if (p.status != deblais::Status::optimal || p.cost != 0 || p.size() != cols.size()) return 1;
    for (int i = 0; i < n; ++i)
      if (p.target[i] != cols[i] || p.source[i] != i || std::abs(n * p.mass[i] - 1) > 1e-14) return 1;
    std::printf("%d,%s,%d,%.9f,%.9f,%.9f,0,0,0,0,0\n", n, family.c_str(), seed, elapsed(t0,t1), elapsed(t1,t2), elapsed(t0,t2));
    return 0;
  }
  if (family != "random" && family != "uniform") return 2;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uniform(0, 1);
  std::vector<double> x((size_t)n * dim), y(x.size()), a(n, 1./n), b(a);
  for (auto& v : x) v = uniform(rng);
  for (auto& v : y) v = uniform(rng);
  if (family == "random") {
    for (auto* masses : {&a, &b}) {
      double total = 0;
      for (auto& v : *masses) total += v = 0.1 + uniform(rng);
      for (auto& v : *masses) v /= total;
    }
  }
  if (openblas_get_num_threads() != opts.threads) {
    std::fprintf(stderr, "expected %d BLAS threads, got %d\n", opts.threads, openblas_get_num_threads());
    return 1;
  }
  const auto cpu0 = std::clock();
  const auto t0 = Clock::now();
  std::unique_ptr<double[]> c(new double[(size_t)n * n]);
  std::vector<double> xn(n), yn(n);
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i) {
    double sx = 0, sy = 0;
#pragma omp simd reduction(+:sx,sy)
    for (int d = 0; d < dim; ++d) {
      const auto k = (size_t)i * dim + d;
      sx += x[k] * x[k];
      sy += y[k] * y[k];
    }
    xn[i] = sx;
    yn[i] = sy;
  }
  cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, n, dim, -2., x.data(), dim, y.data(), dim, 0., c.get(), n);
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) c[(size_t)i*n+j] += xn[i] + yn[j];
  const auto t1 = Clock::now();
  const auto cpu1 = std::clock();
  auto p = deblais::solveMatrix(deblais::DenseMatrix{c.get(), n, n}, family == "random" ? a.data() : nullptr,
                                family == "random" ? b.data() : nullptr, opts);
  const auto t2 = Clock::now();
  std::vector<double> row(n), col(n);
  long double dual = 0;
  double maxerr = 0, violation = 0;
  for (size_t k = 0; k < p.size(); ++k) {
    if (!(p.mass[k] > 0)) return 1;
    row[p.source[k]] += p.mass[k];
    col[p.target[k]] += p.mass[k];
  }
  for (int i = 0; i < n; ++i) {
    maxerr = std::max({maxerr, std::abs(row[i]-a[i]), std::abs(col[i]-b[i])});
    dual += (long double)a[i]*p.potential_source[i] + (long double)b[i]*p.potential_target[i];
  }
#pragma omp parallel for schedule(static) reduction(max:violation)
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      violation = std::max(violation, p.potential_source[i]+p.potential_target[j]-c[(size_t)i*n+j]);
  const double gap = std::abs((double)dual - p.cost);
  if (p.status != deblais::Status::optimal || !(gap < 1e-8 && violation < 1e-8 && maxerr < 1e-10)) return 1;
  std::printf("%d,%s,%d,%.9f,%.9f,%.9f,%.16g,%.6g,%.6g,%.6g,%.3f\n", n, family.c_str(), seed,
              elapsed(t0,t1), elapsed(t1,t2), elapsed(t0,t2), p.cost, maxerr, gap, violation, double(cpu1-cpu0)/CLOCKS_PER_SEC/elapsed(t0,t1));
}
