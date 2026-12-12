// SPDX-License-Identifier: MIT OR Apache-2.0
// The published solve used the headers of v1.2.1; the version written below is
// the one of the headers this file is compiled against.
#include <deblais/deblais.hpp>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: solve source.f64 target.f64 output-prefix threads\n";
    return 2;
  }
  auto read = [](const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() <= 0 || f.tellg() % 24) throw std::runtime_error("invalid cloud");
    std::vector<double> p(static_cast<std::size_t>(f.tellg()) / sizeof(double));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(p.data()), p.size() * sizeof(double));
    if (!f) throw std::runtime_error("read failed");
    return p;
  };
  auto x = read(argv[1]), y = read(argv[2]);
  if (x.size() != y.size()) throw std::runtime_error("unequal clouds");
  const std::size_t n = x.size() / 3;
  const std::string out = argv[3];
  deblais::Options options;
  options.threads = std::stoi(argv[4]);
  std::cerr << "Solving " << n << " x " << n << " in 3D with " << options.threads << " threads\n";
  const deblais::Cloud source{x.data(), n}, target{y.data(), n};
  const auto plan = deblais::solve<3>(source, target, options);
  std::cerr << "Solve returned after " << plan.stats.seconds << " s; checking assignment\n";
  if (plan.status != deblais::Status::optimal) throw std::runtime_error("solver did not return optimal");
  std::vector<std::int32_t> sigma(n, -1);
  std::vector<bool> used(n, false);
  for (std::size_t k = 0; k < plan.size(); ++k) {
    if (plan.mass[k] == 0) continue;
    auto i = plan.source[k], j = plan.target[k];
    if (i < 0 || j < 0 || static_cast<std::size_t>(i) >= n || static_cast<std::size_t>(j) >= n || sigma[i] != -1 ||
        used[j] || std::abs(plan.mass[k] * n - 1) > 1e-8)
      throw std::runtime_error("not a uniform bijective assignment");
    sigma[i] = j;
    used[j] = true;
  }
  for (auto j : sigma)
    if (j < 0) throw std::runtime_error("incomplete assignment");
  // Linear diagnostic: the solve already performs its pruned geometric price check.
  // Do not enumerate the 10^12 pairs a second time.
  const auto certificate = deblais::certify<3>(source, target, plan, false);
  if (!certificate.optimal()) throw std::runtime_error("marginal / duality diagnostic failed");
  auto write = [&](const std::string& path, const auto& data) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(data[0]));
    if (!f) throw std::runtime_error("write failed");
  };
  write(out + ".assignment.i32", sigma);
  write(out + ".potential_source.f64", plan.potential_source);
  write(out + ".potential_target.f64", plan.potential_target);
  std::ofstream f(out + ".json");
  f << std::setprecision(17)
    << "{\n  \"version\": \"" << DEBLAIS_VERSION_STRING << "\",\n"
    << "  \"n\": " << n << ",\n  \"dimension\": 3,\n  \"threads\": " << plan.stats.threads
    << ",\n  \"seconds\": " << plan.stats.seconds << ",\n  \"status\": \"optimal\",\n  \"bijection_verified\": true,\n"
    << "  \"cost\": " << plan.cost << ",\n  \"primal_recomputed\": " << certificate.primal
    << ",\n  \"relative_duality_gap\": " << certificate.gap << ",\n  \"marginal_error\": " << certificate.marginal_error
    << ",\n  \"local_marginal_error\": " << certificate.local_marginal_error
    << ",\n  \"solver_max_violation\": " << plan.stats.max_violation
    << ",\n  \"independent_all_pairs_check\": false\n}\n";
  std::cout << "Validated " << n << " pairs; W2 squared = " << plan.cost << "\n";
}
