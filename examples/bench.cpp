// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Timing of a solve between two random clouds of the unit cube.
//
//   deblais_bench [--dim=2] [--n=100000] [--m=n] [--masses=uniform|random|integer]
//                 [--method=auto|line|simplex|multiscale|decomposition]
//                 [--threads=0] [--seed=1] [--runs=1] [--flows=auto|real|integer] [--auction=1] [--race-auction=0]
//
// One line per run: sizes, threads, method, seconds, pivots and cost.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include <deblais/deblais.hpp>

int main(int argc, char** argv) {
  int dim = 2, threads = 0, runs = 1;
  std::size_t n = 100000, m = 0;
  unsigned seed = 1;
  std::string masses = "uniform", method = "auto", flows = "auto";
  bool auction = true, race_auction = false;
  for (int k = 1; k < argc; ++k) {
    const std::string arg = argv[k];
    const auto value = [&](const char* key) -> const char* {
      const std::string prefix = std::string("--") + key + "=";
      return arg.compare(0, prefix.size(), prefix) == 0 ? arg.c_str() + prefix.size() : nullptr;
    };
    if (const char* v = value("dim"))
      dim = std::atoi(v);
    else if (const char* v = value("n"))
      n = (std::size_t)std::atof(v);
    else if (const char* v = value("m"))
      m = (std::size_t)std::atof(v);
    else if (const char* v = value("threads"))
      threads = std::atoi(v);
    else if (const char* v = value("seed"))
      seed = (unsigned)std::atoi(v);
    else if (const char* v = value("runs"))
      runs = std::atoi(v);
    else if (const char* v = value("masses"))
      masses = v;
    else if (const char* v = value("method"))
      method = v;
    else if (const char* v = value("flows"))
      flows = v;
    else if (const char* v = value("auction"))
      auction = std::atoi(v) != 0;
    else if (const char* v = value("race-auction"))
      race_auction = std::atoi(v) != 0;
    else {
      std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
      return 2;
    }
  }
  if (m == 0) m = n;

  deblais::Options options;
  options.threads = threads;
  const char* names[] = {"auto", "line", "simplex", "multiscale", "decomposition"};
  int chosen = -1;
  for (int k = 0; k < 5; ++k)
    if (method == names[k]) chosen = k;
  if (chosen < 0 || (masses != "uniform" && masses != "random" && masses != "integer")) {
    std::fprintf(stderr, "unknown method or masses\n");
    return 2;
  }
  options.method = (deblais::Method)chosen;
  options.auction = auction;
  options.race_auction = race_auction;
  if (flows == "real") options.flows = deblais::Flows::real;
  if (flows == "integer") options.flows = deblais::Flows::integer;

  for (int run = 0; run < runs; ++run) {
    std::mt19937_64 rng(seed + run);
    std::uniform_real_distribution<double> uniform(0, 1);
    std::vector<double> x(n * dim), y(m * dim), a, b;
    for (double& v : x) v = uniform(rng);
    for (double& v : y) v = uniform(rng);
    if (masses == "integer") {
      // integers in 1..10 with the same total on both sides, so that integer
      // and real flows solve the very same problem
      std::uniform_int_distribution<int> draw(1, 10);
      a.resize(n);
      b.resize(m);
      long long ta = 0, tb = 0;
      for (double& v : a) ta += (long long)(v = draw(rng));
      for (double& v : b) tb += (long long)(v = draw(rng));
      std::uniform_int_distribution<std::size_t> pick(0, m - 1);
      while (ta != tb) {
        double& v = b[pick(rng)];
        if (ta > tb && v < 10)
          ++v, ++tb;
        else if (ta < tb && v > 1)
          --v, --tb;
      }
    } else if (masses == "random") {
      a.resize(n);
      b.resize(m);
      double ta = 0, tb = 0;
      for (double& v : a) ta += v = 0.1 + uniform(rng);
      for (double& v : b) tb += v = 0.1 + uniform(rng);
      for (double& v : a) v /= ta;
      for (double& v : b) v /= tb;
    }
    const deblais::Cloud source(x.data(), n, a.empty() ? nullptr : a.data());
    const deblais::Cloud target(y.data(), m, b.empty() ? nullptr : b.data());
    try {
      const deblais::Plan plan = deblais::solve(dim, source, target, options);
      const char* race = "";
      if (race_auction) {
        race = " single solve";
        if (plan.stats.auction_won.has_value()) race = *plan.stats.auction_won ? " auction won" : " simplex won";
      }
      std::printf(
          "dim %d  n %zu  m %zu  masses %s  seed %u  threads %d  method %s  %.3f s  (start %.3f s)  "
          "pivots %zu  bids %zu  %s flows  cost %.12g%s  %s\n",
          dim, n, m, masses.c_str(), seed + run, plan.stats.threads, names[(int)plan.method], plan.stats.seconds,
          plan.stats.seconds_start, plan.stats.pivots, plan.stats.auction_bids,
          plan.stats.integer_flows ? "integer" : "real", plan.cost, race,
          plan.status == deblais::Status::optimal ? "optimal" : "stalled");
      std::fflush(stdout);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 1;
    }
  }
  return 0;
}
