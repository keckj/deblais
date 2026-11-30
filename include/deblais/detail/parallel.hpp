// SPDX-License-Identifier: MIT OR Apache-2.0
//
// OpenMP when the translation unit is compiled with it, otherwise serial
// stand-ins for the few runtime calls of the library: deblais builds and
// gives the same results without OpenMP, on one thread.
#ifndef DEBLAIS_DETAIL_PARALLEL_HPP
#define DEBLAIS_DETAIL_PARALLEL_HPP

#include <atomic>

/// OpenMP directive that vanishes without OpenMP, so that a serial build
/// stays free of unknown pragma warnings: DEBLAIS_OMP(parallel for) is
/// `#pragma omp parallel for`.
#define DEBLAIS_PRAGMA_(...) _Pragma(#__VA_ARGS__)
#ifdef _OPENMP
#define DEBLAIS_OMP(...) DEBLAIS_PRAGMA_(omp __VA_ARGS__)
#else
#define DEBLAIS_OMP(...)
#endif

#ifdef _OPENMP
#include <omp.h>
#else
namespace deblais::detail {
  inline int omp_get_max_threads() { return 1; }
  inline int omp_get_num_threads() { return 1; }
  inline int omp_get_thread_num() { return 0; }
  inline int omp_in_parallel() { return 0; }
  inline void omp_set_num_threads(int) {}
  inline int omp_get_max_active_levels() { return 1; }
  inline void omp_set_max_active_levels(int) {}
}  // namespace deblais::detail
#endif

namespace deblais::detail {

  inline bool stopRequested(const std::atomic<bool>* stop) {
    return stop && stop->load(std::memory_order_relaxed);
  }

  /// Threads of the next parallel region.
  inline int maxThreads() { return omp_get_max_threads(); }

  /// Sets the number of OpenMP threads for the lifetime of the object.
  class ThreadScope {
   public:
    explicit ThreadScope(int threads) : _previous(omp_get_max_threads()) {
      if (threads > 0) omp_set_num_threads(threads);
    }
    ~ThreadScope() { omp_set_num_threads(_previous); }
    ThreadScope(const ThreadScope&) = delete;
    ThreadScope& operator=(const ThreadScope&) = delete;

   private:
    int _previous;
  };

}  // namespace deblais::detail

#endif
