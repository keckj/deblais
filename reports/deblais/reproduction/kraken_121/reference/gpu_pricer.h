// Full pricing pass on the GPU for the squared Euclidean cost (see colgen_simplex.h).
//
// For every row i, returns the (at most) K arcs with the smallest reduced cost
//   rc(i, j) = |x_i - y_j|^2 + u[i] - (ku[i] == 0 ? v0[j] : v1[j])
// among those with rc < -tol. Nothing is stored per arc: O(n1 + n2) memory.
//
// Build: nvcc -O3 -c gpu_pricer.cu, link with -lcudart.

#ifndef GPU_PRICER_H
#define GPU_PRICER_H

struct GpuPricer;

/// x: n1 points, y: n2 points, both interleaved (D coordinates per point, D <= 4)
GpuPricer *gpu_pricer_create(const double *x, int n1, const double *y, int n2, int D);
void gpu_pricer_destroy(GpuPricer *p);

/// float_filter: reduced costs are first computed in float32 and only the arcs
/// that may be below the threshold (rigorous error bound) are recomputed in
/// double. The result is the same as without the filter.
/// out_cnt: n1 counts, out_j / out_rc: n1 * K entries (row i at i * K, sorted by rc).
/// Returns the time spent on the device (seconds), transfers included.
double gpu_pricer_price(GpuPricer *p, const double *u, const signed char *ku, const double *v0, const double *v1,
                        double tol, int K, bool float_filter, int *out_cnt, int *out_j, double *out_rc);

/// Number of arcs recomputed in double during the last pass with the float filter
unsigned long long gpu_pricer_last_double_evals(const GpuPricer *p);

#endif
