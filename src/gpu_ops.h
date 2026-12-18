/* gpu_ops.h - transformer ops for the PS4 GPU backend.
 *
 * On the PS4 these append compute dispatches to a PM4 command buffer and are
 * flushed at CPU/GPU sync points.  In host emulation builds the same calls run
 * reference C implementations, so the whole inference path can be tested on a
 * PC without a console.
 */
#ifndef PS4LLM_GPU_OPS_H
#define PS4LLM_GPU_OPS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Weight storage types (ggml type ids). */
#define GPU_TYPE_F32  0u
#define GPU_TYPE_F16  1u
#define GPU_TYPE_Q4_0 2u
#define GPU_TYPE_Q8_0 8u

typedef struct gpu_ops gpu_ops;

/* Reserve the kernel code + command buffer + kernarg arena from the pool.
 * Call gpu_pool_reserve() first. */
gpu_ops *gpu_ops_create(char *err, size_t errsz);
void     gpu_ops_destroy(gpu_ops *o);

/* Start a new command buffer / kernarg arena. */
int gpu_ops_begin(gpu_ops *o);

/* Submit pending dispatches and wait for the GPU.  No-op when nothing is
 * pending. */
int gpu_ops_flush(gpu_ops *o, char *err, size_t errsz);

/* y[n_out] = W[n_out][n_in] * x[n_in].  w is stored as `type`. */
int gpu_ops_matvec(gpu_ops *o, float *y, const void *w, uint32_t type,
                   const float *x, uint32_t n_in, uint32_t n_out);

/* y[i] = x[i] / rms(x) * w[i] */
int gpu_ops_rmsnorm(gpu_ops *o, float *y, const float *x, const float *w,
                    uint32_t n, float eps);

/* Adjacent-pair RoPE on q (n_q heads) and k (n_k heads). */
int gpu_ops_rope(gpu_ops *o, float *q, float *k,
                 const float *cs, const float *sn,
                 int n_q, int n_k, int head_dim);

/* y[i] = a[i] + b[i] */
int gpu_ops_add(gpu_ops *o, float *y, const float *a, const float *b, uint32_t n);

/* 1 when ops run on GCN hardware, 0 for the host reference implementation. */
int gpu_ops_is_gpu(const gpu_ops *o);
const char *gpu_ops_backend(const gpu_ops *o);

#ifdef __cplusplus
}
#endif

#endif
