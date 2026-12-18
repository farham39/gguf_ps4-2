/* gpu_pool.h - GPU-visible memory pool for the model (weights + activations).
 *
 * On the PS4 the pool is mapped direct memory (WC Garlic, type 3) so the GPU
 * can read it with its own addresses.  In host emulation builds the pool is
 * ordinary heap memory and the ops run their reference implementations.
 *
 * The pool is a simple bump allocator: reset it, hand out aligned slices,
 * never free individually.  The app loads one model at a time.
 */
#ifndef PS4LLM_GPU_POOL_H
#define PS4LLM_GPU_POOL_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Reserve a pool of at least `bytes` (rounded up to the platform alignment).
 * Returns 0 on success, -1 on failure (message in err). */
int gpu_pool_reserve(uint64_t bytes, char *err, size_t errsz);

/* Release the pool (safe when not reserved). */
void gpu_pool_release(void);

/* 1 when the pool is mapped GPU direct memory (PS4), 0 for host emulation. */
int gpu_pool_is_gpu(void);

/* 1 when a pool is currently reserved. */
int gpu_pool_reserved(void);

uint8_t *gpu_pool_base(void);
uint64_t gpu_pool_size(void);

/* Reset the bump pointer (keeps the mapping). */
void gpu_pool_reset(void);

/* Allocate `bytes` with `align` alignment from the pool.  NULL on overflow. */
void *gpu_pool_alloc(uint64_t bytes, uint64_t align);

/* GPU address of a pointer inside the pool (identity mapping). */
uint64_t gpu_pool_gpu_addr(const void *p);

/* Bytes handed out so far. */
uint64_t gpu_pool_used(void);

#ifdef __cplusplus
}
#endif

#endif
