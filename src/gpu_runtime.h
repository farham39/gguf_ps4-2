/* gpu_runtime.h - low-level PS4 GCN/GnmDriver compute runtime (phase 2).
 *
 * The runtime owns the GPU-visible direct-memory pool, builds PM4 command
 * buffers for compute dispatches, loads the precompiled GCN kernel and
 * submits work through libSceGnmDriver.  On builds without PS4LLM_HAVE_GPU
 * (host tests) every entry point is a harmless stub.
 *
 * Phase 2 wires the runtime + a built-in compute self-test kernel so the
 * console can validate GPU execution independently of the model code.
 */
#ifndef PS4LLM_GPU_RUNTIME_H
#define PS4LLM_GPU_RUNTIME_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int      available;        /* runtime compiled in (PS4LLM_HAVE_GPU) */
    int      initialized;      /* direct-memory pool mapped + init state ready */
    int      selftest_ran;
    int      selftest_passed;
    int      last_error_code;  /* sceGnm error / errno-like code, 0 = none */
    uint64_t pool_bytes;
    uint64_t pool_used;
    char     last_error[192];
} gpu_runtime_info;

/* 1 when this build contains the PS4 GCN runtime. */
int gpu_runtime_available(void);

/* 1 after a successful compute self-test. */
int gpu_runtime_selftest_ok(void);

/* Build the GNM default hardware state (and the small self-test pool) if it
 * is not ready yet.  Returns 0 on success, -1 on failure (message in err). */
int gpu_runtime_ensure(char *err, size_t errsz);

/* ------------------------------------------------------------ command buffers
 * The model backend builds one PM4 command buffer per CPU/GPU sync point.
 * The caller owns the buffer memory (it must be GPU-visible, e.g. from
 * gpu_pool); the runtime appends the dispatch packets and submits.
 */
typedef struct {
    uint32_t *w;
    uint32_t  cap;
    uint32_t  n;
    int       ovf;
} gpu_cmdbuf;

/* Start a command buffer: copy the default hardware state and the compute
 * prologue.  Returns 0 on success. */
int gpu_cmd_begin(gpu_cmdbuf *cb, void *mem, size_t bytes);

/* Append one compute dispatch.  code_addr is the GPU address of the kernel
 * entry point; args/args_size is the kernarg segment. */
int gpu_cmd_dispatch(gpu_cmdbuf *cb, uint64_t code_addr,
                     uint32_t rsrc1, uint32_t rsrc2, uint32_t user_sgprs,
                     const void *args, uint32_t args_size, uint32_t grid_x);

/* Finish the buffer, submit it and wait for the completion label (watchdog
 * inside).  Returns 0 on success, -1 on failure (message in detail). */
int gpu_cmd_submit(gpu_cmdbuf *cb, char *detail, size_t detailsz);

/* Run the built-in compute self-test: two chained GPU dispatches
 * (out = a + b*scale, then tmp = out + b*scale) per submission, two
 * submissions with CPU-rewritten inputs, results verified on the CPU.
 * Returns 0 on success, -1 on failure (reason in detail /
 * gpu_runtime_status()).  Lazy-initialises the runtime on first use. */
int gpu_runtime_selftest(char *detail, size_t detailsz);

/* Copy the runtime state (safe on all builds). */
void gpu_runtime_info_get(gpu_runtime_info *out);

/* One-line cached status for /health and logs; never initialises the GPU. */
const char *gpu_runtime_status(void);

/* Release the GPU direct-memory pool (used by /api/gpu/release and shutdown). */
void gpu_runtime_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif
