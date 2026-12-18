/* gpu_plan.h - GPU capability planner for GGUF models (phase 3).
 *
 * The planner is deliberately separate from the runtime and from the
 * kernel set: it reads the GGUF directory, checks architecture, tensor
 * shapes/types, RoPE mode and memory budget, and explains why a model is or
 * is not runnable on the GPU.
 */
#ifndef PS4LLM_GPU_PLAN_H
#define PS4LLM_GPU_PLAN_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Direct-memory budget for the GPU pool (weights + activations + command
 * buffer).  Larger models fall back to the CPU engine. */
#define GPU_PLAN_MAX_POOL_BYTES (3584ull << 20)

typedef struct {
    int      supported;        /* 1 only when the GPU backend can run it */
    int      inspected;        /* 1 when the GGUF directory was parsed */
    char     arch[64];
    char     quant[32];
    int      file_type;
    int      n_layers;
    int      n_embd;
    int      n_ff;
    int      n_heads;
    int      n_kv_heads;
    int      n_vocab;
    int      head_dim;
    double   rope_freq_base;
    double   rms_eps;
    uint64_t n_tensors;
    uint64_t weight_bytes;     /* tensor payload bytes in the file */
    uint64_t store_bytes;      /* bytes the weights occupy in the GPU pool */
    uint64_t kv_cache_bytes;   /* KV cache in CPU RAM (F32, n_ctx) */
    uint64_t act_bytes;        /* activation buffers in the GPU pool */
    uint64_t pool_bytes;       /* total GPU pool requirement */
    uint64_t total_bytes;      /* pool + KV cache */
    int      unknown_tensors;  /* tensors with an unknown type/shape */
    int      n_ctx_effective;
    char     reason[256];      /* human-readable decision / blocker */
} gpu_model_plan;

/* Inspect model_path and fill out.  n_ctx is the desired context size
 * (<= 0 uses the model's training context, capped at 4096).
 * Returns 0 when the file was readable (out->supported tells the verdict),
 * -1 when the file could not be inspected. */
int gpu_plan_evaluate(const char *model_path, int n_ctx, gpu_model_plan *out);

/* Short description of the compiled GPU kernel set (for logs / UI). */
const char *gpu_plan_kernel_set(void);

#ifdef __cplusplus
}
#endif

#endif
