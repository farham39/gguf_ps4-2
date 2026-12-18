/* gpu_engine.h - PS4 GCN/GnmDriver GPU backend (phase 3/4).
 *
 * The backend executes llama/mistral-architecture GGUF models through the
 * precompiled GCN2 transformer kernels in GPU direct memory.  Loaded models
 * run matvec/RMSNorm/RoPE/residual-add on the GPU (or the reference C ops on
 * host emulation); GQA attention, SiLU and sampling run on the CPU.
 *
 * engine=auto keeps using llama.cpp on the CPU for every model the GPU
 * backend cannot run (or every model, when the GPU backend is unavailable).
 */
#ifndef PS4LLM_GPU_ENGINE_H
#define PS4LLM_GPU_ENGINE_H

#include "engine.h"
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GPU_ENGINE_NAME "gcn-gpu"

typedef struct gpu_engine gpu_engine;

/* 1 when the GPU backend is compiled in (PS4), or when a host build with
 * llama.cpp explicitly enables the reference emulation (PS4LLM_GPU_EMULATE=1). */
int gpu_engine_available(void);

/* 1 when the backend runs the host reference emulation instead of GCN ops. */
int gpu_engine_is_emulated(void);

/* Human-readable status for /health and logs. */
const char *gpu_engine_status(void);

/* Run the built-in GPU compute self-test (2 submissions, CPU verification).
 * Returns 0 on success, -1 on failure; detail receives a short message. */
int gpu_engine_selftest(char *detail, size_t detailsz);

/* 1 when this GGUF can be executed by the current GPU kernel set
 * (architecture, tensor shapes, quantization, direct-memory budget). */
int gpu_engine_supports_model(const char *model_path);

gpu_engine *gpu_engine_load(const engine_config *cfg);
void        gpu_engine_free(gpu_engine *e);
const char *gpu_engine_model_name(const gpu_engine *e);
int         gpu_engine_chat(gpu_engine *e, const chat_msg *msgs, int n_msgs,
                            const engine_params *p, engine_token_cb cb, void *ud,
                            int *out_prompt_tokens, int *out_completion_tokens);
const char *gpu_engine_last_error(void);

/* Telemetry for the loaded GPU model. */
typedef struct {
    int      active;          /* 1 when a GPU model is loaded */
    int      reference;       /* 1 host reference ops (emulation) */
    int      n_layers;
    int      n_ctx;
    int      quant_f16;       /* 1 when weights were converted to F16 */
    double   tok_per_sec;     /* last chat completion generation speed */
    uint64_t pool_bytes;      /* GPU pool size */
    uint64_t store_bytes;     /* weights stored in the GPU pool */
    uint64_t pool_used;       /* bytes handed out from the pool */
    uint64_t kv_bytes;        /* CPU KV cache size */
} gpu_engine_stats;

void gpu_engine_get_stats(const gpu_engine *e, gpu_engine_stats *out);

/* Forward-only benchmark on the loaded GPU model. */
int gpu_engine_bench(gpu_engine *e, int prefill_tokens, int decode_tokens,
                     double *prefill_tps, double *decode_tps);

#ifdef __cplusplus
}
#endif

#endif
