/* gpu_infer.h - llama-architecture transformer inference on the GPU backend.
 *
 * Model loading:
 *   - GGUF metadata/tensors via gguf.c + the GPU planner (gpu_plan.c)
 *   - weights uploaded to the GPU pool (gpu_tensor.c: native F32/F16/Q4_0/Q8_0,
 *     other quant types converted to F16 with ggml's dequantizer)
 *   - tokenizer / chat template / sampler reused from llama.cpp via a
 *     vocabulary-only model load (no weights, no CPU inference)
 *
 * Forward pass: matvec / rmsnorm / rope / residual add run as GCN dispatches
 * (host builds use reference C implementations); GQA attention + softmax and
 * SiLU are computed on the CPU over the GPU pool buffers.
 */
#ifndef PS4LLM_GPU_INFER_H
#define PS4LLM_GPU_INFER_H

#include "engine.h"

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct gpu_model gpu_model;

/* Load a model.  n_ctx <= 0 uses the model's training context (capped 4096).
 * Returns NULL and fills err on failure. */
gpu_model *gpu_model_load(const char *path, int n_ctx, char *err, size_t errsz);
void       gpu_model_free(gpu_model *m);

const char *gpu_model_name(const gpu_model *m);

/* Run one token at position pos; logits stay in the pool (CPU-readable). */
int gpu_model_forward(gpu_model *m, int token, int pos, char *err, size_t errsz);

/* Benchmark: forward `prefill_tokens` tokens (prefill phase) then
 * `decode_tokens` more (decode phase, growing attention window). */
int gpu_model_bench(gpu_model *m, int prefill_tokens, int decode_tokens,
                    double *prefill_tps, double *decode_tps, char *err, size_t errsz);

/* Chat completion: apply chat template, tokenize, prefill, sample, stream. */
int gpu_model_chat(gpu_model *m, const chat_msg *msgs, int n_msgs,
                   const engine_params *p, engine_token_cb cb, void *ud,
                   int *out_prompt_tokens, int *out_completion_tokens,
                   char *err, size_t errsz);

/* -- observability -- */
int      gpu_model_is_reference(const gpu_model *m);   /* 1 for host reference ops */
double   gpu_model_last_tok_per_sec(const gpu_model *m);
int      gpu_model_n_layers(const gpu_model *m);
int      gpu_model_n_ctx(const gpu_model *m);
uint64_t gpu_model_pool_bytes(const gpu_model *m);
uint64_t gpu_model_store_bytes(const gpu_model *m);
uint64_t gpu_model_pool_used(const gpu_model *m);
uint64_t gpu_model_kv_bytes(const gpu_model *m);
int      gpu_model_quant_f16(const gpu_model *m);       /* 1 if weights were F16-converted */

#ifdef __cplusplus
}
#endif

#endif
