/*
 * gpu_engine.c - PS4 GCN/GnmDriver GPU backend (phase 3/4).
 *
 * Loading:
 *   1. gpu_engine_supports_model() runs the GGUF planner (gpu_plan.c).
 *   2. gpu_engine_load() initialises the low-level runtime (gpu_runtime.c:
 *      direct-memory selftest pool, GNM default state, completion label) on
 *      the console, then gpu_model_load() (gpu_infer.c) reserves the model
 *      pool, uploads tensors and opens a vocabulary-only llama.cpp model for
 *      the tokenizer / chat template / sampler.
 *
 * Host builds with llama.cpp can set PS4LLM_GPU_EMULATE=1 to run the same
 * pipeline with the C reference ops (no GCN hardware); every other host
 * build keeps using llama.cpp on the CPU exactly as before.
 */
#include "gpu_engine.h"
#include "gpu_infer.h"
#include "gpu_plan.h"
#include "gpu_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct gpu_engine {
    gpu_model *model;
};

static char g_gpu_err[512] = "GPU backend has not been probed yet";

int gpu_engine_is_emulated(void)
{
#if !defined(PS4LLM_HAVE_GPU) && defined(USE_LLAMA)
    const char *e = getenv("PS4LLM_GPU_EMULATE");
    return e && strcmp(e, "1") == 0;
#else
    return 0;
#endif
}

int gpu_engine_available(void)
{
    return gpu_runtime_available() || gpu_engine_is_emulated();
}

const char *gpu_engine_status(void)
{
    if (gpu_engine_is_emulated())
        return "host reference emulation enabled (PS4LLM_GPU_EMULATE=1): "
               "CPU reference ops, no GCN runtime in this build";
    return gpu_runtime_status();
}

int gpu_engine_selftest(char *detail, size_t detailsz)
{
    if (detail && detailsz) detail[0] = '\0';
    if (!gpu_runtime_available()) {
        if (detail && detailsz)
            snprintf(detail, detailsz, "GPU compute self-test needs the PS4 GCN runtime (%s)",
                     gpu_runtime_status());
        snprintf(g_gpu_err, sizeof(g_gpu_err), "GPU compute self-test needs the PS4 GCN runtime");
        return -1;
    }
    g_gpu_err[0] = '\0';
    int rc = gpu_runtime_selftest(detail, detailsz);
    if (rc != 0) snprintf(g_gpu_err, sizeof(g_gpu_err), "%s", detail ? detail : gpu_runtime_status());
    return rc;
}

int gpu_engine_supports_model(const char *model_path)
{
    if (!model_path || !model_path[0]) {
        snprintf(g_gpu_err, sizeof(g_gpu_err), "no model path");
        return 0;
    }
    if (!gpu_engine_available()) {
        snprintf(g_gpu_err, sizeof(g_gpu_err),
                 "GPU backend is not built into this version (%s); use engine=auto or engine=cpu",
                 gpu_engine_status());
        return 0;
    }

    gpu_model_plan plan;
    if (gpu_plan_evaluate(model_path, 0, &plan) != 0) {
        snprintf(g_gpu_err, sizeof(g_gpu_err), "cannot run on GPU: %s", plan.reason);
        return 0;
    }
    if (!plan.supported) {
        snprintf(g_gpu_err, sizeof(g_gpu_err), "model is not supported by the GPU kernel set: %s",
                 plan.reason);
        return 0;
    }

    g_gpu_err[0] = '\0';
    return 1;
}

gpu_engine *gpu_engine_load(const engine_config *cfg)
{
    if (!cfg || !cfg->model_path) {
        snprintf(g_gpu_err, sizeof(g_gpu_err), "no model path");
        return NULL;
    }
    if (!gpu_engine_available()) {
        snprintf(g_gpu_err, sizeof(g_gpu_err),
                 "GPU backend is not built into this version (%s); use engine=auto or engine=cpu",
                 gpu_engine_status());
        return NULL;
    }

    if (gpu_runtime_available()) {
        char rerr[256];
        rerr[0] = '\0';
        if (gpu_runtime_ensure(rerr, sizeof(rerr)) != 0) {
            snprintf(g_gpu_err, sizeof(g_gpu_err), "GPU runtime init failed: %s",
                     rerr[0] ? rerr : gpu_runtime_status());
            return NULL;
        }
    }

    char err[512];
    err[0] = '\0';
    gpu_model *m = gpu_model_load(cfg->model_path, cfg->n_ctx, err, sizeof(err));
    if (!m) {
        snprintf(g_gpu_err, sizeof(g_gpu_err), "GPU model load failed: %s",
                 err[0] ? err : "unknown error");
        return NULL;
    }

    gpu_engine *e = (gpu_engine *)calloc(1, sizeof(*e));
    if (!e) {
        gpu_model_free(m);
        snprintf(g_gpu_err, sizeof(g_gpu_err), "out of memory");
        return NULL;
    }
    e->model = m;
    g_gpu_err[0] = '\0';
    return e;
}

void gpu_engine_free(gpu_engine *e)
{
    if (!e) return;
    if (e->model) gpu_model_free(e->model);
    free(e);
}

const char *gpu_engine_model_name(const gpu_engine *e)
{
    return (e && e->model) ? gpu_model_name(e->model) : "";
}

int gpu_engine_chat(gpu_engine *e, const chat_msg *msgs, int n_msgs,
                    const engine_params *p, engine_token_cb cb, void *ud,
                    int *out_prompt_tokens, int *out_completion_tokens)
{
    if (!e || !e->model) {
        snprintf(g_gpu_err, sizeof(g_gpu_err), "GPU engine is not loaded");
        return -1;
    }
    char err[512];
    err[0] = '\0';
    int rc = gpu_model_chat(e->model, msgs, n_msgs, p, cb, ud,
                            out_prompt_tokens, out_completion_tokens, err, sizeof(err));
    if (rc != 0)
        snprintf(g_gpu_err, sizeof(g_gpu_err), "%s",
                 err[0] ? err : "GPU inference failed");
    else
        g_gpu_err[0] = '\0';
    return rc;
}

void gpu_engine_get_stats(const gpu_engine *e, gpu_engine_stats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!e || !e->model) return;
    const gpu_model *m = e->model;
    out->active    = 1;
    out->reference = gpu_model_is_reference(m);
    out->n_layers  = gpu_model_n_layers(m);
    out->n_ctx     = gpu_model_n_ctx(m);
    out->quant_f16 = gpu_model_quant_f16(m);
    out->tok_per_sec = gpu_model_last_tok_per_sec(m);
    out->pool_bytes  = gpu_model_pool_bytes(m);
    out->store_bytes = gpu_model_store_bytes(m);
    out->pool_used   = gpu_model_pool_used(m);
    out->kv_bytes    = gpu_model_kv_bytes(m);
}

int gpu_engine_bench(gpu_engine *e, int prefill_tokens, int decode_tokens,
                     double *prefill_tps, double *decode_tps)
{
    if (prefill_tps) *prefill_tps = 0.0;
    if (decode_tps) *decode_tps = 0.0;
    if (!e || !e->model) {
        snprintf(g_gpu_err, sizeof(g_gpu_err), "GPU engine is not loaded");
        return -1;
    }
    char err[512];
    err[0] = '\0';
    int rc = gpu_model_bench(e->model, prefill_tokens, decode_tokens,
                             prefill_tps, decode_tps, err, sizeof(err));
    if (rc != 0)
        snprintf(g_gpu_err, sizeof(g_gpu_err), "%s", err[0] ? err : "GPU benchmark failed");
    else
        g_gpu_err[0] = '\0';
    return rc;
}

const char *gpu_engine_last_error(void)
{
    return g_gpu_err[0] ? g_gpu_err : "unknown GPU backend error";
}
