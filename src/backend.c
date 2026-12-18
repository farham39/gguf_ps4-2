/*
 * backend.c - engine router / facade.
 *
 * Public API (engine.h) -> CPU backend (engine.cpp, llama.cpp or demo stub)
 *                       -> GPU backend (gpu_engine.c, GCN/GnmDriver)
 *
 * Mode selection:
 *   auto : GPU when available AND the model is supported, otherwise CPU.
 *   cpu  : always CPU (current default behaviour, all GGUF files).
 *   gpu  : require GPU; loading fails with a clear error if unavailable.
 *
 * Phase 3/4 adds the GCN transformer kernel set and llama/mistral inference
 * on the GPU backend (gpu_engine.c / gpu_infer.c): in auto mode a supported
 * model runs on the GPU, any unsupported model or load failure falls back to
 * llama.cpp on the CPU, cpu always runs llama.cpp, and gpu mode fails with
 * the planner's reason.
 */
#include "engine.h"
#include "engine_cpu.h"
#include "gpu_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    BACKEND_KIND_CPU = 0,
    BACKEND_KIND_GPU = 1
} backend_kind;

struct engine {
    backend_kind kind;
    void        *impl;
};

static char g_err[512];
static int  g_active_kind = -1;   /* -1 none, BACKEND_KIND_CPU/GPU when loaded */

static void set_err(const char *msg)
{
    snprintf(g_err, sizeof(g_err), "%s", msg ? msg : "unknown engine error");
}

const char *engine_mode_name(int mode)
{
    switch (mode) {
        case ENGINE_MODE_CPU: return "cpu";
        case ENGINE_MODE_GPU: return "gpu";
        case ENGINE_MODE_AUTO:
        default:              return "auto";
    }
}

const char *engine_gpu_name(void)
{
    return GPU_ENGINE_NAME;
}

int engine_gpu_available(void)
{
    return gpu_engine_available();
}

const char *engine_gpu_status(void)
{
    return gpu_engine_status();
}

int engine_gpu_selftest(char *detail, size_t detailsz)
{
    return gpu_engine_selftest(detail, detailsz);
}

const char *engine_backend(void)
{
    if (g_active_kind == BACKEND_KIND_GPU) return GPU_ENGINE_NAME;
    /* Before the first load (and after unload) report the universal
     * fallback backend so /health and the startup banner stay stable. */
    return cpu_engine_backend();
}

engine *engine_load(const engine_config *cfg)
{
    if (!cfg || !cfg->model_path) {
        set_err("no model path");
        return NULL;
    }

    int mode = cfg->engine_mode;
    if (mode != ENGINE_MODE_CPU && mode != ENGINE_MODE_GPU) mode = ENGINE_MODE_AUTO;

    if (mode != ENGINE_MODE_CPU) {
        int available = gpu_engine_available();
        int supported = available && gpu_engine_supports_model(cfg->model_path);

        if (supported) {
            gpu_engine *ge = gpu_engine_load(cfg);
            if (ge) {
                engine *e = (engine *)calloc(1, sizeof(*e));
                if (!e) {
                    gpu_engine_free(ge);
                    set_err("out of memory");
                    return NULL;
                }
                e->kind = BACKEND_KIND_GPU;
                e->impl = ge;
                g_active_kind = BACKEND_KIND_GPU;
                g_err[0] = '\0';
                return e;
            }
            if (mode == ENGINE_MODE_GPU) {
                set_err(gpu_engine_last_error());
                return NULL;
            }
            /* auto: GPU load failed -> fall through to CPU */
        } else if (mode == ENGINE_MODE_GPU) {
            char msg[512];
            if (!available) {
                snprintf(msg, sizeof(msg),
                         "engine=gpu requested but the GPU backend is not available (%s)",
                         gpu_engine_status());
            } else {
                const char *why = gpu_engine_last_error();
                if (why && why[0] && strcmp(why, "GPU backend has not been probed yet") != 0) {
                    snprintf(msg, sizeof(msg), "engine=gpu requested but %s", why);
                } else {
                    snprintf(msg, sizeof(msg),
                             "engine=gpu requested but this model is not supported by the GPU kernel set yet");
                }
            }
            set_err(msg);
            return NULL;
        }
        /* auto with unsupported/unavailable GPU -> CPU fallback */
    }

    cpu_engine *ce = cpu_engine_load(cfg);
    if (!ce) {
        set_err(cpu_engine_last_error());
        return NULL;
    }
    engine *e = (engine *)calloc(1, sizeof(*e));
    if (!e) {
        cpu_engine_free(ce);
        set_err("out of memory");
        return NULL;
    }
    e->kind = BACKEND_KIND_CPU;
    e->impl = ce;
    g_active_kind = BACKEND_KIND_CPU;
    g_err[0] = '\0';
    return e;
}

void engine_free(engine *e)
{
    if (!e) return;
    if (e->kind == BACKEND_KIND_GPU) gpu_engine_free((gpu_engine *)e->impl);
    else                             cpu_engine_free((cpu_engine *)e->impl);
    free(e);
    g_active_kind = -1;
}

const char *engine_model_name(const engine *e)
{
    if (!e) return "";
    if (e->kind == BACKEND_KIND_GPU) return gpu_engine_model_name((const gpu_engine *)e->impl);
    return cpu_engine_model_name((const cpu_engine *)e->impl);
}

int engine_chat(engine *e, const chat_msg *msgs, int n_msgs,
                const engine_params *p, engine_token_cb cb, void *ud,
                int *out_prompt_tokens, int *out_completion_tokens)
{
    if (!e) {
        set_err("engine is not loaded");
        return -1;
    }
    int rc;
    g_err[0] = '\0';
    if (e->kind == BACKEND_KIND_GPU) {
        rc = gpu_engine_chat((gpu_engine *)e->impl, msgs, n_msgs, p, cb, ud,
                             out_prompt_tokens, out_completion_tokens);
        if (rc != 0) set_err(gpu_engine_last_error());
    } else {
        rc = cpu_engine_chat((cpu_engine *)e->impl, msgs, n_msgs, p, cb, ud,
                             out_prompt_tokens, out_completion_tokens);
        if (rc != 0) set_err(cpu_engine_last_error());
    }
    return rc;
}

const char *engine_last_error(void)
{
    return g_err[0] ? g_err : "unknown engine error";
}

void engine_get_stats(const engine *e, engine_stats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!e) return;
    if (e->kind != BACKEND_KIND_GPU) return;
    gpu_engine_stats gs;
    gpu_engine_get_stats((const gpu_engine *)e->impl, &gs);
    out->backend_is_gpu = gs.active;
    out->reference      = gs.reference;
    out->n_layers       = gs.n_layers;
    out->n_ctx          = gs.n_ctx;
    out->quant_f16      = gs.quant_f16;
    out->tok_per_sec    = gs.tok_per_sec;
    out->pool_bytes     = gs.pool_bytes;
    out->store_bytes    = gs.store_bytes;
    out->pool_used      = gs.pool_used;
    out->kv_bytes       = gs.kv_bytes;
}

int engine_bench(engine *e, int prefill_tokens, int decode_tokens,
                 double *prefill_tps, double *decode_tps)
{
    if (prefill_tps) *prefill_tps = 0.0;
    if (decode_tps) *decode_tps = 0.0;
    if (!e) { set_err("engine is not loaded"); return -1; }
    if (e->kind != BACKEND_KIND_GPU) {
        set_err("benchmark requires the GPU backend (current model is running on llama.cpp CPU)");
        return -1;
    }
    g_err[0] = '\0';
    int rc = gpu_engine_bench((gpu_engine *)e->impl, prefill_tokens, decode_tokens,
                              prefill_tps, decode_tps);
    if (rc != 0) set_err(gpu_engine_last_error());
    return rc;
}
