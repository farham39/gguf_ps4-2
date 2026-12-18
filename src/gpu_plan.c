/* gpu_plan.c - GGUF capability planner for the PS4 GCN GPU backend (phase 3). */
#include "gpu_plan.h"
#include "gguf.h"
#include "gpu_tensor.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GPU_POOL_HEADER_BYTES (2ull << 20)   /* kernel code, cmdbuf, kargs */

static const char *KERNEL_SET_DESC =
    "phase 3 GCN2 kernels: matvec f32/f16/q4_0/q8_0, rmsnorm, rope, add; "
    "attention + softmax + sampling on CPU";

const char *gpu_plan_kernel_set(void)
{
    return KERNEL_SET_DESC;
}

/* Returns 1 so callers in the validation loop can use `rc = fail(...)`. */
static int fail(gpu_model_plan *out, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(out->reason, sizeof(out->reason), fmt, ap);
    va_end(ap);
    out->supported = 0;
    return 1;
}

/* Failure after gguf_inspect(): report the verdict and release the directory.
 * gpu_plan_evaluate itself still returns 0 (file was readable). */
#define PLAN_FAIL(...) do { fail(out, __VA_ARGS__); gguf_model_info_free(&mi); return 0; } while (0)

static int shape_is(const gguf_tensor_desc *td, uint64_t d0, uint64_t d1)
{
    if (td->ndim == 1) return d1 == 1 && td->ne[0] == d0;
    return td->ndim == 2 && td->ne[0] == d0 && td->ne[1] == d1;
}

/* Per-layer required tensors. */
enum {
    L_ATTN_NORM = 0, L_ATTN_Q, L_ATTN_K, L_ATTN_V, L_ATTN_O,
    L_FFN_NORM, L_FFN_GATE, L_FFN_UP, L_FFN_DOWN, L_COUNT
};

static const char *LAYER_NAMES[L_COUNT] = {
    "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
    "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight",
    "ffn_up.weight", "ffn_down.weight"
};

int gpu_plan_evaluate(const char *model_path, int n_ctx, gpu_model_plan *out)
{
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->file_type = -1;
    snprintf(out->quant, sizeof(out->quant), "unknown");

    if (!model_path || !model_path[0]) {
        snprintf(out->reason, sizeof(out->reason), "no model path");
        return -1;
    }

    gguf_model_info mi;
    if (gguf_inspect(model_path, &mi) != 0) {
        snprintf(out->reason, sizeof(out->reason), "not a readable GGUF v2/v3 file");
        return -1;
    }
    out->inspected = 1;
    out->file_type = mi.file_type;
    out->n_layers = mi.n_layers;
    out->n_embd = mi.n_embd;
    out->n_ff = mi.n_ff;
    out->n_heads = mi.n_heads;
    out->n_kv_heads = mi.n_kv_heads ? mi.n_kv_heads : mi.n_heads;
    out->n_vocab = mi.n_vocab;
    out->n_tensors = mi.n_tensors;
    out->weight_bytes = mi.weight_bytes;
    out->unknown_tensors = mi.n_unknown_type_tensors + (mi.has_unknown_dims ? 1 : 0);
    snprintf(out->arch, sizeof(out->arch), "%s", mi.arch);
    snprintf(out->quant, sizeof(out->quant), "%s", ps4llm_quant_name(mi.file_type));
    out->rope_freq_base = mi.rope_freq_base > 0.0 ? mi.rope_freq_base : 10000.0;
    out->rms_eps = mi.rms_eps > 0.0 ? mi.rms_eps : 1e-5;

    int head_dim = (mi.n_heads > 0 && mi.n_embd > 0) ? mi.n_embd / mi.n_heads : 64;
    out->head_dim = head_dim;

    int ctx = n_ctx > 0 ? n_ctx : (mi.n_ctx_train > 0 ? mi.n_ctx_train : 2048);
    if (ctx > 4096) ctx = 4096;
    if (ctx < 16) ctx = 16;
    out->n_ctx_effective = ctx;

    int kv_heads = out->n_kv_heads > 0 ? out->n_kv_heads : 0;
    uint64_t kv_bytes = (uint64_t)(out->n_layers > 0 ? out->n_layers : 0) *
                        (uint64_t)ctx * (uint64_t)kv_heads *
                        (uint64_t)(head_dim > 0 ? head_dim : 0) * 2ull * 4ull;
    out->kv_cache_bytes = kv_bytes;

    if (!mi.arch[0]) PLAN_FAIL("missing general.architecture in GGUF metadata");
    if (mi.version < 2 || mi.version > 3)
        PLAN_FAIL("unsupported GGUF version %u", mi.version);
    if (mi.n_tensors == 0)
        PLAN_FAIL("GGUF has no tensors (vocabulary file?)");

    if (strcmp(mi.arch, "llama") != 0 && strcmp(mi.arch, "mistral") != 0)
        PLAN_FAIL("architecture '%s' is not supported by the GPU engine yet "
                  "(only llama/mistral transformer layouts)", mi.arch);

    if (mi.n_layers <= 0 || mi.n_embd <= 0 || mi.n_ff <= 0 || mi.n_heads <= 0)
        PLAN_FAIL("incomplete transformer metadata (layers=%d embd=%d ff=%d heads=%d)",
                  mi.n_layers, mi.n_embd, mi.n_ff, mi.n_heads);
    if (mi.n_embd % mi.n_heads != 0)
        PLAN_FAIL("embedding length %d is not divisible by head count %d",
                  mi.n_embd, mi.n_heads);
    if (head_dim % 2 != 0)
        PLAN_FAIL("head dimension %d is odd (RoPE needs pairs)", head_dim);
    if (out->n_kv_heads <= 0 || out->n_kv_heads > out->n_heads || out->n_heads % out->n_kv_heads != 0)
        PLAN_FAIL("invalid GQA head counts (heads=%d kv_heads=%d)",
                  out->n_heads, out->n_kv_heads);
    if (mi.n_vocab <= 0)
        PLAN_FAIL("missing vocabulary size");
    if (out->n_layers > 512)
        PLAN_FAIL("unreasonable layer count %d", out->n_layers);

    int n_rot = mi.n_rot > 0 ? mi.n_rot : head_dim;
    if (n_rot != head_dim)
        PLAN_FAIL("partial RoPE (rotary dimension %d of %d) is not supported yet",
                  n_rot, head_dim);
    if (mi.rope_scaling[0] && strcmp(mi.rope_scaling, "none") != 0)
        PLAN_FAIL("rope scaling '%s' is not supported yet", mi.rope_scaling);

    /* ---- tensor directory validation ---- */
    if (mi.n_unknown_type_tensors > 0 || mi.has_unknown_dims)
        PLAN_FAIL("%d tensor(s) use a quant type/layout unknown to the planner",
                  mi.n_unknown_type_tensors);

    int kv_dim = out->n_kv_heads * head_dim;
    int n_layers = mi.n_layers;
    uint16_t *have = (uint16_t *)calloc((size_t)n_layers * L_COUNT, sizeof(*have));
    if (!have) PLAN_FAIL("out of memory");

    int have_tok = 0, have_out_norm = 0, have_out = 0;
    uint64_t store_bytes = 0;
    int rc = 0;

    for (uint64_t i = 0; i < mi.n_tensors && rc == 0; i++) {
        const gguf_tensor_desc *td = &mi.tensors[i];
        uint64_t d0 = 0, d1 = 1;
        int slot = -1, layer = -1;
        int known = 1;

        if (strcmp(td->name, "token_embd.weight") == 0) {
            have_tok = 1; d0 = (uint64_t)mi.n_embd; d1 = (uint64_t)mi.n_vocab;
        } else if (strcmp(td->name, "output_norm.weight") == 0) {
            have_out_norm = 1; d0 = (uint64_t)mi.n_embd; d1 = 1;
        } else if (strcmp(td->name, "output.weight") == 0) {
            have_out = 1; d0 = (uint64_t)mi.n_embd; d1 = (uint64_t)mi.n_vocab;
        } else if (strncmp(td->name, "blk.", 4) == 0) {
            char *end = NULL;
            long l = strtol(td->name + 4, &end, 10);
            if (end == td->name + 4 || *end != '.' || l < 0 || l >= n_layers) {
                known = 0;
            } else {
                layer = (int)l;
                const char *rest = end + 1;
                for (int s = 0; s < L_COUNT; s++) {
                    if (strcmp(rest, LAYER_NAMES[s]) == 0) { slot = s; break; }
                }
                if (slot < 0) {
                    known = 0;
                } else {
                    switch (slot) {
                    case L_ATTN_NORM: d0 = (uint64_t)mi.n_embd; d1 = 1; break;
                    case L_ATTN_Q:    d0 = (uint64_t)mi.n_embd; d1 = (uint64_t)mi.n_embd; break;
                    case L_ATTN_K:    d0 = (uint64_t)mi.n_embd; d1 = (uint64_t)kv_dim; break;
                    case L_ATTN_V:    d0 = (uint64_t)mi.n_embd; d1 = (uint64_t)kv_dim; break;
                    case L_ATTN_O:    d0 = (uint64_t)mi.n_embd; d1 = (uint64_t)mi.n_embd; break;
                    case L_FFN_NORM:  d0 = (uint64_t)mi.n_embd; d1 = 1; break;
                    case L_FFN_GATE:  d0 = (uint64_t)mi.n_embd; d1 = (uint64_t)mi.n_ff; break;
                    case L_FFN_UP:    d0 = (uint64_t)mi.n_embd; d1 = (uint64_t)mi.n_ff; break;
                    case L_FFN_DOWN:  d0 = (uint64_t)mi.n_ff;   d1 = (uint64_t)mi.n_embd; break;
                    default: known = 0; break;
                    }
                }
            }
        } else {
            known = 0;
        }

        if (!known) {
            rc = fail(out, "tensor '%s' is not part of the supported llama/mistral layout "
                           "(biases, MoE, QK-norm, rope_freqs etc. are not supported yet)", td->name);
            break;
        }
        if (!shape_is(td, d0, d1)) {
            rc = fail(out, "tensor '%s' has an unexpected shape", td->name);
            break;
        }
        uint32_t st = 0;
        uint64_t sb = 0;
        if (gpu_tensor_plan(td, &st, &sb, NULL) != 0) {
            rc = fail(out, "tensor '%s' uses unsupported quantization type %u",
                      td->name, td->type);
            break;
        }
        if (sb > (1ull << 40)) {
            rc = fail(out, "tensor '%s' is unreasonably large", td->name);
            break;
        }
        store_bytes += sb;
        if (layer >= 0) {
            uint16_t bit = (uint16_t)(1u << slot);
            if (have[layer * L_COUNT + slot] & bit) {
                rc = fail(out, "duplicate tensor '%s'", td->name);
                break;
            }
            have[layer * L_COUNT + slot] |= bit;
        }
    }

    if (rc == 0) {
        if (!have_tok) rc = fail(out, "missing token_embd.weight");
        else if (!have_out_norm) rc = fail(out, "missing output_norm.weight");
        else {
            for (int l = 0; l < n_layers && rc == 0; l++) {
                for (int s = 0; s < L_COUNT; s++) {
                    if (!have[l * L_COUNT + s]) {
                        rc = fail(out, "missing blk.%d.%s", l, LAYER_NAMES[s]);
                        break;
                    }
                }
            }
        }
    }
    free(have);
    if (rc != 0) {
        gguf_model_info_free(&mi);
        return 0;
    }
    (void)have_out;   /* output.weight is optional (tied embeddings) */

    /* ---- memory budget ---- */
    uint64_t act_floats = (uint64_t)mi.n_embd * 4ull           /* x, xb, q, attn_out */
                        + (uint64_t)kv_dim * 2ull             /* k, v */
                        + (uint64_t)mi.n_ff * 2ull            /* gate, up */
                        + (uint64_t)mi.n_vocab                /* logits */
                        + (uint64_t)head_dim * 2ull;          /* cos, sin */
    uint64_t act_bytes = act_floats * 4ull;
    uint64_t pool = GPU_POOL_HEADER_BYTES + store_bytes + act_bytes;
    pool = (pool + (2ull << 20) - 1) & ~((2ull << 20) - 1);

    out->store_bytes = store_bytes;
    out->act_bytes = act_bytes;
    out->pool_bytes = pool;
    out->total_bytes = pool + kv_bytes;

    if (pool > GPU_PLAN_MAX_POOL_BYTES) {
        rc = fail(out, "model needs %llu MiB of GPU memory (weights stored as %s) "
                       "which exceeds the %llu MiB budget",
                  (unsigned long long)(pool >> 20),
                  store_bytes > mi.weight_bytes ? "F16-converted" : "native",
                  (unsigned long long)(GPU_PLAN_MAX_POOL_BYTES >> 20));
        (void)rc;
        gguf_model_info_free(&mi);
        return 0;
    }

    out->supported = 1;
    snprintf(out->reason, sizeof(out->reason),
             "supported: %s, %d layers, embd=%d ff=%d heads=%d/%d, "
             "GPU pool %llu MiB (weights %llu MiB as %s), CPU KV cache %llu MiB, ctx %d",
             out->arch, n_layers, mi.n_embd, mi.n_ff, out->n_heads, out->n_kv_heads,
             (unsigned long long)(pool >> 20),
             (unsigned long long)(store_bytes >> 20),
             store_bytes > mi.weight_bytes ? "F16-converted" : "native",
             (unsigned long long)(kv_bytes >> 20), ctx);
    gguf_model_info_free(&mi);
    return 0;
}
