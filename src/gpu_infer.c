/* gpu_infer.c - llama-architecture transformer on the GPU backend (phase 3/4).
 *
 * Model loading:
 *   - GGUF metadata/tensors via gguf.c + the GPU planner (gpu_plan.c)
 *   - weights uploaded to the GPU pool (gpu_tensor.c: native F32/F16/Q4_0/Q8_0;
 *     other quant types converted to F16 with ggml's dequantizer)
 *   - tokenizer / chat template / sampler reused from llama.cpp through a
 *     vocabulary-only model load (no weights, no CPU graph execution)
 *
 * Forward pass (one token at a time):
 *   GPU ops   : rmsnorm, q/k/v/o/gate/up/down matvecs, RoPE, residual add
 *   CPU ops   : GQA attention + softmax, SiLU(gate)*up, embedding row lookup,
 *               cos/sin table, sampling
 * On host builds without llama.cpp this file compiles to stubs; with
 * USE_LLAMA=1 and PS4LLM_GPU_EMULATE=1 the C reference ops run the full
 * pipeline on the CPU for testing.
 */
#include "gpu_infer.h"
#include "gguf.h"
#include "gpu_ops.h"
#include "gpu_plan.h"
#include "gpu_pool.h"
#include "gpu_tensor.h"
#include "util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_LLAMA

#include "ggml.h"
#include "llama.h"

typedef struct {
    gpu_tensor attn_norm;
    gpu_tensor wq, wk, wv, wo;
    gpu_tensor ffn_norm;
    gpu_tensor wgate, wup, wdown;
} gpu_layer;

struct gpu_model {
    char path[1024];
    char name[160];

    struct llama_model       *vocab_model;
    const struct llama_vocab *vocab;

    gguf_model_info info;
    gpu_model_plan  plan;
    gpu_ops        *ops;

    int   n_ctx;
    int   n_layers, n_embd, n_ff, n_heads, n_kv_heads, head_dim, n_vocab, kv_dim;
    float rope_freq_base;
    float rms_eps;

    gpu_tensor tok_embd;
    gpu_tensor out_norm;
    gpu_tensor out_w;
    int        out_tied;

    gpu_layer *layers;

    /* activation buffers inside the GPU pool */
    float *x, *xb, *q, *k, *v, *attn, *gate, *up, *logits, *cs, *sn;
    float *scores;                 /* attention scratch (CPU heap, n_ctx floats) */
    float *kcache, *vcache;        /* CPU KV cache: [n_layers][n_ctx][kv_dim] */

    double last_tok_per_sec;
    int    is_reference;
    int    weights_f16;             /* some 2D weights were dequantized to F16 on load */
};

/* ------------------------------------------------------------ misc */

static void set_err(char *err, size_t errsz, const char *msg)
{
    if (err && errsz) snprintf(err, errsz, "%s", msg ? msg : "unknown error");
}

static int g_backend_inited = 0;

static void quiet_log(enum ggml_log_level level, const char *text, void *ud)
{
    (void)level; (void)ud; (void)text;
    /* keep the console quiet: the GPU backend reports its own errors */
}

static float *alloc_f32(gpu_model *m, size_t n)
{
    (void)m;
    return (float *)gpu_pool_alloc(n * sizeof(float), 64);
}

/* ------------------------------------------------------------ tensor slots */

static gpu_tensor *tensor_slot(gpu_model *m, const char *name)
{
    if (strcmp(name, "token_embd.weight") == 0) return &m->tok_embd;
    if (strcmp(name, "output_norm.weight") == 0) return &m->out_norm;
    if (strcmp(name, "output.weight") == 0)      return &m->out_w;
    if (strncmp(name, "blk.", 4) == 0) {
        char *end = NULL;
        long l = strtol(name + 4, &end, 10);
        if (end == name + 4 || *end != '.' || l < 0 || l >= m->n_layers) return NULL;
        gpu_layer *L = &m->layers[l];
        const char *r = end + 1;
        if (strcmp(r, "attn_norm.weight") == 0)  return &L->attn_norm;
        if (strcmp(r, "attn_q.weight") == 0)     return &L->wq;
        if (strcmp(r, "attn_k.weight") == 0)     return &L->wk;
        if (strcmp(r, "attn_v.weight") == 0)     return &L->wv;
        if (strcmp(r, "attn_output.weight") == 0) return &L->wo;
        if (strcmp(r, "ffn_norm.weight") == 0)   return &L->ffn_norm;
        if (strcmp(r, "ffn_gate.weight") == 0)   return &L->wgate;
        if (strcmp(r, "ffn_up.weight") == 0)     return &L->wup;
        if (strcmp(r, "ffn_down.weight") == 0)   return &L->wdown;
    }
    return NULL;
}

/* ------------------------------------------------------------ load / free */

gpu_model *gpu_model_load(const char *path, int n_ctx, char *err, size_t errsz)
{
    if (err && errsz) err[0] = '\0';
    if (!path || !path[0]) {
        set_err(err, errsz, "no model path");
        return NULL;
    }

    gpu_model *m = (gpu_model *)calloc(1, sizeof(*m));
    if (!m) { set_err(err, errsz, "out of memory"); return NULL; }
    snprintf(m->path, sizeof(m->path), "%s", path);

    int reserved_here = 0;

    if (gguf_inspect(path, &m->info) != 0) {
        set_err(err, errsz, "not a readable GGUF v2/v3 file");
        goto fail;
    }
    if (gpu_plan_evaluate(path, n_ctx, &m->plan) != 0) {
        set_err(err, errsz, m->plan.reason[0] ? m->plan.reason : "cannot inspect model");
        goto fail;
    }
    if (!m->plan.supported) {
        char msg[320];
        snprintf(msg, sizeof(msg), "model is not supported by the GPU engine: %s", m->plan.reason);
        set_err(err, errsz, msg);
        goto fail;
    }

    m->n_ctx = m->plan.n_ctx_effective;
    m->n_layers = m->plan.n_layers;
    m->n_embd = m->plan.n_embd;
    m->n_ff = m->plan.n_ff;
    m->n_heads = m->plan.n_heads;
    m->n_kv_heads = m->plan.n_kv_heads;
    m->head_dim = m->plan.head_dim;
    m->n_vocab = m->plan.n_vocab;
    m->kv_dim = m->n_kv_heads * m->head_dim;
    m->rope_freq_base = (float)m->plan.rope_freq_base;
    m->rms_eps = (float)m->plan.rms_eps;

    if (!g_backend_inited) {
        llama_log_set(quiet_log, NULL);
        llama_backend_init();
        g_backend_inited = 1;
    }

    /* Vocabulary-only llama.cpp model: tokenizer, chat template and EOG ids
     * without loading weights or running CPU inference. */
    {
        struct llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        m->vocab_model = llama_model_load_from_file(path, mp);
        if (!m->vocab_model) {
            set_err(err, errsz, "cannot load the tokenizer/vocabulary (llama.cpp vocab-only load failed)");
            goto fail;
        }
        m->vocab = llama_model_get_vocab(m->vocab_model);
        if (!m->vocab) {
            set_err(err, errsz, "model has no vocabulary");
            goto fail;
        }
    }

    if (gpu_pool_reserve(m->plan.pool_bytes, err, errsz) != 0) goto fail;
    reserved_here = 1;
    gpu_pool_reset();

    m->ops = gpu_ops_create(err, errsz);
    if (!m->ops) goto fail;
    m->is_reference = !gpu_ops_is_gpu(m->ops);

    m->layers = (gpu_layer *)calloc((size_t)m->n_layers, sizeof(gpu_layer));
    if (!m->layers) { set_err(err, errsz, "out of memory"); goto fail; }

    {
        FILE *f = fopen(path, "rb");
        if (!f) { set_err(err, errsz, "cannot open the model file"); goto fail; }
        for (uint64_t i = 0; i < m->info.n_tensors; i++) {
            const gguf_tensor_desc *td = &m->info.tensors[i];
            gpu_tensor *slot = tensor_slot(m, td->name);
            if (!slot) {
                char msg[256];
                snprintf(msg, sizeof(msg), "unexpected tensor '%s'", td->name);
                fclose(f);
                set_err(err, errsz, msg);
                goto fail;
            }
            /* Mirror gpu_tensor_plan(): native 2D types stay as-is, every
             * other 2D type is dequantized and stored as F16. */
            if (td->ndim == 2 && td->type != 0u && td->type != 1u &&
                td->type != 2u && td->type != 8u)
                m->weights_f16 = 1;
            if (gpu_tensor_load(f, &m->info, td, slot, err, errsz) != 0) {
                char msg[320];
                snprintf(msg, sizeof(msg), "loading %s: %s", td->name,
                         (err && err[0]) ? err : "unknown error");
                fclose(f);
                set_err(err, errsz, msg);
                goto fail;
            }
        }
        fclose(f);
    }
    m->out_tied = (m->out_w.data == NULL);

    /* activation buffers in the pool */
    {
        size_t hd2 = (size_t)(m->head_dim / 2);
        m->x      = alloc_f32(m, (size_t)m->n_embd);
        m->xb     = alloc_f32(m, (size_t)m->n_embd);
        m->q      = alloc_f32(m, (size_t)m->n_embd);
        m->k      = alloc_f32(m, (size_t)m->kv_dim);
        m->v      = alloc_f32(m, (size_t)m->kv_dim);
        m->attn   = alloc_f32(m, (size_t)m->n_embd);
        m->gate   = alloc_f32(m, (size_t)m->n_ff);
        m->up     = alloc_f32(m, (size_t)m->n_ff);
        m->logits = alloc_f32(m, (size_t)m->n_vocab);
        m->cs     = alloc_f32(m, hd2 ? hd2 : 1);
        m->sn     = alloc_f32(m, hd2 ? hd2 : 1);
        if (!m->x || !m->xb || !m->q || !m->k || !m->v || !m->attn ||
            !m->gate || !m->up || !m->logits || !m->cs || !m->sn) {
            set_err(err, errsz, "GPU pool too small for activation buffers");
            goto fail;
        }
    }

    m->scores = (float *)calloc((size_t)m->n_ctx, sizeof(float));
    {
        size_t kv_elems = (size_t)m->n_layers * (size_t)m->n_ctx * (size_t)m->kv_dim;
        m->kcache = (float *)calloc(kv_elems, sizeof(float));
        m->vcache = (float *)calloc(kv_elems, sizeof(float));
    }
    if (!m->scores || !m->kcache || !m->vcache) {
        set_err(err, errsz, "out of memory for the KV cache");
        goto fail;
    }

    util_basename(path, m->name, sizeof(m->name));
    return m;

fail:
    if (m->layers) free(m->layers);
    if (m->scores) free(m->scores);
    if (m->kcache) free(m->kcache);
    if (m->vcache) free(m->vcache);
    if (m->ops) gpu_ops_destroy(m->ops);
    if (m->vocab_model) llama_model_free(m->vocab_model);
    gguf_model_info_free(&m->info);
    if (reserved_here) gpu_pool_release();
    free(m);
    return NULL;
}

void gpu_model_free(gpu_model *m)
{
    if (!m) return;
    if (m->layers) free(m->layers);
    if (m->scores) free(m->scores);
    if (m->kcache) free(m->kcache);
    if (m->vcache) free(m->vcache);
    if (m->ops) gpu_ops_destroy(m->ops);
    if (m->vocab_model) llama_model_free(m->vocab_model);
    gguf_model_info_free(&m->info);
    gpu_pool_release();
    free(m);
}

/* ------------------------------------------------------------ forward */

static void cpu_attention(gpu_model *m, int layer, int pos)
{
    const float *kc = m->kcache + (size_t)layer * (size_t)m->n_ctx * (size_t)m->kv_dim;
    const float *vc = m->vcache + (size_t)layer * (size_t)m->n_ctx * (size_t)m->kv_dim;
    int groups = m->n_heads / m->n_kv_heads;
    float scale = 1.0f / sqrtf((float)m->head_dim);
    int hd = m->head_dim;

    for (int h = 0; h < m->n_heads; h++) {
        int kvh = h / groups;
        const float *qh = m->q + (size_t)h * (size_t)hd;
        const float *kbase = kc + (size_t)kvh * (size_t)hd;
        const float *vbase = vc + (size_t)kvh * (size_t)hd;
        float maxs = -INFINITY;
        for (int t = 0; t <= pos; t++) {
            const float *kt = kbase + (size_t)t * (size_t)m->kv_dim;
            float s = 0.0f;
            for (int d = 0; d < hd; d++) s += qh[d] * kt[d];
            s *= scale;
            m->scores[t] = s;
            if (s > maxs) maxs = s;
        }
        float sum = 0.0f;
        for (int t = 0; t <= pos; t++) {
            float e = expf(m->scores[t] - maxs);
            m->scores[t] = e;
            sum += e;
        }
        float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        float *oh = m->attn + (size_t)h * (size_t)hd;
        for (int d = 0; d < hd; d++) oh[d] = 0.0f;
        for (int t = 0; t <= pos; t++) {
            float wgt = m->scores[t] * inv;
            const float *vt = vbase + (size_t)t * (size_t)m->kv_dim;
            for (int d = 0; d < hd; d++) oh[d] += wgt * vt[d];
        }
    }
}

int gpu_model_forward(gpu_model *m, int token, int pos, char *err, size_t errsz)
{
    if (!m) return -1;
    if (pos < 0 || pos >= m->n_ctx) { set_err(err, errsz, "context window is full"); return -1; }
    if (token < 0 || token >= m->n_vocab) { set_err(err, errsz, "token id out of range"); return -1; }

    /* token embedding: row -> x (CPU reads the pool, no separate copy) */
    if (gpu_tensor_row_f32(&m->tok_embd, (uint32_t)token, m->x) != 0) {
        set_err(err, errsz, "embedding lookup failed");
        return -1;
    }

    /* RoPE cos/sin for this position (adjacent pairs, llama NORM style) */
    {
        int half = m->head_dim / 2;
        double base = (double)m->rope_freq_base;
        for (int j = 0; j < half; j++) {
            double theta = (double)pos * pow(base, -(2.0 * (double)j) / (double)m->head_dim);
            m->cs[j] = (float)cos(theta);
            m->sn[j] = (float)sin(theta);
        }
    }

    if (gpu_ops_begin(m->ops) != 0) {
        set_err(err, errsz, "cannot start a GPU command buffer");
        return -1;
    }

    for (int l = 0; l < m->n_layers; l++) {
        gpu_layer *L = &m->layers[l];

        /* attention block: norm + QKV projections + RoPE */
        gpu_ops_rmsnorm(m->ops, m->xb, m->x, (const float *)L->attn_norm.data,
                        (uint32_t)m->n_embd, m->rms_eps);
        gpu_ops_matvec(m->ops, m->q, L->wq.data, L->wq.type, m->xb,
                       (uint32_t)m->n_embd, (uint32_t)m->n_embd);
        gpu_ops_matvec(m->ops, m->k, L->wk.data, L->wk.type, m->xb,
                       (uint32_t)m->n_embd, (uint32_t)m->kv_dim);
        gpu_ops_matvec(m->ops, m->v, L->wv.data, L->wv.type, m->xb,
                       (uint32_t)m->n_embd, (uint32_t)m->kv_dim);
        gpu_ops_rope(m->ops, m->q, m->k, m->cs, m->sn,
                     m->n_heads, m->n_kv_heads, m->head_dim);
        if (gpu_ops_flush(m->ops, err, errsz) != 0) return -1;

        /* attention on the CPU: K/V appended to the cache, softmax over 0..pos */
        {
            float *kc = m->kcache + (size_t)l * (size_t)m->n_ctx * (size_t)m->kv_dim +
                        (size_t)pos * (size_t)m->kv_dim;
            float *vc = m->vcache + (size_t)l * (size_t)m->n_ctx * (size_t)m->kv_dim +
                        (size_t)pos * (size_t)m->kv_dim;
            memcpy(kc, m->k, (size_t)m->kv_dim * sizeof(float));
            memcpy(vc, m->v, (size_t)m->kv_dim * sizeof(float));
        }
        cpu_attention(m, l, pos);

        if (gpu_ops_begin(m->ops) != 0) {
            set_err(err, errsz, "cannot start a GPU command buffer");
            return -1;
        }

        /* output projection + residual + FFN (gate/up) */
        gpu_ops_matvec(m->ops, m->xb, L->wo.data, L->wo.type, m->attn,
                       (uint32_t)m->n_embd, (uint32_t)m->n_embd);
        gpu_ops_add(m->ops, m->x, m->x, m->xb, (uint32_t)m->n_embd);
        gpu_ops_rmsnorm(m->ops, m->xb, m->x, (const float *)L->ffn_norm.data,
                        (uint32_t)m->n_embd, m->rms_eps);
        gpu_ops_matvec(m->ops, m->gate, L->wgate.data, L->wgate.type, m->xb,
                       (uint32_t)m->n_embd, (uint32_t)m->n_ff);
        gpu_ops_matvec(m->ops, m->up, L->wup.data, L->wup.type, m->xb,
                       (uint32_t)m->n_embd, (uint32_t)m->n_ff);
        if (gpu_ops_flush(m->ops, err, errsz) != 0) return -1;

        /* SiLU(gate) * up on the CPU (the FFN matvecs dominate) */
        for (int i = 0; i < m->n_ff; i++) {
            float g = m->gate[i];
            m->gate[i] = (g / (1.0f + expf(-g))) * m->up[i];
        }

        if (gpu_ops_begin(m->ops) != 0) {
            set_err(err, errsz, "cannot start a GPU command buffer");
            return -1;
        }
        gpu_ops_matvec(m->ops, m->xb, L->wdown.data, L->wdown.type, m->gate,
                       (uint32_t)m->n_ff, (uint32_t)m->n_embd);
        gpu_ops_add(m->ops, m->x, m->x, m->xb, (uint32_t)m->n_embd);
        /* the next layer's norm continues in the same command buffer */
    }

    gpu_ops_rmsnorm(m->ops, m->xb, m->x, (const float *)m->out_norm.data,
                    (uint32_t)m->n_embd, m->rms_eps);
    {
        const gpu_tensor *lm = m->out_tied ? &m->tok_embd : &m->out_w;
        gpu_ops_matvec(m->ops, m->logits, lm->data, lm->type, m->xb,
                       (uint32_t)m->n_embd, (uint32_t)m->n_vocab);
    }
    if (gpu_ops_flush(m->ops, err, errsz) != 0) return -1;
    return 0;
}

/* ------------------------------------------------------------ chat */

static int sample_next(struct llama_sampler *smpl, llama_token_data *cands,
                       const float *logits, int n_vocab)
{
    for (int i = 0; i < n_vocab; i++) {
        cands[i].id = i;
        cands[i].logit = logits[i];
        cands[i].p = 0.0f;
    }
    llama_token_data_array cur;
    cur.data = cands;
    cur.size = (size_t)n_vocab;
    cur.selected = -1;
    cur.sorted = false;
    llama_sampler_apply(smpl, &cur);
    if (cur.selected < 0 || (size_t)cur.selected >= cur.size) return 0;
    return (int)cur.data[cur.selected].id;
}

int gpu_model_chat(gpu_model *m, const chat_msg *msgs, int n_msgs,
                   const engine_params *p, engine_token_cb cb, void *ud,
                   int *out_prompt_tokens, int *out_completion_tokens,
                   char *err, size_t errsz)
{
    if (out_prompt_tokens) *out_prompt_tokens = 0;
    if (out_completion_tokens) *out_completion_tokens = 0;
    if (!m || !m->vocab) { set_err(err, errsz, "model not loaded"); return -1; }
    if (n_msgs <= 0) { set_err(err, errsz, "empty messages"); return -1; }

    engine_params def;
    memset(&def, 0, sizeof(def));
    def.temperature = 0.7f; def.top_p = 0.95f; def.min_p = 0.05f;
    def.top_k = 40; def.max_tokens = 256; def.seed = 0;
    if (!p) p = &def;

    /* ---- 1. chat template ---- */
    char *prompt = NULL;
    int prompt_len = 0;
    {
        struct llama_chat_message *cmsgs =
            (struct llama_chat_message *)calloc((size_t)n_msgs, sizeof(*cmsgs));
        if (!cmsgs) { set_err(err, errsz, "out of memory"); return -1; }
        for (int i = 0; i < n_msgs; i++) {
            cmsgs[i].role    = msgs[i].role && msgs[i].role[0] ? msgs[i].role : "user";
            cmsgs[i].content = msgs[i].content ? msgs[i].content : "";
        }
        const char *tmpl = llama_model_chat_template(m->vocab_model, NULL);
        int need = llama_chat_apply_template(tmpl, cmsgs, (size_t)n_msgs, true, NULL, 0);
        if (need > 0) {
            prompt = (char *)malloc((size_t)need + 1);
            if (prompt) {
                prompt_len = llama_chat_apply_template(tmpl, cmsgs, (size_t)n_msgs, true,
                                                       prompt, need);
                if (prompt_len < 0) prompt_len = 0;
                if (prompt_len > need) prompt_len = need;   /* buffer is need+1 bytes */
                prompt[prompt_len] = '\0';
            }
        }
        free(cmsgs);
    }
    if (!prompt || prompt_len <= 0) {
        free(prompt);
        sbuf sb;
        sb_init(&sb);
        for (int i = 0; i < n_msgs; i++) {
            sb_puts(&sb, msgs[i].role ? msgs[i].role : "user");
            sb_puts(&sb, ": ");
            sb_puts(&sb, msgs[i].content ? msgs[i].content : "");
            sb_puts(&sb, "\n");
        }
        sb_puts(&sb, "assistant: ");
        prompt_len = (int)sb.len;
        prompt = sb.buf;
        sb.buf = NULL;
        sb_free(&sb);
    }
    if (!prompt) { set_err(err, errsz, "out of memory"); return -1; }

    /* ---- 2. tokenize ---- */
    int max_gen = p->max_tokens > 0 ? p->max_tokens : 256;
    if (max_gen > m->n_ctx / 2) max_gen = m->n_ctx / 2;
    if (max_gen < 1) max_gen = 1;

    int cap = prompt_len + 64;
    if (cap > m->n_ctx) cap = m->n_ctx;
    if (cap < 16) cap = 16;
    llama_token *tokens = (llama_token *)malloc(sizeof(llama_token) * (size_t)cap);
    if (!tokens) { free(prompt); set_err(err, errsz, "out of memory"); return -1; }

    int n_tok = llama_tokenize(m->vocab, prompt, prompt_len, tokens, cap, true, true);
    if (n_tok < 0) {
        int required = -n_tok;
        if (required > prompt_len + 64) required = prompt_len + 64;
        llama_token *nt = (llama_token *)realloc(tokens, sizeof(llama_token) * (size_t)required);
        if (!nt) { free(tokens); free(prompt); set_err(err, errsz, "out of memory"); return -1; }
        tokens = nt;
        cap = required;
        n_tok = llama_tokenize(m->vocab, prompt, prompt_len, tokens, cap, true, true);
    }
    free(prompt);
    if (n_tok <= 0) { free(tokens); set_err(err, errsz, "tokenization failed"); return -1; }

    int room = m->n_ctx - max_gen;
    if (room < 1) room = 1;
    if (n_tok > room) {
        int drop = n_tok - room;
        memmove(tokens, tokens + drop, sizeof(llama_token) * (size_t)room);
        n_tok = room;
    }
    if (out_prompt_tokens) *out_prompt_tokens = n_tok;

    /* ---- 3. prefill ---- */
    int pos = 0;
    for (int i = 0; i < n_tok; i++) {
        if (gpu_model_forward(m, (int)tokens[i], pos++, err, errsz) != 0) {
            free(tokens);
            return -1;
        }
    }

    /* ---- 4. sampler (llama.cpp sampler chain on our logits) ---- */
    struct llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    sp.no_perf = true;
    struct llama_sampler *smpl = llama_sampler_chain_init(sp);

    int top_k = p->top_k > 0 ? p->top_k : 40;
    float top_p = (p->top_p > 0.0f && p->top_p <= 1.0f) ? p->top_p : 0.95f;
    float min_p = (p->min_p >= 0.0f && p->min_p <= 1.0f) ? p->min_p : 0.05f;
    float temp = p->temperature >= 0.0f ? p->temperature : 0.7f;
    if (temp == 0.0f) temp = 0.01f;

    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(top_k));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_min_p(min_p, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
    uint32_t seed = p->seed ? (uint32_t)p->seed : (uint32_t)(util_now_ms() & 0xffffffffu);
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));

    llama_token_data *cands =
        (llama_token_data *)malloc(sizeof(llama_token_data) * (size_t)m->n_vocab);
    if (!cands) {
        llama_sampler_free(smpl);
        free(tokens);
        set_err(err, errsz, "out of memory");
        return -1;
    }

    /* ---- 5. generate ---- */
    int generated = 0;
    char piece[512];
    uint64_t t0 = util_now_ms();

    for (int i = 0; i < max_gen; i++) {
        int id = sample_next(smpl, cands, m->logits, m->n_vocab);
        if (llama_vocab_is_eog(m->vocab, (llama_token)id)) break;

        int pl = llama_token_to_piece(m->vocab, (llama_token)id, piece,
                                      (int32_t)(sizeof(piece) - 1), 0, true);
        if (pl < 0) break;
        piece[pl] = '\0';
        generated++;

        int keep_going = 1;
        if (cb && pl > 0) keep_going = cb(piece, ud);
        if (!keep_going) break;

        llama_sampler_accept(smpl, (llama_token)id);
        if (i + 1 < max_gen) {
            if (pos >= m->n_ctx) break;
            if (gpu_model_forward(m, id, pos++, err, errsz) != 0) break;
        }
    }

    uint64_t dt = util_now_ms() - t0;
    m->last_tok_per_sec = (dt > 0) ? ((double)generated * 1000.0 / (double)dt)
                                   : (double)generated;

    free(cands);
    llama_sampler_free(smpl);
    free(tokens);
    if (out_completion_tokens) *out_completion_tokens = generated;
    return 0;
}

/* ------------------------------------------------------------ benchmark */

int gpu_model_bench(gpu_model *m, int prefill_tokens, int decode_tokens,
                    double *prefill_tps, double *decode_tps, char *err, size_t errsz)
{
    if (!m) { set_err(err, errsz, "model not loaded"); return -1; }
    if (prefill_tokens <= 0) prefill_tokens = 16;
    if (decode_tokens <= 0) decode_tokens = 8;
    int max_pre = m->n_ctx / 2;
    if (max_pre < 1) max_pre = 1;
    if (prefill_tokens > max_pre) prefill_tokens = max_pre;
    if (decode_tokens > 64) decode_tokens = 64;
    if (prefill_tokens + decode_tokens > m->n_ctx) decode_tokens = m->n_ctx - prefill_tokens;
    if (decode_tokens < 0) decode_tokens = 0;

    int dummy = (m->n_vocab > 1) ? 1 : 0;

    uint64_t t0 = util_now_ms();
    for (int i = 0; i < prefill_tokens; i++) {
        if (gpu_model_forward(m, dummy, i, err, errsz) != 0) return -1;
    }
    uint64_t t1 = util_now_ms();
    for (int i = 0; i < decode_tokens; i++) {
        if (gpu_model_forward(m, dummy, prefill_tokens + i, err, errsz) != 0) return -1;
    }
    uint64_t t2 = util_now_ms();

    double pre_ms = (double)(t1 - t0);
    double dec_ms = (double)(t2 - t1);
    if (prefill_tps) *prefill_tps = pre_ms > 0.0 ? (double)prefill_tokens * 1000.0 / pre_ms
                                                 : (double)prefill_tokens;
    if (decode_tps) *decode_tps = dec_ms > 0.0 ? (double)decode_tokens * 1000.0 / dec_ms
                                               : (double)decode_tokens;
    return 0;
}

/* ------------------------------------------------------------ observability */

const char *gpu_model_name(const gpu_model *m) { return m ? m->name : ""; }
int gpu_model_is_reference(const gpu_model *m) { return m ? m->is_reference : 0; }
double gpu_model_last_tok_per_sec(const gpu_model *m) { return m ? m->last_tok_per_sec : 0.0; }
int gpu_model_n_layers(const gpu_model *m) { return m ? m->n_layers : 0; }
int gpu_model_n_ctx(const gpu_model *m) { return m ? m->n_ctx : 0; }
uint64_t gpu_model_pool_bytes(const gpu_model *m) { return m ? m->plan.pool_bytes : 0; }
uint64_t gpu_model_store_bytes(const gpu_model *m) { return m ? m->plan.store_bytes : 0; }
uint64_t gpu_model_pool_used(const gpu_model *m) { return m ? gpu_pool_used() : 0; }
uint64_t gpu_model_kv_bytes(const gpu_model *m) { return m ? m->plan.kv_cache_bytes : 0; }
int gpu_model_quant_f16(const gpu_model *m) { return m ? m->weights_f16 : 0; }

#else /* !USE_LLAMA: host demo build without llama.cpp */

struct gpu_model { int unused; };

gpu_model *gpu_model_load(const char *path, int n_ctx, char *err, size_t errsz)
{
    (void)path; (void)n_ctx;
    if (err && errsz) snprintf(err, errsz,
        "GPU inference needs the llama.cpp tokenizer/sampler (rebuild with USE_LLAMA=1)");
    return NULL;
}
void gpu_model_free(gpu_model *m) { (void)m; }
const char *gpu_model_name(const gpu_model *m) { (void)m; return ""; }
int gpu_model_forward(gpu_model *m, int token, int pos, char *err, size_t errsz)
{
    (void)m; (void)token; (void)pos;
    if (err && errsz) snprintf(err, errsz, "GPU inference needs llama.cpp (USE_LLAMA=1)");
    return -1;
}
int gpu_model_chat(gpu_model *m, const chat_msg *msgs, int n_msgs,
                   const engine_params *p, engine_token_cb cb, void *ud,
                   int *out_prompt_tokens, int *out_completion_tokens,
                   char *err, size_t errsz)
{
    (void)m; (void)msgs; (void)n_msgs; (void)p; (void)cb; (void)ud;
    if (out_prompt_tokens) *out_prompt_tokens = 0;
    if (out_completion_tokens) *out_completion_tokens = 0;
    if (err && errsz) snprintf(err, errsz, "GPU inference needs llama.cpp (USE_LLAMA=1)");
    return -1;
}
int gpu_model_bench(gpu_model *m, int prefill_tokens, int decode_tokens,
                    double *prefill_tps, double *decode_tps, char *err, size_t errsz)
{
    (void)m; (void)prefill_tokens; (void)decode_tokens;
    if (prefill_tps) *prefill_tps = 0.0;
    if (decode_tps) *decode_tps = 0.0;
    if (err && errsz) snprintf(err, errsz, "GPU inference needs llama.cpp (USE_LLAMA=1)");
    return -1;
}
int gpu_model_is_reference(const gpu_model *m) { (void)m; return 0; }
double gpu_model_last_tok_per_sec(const gpu_model *m) { (void)m; return 0.0; }
int gpu_model_n_layers(const gpu_model *m) { (void)m; return 0; }
int gpu_model_n_ctx(const gpu_model *m) { (void)m; return 0; }
uint64_t gpu_model_pool_bytes(const gpu_model *m) { (void)m; return 0; }
uint64_t gpu_model_store_bytes(const gpu_model *m) { (void)m; return 0; }
uint64_t gpu_model_pool_used(const gpu_model *m) { (void)m; return 0; }
uint64_t gpu_model_kv_bytes(const gpu_model *m) { (void)m; return 0; }
int gpu_model_quant_f16(const gpu_model *m) { (void)m; return 0; }

#endif
