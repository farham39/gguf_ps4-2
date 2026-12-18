/*
 * engine.cpp - inference backend.
 *
 * Built with -DUSE_LLAMA it links against llama.cpp and runs real GGUF
 * models (this is what the PS4 build uses). Without it, a small demo
 * backend streams a canned answer so the web UI / API can be tested on
 * any machine without a model.
 */
#include "engine.h"
#include "engine_cpu.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_LLAMA
#include "llama.h"
#include "ggml.h"

/* KV-cache reset. llama.cpp renamed this API several times:
 *   style 1 (b6xxx+) : llama_memory_clear(llama_get_memory(ctx), true)
 *   style 2 (b4xxx)  : llama_kv_self_clear(ctx)
 *   style 3 (older)  : llama_kv_cache_clear(ctx)
 * The Makefile detects which one your llama.cpp has and passes -DPS4LLM_KV_STYLE=N.
 */
#ifndef PS4LLM_KV_STYLE
#define PS4LLM_KV_STYLE 1
#endif
#if PS4LLM_KV_STYLE == 1
#define PS4LLM_KV_CLEAR(e) llama_memory_clear(llama_get_memory((e)->ctx), true)
#elif PS4LLM_KV_STYLE == 2
#define PS4LLM_KV_CLEAR(e) llama_kv_self_clear((e)->ctx)
#else
#define PS4LLM_KV_CLEAR(e) llama_kv_cache_clear((e)->ctx)
#endif

struct cpu_engine {
    struct llama_model   *model;
    struct llama_context *ctx;
    const struct llama_vocab *vocab;
    int   n_ctx;
    int   n_batch;
    char  name[160];
};

static char g_err[512];
static int  g_backend_ready = 0;

static void set_err(const char *msg) { snprintf(g_err, sizeof(g_err), "%s", msg ? msg : "unknown error"); }

static void quiet_log(enum ggml_log_level level, const char *text, void *ud)
{
    (void)level; (void)ud;
    /* keep the console readable: only forward llama.cpp errors */
    if (level >= GGML_LOG_LEVEL_ERROR && text) fputs(text, stderr);
}

cpu_engine *cpu_engine_load(const engine_config *cfg)
{
    if (!cfg || !cfg->model_path) { set_err("no model path"); return NULL; }

    if (!g_backend_ready) {
        llama_log_set(quiet_log, NULL);
        llama_backend_init();
        g_backend_ready = 1;
    }

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = cfg->n_gpu_layers;
    /* mmap is the default (load_mode = LLAMA_LOAD_MODE_AUTO uses mmap when
       supported); the old use_mmap field was removed in newer llama.cpp. */

    struct llama_model *model = llama_model_load_from_file(cfg->model_path, mp);
    if (!model) { set_err("llama_model_load_from_file failed (unsupported GGUF or not enough RAM?)"); return NULL; }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t)(cfg->n_ctx > 0 ? cfg->n_ctx : 2048);
    cp.n_batch         = (uint32_t)(cfg->n_batch > 0 ? cfg->n_batch : 512);
    cp.n_ubatch        = cp.n_batch;
    cp.n_threads       = cfg->n_threads > 0 ? cfg->n_threads : 4;
    cp.n_threads_batch = cp.n_threads;
    cp.no_perf         = true;

    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        set_err("llama_init_from_model failed (try a smaller context size)");
        return NULL;
    }

    cpu_engine *e = (cpu_engine *)calloc(1, sizeof(cpu_engine));
    if (!e) { llama_free(ctx); llama_model_free(model); set_err("out of memory"); return NULL; }
    e->model = model;
    e->ctx   = ctx;
    e->vocab = llama_model_get_vocab(model);
    e->n_ctx = (int)llama_n_ctx(ctx);
    e->n_batch = (int)llama_n_batch(ctx);
    util_basename(cfg->model_path, e->name, sizeof(e->name));
    g_err[0] = '\0';
    return e;
}

void cpu_engine_free(cpu_engine *e)
{
    if (!e) return;
    if (e->ctx)   llama_free(e->ctx);
    if (e->model) llama_model_free(e->model);
    free(e);
}

const char *cpu_engine_backend(void) { return "llama.cpp"; }
const char *cpu_engine_model_name(const cpu_engine *e) { return e ? e->name : ""; }
const char *cpu_engine_last_error(void) { return g_err[0] ? g_err : "unknown error"; }

int cpu_engine_chat(cpu_engine *e, const chat_msg *msgs, int n_msgs,
                const engine_params *p, engine_token_cb cb, void *ud,
                int *out_prompt_tokens, int *out_completion_tokens)
{
    if (out_prompt_tokens) *out_prompt_tokens = 0;
    if (out_completion_tokens) *out_completion_tokens = 0;
    if (!e || !e->ctx || !e->model) { set_err("engine not loaded"); return -1; }
    if (n_msgs <= 0) { set_err("empty messages"); return -1; }

    engine_params def;
    memset(&def, 0, sizeof(def));
    def.temperature = 0.7f; def.top_p = 0.95f; def.min_p = 0.05f;
    def.top_k = 40; def.max_tokens = 256; def.seed = 0;
    if (!p) p = &def;

    /* ---- 1. apply the model's chat template ---- */
    struct llama_chat_message *cmsgs =
        (struct llama_chat_message *)calloc((size_t)n_msgs, sizeof(*cmsgs));
    if (!cmsgs) { set_err("out of memory"); return -1; }
    for (int i = 0; i < n_msgs; i++) {
        cmsgs[i].role    = msgs[i].role && msgs[i].role[0] ? msgs[i].role : "user";
        cmsgs[i].content = msgs[i].content ? msgs[i].content : "";
    }

    const char *tmpl = llama_model_chat_template(e->model, NULL);
    int need = llama_chat_apply_template(tmpl, cmsgs, (size_t)n_msgs, true, NULL, 0);
    char *prompt = NULL;
    int prompt_len = 0;
    if (need > 0) {
        prompt = (char *)malloc((size_t)need + 1);
        if (prompt) {
            prompt_len = llama_chat_apply_template(tmpl, cmsgs, (size_t)n_msgs, true, prompt, need);
            if (prompt_len < 0) prompt_len = 0;
            prompt[prompt_len] = '\0';
        }
    }
    free(cmsgs);
    if (!prompt || prompt_len <= 0) {
        /* no template in the GGUF: plain "role: content" fallback */
        sbuf sb; sb_init(&sb);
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
    if (!prompt) { set_err("out of memory"); return -1; }

    /* ---- 2. tokenize ---- */
    int n_ctx = e->n_ctx > 0 ? e->n_ctx : 2048;
    int max_gen = p->max_tokens > 0 ? p->max_tokens : 256;
    if (max_gen > n_ctx / 2) max_gen = n_ctx / 2;
    if (max_gen < 1) max_gen = 1;

    int cap = n_ctx;
    llama_token *tokens = (llama_token *)malloc(sizeof(llama_token) * (size_t)cap);
    if (!tokens) { free(prompt); set_err("out of memory"); return -1; }

    int n_tok = llama_tokenize(e->vocab, prompt, prompt_len, tokens, cap, true, true);
    if (n_tok < 0) {
        int required = -n_tok;
        llama_token *nt = (llama_token *)realloc(tokens, sizeof(llama_token) * (size_t)required);
        if (!nt) { free(tokens); free(prompt); set_err("out of memory"); return -1; }
        tokens = nt;
        cap = required;
        n_tok = llama_tokenize(e->vocab, prompt, prompt_len, tokens, cap, true, true);
    }
    free(prompt);
    if (n_tok <= 0) { free(tokens); set_err("tokenization failed"); return -1; }

    /* keep the newest tokens if the conversation is longer than the context */
    int room = n_ctx - max_gen;
    if (room < 1) room = 1;
    if (n_tok > room) {
        int drop = n_tok - room;
        memmove(tokens, tokens + drop, sizeof(llama_token) * (size_t)room);
        n_tok = room;
    }

    if (out_prompt_tokens) *out_prompt_tokens = n_tok;

    /* ---- 3. reset KV cache, feed the prompt ---- */
    PS4LLM_KV_CLEAR(e);

    /* llama_decode rejects batches larger than n_batch (llama_batch_get_one
       puts the whole prompt in one batch), so feed the prompt in chunks.
       Positions continue automatically from the KV cache. */
    int n_batch = e->n_batch > 0 ? e->n_batch : 512;
    int dec_rc = 0;
    for (int off = 0; off < n_tok; off += n_batch) {
        int chunk = n_tok - off;
        if (chunk > n_batch) chunk = n_batch;
        dec_rc = llama_decode(e->ctx, llama_batch_get_one(tokens + off, chunk));
        if (dec_rc != 0) break;
    }
    if (dec_rc != 0) {
        free(tokens);
        set_err("llama_decode failed on prompt (context too small?)");
        return -1;
    }
    free(tokens);

    /* ---- 4. sampler ---- */
    struct llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    sp.no_perf = true;
    struct llama_sampler *smpl = llama_sampler_chain_init(sp);

    int top_k = p->top_k > 0 ? p->top_k : 40;
    float top_p = (p->top_p > 0.0f && p->top_p <= 1.0f) ? p->top_p : 0.95f;
    float min_p = (p->min_p >= 0.0f && p->min_p <= 1.0f) ? p->min_p : 0.05f;
    float temp  = p->temperature >= 0.0f ? p->temperature : 0.7f;
    if (temp == 0.0f) temp = 0.01f;   /* llama.cpp rejects exact 0 */

    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(top_k));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_min_p(min_p, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
    uint32_t seed = p->seed ? (uint32_t)p->seed : (uint32_t)(util_now_ms() & 0xffffffffu);
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));

    /* ---- 5. generate ---- */
    int generated = 0;
    int stop = 0;
    llama_token cur = 0;
    char piece[512];

    for (int i = 0; i < max_gen && !stop; i++) {
        llama_token id = llama_sampler_sample(smpl, e->ctx, -1);
        if (llama_vocab_is_eog(e->vocab, id)) break;

        int pl = llama_token_to_piece(e->vocab, id, piece, (int32_t)(sizeof(piece) - 1), 0, true);
        if (pl < 0) break;
        piece[pl] = '\0';
        generated++;

        if (cb && pl > 0 && !cb(piece, ud)) { stop = 1; break; }

        llama_sampler_accept(smpl, id);
        cur = id;
        if (llama_decode(e->ctx, llama_batch_get_one(&cur, 1)) != 0) break;
    }

    llama_sampler_free(smpl);
    if (out_completion_tokens) *out_completion_tokens = generated;
    return 0;
}

#else /* ---------------- demo stub (no llama.cpp) ---------------- */

struct cpu_engine {
    char name[160];
};

static char g_err[256] = "";

cpu_engine *cpu_engine_load(const engine_config *cfg)
{
    cpu_engine *e = (cpu_engine *)calloc(1, sizeof(cpu_engine));
    if (!e) return NULL;
    util_basename(cfg && cfg->model_path ? cfg->model_path : "demo.gguf", e->name, sizeof(e->name));
    return e;
}

void cpu_engine_free(cpu_engine *e) { free(e); }
const char *cpu_engine_backend(void) { return "demo-stub (llama.cpp not compiled in)"; }
const char *cpu_engine_model_name(const cpu_engine *e) { return e ? e->name : ""; }
const char *cpu_engine_last_error(void) { return g_err; }

int cpu_engine_chat(cpu_engine *e, const chat_msg *msgs, int n_msgs,
                const engine_params *p, engine_token_cb cb, void *ud,
                int *out_prompt_tokens, int *out_completion_tokens)
{
    (void)e;
    if (out_prompt_tokens) *out_prompt_tokens = 0;
    if (out_completion_tokens) *out_completion_tokens = 0;

    const char *last = "";
    for (int i = n_msgs - 1; i >= 0; i--) {
        if (msgs[i].role && strcmp(msgs[i].role, "user") == 0) { last = msgs[i].content ? msgs[i].content : ""; break; }
    }

    const char *parts[] = {
        "سلام! ", "این ", "یک ", "پاسخ ", "آزمایشی ", "است ", "و ", "مدل ", "واقعی ",
        "روی ", "PS4 ", "اجرا ", "می‌شود.\n\n", "شما ", "نوشتید: ", "\"", last, "\"\n",
        "برای ", "پاسخ ", "واقعی ", "برنامه ", "را ", "با ", "llama.cpp ", "بسازید."
    };
    int n_parts = (int)(sizeof(parts) / sizeof(parts[0]));
    int max_tokens = (p && p->max_tokens > 0) ? p->max_tokens : 256;
    int emitted = 0;
    for (int i = 0; i < n_parts && emitted < max_tokens; i++) {
        if (cb && !cb(parts[i], ud)) break;
        emitted++;
    }
    if (out_completion_tokens) *out_completion_tokens = emitted;
    return 0;
}

#endif
