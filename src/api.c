#include "api.h"
#include "assets.h"
#include "engine.h"
#include "gguf.h"
#include "gpu_plan.h"
#include "gpu_runtime.h"
#include "json.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "threads.h"

#define MAX_MODELS 64
#define MAX_BODY   (16u * 1024u * 1024u)

/* ------------------------------------------------------------ state */

static const char *const *g_scan_dirs = NULL;
static int          g_scan_ndirs = 0;
static char         g_upload_dir[1024];
static char         g_default_model[512];

static model_entry  g_models[MAX_MODELS];
static int          g_nmodels = 0;
static pthread_mutex_t g_models_mu = PTHREAD_MUTEX_INITIALIZER;

static engine      *g_engine = NULL;
static char         g_loaded_path[1024];
/* Copy of the loaded model name/path for status endpoints.  Kept behind its
   own lock so /health never blocks (or races) while a long inference holds
   g_infer_mu. */
static char         g_loaded_name[160];
static pthread_mutex_t g_infer_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_state_mu = PTHREAD_MUTEX_INITIALIZER;

static int          g_threads = 4;
static int          g_ctx = 2048;
static int          g_engine_mode = ENGINE_MODE_AUTO;
static uint64_t     g_start_ms = 0;
static int          g_req_counter = 0;
static char         g_ip[64] = "127.0.0.1";

/* ------------------------------------------------------------ helpers */

static void url_decode(const char *in, char *out, size_t outsz)
{
    size_t o = 0;
    for (size_t i = 0; in[i] && o + 1 < outsz; i++) {
        if (in[i] == '%' && in[i + 1] && in[i + 2]) {
            char hex[3] = { in[i + 1], in[i + 2], 0 };
            out[o++] = (char)strtol(hex, NULL, 16);
            i += 2;
        } else if (in[i] == '+') {
            out[o++] = ' ';
        } else {
            out[o++] = in[i];
        }
    }
    out[o] = '\0';
}

static const char *query_param(const char *query, const char *key, char *out, size_t outsz)
{
    out[0] = '\0';
    if (!query || !*query) return out;
    size_t klen = strlen(key);
    const char *p = query;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t seg = amp ? (size_t)(amp - p) : strlen(p);
        if (seg > klen && strncmp(p, key, klen) == 0 && p[klen] == '=') {
            char tmp[1024];
            size_t vlen = seg - klen - 1;
            if (vlen >= sizeof(tmp)) vlen = sizeof(tmp) - 1;
            memcpy(tmp, p + klen + 1, vlen);
            tmp[vlen] = '\0';
            url_decode(tmp, out, outsz);
            return out;
        }
        if (!amp) break;
        p = amp + 1;
    }
    return out;
}

/* Update the status snapshot.  Safe to call with g_infer_mu held or not. */
static void set_loaded_info(const char *path, const char *name)
{
    pthread_mutex_lock(&g_state_mu);
    snprintf(g_loaded_path, sizeof(g_loaded_path), "%s", path ? path : "");
    snprintf(g_loaded_name, sizeof(g_loaded_name), "%s", name ? name : "");
    pthread_mutex_unlock(&g_state_mu);
}

static void get_loaded_info(char *path, size_t pathsz, char *name, size_t namesz)
{
    pthread_mutex_lock(&g_state_mu);
    if (path && pathsz) snprintf(path, pathsz, "%s", g_loaded_path);
    if (name && namesz) snprintf(name, namesz, "%s", g_loaded_name);
    pthread_mutex_unlock(&g_state_mu);
}

static int model_is_loaded(const char *path)
{
    if (!path) return 0;
    char cur[1024];
    get_loaded_info(cur, sizeof(cur), NULL, 0);
    return cur[0] && strcmp(cur, path) == 0;
}

static int api_model_count(void)
{
    pthread_mutex_lock(&g_models_mu);
    int n = g_nmodels;
    pthread_mutex_unlock(&g_models_mu);
    return n;
}

static void api_rescan(void)
{
    /* Heap, not stack: model_entry is >1.2 KB and 64 of them overflow the
       small default stack of a PS4 connection thread when inlined. */
    model_entry *tmp = (model_entry *)calloc(MAX_MODELS, sizeof(model_entry));
    if (!tmp) return;
    int n = models_scan(g_scan_dirs, g_scan_ndirs, tmp, MAX_MODELS);
    pthread_mutex_lock(&g_models_mu);
    if (n > 0) memcpy(g_models, tmp, sizeof(model_entry) * (size_t)n);
    g_nmodels = n;
    pthread_mutex_unlock(&g_models_mu);
    free(tmp);
}

/* Copies the matching entry into *out.  Returns 1 when found, 0 otherwise. */
static int find_model_locked(const char *id, model_entry *out)
{
    int found = 0;
    pthread_mutex_lock(&g_models_mu);
    if (g_nmodels > 0) {
        model_entry *hit = NULL;
        if (!id || !*id) {
            hit = &g_models[0];
        } else {
            for (int i = 0; i < g_nmodels && !hit; i++) {
                char base[160];
                util_basename(g_models[i].path, base, sizeof(base));
                if (strcmp(g_models[i].name, id) == 0 ||
                    strcmp(base, id) == 0 ||
                    strcmp(g_models[i].path, id) == 0) {
                    hit = &g_models[i];
                }
            }
            /* loose match: "qwen2.5" matches "qwen2.5-0.5b-instruct-q4_k_m.gguf" */
            for (int i = 0; i < g_nmodels && !hit; i++) {
                if (strstr(g_models[i].name, id) || strstr(g_models[i].path, id)) hit = &g_models[i];
            }
        }
        if (hit && out) {
            *out = *hit;
            found = 1;
        }
    }
    pthread_mutex_unlock(&g_models_mu);
    return found;
}

/* caller holds g_infer_mu */
static int ensure_loaded(model_entry *m, char *err, size_t errsz)
{
    if (!m) { snprintf(err, errsz, "no model available"); return -1; }

    char cur_path[1024];
    get_loaded_info(cur_path, sizeof(cur_path), NULL, 0);
    if (g_engine && strcmp(cur_path, m->path) == 0) return 0;

    if (g_engine) {
        engine_free(g_engine);
        g_engine = NULL;
        set_loaded_info("", "");
    }

    engine_config ec;
    memset(&ec, 0, sizeof(ec));
    ec.model_path  = m->path;
    ec.n_ctx       = g_ctx;
    ec.n_threads   = g_threads;
    ec.n_batch     = 512;
    ec.n_gpu_layers = 0;
    ec.engine_mode = g_engine_mode;

    g_engine = engine_load(&ec);
    if (!g_engine) {
        set_loaded_info("", "");
        snprintf(err, errsz, "%s", engine_last_error());
        return -1;
    }
    set_loaded_info(m->path, engine_model_name(g_engine));
    return 0;
}

/* ------------------------------------------------------------ static assets */

static void serve_asset(http_req *r, const char *path)
{
    for (int i = 0; i < web_assets_count; i++) {
        if (strcmp(web_assets[i].path, path) == 0) {
            http_reply(r, 200, web_assets[i].ctype, web_assets[i].data, web_assets[i].len);
            return;
        }
    }
    http_reply_error(r, 404, "not found");
}

/* ------------------------------------------------------------ body */

static json_value *read_json(http_req *r, char *err, size_t errsz)
{
    char *body = NULL;
    size_t len = 0;
    int rc = http_read_body(r, &body, &len, MAX_BODY);
    if (rc == -2) { snprintf(err, errsz, "request body too large"); return NULL; }
    if (rc != 0)  { snprintf(err, errsz, "could not read request body"); return NULL; }
    if (len == 0) { free(body); snprintf(err, errsz, "empty body"); return NULL; }
    json_value *j = json_parse(body, len);
    free(body);
    if (!j) snprintf(err, errsz, "invalid JSON");
    return j;
}

typedef struct {
    char **roles;
    char **contents;
    int    n;
} msg_list;

static void msg_list_free(msg_list *m)
{
    for (int i = 0; i < m->n; i++) {
        free(m->roles[i]);
        free(m->contents[i]);
    }
    free(m->roles);
    free(m->contents);
    m->roles = NULL; m->contents = NULL; m->n = 0;
}

static int parse_messages(json_value *root, msg_list *out)
{
    memset(out, 0, sizeof(*out));
    json_value *arr = json_get(root, "messages");
    if (!json_is_type(arr, JSON_ARR) || arr->count <= 0) return -1;

    int n = arr->count;
    out->roles = (char **)calloc((size_t)n, sizeof(char *));
    out->contents = (char **)calloc((size_t)n, sizeof(char *));
    if (!out->roles || !out->contents) { msg_list_free(out); return -1; }
    out->n = n;

    for (int i = 0; i < n; i++) {
        json_value *m = arr->items[i];
        const char *role = json_string(json_get(m, "role"), "user");
        out->roles[i] = util_strdup(role ? role : "user");

        json_value *c = json_get(m, "content");
        if (json_is_type(c, JSON_STR)) {
            out->contents[i] = util_strdup(c->str ? c->str : "");
        } else if (json_is_type(c, JSON_ARR)) {
            sbuf sb; sb_init(&sb);
            for (int k = 0; k < c->count; k++) {
                json_value *part = c->items[k];
                const char *txt = json_string(json_get(part, "text"), NULL);
                if (txt) sb_puts(&sb, txt);
            }
            out->contents[i] = util_strdup(sb_cstr(&sb));
            sb_free(&sb);
        } else {
            out->contents[i] = util_strdup("");
        }
        if (!out->roles[i] || !out->contents[i]) { msg_list_free(out); return -1; }
    }
    return 0;
}

/* ------------------------------------------------------------ generation */

typedef struct {
    http_req   *r;           /* NULL => buffered (non streaming) */
    sbuf       *sink;
    const char *id;
    const char *model;
    long long   created;
    int         legacy;      /* 1 => /v1/completions shape */
    int         ollama;      /* 1 => NDJSON ollama shape */
    int         n;
} gen_out;

static int gen_cb(const char *piece, void *ud)
{
    gen_out *g = (gen_out *)ud;
    if (!piece) return 1;

    if (g->r) {
        sbuf sb; sb_init(&sb);
        if (g->ollama) {
            sb_puts(&sb, "{\"model\":");
            sb_json_str(&sb, g->model);
            sb_printf(&sb, ",\"created_at\":\"%lld\",\"message\":{\"role\":\"assistant\",\"content\":", g->created);
            sb_json_str(&sb, piece);
            sb_puts(&sb, "},\"done\":false}\n");
        } else {
            sb_printf(&sb, "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":",
                      g->id, g->legacy ? "text_completion" : "chat.completion.chunk", g->created);
            sb_json_str(&sb, g->model);
            if (g->legacy) {
                sb_puts(&sb, ",\"choices\":[{\"index\":0,\"text\":");
                sb_json_str(&sb, piece);
                sb_puts(&sb, ",\"finish_reason\":null}]}\n\n");
            } else {
                sb_puts(&sb, ",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
                sb_json_str(&sb, piece);
                sb_puts(&sb, "},\"finish_reason\":null}]}\n\n");
            }
        }
        int rc = http_stream_write(g->r, sb_cstr(&sb), sb.len);
        sb_free(&sb);
        if (rc != 0) return 0;
    } else if (g->sink) {
        sb_puts(g->sink, piece);
    }
    g->n++;
    return 1;
}

/* ------------------------------------------------------------ endpoints */

static void handle_health(http_req *r)
{
    sbuf sb; sb_init(&sb);
    sb_puts(&sb, "{\"status\":\"ok\",\"backend\":");
    sb_json_str(&sb, engine_backend());
    sb_puts(&sb, ",\"engine_mode\":");
    sb_json_str(&sb, engine_mode_name(g_engine_mode));
    sb_printf(&sb, ",\"gpu_available\":%s,\"gpu_status\":", engine_gpu_available() ? "true" : "false");
    sb_json_str(&sb, engine_gpu_status());
    sb_puts(&sb, ",\"model\":");
    char loaded[160];
    get_loaded_info(NULL, 0, loaded, sizeof(loaded));
    sb_json_str(&sb, loaded);
    sb_printf(&sb, ",\"uptime_s\":%llu}\n",
              (unsigned long long)((util_now_ms() - g_start_ms) / 1000));
    http_reply_json(r, 200, sb_cstr(&sb));
    sb_free(&sb);
}

static void handle_info(http_req *r)
{
    sbuf sb; sb_init(&sb);
    sb_puts(&sb, "{\"app\":\"PS4 LLM Studio\",\"version\":\"1.0.0\",\"backend\":");
    sb_json_str(&sb, engine_backend());
    sb_puts(&sb, ",\"engine_mode\":");
    sb_json_str(&sb, engine_mode_name(g_engine_mode));
    sb_printf(&sb, ",\"gpu_available\":%s,\"gpu_status\":", engine_gpu_available() ? "true" : "false");
    sb_json_str(&sb, engine_gpu_status());
    sb_puts(&sb, ",\"ip\":");
    sb_json_str(&sb, g_ip);
    sb_printf(&sb, ",\"port\":%d,\"threads\":%d,\"ctx\":%d,\"models\":%d,\"uptime_s\":%llu,\"api\":\"/v1\"}\n",
              httpd_port(), g_threads, g_ctx, api_model_count(),
              (unsigned long long)((util_now_ms() - g_start_ms) / 1000));
    http_reply_json(r, 200, sb_cstr(&sb));
    sb_free(&sb);
}

/* Phase 2 GPU runtime + planner endpoints. */
static void gpu_append_state(sbuf *sb)
{
    gpu_runtime_info gi;
    gpu_runtime_info_get(&gi);
    sb_printf(sb, "\"available\":%s,\"status\":", engine_gpu_available() ? "true" : "false");
    sb_json_str(sb, engine_gpu_status());
    sb_puts(sb, ",\"kernel_set\":");
    sb_json_str(sb, gpu_plan_kernel_set());
    sb_printf(sb, ",\"initialized\":%s,\"selftest_ran\":%s,\"selftest_passed\":%s",
              gi.initialized ? "true" : "false",
              gi.selftest_ran ? "true" : "false",
              gi.selftest_passed ? "true" : "false");
    sb_printf(sb, ",\"pool_bytes\":%llu,\"pool_used\":%llu,\"last_error_code\":%d,\"last_error\":",
              (unsigned long long)gi.pool_bytes, (unsigned long long)gi.pool_used,
              gi.last_error_code);
    sb_json_str(sb, gi.last_error);
}

/* Loaded-model telemetry (locks g_infer_mu briefly; safe during streaming
 * only when no generation is running: the lock waits for it). */
static void gpu_append_model_state(sbuf *sb)
{
    engine_stats st;
    memset(&st, 0, sizeof(st));
    /* trylock: status polls must never block behind a streaming generation */
    int locked = (pthread_mutex_trylock(&g_infer_mu) == 0);
    if (locked) {
        engine_get_stats(g_engine, &st);
        pthread_mutex_unlock(&g_infer_mu);
    }

    sb_printf(sb, ",\"model_busy\":%s,\"model_on_gpu\":%s,\"ops_backend\":",
              locked ? "false" : "true", st.backend_is_gpu ? "true" : "false");
    sb_json_str(sb, st.backend_is_gpu ? (st.reference ? "host-reference" : "gcn-gpu") : "cpu");
    sb_printf(sb, ",\"ops_reference\":%s,\"model_layers\":%d,\"model_ctx\":%d,\"weights_f16\":%s",
              st.reference ? "true" : "false", st.n_layers, st.n_ctx,
              st.quant_f16 ? "true" : "false");
    sb_printf(sb, ",\"last_tok_per_sec\":%.3f,\"model_pool_bytes\":%llu,"
                  "\"model_store_bytes\":%llu,\"model_pool_used\":%llu,\"model_kv_bytes\":%llu",
              st.tok_per_sec,
              (unsigned long long)st.pool_bytes,
              (unsigned long long)st.store_bytes,
              (unsigned long long)st.pool_used,
              (unsigned long long)st.kv_bytes);
}

static void handle_gpu_info(http_req *r)
{
    sbuf sb; sb_init(&sb);
    sb_putc(&sb, '{');
    gpu_append_state(&sb);
    gpu_append_model_state(&sb);
    sb_puts(&sb, "}\n");
    http_reply_json(r, 200, sb_cstr(&sb));
    sb_free(&sb);
}

static void handle_gpu_selftest(http_req *r)
{
    char detail[384];
    detail[0] = '\0';
    /* Serialize with model load/unload and GPU release: the self-test owns the
       GPU direct-memory pool while it runs. */
    pthread_mutex_lock(&g_infer_mu);
    int rc = engine_gpu_selftest(detail, sizeof(detail));
    pthread_mutex_unlock(&g_infer_mu);
    sbuf sb; sb_init(&sb);
    sb_printf(&sb, "{\"ok\":%s,\"detail\":", rc == 0 ? "true" : "false");
    sb_json_str(&sb, detail);
    sb_putc(&sb, ',');
    gpu_append_state(&sb);
    gpu_append_model_state(&sb);
    sb_puts(&sb, "}\n");
    http_reply_json(r, 200, sb_cstr(&sb));
    sb_free(&sb);
}

static void handle_gpu_release(http_req *r)
{
    /* Never release the runtime pool while the loaded model is using GCN ops:
       the completion label and hardware state live there. */
    pthread_mutex_lock(&g_infer_mu);
    engine_stats st;
    memset(&st, 0, sizeof(st));
    engine_get_stats(g_engine, &st);
    if (!st.backend_is_gpu) gpu_runtime_shutdown();
    pthread_mutex_unlock(&g_infer_mu);
    handle_gpu_info(r);
}

static void handle_gpu_bench(http_req *r)
{
    int prefill = 16, decode = 8;
    char *body = NULL;
    size_t len = 0;
    if (http_read_body(r, &body, &len, 1024u * 1024u) == 0 && body && len > 0) {
        json_value *j = json_parse(body, len);
        if (j) {
            json_value *pv = json_get(j, "prefill");
            json_value *dv = json_get(j, "decode");
            if (json_is_type(pv, JSON_NUM)) {
                int v = (int)json_number(pv, 16);
                if (v > 0) prefill = v;
            }
            if (json_is_type(dv, JSON_NUM)) {
                int v = (int)json_number(dv, 8);
                if (v > 0) decode = v;
            }
            json_free(j);
        }
    }
    free(body);
    if (prefill > 256) prefill = 256;
    if (decode > 64) decode = 64;

    double ptps = 0.0, dtps = 0.0;
    int rc = -1;
    int on_gpu = 0, reference = 0;
    char err[512];
    err[0] = '\0';

    pthread_mutex_lock(&g_infer_mu);
    if (!g_engine) {
        snprintf(err, sizeof(err), "no model loaded (send a chat request or POST /api/load first)");
    } else {
        engine_stats st;
        engine_get_stats(g_engine, &st);
        on_gpu = st.backend_is_gpu;
        reference = st.reference;
        rc = engine_bench(g_engine, prefill, decode, &ptps, &dtps);
        if (rc != 0) snprintf(err, sizeof(err), "%s", engine_last_error());
    }
    pthread_mutex_unlock(&g_infer_mu);

    sbuf sb; sb_init(&sb);
    sb_printf(&sb, "{\"ok\":%s,\"error\":", rc == 0 ? "true" : "false");
    sb_json_str(&sb, err);
    sb_printf(&sb, ",\"backend\":\"%s\",\"reference\":%s,\"prefill_tokens\":%d,"
                   "\"decode_tokens\":%d,\"prefill_tok_per_sec\":%.3f,"
                   "\"decode_tok_per_sec\":%.3f}\n",
              on_gpu ? (reference ? "host-reference" : "gcn-gpu") : "llama.cpp-cpu",
              reference ? "true" : "false",
              rc == 0 ? prefill : 0, rc == 0 ? decode : 0,
              rc == 0 ? ptps : 0.0, rc == 0 ? dtps : 0.0);
    http_reply_json(r, 200, sb_cstr(&sb));
    sb_free(&sb);
}

static void handle_gpu_plan(http_req *r)
{
    char model[256];
    query_param(http_query(r), "model", model, sizeof(model));
    if (!model[0]) { http_reply_error(r, 400, "missing ?model="); return; }

    api_rescan();
    model_entry m;
    if (!find_model_locked(model, &m)) { http_reply_error(r, 404, "model not found"); return; }

    gpu_model_plan plan;
    gpu_plan_evaluate(m.path, g_ctx, &plan);

    sbuf sb; sb_init(&sb);
    sb_printf(&sb, "{\"supported\":%s,\"inspected\":%s,\"arch\":",
              plan.supported ? "true" : "false", plan.inspected ? "true" : "false");
    sb_json_str(&sb, plan.arch);
    sb_puts(&sb, ",\"quant\":");
    sb_json_str(&sb, plan.quant);
    sb_puts(&sb, ",\"reason\":");
    sb_json_str(&sb, plan.reason);
    sb_puts(&sb, ",\"kernel_set\":");
    sb_json_str(&sb, gpu_plan_kernel_set());
    sb_printf(&sb, ",\"file_type\":%d,\"n_layers\":%d,\"n_embd\":%d,\"n_ff\":%d,\"n_heads\":%d,"
                   "\"n_kv_heads\":%d,\"head_dim\":%d,\"n_vocab\":%d,\"n_ctx_effective\":%d,"
                   "\"n_tensors\":%llu,\"weight_bytes\":%llu,\"store_bytes\":%llu,"
                   "\"act_bytes\":%llu,\"pool_bytes\":%llu,\"kv_cache_bytes\":%llu,"
                   "\"total_bytes\":%llu,\"rope_freq_base\":%.1f,\"rms_eps\":%.9g,"
                   "\"unknown_tensors\":%d}\n",
              plan.file_type, plan.n_layers, plan.n_embd, plan.n_ff, plan.n_heads,
              plan.n_kv_heads, plan.head_dim, plan.n_vocab, plan.n_ctx_effective,
              (unsigned long long)plan.n_tensors,
              (unsigned long long)plan.weight_bytes,
              (unsigned long long)plan.store_bytes,
              (unsigned long long)plan.act_bytes,
              (unsigned long long)plan.pool_bytes,
              (unsigned long long)plan.kv_cache_bytes,
              (unsigned long long)plan.total_bytes,
              plan.rope_freq_base, plan.rms_eps,
              plan.unknown_tensors);
    http_reply_json(r, 200, sb_cstr(&sb));
    sb_free(&sb);
}

static void handle_models_json(http_req *r)
{
    model_entry *local = (model_entry *)calloc(MAX_MODELS, sizeof(model_entry));
    if (!local) { http_reply_error(r, 500, "out of memory"); return; }
    int n;
    api_rescan();
    pthread_mutex_lock(&g_models_mu);
    n = g_nmodels;
    if (n > 0) memcpy(local, g_models, sizeof(model_entry) * (size_t)n);
    pthread_mutex_unlock(&g_models_mu);

    sbuf sb; sb_init(&sb);
    sb_puts(&sb, "{\"models\":[");
    for (int i = 0; i < n; i++) {
        if (i) sb_putc(&sb, ',');
        sb_puts(&sb, "{\"id\":");
        sb_json_str(&sb, local[i].name);
        sb_puts(&sb, ",\"name\":");
        sb_json_str(&sb, local[i].name);
        sb_puts(&sb, ",\"file\":");
        {
            char base[160];
            util_basename(local[i].path, base, sizeof(base));
            sb_json_str(&sb, base);
        }
        sb_puts(&sb, ",\"arch\":");
        sb_json_str(&sb, local[i].arch);
        sb_puts(&sb, ",\"quant\":");
        sb_json_str(&sb, ps4llm_quant_name(local[i].file_type));
        sb_printf(&sb, ",\"size\":%ld,\"loaded\":%s}", local[i].size,
                  model_is_loaded(local[i].path) ? "true" : "false");
    }
    sb_puts(&sb, "],\"dir\":");
    sb_json_str(&sb, g_upload_dir);
    sb_puts(&sb, "}\n");
    http_reply_json(r, 200, sb_cstr(&sb));
    sb_free(&sb);
    free(local);
}

static void handle_v1_models(http_req *r)
{
    model_entry *local = (model_entry *)calloc(MAX_MODELS, sizeof(model_entry));
    if (!local) { http_reply_error(r, 500, "out of memory"); return; }
    int n;
    api_rescan();
    pthread_mutex_lock(&g_models_mu);
    n = g_nmodels;
    if (n > 0) memcpy(local, g_models, sizeof(model_entry) * (size_t)n);
    pthread_mutex_unlock(&g_models_mu);

    sbuf sb; sb_init(&sb);
    sb_puts(&sb, "{\"object\":\"list\",\"data\":[");
    for (int i = 0; i < n; i++) {
        if (i) sb_putc(&sb, ',');
        sb_puts(&sb, "{\"id\":");
        sb_json_str(&sb, local[i].name);
        sb_printf(&sb, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"ps4\"}",
                  (long long)time(NULL));
    }
    sb_puts(&sb, "]}\n");
    http_reply_json(r, 200, sb_cstr(&sb));
    sb_free(&sb);
    free(local);
}

static void handle_upload(http_req *r)
{
    char name[256];
    query_param(http_query(r), "name", name, sizeof(name));
    if (!name[0]) { http_reply_error(r, 400, "missing ?name="); return; }
    if (!util_ends_with_ci(name, ".gguf")) { http_reply_error(r, 400, "only .gguf files are accepted"); return; }
    if (strstr(name, "..") || strchr(name, '/') || strchr(name, '\\')) {
        http_reply_error(r, 400, "invalid file name");
        return;
    }

    long total = http_content_length(r);
    if (total <= 0) { http_reply_error(r, 400, "Content-Length required"); return; }

    if (util_mkdir_p(g_upload_dir) != 0) {
        http_reply_error(r, 500, "model directory is not writable");
        return;
    }

    char path[1400], tmp_path[1420];
    snprintf(path, sizeof(path), "%s/%s", g_upload_dir, name);
    snprintf(tmp_path, sizeof(tmp_path), "%s.upload.tmp", path);

    /* Write to a side file and only replace the real model when complete.
       Replacing a model that is currently loaded would otherwise overwrite
       the file llama.cpp has mmap'ed and crash on the next token. */
    FILE *f = fopen(tmp_path, "wb");
    if (!f) { http_reply_error(r, 500, "cannot create file on the console"); return; }

    const size_t buf_size = 65536;
    char *buf = (char *)malloc(buf_size);
    if (!buf) {
        fclose(f);
        remove(tmp_path);
        http_reply_error(r, 500, "out of memory");
        return;
    }
    long remaining = total;
    while (remaining > 0) {
        size_t want = (size_t)remaining < buf_size ? (size_t)remaining : buf_size;
        if (http_read_raw(r, buf, want) != 0) {
            free(buf);
            fclose(f);
            remove(tmp_path);
            http_reply_error(r, 400, "upload interrupted");
            return;
        }
        if (fwrite(buf, 1, want, f) != want) {
            free(buf);
            fclose(f);
            remove(tmp_path);
            http_reply_error(r, 500, "disk full?");
            return;
        }
        remaining -= (long)want;
    }
    free(buf);
    fclose(f);

    /* Serialise with inference: wait for any running chat, then unload the
       old model if this upload replaces it, and swap the file in. */
    pthread_mutex_lock(&g_infer_mu);
    if (g_engine && model_is_loaded(path)) {
        engine_free(g_engine);
        g_engine = NULL;
        set_loaded_info("", "");
    }
    int rr = rename(tmp_path, path);
    if (rr != 0) {
        remove(path);
        rr = rename(tmp_path, path);
    }
    pthread_mutex_unlock(&g_infer_mu);
    if (rr != 0) {
        remove(tmp_path);
        http_reply_error(r, 500, "cannot save uploaded model");
        return;
    }

    api_rescan();

    sbuf sb; sb_init(&sb);
    sb_puts(&sb, "{\"ok\":true,\"file\":");
    sb_json_str(&sb, name);
    sb_printf(&sb, ",\"size\":%ld}\n", total);
    http_reply_json(r, 200, sb_cstr(&sb));
    sb_free(&sb);
}

static void handle_load(http_req *r)
{
    char err[256];
    json_value *root = read_json(r, err, sizeof(err));
    if (!root) { http_reply_error(r, 400, err); return; }

    const char *id = json_string(json_get(root, "model"), NULL);
    char idcopy[256];
    snprintf(idcopy, sizeof(idcopy), "%s", id ? id : "");
    json_free(root);

    api_rescan();

    pthread_mutex_lock(&g_infer_mu);
    model_entry m;
    if (!find_model_locked(idcopy, &m)) {
        pthread_mutex_unlock(&g_infer_mu);
        http_reply_error(r, 404, "model not found");
        return;
    }
    int rc = ensure_loaded(&m, err, sizeof(err));
    const char *nm = rc == 0 ? engine_model_name(g_engine) : "";
    char nmcopy[160];
    snprintf(nmcopy, sizeof(nmcopy), "%s", nm);
    pthread_mutex_unlock(&g_infer_mu);

    if (rc != 0) { http_reply_error(r, 500, err); return; }

    sbuf sb; sb_init(&sb);
    sb_puts(&sb, "{\"ok\":true,\"model\":");
    sb_json_str(&sb, nmcopy);
    sb_puts(&sb, "}\n");
    http_reply_json(r, 200, sb_cstr(&sb));
    sb_free(&sb);
}

static void handle_unload(http_req *r)
{
    pthread_mutex_lock(&g_infer_mu);
    if (g_engine) { engine_free(g_engine); g_engine = NULL; }
    set_loaded_info("", "");
    pthread_mutex_unlock(&g_infer_mu);
    http_reply_json(r, 200, "{\"ok\":true}\n");
}

/* shared by /v1/chat/completions, /v1/completions and /api/chat */
static void handle_generate(http_req *r, int legacy, int ollama)
{
    char err[256];
    json_value *root = read_json(r, err, sizeof(err));
    if (!root) { http_reply_error(r, 400, err); return; }

    msg_list ml;
    char *prompt_copy = NULL;

    if (legacy && !json_is_type(json_get(root, "messages"), JSON_ARR)) {
        /* /v1/completions: {prompt: "..."} */
        const char *pr = json_string(json_get(root, "prompt"), NULL);
        if (!pr) { json_free(root); http_reply_error(r, 400, "prompt or messages required"); return; }
        ml.roles = (char **)calloc(1, sizeof(char *));
        ml.contents = (char **)calloc(1, sizeof(char *));
        ml.n = 1;
        ml.roles[0] = util_strdup("user");
        prompt_copy = util_strdup(pr);
        ml.contents[0] = prompt_copy;
    } else {
        if (parse_messages(root, &ml) != 0) {
            json_free(root);
            http_reply_error(r, 400, "messages[] is required");
            return;
        }
    }

    const char *model_id = json_string(json_get(root, "model"), NULL);
    char model_copy[256];
    snprintf(model_copy, sizeof(model_copy), "%s", model_id ? model_id : "");

    int stream = json_boolval(json_get(root, "stream"), ollama ? 1 : 0);

    engine_params p;
    memset(&p, 0, sizeof(p));
    p.temperature = (float)json_number(json_get(root, "temperature"), 0.7);
    p.top_p       = (float)json_number(json_get(root, "top_p"), 0.95);
    p.top_k       = (int)json_number(json_get(root, "top_k"), 40);
    p.min_p       = (float)json_number(json_get(root, "min_p"), 0.05);
    p.max_tokens  = (int)json_number(json_get(root, "max_tokens"),
                                     (int)json_number(json_get(root, "max_completion_tokens"),
                                     (int)json_number(json_get(root, "num_predict"), 256)));
    p.seed        = (unsigned)json_number(json_get(root, "seed"), 0);

    json_free(root);

    chat_msg *msgs = (chat_msg *)calloc((size_t)ml.n, sizeof(chat_msg));
    if (!msgs) { msg_list_free(&ml); http_reply_error(r, 500, "out of memory"); return; }
    for (int i = 0; i < ml.n; i++) {
        msgs[i].role = ml.roles[i];
        msgs[i].content = ml.contents[i];
    }

    api_rescan();

    char idbuf[64];
    int req_id;
    pthread_mutex_lock(&g_models_mu);
    req_id = ++g_req_counter;
    pthread_mutex_unlock(&g_models_mu);
    snprintf(idbuf, sizeof(idbuf), "%s-%d", ollama ? "ps4llm" : "chatcmpl", req_id);

    char model_name[160] = "";
    int http_status = 0;
    int ptok = 0, ctok = 0;
    char fail_msg[256] = "";

    pthread_mutex_lock(&g_infer_mu);

    model_entry m;
    if (!find_model_locked(model_copy, &m)) {
        if (api_model_count()) snprintf(fail_msg, sizeof(fail_msg), "model '%s' not found", model_copy);
        else snprintf(fail_msg, sizeof(fail_msg), "no .gguf model found on the console");
        http_status = 404;
    } else if (ensure_loaded(&m, err, sizeof(err)) != 0) {
        snprintf(fail_msg, sizeof(fail_msg), "%s", err);
        http_status = 500;
    } else {
        snprintf(model_name, sizeof(model_name), "%s", m.name);
    }

    if (http_status) {
        pthread_mutex_unlock(&g_infer_mu);
        free(msgs);
        msg_list_free(&ml);
        http_reply_error(r, http_status, fail_msg);
        return;
    }

    long long created = (long long)time(NULL);

    if (stream) {
        if (http_stream_begin(r, ollama ? "application/x-ndjson" : "text/event-stream; charset=utf-8") != 0) {
            pthread_mutex_unlock(&g_infer_mu);
            free(msgs);
            msg_list_free(&ml);
            return;
        }

        /* opening chunk (role) - some clients need it */
        if (!legacy && !ollama) {
            sbuf sb; sb_init(&sb);
            sb_printf(&sb, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":",
                      idbuf, created);
            sb_json_str(&sb, model_name);
            sb_puts(&sb, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n");
            http_stream_write(r, sb_cstr(&sb), sb.len);
            sb_free(&sb);
        }

        gen_out g;
        memset(&g, 0, sizeof(g));
        g.r = r; g.id = idbuf; g.model = model_name; g.created = created;
        g.legacy = legacy; g.ollama = ollama;

        int rc = engine_chat(g_engine, msgs, ml.n, &p, gen_cb, &g, &ptok, &ctok);

        if (rc == 0) {
            if (ollama) {
                sbuf sb; sb_init(&sb);
                sb_puts(&sb, "{\"model\":");
                sb_json_str(&sb, model_name);
                sb_puts(&sb, ",\"created_at\":\"");
                sb_printf(&sb, "%lld", created);
                sb_puts(&sb, "\",\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,");
                sb_printf(&sb, "\"prompt_eval_count\":%d,\"eval_count\":%d}\n", ptok, ctok);
                http_stream_write(r, sb_cstr(&sb), sb.len);
                sb_free(&sb);
            } else {
                sbuf sb; sb_init(&sb);
                sb_printf(&sb, "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":",
                          idbuf, legacy ? "text_completion" : "chat.completion.chunk", created);
                sb_json_str(&sb, model_name);
                sb_puts(&sb, ",\"choices\":[{\"index\":0,");
                sb_puts(&sb, legacy ? "\"text\":\"\"" : "\"delta\":{}");
                sb_printf(&sb, ",\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}\n\n",
                          ptok, ctok, ptok + ctok);
                http_stream_write(r, sb_cstr(&sb), sb.len);
                sb_free(&sb);
                http_stream_puts(r, "data: [DONE]\n\n");
            }
        }
        http_stream_end(r);
    } else {
        sbuf out; sb_init(&out);
        gen_out g;
        memset(&g, 0, sizeof(g));
        g.sink = &out; g.id = idbuf; g.model = model_name; g.created = created;
        g.legacy = legacy; g.ollama = ollama;

        int rc = engine_chat(g_engine, msgs, ml.n, &p, gen_cb, &g, &ptok, &ctok);

        if (rc != 0) {
            sb_free(&out);
            pthread_mutex_unlock(&g_infer_mu);
            free(msgs);
            msg_list_free(&ml);
            http_reply_error(r, 500, engine_last_error());
            return;
        }

        sbuf sb; sb_init(&sb);
        if (ollama) {
            sb_puts(&sb, "{\"model\":");
            sb_json_str(&sb, model_name);
            sb_printf(&sb, ",\"created_at\":\"%lld\",\"message\":{\"role\":\"assistant\",\"content\":", created);
            sb_json_str(&sb, sb_cstr(&out));
            sb_printf(&sb, "},\"done\":true,\"prompt_eval_count\":%d,\"eval_count\":%d}\n", ptok, ctok);
        } else {
            sb_printf(&sb, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":",
                      idbuf, legacy ? "text_completion" : "chat.completion", created);
            sb_json_str(&sb, model_name);
            sb_puts(&sb, ",\"choices\":[{\"index\":0,");
            if (legacy) {
                sb_puts(&sb, "\"text\":");
            } else {
                sb_puts(&sb, "\"message\":{\"role\":\"assistant\",\"content\":");
            }
            sb_json_str(&sb, sb_cstr(&out));
            if (!legacy) sb_puts(&sb, "}");
            sb_printf(&sb, ",\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}\n",
                      ptok, ctok, ptok + ctok);
        }
        http_reply_json(r, 200, sb_cstr(&sb));
        sb_free(&sb);
        sb_free(&out);
    }

    pthread_mutex_unlock(&g_infer_mu);
    free(msgs);
    msg_list_free(&ml);
}

/* ------------------------------------------------------------ router */

void api_handle(http_req *r)
{
    const char *path = http_path(r);
    const char *method = http_method(r);
    int is_get = strcmp(method, "GET") == 0;
    int is_post = strcmp(method, "POST") == 0;

    if (is_get) {
        if (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0) { serve_asset(r, "/"); return; }
        if (strcmp(path, "/style.css") == 0)  { serve_asset(r, "/style.css"); return; }
        if (strcmp(path, "/app.js") == 0)     { serve_asset(r, "/app.js"); return; }
        if (strcmp(path, "/favicon.ico") == 0) { http_reply(r, 204, NULL, NULL, 0); return; }
        if (strcmp(path, "/health") == 0)     { handle_health(r); return; }
        if (strcmp(path, "/api/info") == 0 || strcmp(path, "/api/ps4") == 0) { handle_info(r); return; }
        if (strcmp(path, "/api/gpu") == 0 || strcmp(path, "/api/gpu/info") == 0) { handle_gpu_info(r); return; }
        if (strcmp(path, "/api/gpu/plan") == 0) { handle_gpu_plan(r); return; }
        if (strcmp(path, "/api/models") == 0) { handle_models_json(r); return; }
        if (strcmp(path, "/v1/models") == 0)  { handle_v1_models(r); return; }
    }

    if (is_post) {
        if (strcmp(path, "/v1/chat/completions") == 0) { handle_generate(r, 0, 0); return; }
        if (strcmp(path, "/v1/completions") == 0)      { handle_generate(r, 1, 0); return; }
        if (strcmp(path, "/api/chat") == 0)            { handle_generate(r, 0, 1); return; }
        if (strcmp(path, "/api/upload") == 0)          { handle_upload(r); return; }
        if (strcmp(path, "/api/load") == 0)            { handle_load(r); return; }
        if (strcmp(path, "/api/unload") == 0)          { handle_unload(r); return; }
        if (strcmp(path, "/api/gpu/selftest") == 0)    { handle_gpu_selftest(r); return; }
        if (strcmp(path, "/api/gpu/release") == 0)     { handle_gpu_release(r); return; }
        if (strcmp(path, "/api/gpu/bench") == 0)       { handle_gpu_bench(r); return; }
    }

    http_reply_error(r, 404, "unknown endpoint");
}

const char *api_loaded_model(void)
{
    static char tmp[160];
    get_loaded_info(NULL, 0, tmp, sizeof(tmp));
    return tmp;
}

int api_init(const api_config *cfg)
{
    if (!cfg) return -1;
    g_scan_dirs = cfg->model_dirs;
    g_scan_ndirs = cfg->n_dirs;
    snprintf(g_upload_dir, sizeof(g_upload_dir), "%s",
             cfg->upload_dir ? cfg->upload_dir : "models");
    snprintf(g_default_model, sizeof(g_default_model), "%s",
             cfg->default_model ? cfg->default_model : "");
    g_threads = cfg->n_threads > 0 ? cfg->n_threads : 4;
    g_ctx = cfg->n_ctx > 0 ? cfg->n_ctx : 2048;
    g_engine_mode = (cfg->engine_mode == ENGINE_MODE_CPU || cfg->engine_mode == ENGINE_MODE_GPU)
                    ? cfg->engine_mode : ENGINE_MODE_AUTO;
    g_start_ms = util_now_ms();
    util_local_ip(g_ip, sizeof(g_ip));

    api_rescan();

    if (g_default_model[0]) {
        pthread_mutex_lock(&g_infer_mu);
        model_entry m;
        if (find_model_locked(g_default_model, &m)) {
            char err[256];
            if (ensure_loaded(&m, err, sizeof(err)) != 0) {
                fprintf(stderr, "[api] could not preload model: %s\n", err);
            }
        }
        pthread_mutex_unlock(&g_infer_mu);
    }
    return 0;
}

void api_shutdown(void)
{
    pthread_mutex_lock(&g_infer_mu);
    if (g_engine) { engine_free(g_engine); g_engine = NULL; }
    set_loaded_info("", "");
    pthread_mutex_unlock(&g_infer_mu);
}
