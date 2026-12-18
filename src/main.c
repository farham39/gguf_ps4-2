/*
 * PS4 LLM Studio - entry point
 *
 * Runs a tiny HTTP server on the console (default port 1234) that
 *   - serves the chat web UI  (open http://<ps4-ip>:1234 on your phone)
 *   - exposes an OpenAI compatible API (/v1/models, /v1/chat/completions)
 *   - runs GGUF models locally through llama.cpp
 */
#include "api.h"
#include "engine.h"
#include "gguf.h"
#include "httpd.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  include <windows.h>
#  define SLEEP_MS(ms) Sleep(ms)
#else
#  include <unistd.h>
#  include <signal.h>
#  define SLEEP_MS(ms) usleep((useconds_t)(ms) * 1000u)
#endif

/* PS4 note: OpenOrbis provides plain BSD sockets (socket/bind/listen/accept)
   via libkernel/libc; no libSceNet / sceNetInit() call is needed (see the
   toolchain's samples/networking). Do not reference sceNetInit here either:
   create-fself rejects imports that are not resolved from a linked library. */

#define APP_NAME    "PS4 LLM Studio"
#define APP_VERSION "1.0.0"

/* ------------------------------------------------------------ config */

typedef struct {
    int         port;
    int         threads;
    int         ctx;
    char        engine[16];   /* auto / cpu / gpu */
    char        model[256];
    char        models_dir[512];
} app_config;

static void config_defaults(app_config *c)
{
    memset(c, 0, sizeof(*c));
    c->port    = 1234;
#ifdef __ORBIS__
    c->threads = 6;
#else
    c->threads = 4;
#endif
    c->ctx = 2048;
    snprintf(c->engine, sizeof(c->engine), "auto");
#ifdef __ORBIS__
    snprintf(c->models_dir, sizeof(c->models_dir), "/data/models");
#else
    snprintf(c->models_dir, sizeof(c->models_dir), "models");
#endif
}

static void config_parse_file(app_config *c, const char *path)
{
    size_t len = 0;
    char *text = util_read_file(path, &len);
    if (!text) return;

    char *p = text;
    while (p && *p) {
        char *nl = strchr(p, '\n');
        if (nl) *nl = '\0';
        char *line = p;
        util_trim(line);
        char *eq = strchr(line, '=');
        if (line[0] && line[0] != '#' && line[0] != ';' && eq) {
            *eq = '\0';
            char *key = line;
            char *val = eq + 1;
            util_trim(key);
            util_trim(val);
            if (!strcmp(key, "port"))        c->port = atoi(val);
            else if (!strcmp(key, "threads")) c->threads = atoi(val);
            else if (!strcmp(key, "ctx"))     c->ctx = atoi(val);
            else if (!strcmp(key, "engine"))  snprintf(c->engine, sizeof(c->engine), "%s", val);
            else if (!strcmp(key, "model"))   snprintf(c->model, sizeof(c->model), "%s", val);
            else if (!strcmp(key, "models_dir")) snprintf(c->models_dir, sizeof(c->models_dir), "%s", val);
        }
        p = nl ? nl + 1 : NULL;
    }
    free(text);
}

static void config_parse_env(app_config *c)
{
    const char *v;
    if ((v = getenv("PS4LLM_PORT")) != NULL)    c->port = atoi(v);
    if ((v = getenv("PS4LLM_THREADS")) != NULL) c->threads = atoi(v);
    if ((v = getenv("PS4LLM_CTX")) != NULL)     c->ctx = atoi(v);
    if ((v = getenv("PS4LLM_ENGINE")) != NULL)  snprintf(c->engine, sizeof(c->engine), "%s", v);
    if ((v = getenv("PS4LLM_MODEL")) != NULL)   snprintf(c->model, sizeof(c->model), "%s", v);
    if ((v = getenv("PS4LLM_MODELS")) != NULL)  snprintf(c->models_dir, sizeof(c->models_dir), "%s", v);
}

/* ------------------------------------------------------------ helpers */

static int parse_engine_mode(const char *s)
{
    if (!s || !s[0]) return ENGINE_MODE_AUTO;
    if (!strcmp(s, "cpu")) return ENGINE_MODE_CPU;
    if (!strcmp(s, "gpu")) return ENGINE_MODE_GPU;
    if (!strcmp(s, "auto")) return ENGINE_MODE_AUTO;
    fprintf(stderr, "[ps4llm] unknown engine '%s' (expected auto/cpu/gpu), using auto\n", s);
    return ENGINE_MODE_AUTO;
}

static const char *pick_writable_dir(const char *const *candidates, int n)
{
    for (int i = 0; i < n; i++) {
        if (!candidates[i]) continue;
        if (util_mkdir_p(candidates[i]) == 0) return candidates[i];
    }
    return candidates[0];
}

static void print_banner(const app_config *c, const char *upload_dir, int n_models, int engine_mode)
{
    char ip[64];
    util_local_ip(ip, sizeof(ip));

    printf("\n");
    printf("  ==========================================================\n");
    printf("   %s  v%s\n", APP_NAME, APP_VERSION);
    printf("  ----------------------------------------------------------\n");
    printf("   backend   : %s  (engine: %s)\n", engine_backend(), engine_mode_name(engine_mode));
    printf("   gpu       : %s  [%s]\n", engine_gpu_available() ? "available" : "not available", engine_gpu_status());
    printf("   models    : %s  (%d file%s)\n", upload_dir, n_models, n_models == 1 ? "" : "s");
    printf("   threads   : %d      ctx: %d\n", c->threads, c->ctx);
    printf("   ----------------------------------------------------------\n");
    printf("   Open on your phone (same Wi-Fi):\n");
    printf("     http://%s:%d\n", ip, c->port);
    printf("   API base URL:\n");
    printf("     http://%s:%d/v1\n", ip, c->port);
    printf("  ==========================================================\n\n");
    fflush(stdout);
}

/* ------------------------------------------------------------ main */

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;

    util_net_init();
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

#ifdef _WIN32
    /* Windows console: make sure UTF-8 output is not garbled */
    SetConsoleOutputCP(65001);
#else
    signal(SIGPIPE, SIG_IGN);
#endif

    app_config cfg;
    config_defaults(&cfg);

#ifdef __ORBIS__
    config_parse_file(&cfg, "/data/ps4llm.conf");
    config_parse_file(&cfg, "/app0/ps4llm.conf");
#else
    config_parse_file(&cfg, "ps4llm.conf");
#endif
    config_parse_env(&cfg);

    int engine_mode = parse_engine_mode(cfg.engine);

    /* model search path: the writable dir first, then read-only fallbacks */
#ifdef __ORBIS__
    const char *writable[] = { "/data/models", "/data/ps4llm/models", "/user/data/models", "/mnt/usb0/models", "/mnt/usb1/models" };
    const char *readonly[] = { "/app0/models", "/data/models", "/user/data/models", "/mnt/usb0/models", "/mnt/usb1/models" };
#else
    const char *writable[] = { cfg.models_dir, "models", "../models" };
    const char *readonly[] = { cfg.models_dir, "models", "../models", "./gguf" };
#endif

    const char *upload_dir = pick_writable_dir(writable, (int)(sizeof(writable) / sizeof(writable[0])));

    static const char *scan_dirs[8];
    int n_scan = 0;
    scan_dirs[n_scan++] = upload_dir;
    for (size_t i = 0; i < sizeof(readonly) / sizeof(readonly[0]) && n_scan < 8; i++) {
        int dup = 0;
        for (int k = 0; k < n_scan; k++)
            if (strcmp(scan_dirs[k], readonly[i]) == 0) { dup = 1; break; }
        if (!dup) scan_dirs[n_scan++] = readonly[i];
    }

    api_config ac;
    memset(&ac, 0, sizeof(ac));
    ac.model_dirs    = scan_dirs;
    ac.n_dirs        = n_scan;
    ac.upload_dir    = upload_dir;
    ac.n_threads     = cfg.threads > 0 ? cfg.threads : 4;
    ac.n_ctx         = cfg.ctx > 0 ? cfg.ctx : 2048;
    ac.default_model = cfg.model[0] ? cfg.model : NULL;
    ac.engine_mode   = engine_mode;

    if (api_init(&ac) != 0) {
        fprintf(stderr, "[ps4llm] api_init failed\n");
        return 1;
    }
    int rc = httpd_start(cfg.port, api_handle);
    if (rc != 0) {
        fprintf(stderr, "[ps4llm] cannot listen on port %d (error %d)\n", cfg.port, rc);
        fprintf(stderr, "[ps4llm] is another app already using this port?\n");
        api_shutdown();
        util_net_shutdown();
        return 1;
    }

    model_entry *tmp = (model_entry *)calloc(64, sizeof(model_entry));
    int n_models = tmp ? models_scan(scan_dirs, n_scan, tmp, 64) : 0;
    print_banner(&cfg, upload_dir, n_models, engine_mode);
    free(tmp);

    /* keep the process alive; the console app runs until the user quits */
    for (;;) SLEEP_MS(1000);

    httpd_stop();
    api_shutdown();
    util_net_shutdown();
    return 0;
}
