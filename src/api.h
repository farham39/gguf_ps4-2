/* api.h - HTTP API + web UI routing (OpenAI compatible) */
#ifndef PS4LLM_API_H
#define PS4LLM_API_H

#include "httpd.h"
#include "engine.h"

typedef struct {
    const char *const *model_dirs;   /* where to look for .gguf files */
    int                n_dirs;
    const char        *upload_dir;   /* writable dir for uploaded models */
    int                n_threads;
    int                n_ctx;
    const char        *default_model;
    int                engine_mode;  /* engine_mode: auto / cpu / gpu */
} api_config;

int         api_init(const api_config *cfg);
void        api_handle(http_req *r);
const char *api_loaded_model(void);
void        api_shutdown(void);

#endif
