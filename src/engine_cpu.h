/* engine_cpu.h - internal llama.cpp/demo CPU backend (engine.cpp).
 * Public callers use engine.h; backend.c dispatches to this or gpu_engine.c. */
#ifndef PS4LLM_ENGINE_CPU_H
#define PS4LLM_ENGINE_CPU_H

#include "engine.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cpu_engine cpu_engine;

cpu_engine *cpu_engine_load(const engine_config *cfg);
void        cpu_engine_free(cpu_engine *e);
const char *cpu_engine_backend(void);
const char *cpu_engine_model_name(const cpu_engine *e);
int         cpu_engine_chat(cpu_engine *e, const chat_msg *msgs, int n_msgs,
                            const engine_params *p, engine_token_cb cb, void *ud,
                            int *out_prompt_tokens, int *out_completion_tokens);
const char *cpu_engine_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
