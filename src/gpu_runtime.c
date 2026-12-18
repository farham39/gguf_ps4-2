/*
 * gpu_runtime.c - PS4 GCN/GnmDriver compute runtime (phase 2).
 *
 * Built only for the PS4 target (PS4LLM_HAVE_GPU); host builds get stubs so
 * make / tests keep working on a PC.  The runtime:
 *   1. reserves a small GPU-visible direct-memory pool (WC Garlic, type 3,
 *      with fallback to normal direct memory) through libkernel,
 *   2. creates the default Gnm hardware state (sceGnmDrawInitDefaultHardwareState350),
 *   3. copies the precompiled GCN kernel (src/gpu_kernel_selftest.h) into it,
 *   4. builds a PM4 command buffer: compute register setup, DISPATCH_DIRECT,
 *      cache maintenance and an end-of-pipe completion label,
 *   5. submits it with sceGnmSubmitCommandBuffers() + sceGnmSubmitDone()
 *      and waits for the label with a timeout.
 *
 * The PM4 packet layout and cache maintenance follow the known-good PS4
 * GCN2 (Bonaire/gfx701) compute submission sequence.
 */
#include "gpu_runtime.h"
#include "threads.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#ifdef PS4LLM_HAVE_GPU
#include <orbis/libkernel.h>
#include <orbis/GnmDriver.h>
#include "gpu_kernel_selftest.h"
#endif

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static gpu_runtime_info g_info;
#ifdef PS4LLM_HAVE_GPU
static char g_status[256] =
    "phase 2 GCN runtime compiled; compute self-test not run yet (POST /api/gpu/selftest)";
#else
static char g_status[256] = "GPU runtime not compiled in this build (CPU-only host build)";
#endif

int gpu_runtime_available(void)
{
#ifdef PS4LLM_HAVE_GPU
    return 1;
#else
    return 0;
#endif
}

const char *gpu_runtime_status(void)
{
    return g_status;
}

void gpu_runtime_info_get(gpu_runtime_info *out)
{
    if (!out) return;
    pthread_mutex_lock(&g_mu);
    *out = g_info;
    out->available = gpu_runtime_available();
    pthread_mutex_unlock(&g_mu);
}

#ifdef PS4LLM_HAVE_GPU

/* ------------------------------------------------------------ constants */

#define ALIGN_2MB            (2ull << 20)
#define DEFAULT_SELFTEST_N   4096u
#define DCB_OFF              0u
#define DCB_BYTES            (512u * 1024u)
#define KARGS_OFF            (512u * 1024u)
#define KARGS_BYTES          (64u * 1024u)
#define SCRATCH_OFF          (576u * 1024u)
#define SCRATCH_BYTES        4096u
#define CODE_OFF             (580u * 1024u)   /* 256-byte aligned */
#define DATA_OFF             (640u * 1024u)
#define MIN_POOL_BYTES       (2ull << 20)

/* SH registers (offsets from the compute register base, as used by Gnm) */
#define SH_START_X                  0x204
#define SH_NUM_THREAD_X             0x207
#define SH_PGM_LO                   0x20C
#define SH_PGM_RSRC1                0x212
#define SH_RESOURCE_LIMITS          0x215
#define SH_STATIC_THREAD_MGMT_SE0   0x216
#define SH_TMPRING_SIZE             0x218
#define SH_USER_DATA_0              0x240

#define EV_CS_PARTIAL_FLUSH         (7u | (4u << 8))
#define EV_BOTTOM_OF_PIPE_TS        (0x28u | (5u << 8))
#define EV_CACHE_FLUSH_AND_INV_TS   (0x14u | (5u << 8))
#define EOP_WB_INV_L1_L2            (0x38u << 12)
#define COHER_TCL1_KCACHE           ((1u << 22) | (1u << 27))
#define COHER_L2_TCL1_KCACHE        ((1u << 22) | (1u << 23) | (1u << 27))
#define LABEL_DONE                  0x600DF00Du

/* ------------------------------------------------------------ state */

static uint8_t       *g_pool;
static uint64_t       g_pool_bytes;
static off_t          g_pool_off;
static int            g_pool_memtype;
static uint32_t       g_init_state[256];
static volatile uint32_t *g_label;
static volatile uint64_t *g_stamps;

static void set_status_locked(void)
{
    if (g_info.selftest_passed) {
        snprintf(g_status, sizeof(g_status),
                 "phase 2 GCN runtime ready: compute self-test passed (%llu MiB GPU pool)",
                 (unsigned long long)(g_info.pool_bytes >> 20));
    } else if (g_info.selftest_ran) {
        snprintf(g_status, sizeof(g_status),
                 "phase 2 GCN runtime self-test FAILED: %s",
                 g_info.last_error[0] ? g_info.last_error : "unknown error");
    } else if (g_info.initialized) {
        snprintf(g_status, sizeof(g_status),
                 "phase 2 GCN runtime initialised (%llu MiB GPU pool); compute self-test not run yet",
                 (unsigned long long)(g_info.pool_bytes >> 20));
    } else if (g_info.last_error[0]) {
        snprintf(g_status, sizeof(g_status),
                 "phase 2 GCN runtime unavailable: %s", g_info.last_error);
    } else {
        snprintf(g_status, sizeof(g_status),
                 "phase 2 GCN runtime compiled; compute self-test not run yet (POST /api/gpu/selftest)");
    }
}

static void set_error_locked(int code, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_info.last_error, sizeof(g_info.last_error), fmt, ap);
    va_end(ap);
    g_info.last_error_code = code;
    set_status_locked();
}

/* ------------------------------------------------------------ PM4 builder */

typedef struct {
    uint32_t *w;
    uint32_t  cap;
    uint32_t  n;
    int       ovf;
} pm4;

static void pm4_put(pm4 *p, uint32_t w)
{
    if (p->n < p->cap) p->w[p->n] = w;
    else p->ovf = 1;
    p->n++;
}

static void pm4_pkt3(pm4 *p, uint32_t op, uint32_t ndata, int compute)
{
    pm4_put(p, (3u << 30) | ((ndata - 1u) << 16) | (op << 8) | (compute ? 2u : 0u));
}

static void pm4_set_sh(pm4 *p, uint32_t reg, uint32_t n, const uint32_t *v)
{
    pm4_pkt3(p, 0x76, n + 1u, 0);
    pm4_put(p, reg);
    for (uint32_t i = 0; i < n; i++) pm4_put(p, v[i]);
}

static void pm4_set_sh1(pm4 *p, uint32_t reg, uint32_t a)
{
    pm4_set_sh(p, reg, 1, &a);
}

static void pm4_acquire(pm4 *p, uint32_t cntl)
{
    pm4_pkt3(p, 0x58, 6, 0);
    pm4_put(p, cntl);
    pm4_put(p, 0xFFFFFFFFu);
    pm4_put(p, 0);
    pm4_put(p, 0);
    pm4_put(p, 0);
    pm4_put(p, 0x0A);
}

static void pm4_eop(pm4 *p, uint32_t event, uint64_t addr, uint32_t data_sel, uint32_t value)
{
    pm4_pkt3(p, 0x47, 5, 0);
    pm4_put(p, event);
    pm4_put(p, (uint32_t)addr);
    pm4_put(p, (uint32_t)((addr >> 32) & 0xFFFFu) | (data_sel << 29));
    pm4_put(p, value);
    pm4_put(p, 0);
}

/* ------------------------------------------------------------ direct memory */

static void pool_release_locked(void)
{
    if (g_pool) {
        sceKernelMunmap(g_pool, (size_t)g_pool_bytes);
        sceKernelReleaseDirectMemory(g_pool_off, (size_t)g_pool_bytes);
        g_pool = NULL;
        g_pool_bytes = 0;
        g_info.pool_bytes = 0;
        g_info.pool_used = 0;
        g_info.initialized = 0;
    }
}

static int pool_reserve_locked(void)
{
    static const uint64_t sizes[] = { 8ull << 20, 4ull << 20, 2ull << 20 };
    static const int types[] = { 3 /* WC Garlic */, 0 /* normal */ };
    if (g_pool) return 0;

    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        uint64_t size = sizes[si];
        if (size < MIN_POOL_BYTES) continue;
        for (size_t ti = 0; ti < sizeof(types) / sizeof(types[0]); ti++) {
            off_t off = 0;
            int32_t r = sceKernelAllocateDirectMemory(0, (off_t)sceKernelGetDirectMemorySize(),
                                                      (size_t)size, (size_t)ALIGN_2MB,
                                                      types[ti], &off);
            if (r != 0) {
                if (ti + 1 == sizeof(types) / sizeof(types[0]))
                    set_error_locked((int)r,
                                     "sceKernelAllocateDirectMemory(%llu MiB, type %d) -> 0x%08x",
                                     (unsigned long long)(size >> 20), types[ti], (unsigned)r);
                continue;
            }
            void *addr = NULL;
            r = sceKernelMapDirectMemory(&addr, (size_t)size, 0x33, 0, off, (size_t)ALIGN_2MB);
            if (r != 0 || !addr) {
                sceKernelReleaseDirectMemory(off, (size_t)size);
                set_error_locked((int)r,
                                 "sceKernelMapDirectMemory(%llu MiB) -> 0x%08x",
                                 (unsigned long long)(size >> 20), (unsigned)r);
                continue;
            }
            if ((uint64_t)(uintptr_t)addr + size > (1ull << 40)) {
                sceKernelMunmap(addr, (size_t)size);
                sceKernelReleaseDirectMemory(off, (size_t)size);
                set_error_locked(0, "direct memory %p is outside the 40-bit GPU address space", addr);
                continue;
            }
            g_pool = (uint8_t *)addr;
            g_pool_bytes = size;
            g_pool_off = off;
            g_pool_memtype = types[ti];
            g_info.pool_bytes = size;
            g_info.last_error[0] = '\0';
            g_info.last_error_code = 0;
            return 0;
        }
    }
    return -1;
}

/* ------------------------------------------------------------ runtime init */

static int runtime_init_locked(void)
{
    if (g_info.initialized) return 0;
    if (pool_reserve_locked() != 0) {
        g_info.selftest_ran = 1;
        g_info.selftest_passed = 0;
        set_status_locked();
        return -1;
    }

    g_label  = (volatile uint32_t *)(g_pool + SCRATCH_OFF);
    g_stamps = (volatile uint64_t *)(g_pool + SCRATCH_OFF + 16);

    memset(g_init_state, 0, sizeof(g_init_state));
    int32_t r = sceGnmDrawInitDefaultHardwareState350(g_init_state, 256);
    if (r < 0) {
        set_error_locked((int)r, "sceGnmDrawInitDefaultHardwareState350 -> 0x%08x", (unsigned)r);
        pool_release_locked();
        g_info.selftest_ran = 1;
        g_info.selftest_passed = 0;
        set_status_locked();
        return -1;
    }

    if (GPU_SELFTEST_CODE_SIZE > SCRATCH_OFF - CODE_OFF) {
        set_error_locked(0, "kernel code does not fit in the runtime pool");
        pool_release_locked();
        g_info.selftest_ran = 1;
        g_info.selftest_passed = 0;
        set_status_locked();
        return -1;
    }

    memcpy(g_pool + CODE_OFF, gpu_selftest_code, GPU_SELFTEST_CODE_SIZE);
    g_info.initialized = 1;
    g_info.pool_used = DATA_OFF + 4ull * DEFAULT_SELFTEST_N * 4ull;
    g_info.selftest_ran = 0;
    g_info.selftest_passed = 0;
    set_status_locked();
    return 0;
}

/* ------------------------------------------------------------ submit */

static int gpu_submit_locked(pm4 *p, char *detail, size_t detailsz)
{
    while (p->n % 8u) pm4_put(p, 0x80000000u); /* end-of-packet padding */
    if (p->ovf || p->n > p->cap) {
        set_error_locked(0, "command buffer overflow (%u dwords, cap %u)", p->n, p->cap);
        if (detail) snprintf(detail, detailsz, "%s", g_info.last_error);
        return -1;
    }

    *g_label = 0;
    __asm__ volatile("sfence" ::: "memory"); /* GPU must see CPU writes */

    void *dcbs[1] = { (void *)p->w };
    uint32_t sizes[1] = { p->n * 4u };
    int32_t r = sceGnmSubmitCommandBuffers(1, dcbs, sizes, NULL, NULL);
    if (r != 0) {
        set_error_locked((int)r, "sceGnmSubmitCommandBuffers -> 0x%08x", (unsigned)r);
        if (detail) snprintf(detail, detailsz, "%s", g_info.last_error);
        return -1;
    }
    r = sceGnmSubmitDone();
    if (r != 0) {
        set_error_locked((int)r, "sceGnmSubmitDone -> 0x%08x", (unsigned)r);
        if (detail) snprintf(detail, detailsz, "%s", g_info.last_error);
        return -1;
    }

    uint64_t t0 = sceKernelReadTsc();
    uint64_t freq = sceKernelGetTscFrequency();
    if (!freq) freq = 1;
    while (*g_label != LABEL_DONE) {
        uint64_t dt = sceKernelReadTsc() - t0;
        if (dt > freq * 10ull) { /* 10 second watchdog */
            set_error_locked(0, "GPU did not finish within 10 s");
            if (detail) snprintf(detail, detailsz, "%s", g_info.last_error);
            return -1;
        }
        if (dt > freq / 50ull) sceKernelUsleep(200);
        else __asm__ volatile("pause\n" ::: "memory");
    }
    __asm__ volatile("mfence" ::: "memory");
    __asm__ volatile("lfence" ::: "memory");
    (void)g_stamps;
    return 0;
}

/* ------------------------------------------------------------ generic cmdbuf */

int gpu_cmd_begin(gpu_cmdbuf *cb, void *mem, size_t bytes)
{
    if (!cb || !mem) return -1;
    if (bytes < sizeof(g_init_state) + 4096u) return -1;

    pthread_mutex_lock(&g_mu);
    int ready = g_info.initialized;
    pthread_mutex_unlock(&g_mu);
    if (!ready) return -1;

    pm4 p;
    p.w = (uint32_t *)mem;
    p.cap = (uint32_t)(bytes / 4u);
    p.n = 0;
    p.ovf = 0;
    memcpy(p.w, g_init_state, sizeof(g_init_state));
    p.n = 256u;

    uint32_t all[2] = { 0xFFFFFFFFu, 0xFFFFFFFFu };
    uint32_t zero3[3] = { 0, 0, 0 };
    pm4_set_sh1(&p, SH_RESOURCE_LIMITS, 0);
    pm4_set_sh(&p, SH_STATIC_THREAD_MGMT_SE0, 2, all);
    pm4_set_sh1(&p, SH_TMPRING_SIZE, 0);
    pm4_set_sh(&p, SH_START_X, 3, zero3);
    pm4_acquire(&p, COHER_L2_TCL1_KCACHE);

    cb->w = p.w;
    cb->cap = p.cap;
    cb->n = p.n;
    cb->ovf = p.ovf;
    return p.ovf ? -1 : 0;
}

int gpu_cmd_dispatch(gpu_cmdbuf *cb, uint64_t code_addr,
                     uint32_t rsrc1, uint32_t rsrc2, uint32_t user_sgprs,
                     const void *args, uint32_t args_size, uint32_t grid_x)
{
    if (!cb || !cb->w || !args) return -1;
    if (user_sgprs != 6u) return -1;
    (void)args_size;

    pm4 p;
    p.w = cb->w;
    p.cap = cb->cap;
    p.n = cb->n;
    p.ovf = cb->ovf;

    uint64_t a = (uint64_t)(uintptr_t)args;
    uint32_t pgm[2]  = { (uint32_t)(code_addr >> 8), (uint32_t)((code_addr >> 40) & 0xFFu) };
    uint32_t rsrc[2] = { rsrc1, rsrc2 };
    uint32_t nthr[3] = { 64u, 1u, 1u };
    uint32_t user[6] = { 0, 0, 0, 0,
                         (uint32_t)(a & 0xFFFFFFFFu),
                         (uint32_t)((a >> 32) & 0xFFu) };

    pm4_set_sh(&p, SH_PGM_LO, 2, pgm);
    pm4_set_sh(&p, SH_PGM_RSRC1, 2, rsrc);
    pm4_set_sh(&p, SH_NUM_THREAD_X, 3, nthr);
    pm4_set_sh(&p, SH_USER_DATA_0, 6, user);
    pm4_pkt3(&p, 0x15, 4, 1); /* DISPATCH_DIRECT (compute) */
    pm4_put(&p, grid_x ? grid_x : 1u);
    pm4_put(&p, 1);
    pm4_put(&p, 1);
    pm4_put(&p, 1);
    pm4_pkt3(&p, 0x46, 1, 0); /* EVENT_WRITE CS_PARTIAL_FLUSH */
    pm4_put(&p, EV_CS_PARTIAL_FLUSH);
    pm4_acquire(&p, COHER_TCL1_KCACHE);

    cb->n = p.n;
    cb->ovf = p.ovf;
    return p.ovf ? -1 : 0;
}

int gpu_cmd_submit(gpu_cmdbuf *cb, char *detail, size_t detailsz)
{
    if (!cb || !cb->w) return -1;
    pthread_mutex_lock(&g_mu);
    if (!g_info.initialized) {
        if (detail && detailsz) snprintf(detail, detailsz, "GPU runtime is not initialised");
        pthread_mutex_unlock(&g_mu);
        return -1;
    }

    pm4 p;
    p.w = cb->w;
    p.cap = cb->cap;
    p.n = cb->n;
    p.ovf = cb->ovf;

    uint64_t label_addr = (uint64_t)(uintptr_t)g_label;
    pm4_eop(&p, EV_CACHE_FLUSH_AND_INV_TS | EOP_WB_INV_L1_L2, label_addr, 1, LABEL_DONE);

    int rc = gpu_submit_locked(&p, detail, detailsz);
    cb->n = p.n;
    cb->ovf = p.ovf;
    pthread_mutex_unlock(&g_mu);
    return rc;
}

/* One compute dispatch: PGM registers, DISPATCH_DIRECT, CS flush and the
 * L1/scalar cache acquire that makes the next dispatch see these writes. */
static void emit_dispatch(pm4 *out, uint64_t code_addr, uint32_t groups,
                          uint64_t args_addr)
{
    uint32_t pgm[2] = { (uint32_t)(code_addr >> 8), (uint32_t)((code_addr >> 40) & 0xFFu) };
    uint32_t rsrc[2] = { GPU_SELFTEST_RSRC1, GPU_SELFTEST_RSRC2 };
    uint32_t nthr[3] = { 64u, 1u, 1u };
    uint32_t user[6] = { 0, 0, 0, 0,
                         (uint32_t)(args_addr & 0xFFFFFFFFu),
                         (uint32_t)((args_addr >> 32) & 0xFFu) };

    pm4_set_sh(out, SH_PGM_LO, 2, pgm);
    pm4_set_sh(out, SH_PGM_RSRC1, 2, rsrc);
    pm4_set_sh(out, SH_NUM_THREAD_X, 3, nthr);
    pm4_set_sh(out, SH_USER_DATA_0, GPU_SELFTEST_USER_SGPRS, user);
    pm4_pkt3(out, 0x15, 4, 1); /* DISPATCH_DIRECT (compute) */
    pm4_put(out, groups);
    pm4_put(out, 1);
    pm4_put(out, 1);
    pm4_put(out, 1);
    pm4_pkt3(out, 0x46, 1, 0); /* EVENT_WRITE CS_PARTIAL_FLUSH */
    pm4_put(out, EV_CS_PARTIAL_FLUSH);
    pm4_acquire(out, COHER_TCL1_KCACHE);
}

static int build_selftest_cb_locked(uint32_t n, uint64_t args_addr,
                                    uint64_t stamps_addr, uint64_t label_addr,
                                    pm4 *out)
{
    uint8_t *base = g_pool;
    uint64_t code_addr = (uint64_t)(uintptr_t)(base + CODE_OFF) +
                         GPU_SELFTEST_ENTRY_OFFSET;
    uint32_t *dcb = (uint32_t *)(base + DCB_OFF);

    memcpy(dcb, g_init_state, sizeof(g_init_state)); /* 256 dwords */
    out->w = dcb;
    out->cap = DCB_BYTES / 4u;
    out->n = 256u;
    out->ovf = 0;

    uint32_t all[2] = { 0xFFFFFFFFu, 0xFFFFFFFFu };
    uint32_t zero3[3] = { 0, 0, 0 };
    uint32_t groups = (n + 63u) / 64u;

    pm4_set_sh1(out, SH_RESOURCE_LIMITS, 0);
    pm4_set_sh(out, SH_STATIC_THREAD_MGMT_SE0, 2, all);
    pm4_set_sh1(out, SH_TMPRING_SIZE, 0);
    pm4_set_sh(out, SH_START_X, 3, zero3);
    pm4_acquire(out, COHER_L2_TCL1_KCACHE);
    pm4_eop(out, EV_BOTTOM_OF_PIPE_TS, stamps_addr, 3, 0);

    /* Chained dispatches: the second reads the first one's output, which is
     * exactly the GPU-to-GPU cache-coherency case the transformer kernels
     * rely on. */
    emit_dispatch(out, code_addr, groups, args_addr);
    emit_dispatch(out, code_addr, groups, args_addr + 64);

    pm4_eop(out, EV_CACHE_FLUSH_AND_INV_TS, stamps_addr + 8, 3, 0);
    pm4_eop(out, EV_CACHE_FLUSH_AND_INV_TS | EOP_WB_INV_L1_L2, label_addr, 1, LABEL_DONE);
    return out->ovf ? -1 : 0;
}

static int verify_values(const float *a, const float *b, const float *out,
                         const float *tmp, uint32_t n, float scale,
                         uint32_t *bad_i, float *got, float *want)
{
    for (uint32_t i = 0; i < n; i++) {
        double e_out = (double)a[i] + (double)b[i] * (double)scale;
        double e_tmp = e_out + (double)b[i] * (double)scale;
        double d = (double)out[i] - e_out;
        if (d < 0) d = -d;
        double tol = 1e-4 * (1.0 + (e_out < 0 ? -e_out : e_out));
        if (d > tol) {
            *bad_i = i;
            *got = out[i];
            *want = (float)e_out;
            return -1;
        }
        d = (double)tmp[i] - e_tmp;
        if (d < 0) d = -d;
        tol = 1e-4 * (1.0 + (e_tmp < 0 ? -e_tmp : e_tmp));
        if (d > tol) {
            *bad_i = i;
            *got = tmp[i];
            *want = (float)e_tmp;
            return -1;
        }
    }
    return 0;
}

int gpu_runtime_selftest_ok(void)
{
    int ok;
    pthread_mutex_lock(&g_mu);
    ok = g_info.selftest_passed;
    pthread_mutex_unlock(&g_mu);
    return ok;
}

int gpu_runtime_ensure(char *err, size_t errsz)
{
    if (err && errsz) err[0] = '\0';
    pthread_mutex_lock(&g_mu);
    int rc = runtime_init_locked();
    if (rc != 0 && err && errsz) snprintf(err, errsz, "%s", g_info.last_error);
    pthread_mutex_unlock(&g_mu);
    return rc;
}

int gpu_runtime_selftest(char *detail, size_t detailsz)
{
    if (detail && detailsz) detail[0] = '\0';
    pthread_mutex_lock(&g_mu);

    if (runtime_init_locked() != 0) {
        g_info.selftest_ran = 1;
        g_info.selftest_passed = 0;
        if (detail) snprintf(detail, detailsz, "%s", g_info.last_error);
        pthread_mutex_unlock(&g_mu);
        return -1;
    }

    const uint32_t n = DEFAULT_SELFTEST_N;
    float *a   = (float *)(g_pool + DATA_OFF);
    float *b   = a + n;
    float *out = b + n;
    float *tmp = out + n;
    const float scale = 1.5f;

    uint8_t *kargs = g_pool + KARGS_OFF;
    memset(kargs, 0, 128);
    uint64_t pa = (uint64_t)(uintptr_t)a;
    uint64_t pb = (uint64_t)(uintptr_t)b;
    uint64_t po = (uint64_t)(uintptr_t)out;
    uint64_t pt = (uint64_t)(uintptr_t)tmp;
    /* dispatch 1: out = a + b*scale */
    memcpy(kargs + 0, &pa, 8);
    memcpy(kargs + 8, &pb, 8);
    memcpy(kargs + 16, &po, 8);
    memcpy(kargs + 24, &scale, 4);
    memcpy(kargs + 28, &n, 4);
    /* dispatch 2: tmp = out + b*scale (reads the previous dispatch's output) */
    memcpy(kargs + 64 + 0, &po, 8);
    memcpy(kargs + 64 + 8, &pb, 8);
    memcpy(kargs + 64 + 16, &pt, 8);
    memcpy(kargs + 64 + 24, &scale, 4);
    memcpy(kargs + 64 + 28, &n, 4);

    uint64_t args_addr  = (uint64_t)(uintptr_t)kargs;
    uint64_t labels_addr = (uint64_t)(uintptr_t)g_label;
    uint64_t stamps_addr = (uint64_t)(uintptr_t)g_stamps;

    pm4 p;
    if (build_selftest_cb_locked(n, args_addr, stamps_addr, labels_addr, &p) != 0) {
        set_error_locked(0, "command buffer overflow while building self-test");
        g_info.selftest_ran = 1;
        g_info.selftest_passed = 0;
        if (detail) snprintf(detail, detailsz, "%s", g_info.last_error);
        pthread_mutex_unlock(&g_mu);
        return -1;
    }

    /* Round 1: fresh inputs in the CPU-written buffers. */
    for (uint32_t i = 0; i < n; i++) {
        a[i] = (float)((i % 97u) - 48) * 0.25f;
        b[i] = (float)((int)(i % 53u) - 26) * 0.5f;
        out[i] = -12345.0f;
        tmp[i] = -54321.0f;
    }
    __asm__ volatile("sfence" ::: "memory");
    if (gpu_submit_locked(&p, detail, detailsz) != 0) goto fail;

    uint32_t bad_i = 0; float got = 0, want = 0;
    if (verify_values(a, b, out, tmp, n, scale, &bad_i, &got, &want) != 0) {
        set_error_locked(0, "self-test round 1 mismatch at %u: got %.6f want %.6f",
                         bad_i, (double)got, (double)want);
        if (detail) snprintf(detail, detailsz, "%s", g_info.last_error);
        goto fail;
    }

    /* Round 2: rewrite the same addresses from the CPU; the submission start
     * invalidates the GPU L2/L1/scalar caches, so stale data must not appear. */
    for (uint32_t i = 0; i < n; i++) {
        a[i] = (float)((i % 31u) - 15) * 0.75f;
        b[i] = (float)((i % 17u) + 1) * -0.5f;
        out[i] = 54321.0f;
        tmp[i] = 12345.0f;
    }
    __asm__ volatile("sfence" ::: "memory");
    if (gpu_submit_locked(&p, detail, detailsz) != 0) goto fail;

    if (verify_values(a, b, out, tmp, n, scale, &bad_i, &got, &want) != 0) {
        set_error_locked(0, "self-test round 2 mismatch at %u: got %.6f want %.6f",
                         bad_i, (double)got, (double)want);
        if (detail) snprintf(detail, detailsz, "%s", g_info.last_error);
        goto fail;
    }

    g_info.last_error[0] = '\0';
    g_info.last_error_code = 0;
    g_info.selftest_ran = 1;
    g_info.selftest_passed = 1;
    set_status_locked();
    if (detail) {
        snprintf(detail, detailsz,
                 "compute self-test passed: 2 submissions x 2 chained dispatches, %u elements, scale=%.1f, %llu MiB pool (type %d)",
                 n, (double)scale, (unsigned long long)(g_pool_bytes >> 20), g_pool_memtype);
    }
    pthread_mutex_unlock(&g_mu);
    return 0;

fail:
    g_info.selftest_ran = 1;
    g_info.selftest_passed = 0;
    set_status_locked();
    pthread_mutex_unlock(&g_mu);
    return -1;
}

void gpu_runtime_shutdown(void)
{
    pthread_mutex_lock(&g_mu);
    pool_release_locked();
    g_info.selftest_ran = 0;
    g_info.selftest_passed = 0;
    g_info.last_error[0] = '\0';
    g_info.last_error_code = 0;
    set_status_locked();
    pthread_mutex_unlock(&g_mu);
}

#else /* !PS4LLM_HAVE_GPU */

int gpu_runtime_selftest(char *detail, size_t detailsz)
{
    if (detail && detailsz)
        snprintf(detail, detailsz, "GPU runtime is not compiled in this build (CPU-only host build)");
    pthread_mutex_lock(&g_mu);
    g_info.selftest_ran = 1;
    g_info.selftest_passed = 0;
    snprintf(g_info.last_error, sizeof(g_info.last_error),
             "GPU runtime is not compiled in this build");
    pthread_mutex_unlock(&g_mu);
    return -1;
}

void gpu_runtime_shutdown(void)
{
    /* nothing to release on host builds */
}

int gpu_runtime_selftest_ok(void)
{
    return 0;
}

int gpu_runtime_ensure(char *err, size_t errsz)
{
    if (err && errsz) snprintf(err, errsz, "GPU runtime is not compiled in this build");
    return -1;
}

int gpu_cmd_begin(gpu_cmdbuf *cb, void *mem, size_t bytes)
{
    (void)cb; (void)mem; (void)bytes;
    return -1;
}

int gpu_cmd_dispatch(gpu_cmdbuf *cb, uint64_t code_addr,
                     uint32_t rsrc1, uint32_t rsrc2, uint32_t user_sgprs,
                     const void *args, uint32_t args_size, uint32_t grid_x)
{
    (void)cb; (void)code_addr; (void)rsrc1; (void)rsrc2;
    (void)user_sgprs; (void)args; (void)args_size; (void)grid_x;
    return -1;
}

int gpu_cmd_submit(gpu_cmdbuf *cb, char *detail, size_t detailsz)
{
    (void)cb;
    if (detail && detailsz) detail[0] = '\0';
    return -1;
}

#endif
