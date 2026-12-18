/* gpu_ops.c - transformer ops: GCN dispatches (PS4) or reference C (host). */
#include "gpu_ops.h"
#include "gpu_kernels.h"
#include "gpu_pool.h"
#include "gpu_runtime.h"
#include "gpu_kernels_ids.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CMDBUF_BYTES (256u * 1024u)
#define KARGS_BYTES  (256u * 1024u)

/* Kernarg layouts (must match src/gpu_kernels.cl exactly). */
typedef struct { uint64_t w, x, y; uint32_t n_in, n_out; } mv_args;
typedef struct { uint64_t x, w, y; uint32_t n; float eps; } norm_args;
typedef struct { uint64_t q, k, cs, sn; uint32_t n_q, n_k, head_dim; } rope_args;
typedef struct { uint64_t y, a, b; uint32_t n; } add_args;

_Static_assert(sizeof(mv_args) == 32, "matvec kernarg layout");
_Static_assert(sizeof(norm_args) == 32, "rmsnorm kernarg layout");
_Static_assert(sizeof(rope_args) == 48, "rope kernarg layout (44 bytes used)");
_Static_assert(sizeof(add_args) == 32, "add kernarg layout (28 bytes used)");

struct gpu_ops {
    gpu_cmdbuf cb;
    uint8_t   *cmdbuf_mem;
    uint8_t   *kargs;
    uint32_t   kargs_cap;
    uint32_t   kargs_used;
    uint64_t   code_addr;
    int        is_gpu;
    int        pending;
    int        failed;
};

/* ------------------------------------------------------------ reference ops */

static float ref_f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign << 31;
        } else {
            exp = 127u - 15u + 1u;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        f = (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static void ref_matvec(gpu_ops *o, float *y, const void *w, uint32_t type,
                       const float *x, uint32_t n_in, uint32_t n_out)
{
    (void)o;
    if (type == GPU_TYPE_F32) {
        const float *wf = (const float *)w;
        for (uint32_t r = 0; r < n_out; r++) {
            const float *wr = wf + (size_t)r * n_in;
            double acc = 0.0;
            for (uint32_t i = 0; i < n_in; i++) acc += (double)wr[i] * (double)x[i];
            y[r] = (float)acc;
        }
    } else if (type == GPU_TYPE_F16) {
        const uint16_t *wh = (const uint16_t *)w;
        for (uint32_t r = 0; r < n_out; r++) {
            const uint16_t *wr = wh + (size_t)r * n_in;
            double acc = 0.0;
            for (uint32_t i = 0; i < n_in; i++) acc += (double)ref_f16_to_f32(wr[i]) * (double)x[i];
            y[r] = (float)acc;
        }
    } else if (type == GPU_TYPE_Q4_0) {
        uint32_t nblk = n_in >> 5;
        const uint8_t *wb = (const uint8_t *)w;
        for (uint32_t r = 0; r < n_out; r++) {
            const uint8_t *row = wb + (size_t)r * nblk * 18u;
            double acc = 0.0;
            for (uint32_t b = 0; b < nblk; b++) {
                const uint8_t *blk = row + (size_t)b * 18u;
                uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                double d = (double)ref_f16_to_f32(dh);
                const uint8_t *qs = blk + 2;
                uint32_t base = b * 32u;
                for (uint32_t j = 0; j < 16; j++) {
                    int x0 = (int)(qs[j] & 0x0Fu) - 8;
                    int x1 = (int)(qs[j] >> 4) - 8;
                    acc += d * (double)x0 * (double)x[base + j];
                    acc += d * (double)x1 * (double)x[base + j + 16u];
                }
            }
            y[r] = (float)acc;
        }
    } else if (type == GPU_TYPE_Q8_0) {
        uint32_t nblk = n_in >> 5;
        const uint8_t *wb = (const uint8_t *)w;
        for (uint32_t r = 0; r < n_out; r++) {
            const uint8_t *row = wb + (size_t)r * nblk * 34u;
            double acc = 0.0;
            for (uint32_t b = 0; b < nblk; b++) {
                const uint8_t *blk = row + (size_t)b * 34u;
                uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                double d = (double)ref_f16_to_f32(dh);
                const uint8_t *qs = blk + 2;
                uint32_t base = b * 32u;
                for (uint32_t j = 0; j < 32u; j++) {
                    int q = (int)(int8_t)qs[j];
                    acc += d * (double)q * (double)x[base + j];
                }
            }
            y[r] = (float)acc;
        }
    } else {
        for (uint32_t r = 0; r < n_out; r++) y[r] = 0.0f;
    }
}

static void ref_rmsnorm(float *y, const float *x, const float *w, uint32_t n, float eps)
{
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    /* the GPU kernel computes 1/sqrt(mean + eps) */
    double d = ss / (double)n + (double)eps;
    float inv = (float)(d > 0.0 ? 1.0 / sqrt(d) : 0.0);
    for (uint32_t i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
}

static void ref_rope(float *q, float *k, const float *cs, const float *sn,
                     int n_q, int n_k, int head_dim)
{
    int half = head_dim >> 1;
    for (int which = 0; which < n_q + n_k; which++) {
        float *base = which < n_q ? q + which * head_dim : k + (which - n_q) * head_dim;
        for (int j = 0; j < half; j++) {
            float c = cs[j], s = sn[j];
            float a = base[2 * j], b = base[2 * j + 1];
            base[2 * j]     = a * c - b * s;
            base[2 * j + 1] = a * s + b * c;
        }
    }
}

static void ref_add(float *y, const float *a, const float *b, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) y[i] = a[i] + b[i];
}

/* ------------------------------------------------------------ create/destroy */

gpu_ops *gpu_ops_create(char *err, size_t errsz)
{
    if (err && errsz) err[0] = '\0';
    if (!gpu_pool_reserved()) {
        if (err && errsz) snprintf(err, errsz, "GPU pool is not reserved");
        return NULL;
    }

    gpu_ops *o = (gpu_ops *)calloc(1, sizeof(*o));
    if (!o) {
        if (err && errsz) snprintf(err, errsz, "out of memory");
        return NULL;
    }
    o->is_gpu = gpu_pool_is_gpu();

    if (o->is_gpu) {
        uint32_t code_sz = gpu_kernels_code_size();
        uint8_t *code = (uint8_t *)gpu_pool_alloc(code_sz, 4096);
        o->cmdbuf_mem = (uint8_t *)gpu_pool_alloc(CMDBUF_BYTES, 4096);
        o->kargs = (uint8_t *)gpu_pool_alloc(KARGS_BYTES, 4096);
        if (!code || !o->cmdbuf_mem || !o->kargs) {
            if (err && errsz) snprintf(err, errsz, "GPU pool too small for the command buffer");
            free(o);
            return NULL;
        }
        memcpy(code, gpu_kernels_code_ptr(), code_sz);
        o->code_addr = gpu_pool_gpu_addr(code);
        o->kargs_cap = KARGS_BYTES;
    }
    return o;
}

void gpu_ops_destroy(gpu_ops *o)
{
    free(o);
}

int gpu_ops_is_gpu(const gpu_ops *o) { return o ? o->is_gpu : 0; }
const char *gpu_ops_backend(const gpu_ops *o)
{
    return (o && o->is_gpu) ? "gcn-gpu" : "host-reference";
}

/* ------------------------------------------------------------ dispatch */

static uint8_t *kargs_alloc(gpu_ops *o, size_t sz)
{
    uint32_t off = (o->kargs_used + 15u) & ~15u;
    if (off + sz > o->kargs_cap) return NULL;
    o->kargs_used = off + (uint32_t)sz;
    return o->kargs + off;
}

static int dispatch(gpu_ops *o, int kid, const void *args, uint32_t args_size,
                    uint32_t grid_x)
{
    const gpu_kernel_desc *k = gpu_kernel_get(kid);
    /* The compiler reports the exact kernarg segment size (e.g. 44 for rope),
     * which can be smaller than the padded C struct. */
    if (!k || !args || args_size < k->kernarg) { o->failed = 1; return -1; }
    uint8_t *slot = kargs_alloc(o, k->kernarg);
    if (!slot) { o->failed = 1; return -1; }
    memcpy(slot, args, k->kernarg);
    int rc = gpu_cmd_dispatch(&o->cb, o->code_addr + k->entry,
                              k->rsrc1, k->rsrc2, k->user_sgprs,
                              slot, k->kernarg, grid_x);
    if (rc != 0) { o->failed = 1; return -1; }
    o->pending++;
    return 0;
}

int gpu_ops_begin(gpu_ops *o)
{
    if (!o) return -1;
    if (o->pending) return -1;              /* flush before reusing the arena */
    o->kargs_used = 0;
    o->failed = 0;
    if (!o->is_gpu) return 0;
    if (gpu_cmd_begin(&o->cb, o->cmdbuf_mem, CMDBUF_BYTES) != 0) {
        o->failed = 1;
        return -1;
    }
    return 0;
}

int gpu_ops_flush(gpu_ops *o, char *err, size_t errsz)
{
    if (err && errsz) err[0] = '\0';
    if (!o) return -1;
    if (o->failed) {
        o->failed = 0;
        o->pending = 0;
        if (err && errsz) snprintf(err, errsz, "GPU dispatch failed (invalid argument or command buffer overflow)");
        return -1;
    }
    if (!o->pending) return 0;
    o->pending = 0;
    if (!o->is_gpu) return 0;
    int rc = gpu_cmd_submit(&o->cb, err, errsz);
    if (rc != 0 && err && errsz && !err[0])
        snprintf(err, errsz, "GPU command buffer submission failed");
    return rc;
}

static int kid_for_type(uint32_t type)
{
    switch (type) {
    case GPU_TYPE_F32:  return GK_MATVEC_F32;
    case GPU_TYPE_F16:  return GK_MATVEC_F16;
    case GPU_TYPE_Q4_0: return GK_MATVEC_Q4_0;
    case GPU_TYPE_Q8_0: return GK_MATVEC_Q8_0;
    default:            return -1;
    }
}

int gpu_ops_matvec(gpu_ops *o, float *y, const void *w, uint32_t type,
                   const float *x, uint32_t n_in, uint32_t n_out)
{
    if (!o || !y || !w || !x || n_in == 0 || n_out == 0) { if (o) o->failed = 1; return -1; }
    if (!o->is_gpu) {
        ref_matvec(o, y, w, type, x, n_in, n_out);
        return 0;
    }
    int kid = kid_for_type(type);
    if (kid < 0) { o->failed = 1; return -1; }
    if ((type == GPU_TYPE_Q4_0 || type == GPU_TYPE_Q8_0) && (n_in & 31u)) {
        o->failed = 1;
        return -1;
    }

    mv_args a;
    memset(&a, 0, sizeof(a));
    a.w = gpu_pool_gpu_addr(w);
    a.x = gpu_pool_gpu_addr(x);
    a.y = gpu_pool_gpu_addr(y);
    a.n_in = n_in;
    a.n_out = n_out;
    return dispatch(o, kid, &a, (uint32_t)sizeof(a), n_out);
}

int gpu_ops_rmsnorm(gpu_ops *o, float *y, const float *x, const float *w,
                    uint32_t n, float eps)
{
    if (!o || !y || !x || !w || n == 0) { if (o) o->failed = 1; return -1; }
    if (!o->is_gpu) {
        ref_rmsnorm(y, x, w, n, eps);
        return 0;
    }
    norm_args a;
    memset(&a, 0, sizeof(a));
    a.x = gpu_pool_gpu_addr(x);
    a.w = gpu_pool_gpu_addr(w);
    a.y = gpu_pool_gpu_addr(y);
    a.n = n;
    a.eps = eps;
    return dispatch(o, GK_RMSNORM, &a, (uint32_t)sizeof(a), 1u);
}

int gpu_ops_rope(gpu_ops *o, float *q, float *k,
                 const float *cs, const float *sn,
                 int n_q, int n_k, int head_dim)
{
    if (!o || !q || !k || !cs || !sn || n_q <= 0 || n_k <= 0 || head_dim <= 0) {
        if (o) o->failed = 1;
        return -1;
    }
    if (!o->is_gpu) {
        ref_rope(q, k, cs, sn, n_q, n_k, head_dim);
        return 0;
    }
    rope_args a;
    memset(&a, 0, sizeof(a));
    a.q = gpu_pool_gpu_addr(q);
    a.k = gpu_pool_gpu_addr(k);
    a.cs = gpu_pool_gpu_addr(cs);
    a.sn = gpu_pool_gpu_addr(sn);
    a.n_q = (uint32_t)n_q;
    a.n_k = (uint32_t)n_k;
    a.head_dim = (uint32_t)head_dim;
    uint32_t total = (uint32_t)(n_q + n_k) * (uint32_t)(head_dim / 2);
    uint32_t grid = (total + 63u) / 64u;
    return dispatch(o, GK_ROPE, &a, (uint32_t)sizeof(a), grid);
}

int gpu_ops_add(gpu_ops *o, float *y, const float *a, const float *b, uint32_t n)
{
    if (!o || !y || !a || !b) { if (o) o->failed = 1; return -1; }
    if (n == 0) return 0;
    if (!o->is_gpu) {
        ref_add(y, a, b, n);
        return 0;
    }
    add_args ag;
    memset(&ag, 0, sizeof(ag));
    ag.y = gpu_pool_gpu_addr(y);
    ag.a = gpu_pool_gpu_addr(a);
    ag.b = gpu_pool_gpu_addr(b);
    ag.n = n;
    return dispatch(o, GK_ADD, &ag, (uint32_t)sizeof(ag), (n + 63u) / 64u);
}
