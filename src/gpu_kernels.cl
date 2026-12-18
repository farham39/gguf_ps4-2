/* gpu_kernels.cl - PS4 GCN2 (Bonaire / gfx701) transformer kernels.
 *
 * Phase 3 kernel set for the GPU backend:
 *   k_matvec_f32 / k_matvec_f16 / k_matvec_q4_0 / k_matvec_q8_0
 *   k_rmsnorm, k_rope, k_silu_mul, k_add
 *
 * Compiled ahead of time by scripts/gen_gpu_kernels.py with Zig's clang
 * (amdgcn-amd-amdhsa -mcpu=bonaire) and embedded in src/gpu_kernels_gen.h,
 * so the PS4 build needs no shader compiler.
 *
 * The PS4 recipe compiles with -cl-no-stdinc, therefore OpenCL builtins are
 * spelled through the amdgcn builtins (same approach as gpu_selftest.cl).
 * Every kernel uses a 64-thread workgroup and reduces through LDS.
 *
 * Layout notes (ggml row-major, ne[0] contiguous):
 *   Q4_0 block: 32 values in 18 bytes  = { fp16 d; u8 qs[16]; }
 *   Q8_0 block: 32 values in 34 bytes  = { fp16 d; i8 qs[32]; }
 */

typedef unsigned int   uint;
typedef unsigned short ushort;
typedef unsigned char  uchar;

#define PS4LLM_WG 64u
#define PS4LLM_REQD __attribute__((reqd_work_group_size(PS4LLM_WG, 1, 1)))

/* ------------------------------------------------------------ helpers */

static inline uint ps4llm_lid(void)
{
    return __builtin_amdgcn_workitem_id_x();
}

static inline uint ps4llm_grp(void)
{
    return __builtin_amdgcn_workgroup_id_x();
}

static inline uint ps4llm_gid(void)
{
    return ps4llm_grp() * PS4LLM_WG + ps4llm_lid();
}

static inline void ps4llm_barrier(void)
{
    __builtin_amdgcn_s_barrier();
}

static inline float ps4llm_bits_to_f32(uint u)
{
    union { uint u; float f; } v;
    v.u = u;
    return v.f;
}

/* IEEE-754 binary16 -> binary32 (no half type under -cl-no-stdinc). */
static inline float ps4llm_f16_to_f32(ushort h)
{
    uint sign = (uint)(h >> 15) & 1u;
    uint exp  = (uint)(h >> 10) & 0x1Fu;
    uint mant = (uint)h & 0x3FFu;
    uint f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign << 31;
        } else {
            exp = 127u - 15u + 1u;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        f = (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    return ps4llm_bits_to_f32(f);
}

/* Workgroup sum reduction through LDS.  Returns the total in every lane. */
static inline float ps4llm_reduce(local float *red, float v)
{
    uint l = ps4llm_lid();
    red[l] = v;
    ps4llm_barrier();
    for (uint s = PS4LLM_WG / 2u; s > 0u; s >>= 1) {
        if (l < s) red[l] += red[l + s];
        ps4llm_barrier();
    }
    return red[0];
}

/* ------------------------------------------------------------ matvec */

PS4LLM_REQD
kernel void k_matvec_f32(global const float *w, global const float *x,
                         global float *y, const uint n_in, const uint n_out)
{
    local float red[PS4LLM_WG];
    uint row = ps4llm_grp();
    uint l = ps4llm_lid();
    global const float *wr = w + (unsigned long)row * (unsigned long)n_in;
    float acc = 0.0f;
    for (uint i = l; i < n_in; i += PS4LLM_WG)
        acc += wr[i] * x[i];
    acc = ps4llm_reduce(red, acc);
    if (l == 0u) y[row] = acc;
}

PS4LLM_REQD
kernel void k_matvec_f16(global const ushort *w, global const float *x,
                         global float *y, const uint n_in, const uint n_out)
{
    local float red[PS4LLM_WG];
    uint row = ps4llm_grp();
    uint l = ps4llm_lid();
    global const ushort *wr = w + (unsigned long)row * (unsigned long)n_in;
    float acc = 0.0f;
    for (uint i = l; i < n_in; i += PS4LLM_WG)
        acc += ps4llm_f16_to_f32(wr[i]) * x[i];
    acc = ps4llm_reduce(red, acc);
    if (l == 0u) y[row] = acc;
}

PS4LLM_REQD
kernel void k_matvec_q4_0(global const uchar *w, global const float *x,
                          global float *y, const uint n_in, const uint n_out)
{
    local float red[PS4LLM_WG];
    uint row = ps4llm_grp();
    uint l = ps4llm_lid();
    uint nblk = n_in >> 5;                       /* 32 values per block */
    global const uchar *wr = w + (unsigned long)row * (unsigned long)nblk * 18u;
    float acc = 0.0f;
    for (uint b = l; b < nblk; b += PS4LLM_WG) {
        global const uchar *blk = wr + (unsigned long)b * 18u;
        ushort dh;
        dh = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = ps4llm_f16_to_f32(dh);
        global const uchar *qs = blk + 2;
        uint base = b * 32u;
        for (uint j = 0u; j < 16u; j++) {
            int x0 = (int)(qs[j] & 0x0Fu) - 8;
            int x1 = (int)(qs[j] >> 4)   - 8;
            acc += d * (float)x0 * x[base + j];
            acc += d * (float)x1 * x[base + j + 16u];
        }
    }
    acc = ps4llm_reduce(red, acc);
    if (l == 0u) y[row] = acc;
}

PS4LLM_REQD
kernel void k_matvec_q8_0(global const uchar *w, global const float *x,
                          global float *y, const uint n_in, const uint n_out)
{
    local float red[PS4LLM_WG];
    uint row = ps4llm_grp();
    uint l = ps4llm_lid();
    uint nblk = n_in >> 5;
    global const uchar *wr = w + (unsigned long)row * (unsigned long)nblk * 34u;
    float acc = 0.0f;
    for (uint b = l; b < nblk; b += PS4LLM_WG) {
        global const uchar *blk = wr + (unsigned long)b * 34u;
        ushort dh;
        dh = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = ps4llm_f16_to_f32(dh);
        global const uchar *qs = blk + 2;
        uint base = b * 32u;
        for (uint j = 0u; j < 32u; j++) {
            int q = (int)(signed char)qs[j];
            acc += d * (float)q * x[base + j];
        }
    }
    acc = ps4llm_reduce(red, acc);
    if (l == 0u) y[row] = acc;
}

/* ------------------------------------------------------------ rmsnorm */

PS4LLM_REQD
kernel void k_rmsnorm(global const float *x, global const float *w,
                      global float *y, const uint n, const float eps)
{
    local float red[PS4LLM_WG];
    uint l = ps4llm_lid();
    float ss = 0.0f;
    for (uint i = l; i < n; i += PS4LLM_WG)
        ss += x[i] * x[i];
    ss = ps4llm_reduce(red, ss);
    float scale = 1.0f / __builtin_sqrtf(ss / (float)n + eps);
    for (uint i = l; i < n; i += PS4LLM_WG)
        y[i] = x[i] * scale * w[i];
}

/* ------------------------------------------------------------ rope
 * Adjacent-pair rotation (llama / LLAMA_ROPE_TYPE_NORM).  cos/sin hold
 * head_dim/2 values for the current position and are prepared on the CPU,
 * so the GPU needs no transcendental functions.  q holds n_q heads, k holds
 * n_k heads, each head_dim floats. */
PS4LLM_REQD
kernel void k_rope(global float *q, global float *k,
                   global const float *cs, global const float *sn,
                   const uint n_q, const uint n_k, const uint head_dim)
{
    uint hsize = head_dim >> 1;
    uint i = ps4llm_gid();
    if (i >= (n_q + n_k) * hsize) return;

    uint which = i / hsize;
    uint j = i - which * hsize;
    global float *base = (which < n_q) ? (q + which * head_dim)
                                       : (k + (which - n_q) * head_dim);
    float c = cs[j];
    float s = sn[j];
    float a = base[2u * j];
    float b = base[2u * j + 1u];
    base[2u * j]      = a * c - b * s;
    base[2u * j + 1u] = a * s + b * c;
}

/* SiLU(gate)*up runs on the CPU: the FFN matvecs dominate and this keeps
 * the GPU kernel set free of transcendental functions. */

/* ------------------------------------------------------------ residual add */
PS4LLM_REQD
kernel void k_add(global float *y, global const float *a, global const float *b,
                  const uint n)
{
    uint i = ps4llm_gid();
    if (i < n) y[i] = a[i] + b[i];
}
