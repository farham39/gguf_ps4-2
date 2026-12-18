/* gpu_tensor.c - GGUF tensor upload / on-the-fly dequantization for the GPU pool. */
#include "gpu_tensor.h"
#include "gpu_pool.h"
#ifdef USE_LLAMA
#include "ggml.h"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define GT_FSEEK _fseeki64
#else
#define GT_FSEEK fseeko
#endif

static int is_native(uint32_t type)
{
    return type == 0u || type == 1u || type == 2u || type == 8u;
}

int gpu_tensor_plan(const gguf_tensor_desc *td, uint32_t *stype,
                    uint64_t *bytes, uint64_t *nelem)
{
    if (!td || td->ndim < 1 || td->ndim > 2) return -1;
    uint32_t blck = 0, bsz = 0;
    if (!gguf_type_layout(td->type, &blck, &bsz) || blck == 0 || bsz == 0) return -1;
    uint64_t n0 = td->ne[0];
    if (n0 == 0 || n0 % blck) return -1;
    uint64_t n1 = td->ndim > 1 ? td->ne[1] : 1;
    if (n1 == 0 || n0 > (1ull << 40) || n1 > (1ull << 40)) return -1;
    uint64_t n = n0 * n1;
    if (n > (1ull << 50)) return -1;

    uint32_t st;
    uint64_t b;
    if (td->ndim == 1) {
        /* norm weights: always F32 in the pool */
        st = 0u;
        b = n * 4ull;
    } else if (is_native(td->type)) {
        st = td->type;
        b = (n / blck) * (uint64_t)bsz;
    } else {
#ifdef USE_LLAMA
        const struct ggml_type_traits *tr = ggml_get_type_traits((enum ggml_type)td->type);
        if (!tr || !tr->to_float) return -1;
#endif
        st = 1u;                    /* converted to F16 on load */
        b = n * 2ull;
    }

    if (stype) *stype = st;
    if (bytes) *bytes = b;
    if (nelem) *nelem = n;
    return 0;
}

int gpu_tensor_load(FILE *f, const gguf_model_info *info, const gguf_tensor_desc *td,
                    gpu_tensor *out, char *err, size_t errsz)
{
    if (err && errsz) err[0] = '\0';
    if (!f || !info || !td || !out) return -1;
    memset(out, 0, sizeof(*out));

    uint32_t stype = 0;
    uint64_t bytes = 0, nelem = 0;
    if (gpu_tensor_plan(td, &stype, &bytes, &nelem) != 0) {
        if (err) snprintf(err, errsz, "tensor %s: unsupported type %u or shape", td->name, td->type);
        return -1;
    }

    void *dst = gpu_pool_alloc(bytes ? bytes : 16, 64);
    if (!dst) {
        if (err) snprintf(err, errsz, "GPU pool exhausted while loading %s (%llu bytes)",
                          td->name, (unsigned long long)bytes);
        return -1;
    }

    uint32_t blck = 0, bsz = 0;
    gguf_type_layout(td->type, &blck, &bsz);
    uint64_t file_off = info->data_offset + td->offset;
    int raw_copy = (td->ndim > 1) ? is_native(td->type) : (td->type == 0u);

    if (raw_copy) {
        if (GT_FSEEK(f, (long long)file_off, SEEK_SET) != 0) {
            if (err) snprintf(err, errsz, "tensor %s: seek failed", td->name);
            return -1;
        }
        if (bytes && fread(dst, 1, (size_t)bytes, f) != (size_t)bytes) {
            if (err) snprintf(err, errsz, "tensor %s: short read (%llu bytes)",
                              td->name, (unsigned long long)bytes);
            return -1;
        }
    } else if (td->ndim == 1 && td->type == 1u) {
#ifdef USE_LLAMA
        /* F16 norm weight -> F32 */
        uint16_t *tmp = (uint16_t *)malloc((size_t)nelem * 2u);
        if (!tmp) { if (err) snprintf(err, errsz, "out of memory"); return -1; }
        if (GT_FSEEK(f, (long long)file_off, SEEK_SET) != 0 ||
            fread(tmp, 1, (size_t)nelem * 2u, f) != (size_t)nelem * 2u) {
            free(tmp);
            if (err) snprintf(err, errsz, "tensor %s: read failed", td->name);
            return -1;
        }
        ggml_fp16_to_fp32_row((const ggml_fp16_t *)tmp, (float *)dst, (int64_t)nelem);
        free(tmp);
#else
        if (err) snprintf(err, errsz, "tensor %s: F16 conversion requires llama.cpp", td->name);
        return -1;
#endif
    } else {
#ifdef USE_LLAMA
        /* Dequantize (or convert) to F16/F32 in block-aligned steps. */
        const struct ggml_type_traits *tr = ggml_get_type_traits((enum ggml_type)td->type);
        if (!tr || !tr->to_float) {
            if (err) snprintf(err, errsz, "tensor %s: no dequantizer for type %u", td->name, td->type);
            return -1;
        }
        uint64_t step = blck;
        if (blck < 256u) step = blck * (256u / blck);
        if (step < blck) step = blck;
        if (step > 1024u) step = 1024u - (1024u % blck);

        uint8_t  srcbuf[4096];
        float    ftmp[1024];
        uint16_t htmp[1024];
        size_t src_bytes = (size_t)(step / blck) * bsz;
        if (src_bytes > sizeof(srcbuf) || step > 1024u) {
            if (err) snprintf(err, errsz, "tensor %s: block layout too large", td->name);
            return -1;
        }
        if (GT_FSEEK(f, (long long)file_off, SEEK_SET) != 0) {
            if (err) snprintf(err, errsz, "tensor %s: seek failed", td->name);
            return -1;
        }
        uint16_t *dst16 = (uint16_t *)dst;
        int out_f32 = (td->ndim == 1);      /* 1D tensors stay F32 */
        for (uint64_t off = 0; off < nelem; off += step) {
            uint64_t chunk = nelem - off;
            if (chunk > step) chunk = step;
            size_t rd_bytes = (size_t)(chunk / blck) * bsz;
            if (fread(srcbuf, 1, rd_bytes, f) != rd_bytes) {
                if (err) snprintf(err, errsz, "tensor %s: short read", td->name);
                return -1;
            }
            tr->to_float(srcbuf, ftmp, (int64_t)chunk);
            if (out_f32) {
                memcpy((float *)dst + off, ftmp, (size_t)chunk * 4u);
            } else {
                ggml_fp32_to_fp16_row(ftmp, (ggml_fp16_t *)htmp, (int64_t)chunk);
                memcpy(dst16 + off, htmp, (size_t)chunk * 2u);
            }
        }
#else
        if (err) snprintf(err, errsz, "tensor %s: quantization type %u requires llama.cpp dequantization",
                          td->name, td->type);
        return -1;
#endif
    }

    out->data = dst;
    out->type = stype;
    out->ne0 = (uint32_t)td->ne[0];
    out->ne1 = (uint32_t)(td->ndim > 1 ? td->ne[1] : 1);
    out->nelem = nelem;
    out->bytes = bytes;
    return 0;
}

int gpu_tensor_row_f32(const gpu_tensor *t, uint32_t row, float *dst)
{
    if (!t || !t->data || !dst || row >= t->ne1) return -1;
    uint32_t n = t->ne0;
    if (t->type == 0u) {
        const float *p = (const float *)t->data + (size_t)row * n;
        memcpy(dst, p, (size_t)n * 4u);
        return 0;
    }
    if (t->type == 1u) {
        const uint16_t *p = (const uint16_t *)t->data + (size_t)row * n;
        for (uint32_t i = 0; i < n; i++) {
            uint16_t h = p[i];
            uint32_t sign = (uint32_t)(h >> 15) & 1u;
            uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
            uint32_t mant = (uint32_t)h & 0x3FFu;
            uint32_t f;
            if (exp == 0) {
                if (mant == 0) f = sign << 31;
                else {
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
            memcpy(&dst[i], &f, 4);
        }
        return 0;
    }
    {
#ifdef USE_LLAMA
        const struct ggml_type_traits *tr = ggml_get_type_traits((enum ggml_type)t->type);
        if (!tr || !tr->to_float) return -1;
        uint32_t blck = 0, bsz = 0;
        if (!gguf_type_layout(t->type, &blck, &bsz) || n % blck) return -1;
        size_t row_bytes = (size_t)(n / blck) * bsz;
        const uint8_t *p = (const uint8_t *)t->data + (size_t)row * row_bytes;
        tr->to_float(p, dst, (int64_t)n);
        return 0;
#else
        return -1;
#endif
    }
}
