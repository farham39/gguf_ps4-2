#include "gguf.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>

#ifdef _WIN32
#define GGUF_FTELL _ftelli64
#else
#define GGUF_FTELL ftello
#endif

#define GGUF_MAGIC 0x46554747u

enum {
    GGUF_T_UINT8 = 0, GGUF_T_INT8, GGUF_T_UINT16, GGUF_T_INT16,
    GGUF_T_UINT32, GGUF_T_INT32, GGUF_T_FLOAT32, GGUF_T_BOOL,
    GGUF_T_STRING, GGUF_T_ARRAY, GGUF_T_UINT64, GGUF_T_INT64, GGUF_T_FLOAT64
};

static int rd(void *dst, size_t sz, FILE *f) { return fread(dst, 1, sz, f) == sz; }

static int skip_n(uint64_t n, FILE *f)
{
    unsigned char tmp[256];
    while (n > 0) {
        size_t chunk = n > sizeof(tmp) ? sizeof(tmp) : (size_t)n;
        if (!rd(tmp, chunk, f)) return 0;
        n -= chunk;
    }
    return 1;
}

/* fixed size of a scalar gguf value, 0 = variable (string/array) */
static int scalar_size(uint32_t t)
{
    switch (t) {
    case GGUF_T_UINT8: case GGUF_T_INT8: case GGUF_T_BOOL: return 1;
    case GGUF_T_UINT16: case GGUF_T_INT16: return 2;
    case GGUF_T_UINT32: case GGUF_T_INT32: case GGUF_T_FLOAT32: return 4;
    case GGUF_T_UINT64: case GGUF_T_INT64: case GGUF_T_FLOAT64: return 8;
    default: return 0;
    }
}

static int read_string(FILE *f, char *out, size_t outsz)
{
    uint64_t len = 0;
    if (!rd(&len, 8, f)) return 0;
    if (!out) return skip_n(len, f);            /* skip without a limit */
    if (len > (1ull << 20)) return 0;           /* sanity for real values */
    {
        size_t keep = (size_t)len < outsz - 1 ? (size_t)len : outsz - 1;
        if (keep > 0 && fread(out, 1, keep, f) != keep) return 0;
        out[keep] = '\0';
        if (keep < (size_t)len && !skip_n(len - keep, f)) return 0;
    }
    return 1;
}

static int skip_value(uint32_t type, FILE *f)
{
    int sz = scalar_size(type);
    if (sz > 0) return skip_n((uint64_t)sz, f);
    if (type == GGUF_T_STRING) return read_string(f, NULL, 0);
    if (type == GGUF_T_ARRAY) {
        uint32_t etype = 0;
        uint64_t count = 0;
        if (!rd(&etype, 4, f) || !rd(&count, 8, f)) return 0;
        int esz = scalar_size(etype);
        if (esz > 0) return skip_n((uint64_t)esz * count, f);
        for (uint64_t i = 0; i < count; i++)
            if (!skip_value(etype, f)) return 0;
        return 1;
    }
    return 0;
}

int gguf_probe(const char *path, gguf_info *out)
{
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->file_type = -1;

    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(&magic, 4, f) || magic != GGUF_MAGIC) { fclose(f); return -1; }
    if (!rd(&version, 4, f) || version < 2 || version > 3) { fclose(f); return -1; }
    if (!rd(&n_tensors, 8, f) || !rd(&n_kv, 8, f)) { fclose(f); return -1; }
    if (n_kv > 100000) { fclose(f); return -1; }

    out->n_tensors = (long)n_tensors;

    for (uint64_t i = 0; i < n_kv; i++) {
        char key[256];
        if (!read_string(f, key, sizeof(key))) { fclose(f); return -1; }
        uint32_t vtype = 0;
        if (!rd(&vtype, 4, f)) { fclose(f); return -1; }

        if (vtype == GGUF_T_STRING &&
            (strcmp(key, "general.name") == 0 || strcmp(key, "general.architecture") == 0)) {
            char val[192];
            if (!read_string(f, val, sizeof(val))) { fclose(f); return -1; }
            if (strcmp(key, "general.name") == 0) {
                snprintf(out->name, sizeof(out->name), "%s", val);
            } else {
                snprintf(out->arch, sizeof(out->arch), "%s", val);
            }
            continue;
        }
        if (vtype == GGUF_T_UINT32 && strcmp(key, "general.file_type") == 0) {
            uint32_t v = 0;
            if (!rd(&v, 4, f)) { fclose(f); return -1; }
            out->file_type = (int)v;
            continue;
        }
        if (!skip_value(vtype, f)) { fclose(f); return -1; }
    }

    fclose(f);
    out->ok = 1;
    return 0;
}

const char *ps4llm_quant_name(int file_type)
{
    switch (file_type) {
    case 0:  return "F32";
    case 1:  return "F16";
    case 2:  return "Q4_0";
    case 3:  return "Q4_1";
    case 7:  return "Q8_0";
    case 8:  return "Q5_0";
    case 9:  return "Q5_1";
    case 10: return "Q2_K";
    case 11: return "Q3_K_S";
    case 12: return "Q3_K_M";
    case 13: return "Q3_K_L";
    case 14: return "Q4_K_S";
    case 15: return "Q4_K_M";
    case 16: return "Q5_K_S";
    case 17: return "Q5_K_M";
    case 18: return "Q6_K";
    default: return "GGUF";
    }
}

/* ------------------------------------------------------------ deep inspect */

int gguf_type_layout(uint32_t type, uint32_t *blck, uint32_t *bytes)
{
    uint32_t b = 1, s = 0;
    switch (type) {
    case 0:  b = 1;   s = 4;  break; /* F32 */
    case 1:  b = 1;   s = 2;  break; /* F16 */
    case 2:  b = 32;  s = 18; break; /* Q4_0 */
    case 3:  b = 32;  s = 20; break; /* Q4_1 */
    case 6:  b = 32;  s = 22; break; /* Q5_0 */
    case 7:  b = 32;  s = 24; break; /* Q5_1 */
    case 8:  b = 32;  s = 34; break; /* Q8_0 */
    case 9:  b = 32;  s = 40; break; /* Q8_1 */
    case 10: b = 256; s = 84; break; /* Q2_K */
    case 11: b = 256; s = 110; break;/* Q3_K */
    case 12: b = 256; s = 144; break;/* Q4_K */
    case 13: b = 256; s = 176; break;/* Q5_K */
    case 14: b = 256; s = 210; break;/* Q6_K */
    case 15: b = 256; s = 292; break;/* Q8_K */
    case 16: b = 256; s = 66; break; /* IQ2_XXS */
    case 17: b = 256; s = 74; break; /* IQ2_XS */
    case 18: b = 256; s = 98; break; /* IQ3_XXS */
    case 19: b = 256; s = 50; break; /* IQ1_S */
    case 20: b = 32;  s = 18; break; /* IQ4_NL */
    case 21: b = 256; s = 110; break;/* IQ3_S */
    case 22: b = 256; s = 82; break; /* IQ2_S */
    case 23: b = 256; s = 136; break;/* IQ4_XS */
    case 24: b = 1;   s = 1;  break; /* I8 */
    case 25: b = 1;   s = 2;  break; /* I16 */
    case 26: b = 1;   s = 4;  break; /* I32 */
    case 27: b = 1;   s = 8;  break; /* I64 */
    case 28: b = 1;   s = 8;  break; /* F64 */
    case 29: b = 256; s = 56; break; /* IQ1_M */
    case 30: b = 1;   s = 2;  break; /* BF16 */
    default: return 0;
    }
    if (blck) *blck = b;
    if (bytes) *bytes = s;
    return 1;
}

void gguf_model_info_free(gguf_model_info *info)
{
    if (!info) return;
    free(info->tensors);
    info->tensors = NULL;
    info->n_tensors = 0;
    info->tensors_ok = 0;
}

static int key_ends_with(const char *key, const char *suffix)
{
    size_t kl = strlen(key), sl = strlen(suffix);
    return kl >= sl && strcmp(key + kl - sl, suffix) == 0;
}

static int read_number(FILE *f, uint32_t t, double *out)
{
    uint8_t  u8 = 0;  int8_t  i8 = 0;
    uint16_t u16 = 0; int16_t i16 = 0;
    uint32_t u32 = 0; int32_t i32 = 0;
    uint64_t u64 = 0; int64_t i64 = 0;
    float f32 = 0; double f64 = 0;
    switch (t) {
    case GGUF_T_UINT8:  if (!rd(&u8, 1, f)) return 0;  *out = (double)u8; return 1;
    case GGUF_T_INT8:   if (!rd(&i8, 1, f)) return 0;  *out = (double)i8; return 1;
    case GGUF_T_UINT16: if (!rd(&u16, 2, f)) return 0; *out = (double)u16; return 1;
    case GGUF_T_INT16:  if (!rd(&i16, 2, f)) return 0; *out = (double)i16; return 1;
    case GGUF_T_UINT32: if (!rd(&u32, 4, f)) return 0; *out = (double)u32; return 1;
    case GGUF_T_INT32:  if (!rd(&i32, 4, f)) return 0; *out = (double)i32; return 1;
    case GGUF_T_FLOAT32:if (!rd(&f32, 4, f)) return 0; *out = (double)f32; return 1;
    case GGUF_T_BOOL:   if (!rd(&u8, 1, f)) return 0;  *out = (double)(u8 ? 1 : 0); return 1;
    case GGUF_T_UINT64: if (!rd(&u64, 8, f)) return 0; *out = (double)u64; return 1;
    case GGUF_T_INT64:  if (!rd(&i64, 8, f)) return 0; *out = (double)i64; return 1;
    case GGUF_T_FLOAT64:if (!rd(&f64, 8, f)) return 0; *out = f64; return 1;
    default: return 0;
    }
}

static int skip_array(uint32_t etype, uint64_t count, FILE *f)
{
    int esz = scalar_size(etype);
    if (esz > 0) {
        if (count > (uint64_t)1 << 40) return 0;
        return skip_n((uint64_t)esz * count, f);
    }
    for (uint64_t i = 0; i < count; i++)
        if (!skip_value(etype, f)) return 0;
    return 1;
}

int gguf_inspect(const char *path, gguf_model_info *out)
{
    if (!out || !path) return -1;
    memset(out, 0, sizeof(*out));
    out->file_type = -1;
    out->alignment = 32;
    snprintf(out->path, sizeof(out->path), "%s", path);

    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    uint32_t magic = 0;
    if (!rd(&magic, 4, f) || magic != GGUF_MAGIC) { fclose(f); return -1; }
    if (!rd(&out->version, 4, f) || out->version < 2 || out->version > 3) { fclose(f); return -1; }
    if (!rd(&out->n_tensors, 8, f) || !rd(&out->n_kv, 8, f)) { fclose(f); return -1; }
    if (out->n_kv > 100000 || out->n_tensors > 100000) { fclose(f); return -1; }

    for (uint64_t i = 0; i < out->n_kv; i++) {
        char key[256];
        if (!read_string(f, key, sizeof(key))) { fclose(f); return -1; }
        uint32_t vtype = 0;
        if (!rd(&vtype, 4, f)) { fclose(f); return -1; }

        if (vtype == GGUF_T_STRING) {
            if (strcmp(key, "general.architecture") == 0 || strcmp(key, "general.name") == 0) {
                char val[192];
                if (!read_string(f, val, sizeof(val))) { fclose(f); return -1; }
                if (key[8] == 'a') snprintf(out->arch, sizeof(out->arch), "%s", val);
                else               snprintf(out->name, sizeof(out->name), "%s", val);
            } else if (key_ends_with(key, ".rope.scaling.type")) {
                char val[32];
                if (!read_string(f, val, sizeof(val))) { fclose(f); return -1; }
                snprintf(out->rope_scaling, sizeof(out->rope_scaling), "%s", val);
            } else {
                if (!read_string(f, NULL, 0)) { fclose(f); return -1; }
            }
        } else if (vtype == GGUF_T_ARRAY) {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!rd(&etype, 4, f) || !rd(&count, 8, f)) { fclose(f); return -1; }
            if (strcmp(key, "tokenizer.ggml.tokens") == 0 && etype == GGUF_T_STRING &&
                count > 0 && count < 10000000 && out->n_vocab == 0) {
                out->n_vocab = (int)count;
            }
            if (!skip_array(etype, count, f)) { fclose(f); return -1; }
        } else {
            double v = 0;
            if (!read_number(f, vtype, &v)) { fclose(f); return -1; }
            if (strcmp(key, "general.file_type") == 0) {
                out->file_type = (int)v;
            } else if (strcmp(key, "general.alignment") == 0) {
                if (v >= 1 && v <= (1 << 20)) out->alignment = (uint64_t)v;
            } else if (key_ends_with(key, ".block_count")) {
                out->n_layers = (int)v;
            } else if (key_ends_with(key, ".embedding_length")) {
                out->n_embd = (int)v;
            } else if (key_ends_with(key, ".feed_forward_length")) {
                out->n_ff = (int)v;
            } else if (key_ends_with(key, ".attention.head_count")) {
                out->n_heads = (int)v;
            } else if (key_ends_with(key, ".attention.head_count_kv")) {
                out->n_kv_heads = (int)v;
            } else if (key_ends_with(key, ".context_length")) {
                out->n_ctx_train = (int)v;
            } else if (key_ends_with(key, ".rope.freq_base")) {
                out->rope_freq_base = v;
            } else if (key_ends_with(key, ".rope.dimension_count")) {
                out->n_rot = (int)v;
            } else if (key_ends_with(key, ".attention.layer_norm_rms_epsilon") ||
                       key_ends_with(key, ".attention.layer_norm_epsilon")) {
                out->rms_eps = v;
            } else if (key_ends_with(key, ".vocab_size") && out->n_vocab == 0) {
                out->n_vocab = (int)v;
            }
        }
    }

    if (out->n_tensors > 0) {
        out->tensors = (gguf_tensor_desc *)calloc((size_t)out->n_tensors, sizeof(gguf_tensor_desc));
        if (!out->tensors) { fclose(f); gguf_model_info_free(out); return -1; }
    }

    for (uint64_t i = 0; i < out->n_tensors; i++) {
        gguf_tensor_desc *td = &out->tensors[i];
        if (!read_string(f, td->name, sizeof(td->name))) { fclose(f); gguf_model_info_free(out); return -1; }
        if (!rd(&td->ndim, 4, f) || td->ndim < 1 || td->ndim > GGUF_MAX_DIMS) {
            fclose(f); gguf_model_info_free(out); return -1;
        }
        for (uint32_t d = 0; d < td->ndim; d++)
            if (!rd(&td->ne[d], 8, f)) { fclose(f); gguf_model_info_free(out); return -1; }
        if (!rd(&td->type, 4, f) || !rd(&td->offset, 8, f)) {
            fclose(f); gguf_model_info_free(out); return -1;
        }
        if (td->type < 64) out->types_present |= (1ULL << td->type);

        uint64_t numel = 1;
        int overflow = 0;
        for (uint32_t d = 0; d < td->ndim; d++) {
            if (td->ne[d] == 0 || td->ne[d] > (1ULL << 40) || numel > (1ULL << 60) / td->ne[d]) {
                overflow = 1;
                break;
            }
            numel *= td->ne[d];
        }
        uint32_t blck = 0, bytes = 0;
        if (!overflow && gguf_type_layout(td->type, &blck, &bytes) && blck > 0 &&
            numel % blck == 0 && (numel / blck) <= (1ULL << 60) / bytes) {
            td->size_bytes = (numel / blck) * bytes;
            out->weight_bytes += td->size_bytes;
        } else {
            out->has_unknown_dims = 1;
            out->n_unknown_type_tensors++;
            out->unknown_bytes += 0; /* unknown extent: flagged separately */
        }
    }
    /* The data section starts after the tensor table, padded to alignment. */
    {
        long long pos = (long long)GGUF_FTELL(f);
        if (pos < 0) { fclose(f); gguf_model_info_free(out); return -1; }
        uint64_t a = out->alignment ? out->alignment : 32;
        out->data_offset = ((uint64_t)pos + a - 1) & ~(a - 1);
    }
    out->tensors_ok = 1;
    fclose(f);
    return 0;
}

static int has_entry(model_entry *list, int n, const char *path)
{
    for (int i = 0; i < n; i++)
        if (strcmp(list[i].path, path) == 0) return 1;
    return 0;
}

static int cmp_entry(const void *a, const void *b)
{
    const model_entry *x = (const model_entry *)a;
    const model_entry *y = (const model_entry *)b;
    return strcmp(x->name, y->name);
}

int models_scan(const char *const *dirs, int ndirs, model_entry *out, int max)
{
    int n = 0;
    for (int d = 0; d < ndirs && n < max; d++) {
        const char *dir = dirs[d];
        if (!dir || !util_is_dir(dir)) continue;
        DIR *dh = opendir(dir);
        if (!dh) continue;
        struct dirent *de;
        while ((de = readdir(dh)) != NULL && n < max) {
            if (de->d_name[0] == '.') continue;
            if (!util_ends_with_ci(de->d_name, ".gguf")) continue;

            char path[1024];
            size_t dl = strlen(dir);
            int need_sep = (dl > 0 && dir[dl - 1] != '/' && dir[dl - 1] != '\\');
            snprintf(path, sizeof(path), "%s%s%s", dir, need_sep ? "/" : "", de->d_name);
            if (has_entry(out, n, path)) continue;

            model_entry *e = &out[n];
            memset(e, 0, sizeof(*e));
            snprintf(e->path, sizeof(e->path), "%s", path);
            e->size = util_file_size(path);
            e->file_type = -1;

            gguf_info gi;
            if (gguf_probe(path, &gi) == 0) {
                snprintf(e->arch, sizeof(e->arch), "%s", gi.arch);
                e->file_type = gi.file_type;
                if (gi.name[0]) {
                    snprintf(e->name, sizeof(e->name), "%s", gi.name);
                }
                /* keep the file name if the metadata name is useless */
                if (!e->name[0] || strcmp(e->name, "unknown") == 0) {
                    util_basename(path, e->name, sizeof(e->name));
                }
            } else {
                util_basename(path, e->name, sizeof(e->name));
            }
            n++;
        }
        closedir(dh);
    }
    if (n > 1) qsort(out, (size_t)n, sizeof(model_entry), cmp_entry);
    return n;
}
