/* gguf.h - GGUF metadata probe + model directory scanner + deep inspector */
#ifndef PS4LLM_GGUF_H
#define PS4LLM_GGUF_H

#include <stdint.h>
#include <stddef.h>

typedef struct {
    char   name[160];
    char   arch[64];
    int    file_type;      /* ggml quantization id, -1 unknown */
    long   n_tensors;
    int    ok;
} gguf_info;

typedef struct {
    char path[1024];
    char name[160];
    char arch[64];
    long size;
    int  file_type;   /* ggml quantization id, -1 unknown */
} model_entry;

/* Reads the GGUF header only (fast, does not load tensors). */
int gguf_probe(const char *path, gguf_info *out);

/* Scans every dir for *.gguf files, de-duplicates, sorts by name.
   Returns the number of entries written (<= max). */
int models_scan(const char *const *dirs, int ndirs, model_entry *out, int max);

/* Human readable quant name from ggml file type id (e.g. "Q4_K_M"). */
const char *ps4llm_quant_name(int file_type);

/* ---------------------------------------------------------------- deep info
 * Full metadata + tensor directory.  Used by the GPU backend to decide
 * whether a model can be laid out in GPU memory.  Tensors are allocated on
 * the heap; always release with gguf_model_info_free().
 */
#define GGUF_TENSOR_NAME_MAX 80
#define GGUF_MAX_DIMS        4

typedef struct {
    char     name[GGUF_TENSOR_NAME_MAX];
    uint32_t ndim;
    uint64_t ne[GGUF_MAX_DIMS];   /* element counts (ne[0] is contiguous) */
    uint32_t type;                /* ggml_type id */
    uint64_t offset;              /* relative to the data section */
    uint64_t size_bytes;          /* 0 when the type layout is unknown */
} gguf_tensor_desc;

typedef struct {
    char     path[1024];
    char     name[160];
    char     arch[64];
    uint32_t version;
    uint64_t n_kv;
    uint64_t n_tensors;
    uint64_t data_offset;         /* absolute file offset of the tensor data */
    uint64_t alignment;
    int      file_type;           /* general.file_type, -1 unknown */

    /* common transformer hyper-parameters (0 = not present in the file) */
    int      n_layers;
    int      n_embd;
    int      n_ff;
    int      n_heads;
    int      n_kv_heads;
    int      n_vocab;
    int      n_ctx_train;
    double   rope_freq_base;
    double   rms_eps;
    char     rope_scaling[32];    /* "{arch}.rope.scaling.type" ("" if absent) */
    int      n_rot;               /* "{arch}.rope.dimension_count" (0 if absent) */

    uint64_t types_present;       /* bitmask of ggml_type ids & 63 */
    uint64_t weight_bytes;        /* sum of known tensor sizes */
    uint64_t unknown_bytes;       /* tensors with unknown type layout */
    int      n_unknown_type_tensors;
    int      has_unknown_dims;

    gguf_tensor_desc *tensors;    /* NULL when n_tensors == 0 */
    int      tensors_ok;          /* 1 when the tensor table was parsed */
} gguf_model_info;

/* Deep-inspect a GGUF file: metadata + tensor directory.  Returns 0 on
 * success, -1 on error.  On failure the struct is safe to free. */
int  gguf_inspect(const char *path, gguf_model_info *out);
void gguf_model_info_free(gguf_model_info *info);

/* Block size and byte size of one block for a ggml tensor type.  Returns 1
 * for known types, 0 for unknown ones. */
int  gguf_type_layout(uint32_t type, uint32_t *blck, uint32_t *bytes);

#endif
