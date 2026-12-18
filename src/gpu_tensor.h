/* gpu_tensor.h - load GGUF tensors into the GPU pool.
 *
 * Native storage types (F32, F16, Q4_0, Q8_0) are uploaded as they are.
 * Every other quantized type is converted to F16 on the CPU during load
 * using ggml's own dequantizer (ggml_get_type_traits(...)->to_float), so the
 * GPU only needs the four native matvec kernels.  1D tensors (norm weights)
 * are always stored as F32.
 */
#ifndef PS4LLM_GPU_TENSOR_H
#define PS4LLM_GPU_TENSOR_H

#include <stdint.h>
#include <stdio.h>
#include "gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void *data;       /* pool pointer (GPU address == CPU address) */
    uint32_t    type;       /* storage type: 0 F32, 1 F16, 2 Q4_0, 8 Q8_0 */
    uint32_t    ne0;        /* contiguous length (n_in for a matrix) */
    uint32_t    ne1;        /* rows (n_out for a matrix), 1 for vectors */
    uint64_t    nelem;
    uint64_t    bytes;
} gpu_tensor;

/* Decide how a tensor will be stored.  stype/bytes/nelem are set on success.
 * Returns 0 when the type can be loaded, -1 when unsupported. */
int gpu_tensor_plan(const gguf_tensor_desc *td, uint32_t *stype,
                    uint64_t *bytes, uint64_t *nelem);

/* Read a tensor from the GGUF file into the pool. */
int gpu_tensor_load(FILE *f, const gguf_model_info *info, const gguf_tensor_desc *td,
                    gpu_tensor *out, char *err, size_t errsz);

/* Copy row `row` of a 2D tensor to F32 (used for token embeddings). */
int gpu_tensor_row_f32(const gpu_tensor *t, uint32_t row, float *dst);

#ifdef __cplusplus
}
#endif

#endif
