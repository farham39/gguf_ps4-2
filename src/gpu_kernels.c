/* gpu_kernels.c - accessors for the precompiled GCN kernel blob. */
#include "gpu_kernels.h"

#include "gpu_kernels_gen.h"

const gpu_kernel_desc *gpu_kernel_get(int id)
{
    if (id < 0 || id >= GK_COUNT) return 0;
    return &gpu_kernel_table[id];
}

const unsigned char *gpu_kernels_code_ptr(void)
{
    return gpu_kernels_code;
}

uint32_t gpu_kernels_code_size(void)
{
    return GPU_KERNELS_CODE_SIZE;
}
