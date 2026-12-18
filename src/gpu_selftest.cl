/* gpu_selftest.cl - PS4 GCN compute bring-up kernel (OpenCL C, no stdinc).
 *
 * Compiled ahead of time for the PS4's GCN2 (Bonaire, gfx701) by
 * scripts/gen_gpu_kernels.py and embedded in src/gpu_kernel_selftest.h.
 * The runtime uses it as a self-test before any model is sent to the GPU.
 *
 * OpenCL builtins are spelled through amdgcn builtins because the PS4
 * recipe compiles with -cl-no-stdinc (no OpenCL C headers).
 *
 * Note for the PS4 GCN2: global accesses must compile to buffer (addr64)
 * instructions; FLAT instructions can hang the console GPU.  The generator
 * passes -flat-for-global for that reason.
 */
typedef unsigned int uint;

kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void ps4llm_add_scale(global const float *a,
                      global const float *b,
                      global float *out,
                      const float scale,
                      const uint n)
{
    uint i = __builtin_amdgcn_workgroup_id_x() * 64u + __builtin_amdgcn_workitem_id_x();
    if (i < n)
        out[i] = a[i] + b[i] * scale;
}
