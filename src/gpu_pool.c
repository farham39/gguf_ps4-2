/* gpu_pool.c - GPU-visible memory pool (direct memory on PS4, heap on host). */
#include "gpu_pool.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(PS4LLM_HAVE_GPU)
#include <orbis/libkernel.h>
#endif

#define POOL_ALIGN (2ull << 20)

static uint8_t *g_base;
static uint64_t g_size;
static uint64_t g_used;
static int      g_is_gpu;
#if defined(PS4LLM_HAVE_GPU)
static off_t    g_direct_off;
#endif

int gpu_pool_is_gpu(void) { return g_is_gpu; }
int gpu_pool_reserved(void) { return g_base != NULL; }
uint8_t *gpu_pool_base(void) { return g_base; }
uint64_t gpu_pool_size(void) { return g_size; }
uint64_t gpu_pool_used(void) { return g_used; }

uint64_t gpu_pool_gpu_addr(const void *p)
{
    return (uint64_t)(uintptr_t)p;
}

int gpu_pool_reserve(uint64_t bytes, char *err, size_t errsz)
{
    if (err && errsz) err[0] = '\0';
    if (g_base) {
        if (bytes <= g_size) return 0;
        if (err) snprintf(err, errsz, "GPU pool already reserved with %llu MiB",
                          (unsigned long long)(g_size >> 20));
        return -1;
    }
    if (bytes == 0) bytes = 1;
    bytes = (bytes + POOL_ALIGN - 1) & ~(POOL_ALIGN - 1);

#if defined(PS4LLM_HAVE_GPU)
    {
        static const int types[] = { 3 /* WC Garlic */, 0 /* normal */ };
        int32_t r = 0;
        off_t off = 0;
        void *addr = NULL;
        for (size_t ti = 0; ti < sizeof(types) / sizeof(types[0]); ti++) {
            off = 0;
            r = sceKernelAllocateDirectMemory(0, (off_t)sceKernelGetDirectMemorySize(),
                                              (size_t)bytes, (size_t)POOL_ALIGN,
                                              types[ti], &off);
            if (r != 0) continue;
            addr = NULL;
            r = sceKernelMapDirectMemory(&addr, (size_t)bytes, 0x33, 0, off,
                                         (size_t)POOL_ALIGN);
            if (r != 0 || !addr) {
                sceKernelReleaseDirectMemory(off, (size_t)bytes);
                continue;
            }
            if ((uint64_t)(uintptr_t)addr + bytes > (1ull << 40)) {
                sceKernelMunmap(addr, (size_t)bytes);
                sceKernelReleaseDirectMemory(off, (size_t)bytes);
                if (err) snprintf(err, errsz,
                                  "direct memory %p is outside the 40-bit GPU address space", addr);
                return -1;
            }
            g_base = (uint8_t *)addr;
            g_size = bytes;
            g_used = 0;
            g_is_gpu = 1;
            g_direct_off = off;
            return 0;
        }
        if (err) snprintf(err, errsz,
                          "cannot map %llu MiB of direct memory (sceKernelAllocateDirectMemory -> 0x%08x)",
                          (unsigned long long)(bytes >> 20), (unsigned)r);
        return -1;
    }
#else
    {
        g_base = (uint8_t *)malloc((size_t)bytes);
        if (!g_base) {
            if (err) snprintf(err, errsz, "out of memory (host GPU pool: %llu MiB)",
                              (unsigned long long)(bytes >> 20));
            return -1;
        }
        g_size = bytes;
        g_used = 0;
        g_is_gpu = 0;
        return 0;
    }
#endif
}

void gpu_pool_release(void)
{
    if (!g_base) return;
#if defined(PS4LLM_HAVE_GPU)
    if (g_is_gpu) {
        sceKernelMunmap(g_base, (size_t)g_size);
        sceKernelReleaseDirectMemory(g_direct_off, (size_t)g_size);
    } else
#endif
    {
        free(g_base);
    }
    g_base = NULL;
    g_size = 0;
    g_used = 0;
    g_is_gpu = 0;
}

void gpu_pool_reset(void)
{
    g_used = 0;
}

void *gpu_pool_alloc(uint64_t bytes, uint64_t align)
{
    if (!g_base) return NULL;
    if (align < 16) align = 16;
    if (align & (align - 1)) return NULL;             /* power of two only */
    uint64_t off = (g_used + align - 1) & ~(align - 1);
    if (off > g_size || bytes > g_size - off) return NULL;
    g_used = off + bytes;
    return g_base + off;
}
