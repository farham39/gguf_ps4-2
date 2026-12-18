/*
 * Compatibility shim for building with the OpenOrbis PS4 toolchain.
 *
 * The toolchain targets x86_64-pc-freebsd12-elf, so clang predefines
 * __FreeBSD__ and third-party code (e.g. ggml-cpu.c) may include
 * <pthread_np.h>. The PS4 libc (OpenOrbis) does not ship that header;
 * the non-portable pthread_*_np() functions it declares are guarded by
 * __linux__/__GNU__ in the code that includes it, so an empty header is
 * sufficient.
 */
#ifndef PS4_COMPAT_PTHREAD_NP_H
#define PS4_COMPAT_PTHREAD_NP_H

#endif /* PS4_COMPAT_PTHREAD_NP_H */
