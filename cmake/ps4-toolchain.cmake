# CMake toolchain file: cross-compile for PS4 with the OpenOrbis toolchain.
# Used by scripts/build_llama_ps4.sh to build llama.cpp as static libs.
set(CMAKE_SYSTEM_NAME FreeBSD)
set(CMAKE_SYSTEM_PROCESSOR x86_64)

if(NOT DEFINED ENV{OO_PS4_TOOLCHAIN})
  message(FATAL_ERROR "OO_PS4_TOOLCHAIN is not set")
endif()
set(PS4_TOOLCHAIN "$ENV{OO_PS4_TOOLCHAIN}")
file(TO_CMAKE_PATH "${PS4_TOOLCHAIN}" PS4_TOOLCHAIN)

# Compilers: toolchain-bundled clang if present, otherwise PATH
if(EXISTS "${PS4_TOOLCHAIN}/bin/linux/clang")
  set(CMAKE_C_COMPILER   "${PS4_TOOLCHAIN}/bin/linux/clang")
  set(CMAKE_CXX_COMPILER "${PS4_TOOLCHAIN}/bin/linux/clang++")
elseif(EXISTS "${PS4_TOOLCHAIN}/bin/macos/clang")
  set(CMAKE_C_COMPILER   "${PS4_TOOLCHAIN}/bin/macos/clang")
  set(CMAKE_CXX_COMPILER "${PS4_TOOLCHAIN}/bin/macos/clang++")
else()
  set(CMAKE_C_COMPILER   clang)
  set(CMAKE_CXX_COMPILER clang++)
endif()

# PS4 "Jaguar" = AMD btver2: SSE4.2, AVX, F16C, BMI1 (no AVX2 / FMA / BMI2)
set(PS4_ARCH "-march=btver2 -mtune=btver2")

# Base flags (space-separated: CMAKE_*_FLAGS_INIT must not be a CMake list).
#
# The libc++ headers directory MUST come before the C library include
# directory on the C++ command line. Otherwise <math.h>/<stdlib.h> resolve
# to the raw C headers instead of libc++'s wrappers and the float/double
# overloads of <cmath>/<cstdlib> are lost.
set(PS4_BASE_FLAGS
  "--target=x86_64-pc-freebsd12-elf"
  "-fPIC" "-funwind-tables"
  ${PS4_ARCH}
  "-D__ORBIS__" "-D__FreeBSD__=11" "-D_GNU_SOURCE"
  "-isysroot" "${PS4_TOOLCHAIN}")
list(JOIN PS4_BASE_FLAGS " " PS4_BASE_FLAGS_STR)

set(CMAKE_C_FLAGS_INIT
  "${PS4_BASE_FLAGS_STR} -isystem ${PS4_TOOLCHAIN}/include -isystem ${CMAKE_CURRENT_LIST_DIR}/compat")
set(CMAKE_CXX_FLAGS_INIT
  "${PS4_BASE_FLAGS_STR} -isystem ${PS4_TOOLCHAIN}/include/c++/v1 -isystem ${PS4_TOOLCHAIN}/include -isystem ${CMAKE_CURRENT_LIST_DIR}/compat")

# We only build static libraries -> never try to link a test executable
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

set(CMAKE_FIND_ROOT_PATH "${PS4_TOOLCHAIN}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
