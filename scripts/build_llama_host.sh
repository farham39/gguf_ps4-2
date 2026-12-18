#!/usr/bin/env bash
# Builds llama.cpp for the HOST (Linux / WSL / macOS) - only for local testing
# with `make USE_LLAMA=1`. Result: $LLAMA_DIR/build/lib/*.a
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$ROOT/third_party/llama.cpp}"
LLAMA_BUILD="${LLAMA_BUILD:-$LLAMA_DIR/build}"
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}"
# Same pinned revision as scripts/build_llama_ps4.sh.
LLAMA_COMMIT="${LLAMA_COMMIT:-add4be32f486fccc6fa992d6bb8ea4c70cb37340}"
LLAMA_MARKER="$LLAMA_DIR/.ps4-commit"

command -v cmake >/dev/null 2>&1 || { echo "ERROR: cmake not found" >&2; exit 1; }

fetch_llama() {
  echo "[llama] fetching $LLAMA_REPO @ $LLAMA_COMMIT -> $LLAMA_DIR"
  rm -rf "$LLAMA_DIR"
  mkdir -p "$LLAMA_DIR"
  if command -v git >/dev/null 2>&1; then
    git init -q "$LLAMA_DIR"
    git -C "$LLAMA_DIR" remote add origin "$LLAMA_REPO"
    git -C "$LLAMA_DIR" fetch -q --depth 1 origin "$LLAMA_COMMIT"
    git -C "$LLAMA_DIR" checkout -q FETCH_HEAD
  elif command -v curl >/dev/null 2>&1; then
    curl -fsSL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$LLAMA_COMMIT" \
      | tar -xz --strip-components=1 -C "$LLAMA_DIR"
  else
    echo "ERROR: need git or curl to download llama.cpp" >&2
    exit 1
  fi
  printf '%s\n' "$LLAMA_COMMIT" > "$LLAMA_MARKER"
}

if [ ! -f "$LLAMA_DIR/CMakeLists.txt" ] || \
   [ "$(cat "$LLAMA_MARKER" 2>/dev/null || true)" != "$LLAMA_COMMIT" ]; then
  fetch_llama
fi

CMAKE_GEN_ARGS=()
if [ "${OS:-}" = "Windows_NT" ]; then
  if command -v ninja >/dev/null 2>&1; then
    CMAKE_GEN_ARGS=(-G Ninja)
  elif command -v make >/dev/null 2>&1; then
    CMAKE_GEN_ARGS=(-G "Unix Makefiles")
  fi
fi

# ${arr[@]+"${arr[@]}"} keeps "set -u" happy on old bash (macOS 3.2) when empty.
cmake -S "$LLAMA_DIR" -B "$LLAMA_BUILD" ${CMAKE_GEN_ARGS[@]+"${CMAKE_GEN_ARGS[@]}"} \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_CURL=OFF \
  -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF

JOBS="$( (nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4) )"
cmake --build "$LLAMA_BUILD" -j"$JOBS" --target llama

mkdir -p "$LLAMA_BUILD/lib"
find "$LLAMA_BUILD" -name '*.a' ! -path "$LLAMA_BUILD/lib/*" \
  -exec cp -f {} "$LLAMA_BUILD/lib/" \;
ls -lh "$LLAMA_BUILD/lib"
