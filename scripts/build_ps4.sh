#!/usr/bin/env bash
# One-shot PS4 build: web assets -> llama.cpp (optional) -> eboot.bin -> PS4LLM.pkg
#
#   export OO_PS4_TOOLCHAIN=/path/to/OpenOrbis-PS4-Toolchain
#   bash scripts/build_ps4.sh              # full build with llama.cpp
#   USE_LLAMA=0 bash scripts/build_ps4.sh  # small test build (demo replies)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -z "${OO_PS4_TOOLCHAIN:-}" ]; then
  echo "ERROR: OO_PS4_TOOLCHAIN is not set." >&2
  echo "       export OO_PS4_TOOLCHAIN=/path/to/OpenOrbis-PS4-Toolchain" >&2
  exit 1
fi

command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found" >&2; exit 1; }
command -v make >/dev/null 2>&1 || { echo "ERROR: make not found" >&2; exit 1; }

USE_LLAMA="${USE_LLAMA:-1}"

echo "[1/4] web UI -> src/web_assets.c"
python3 scripts/gen_assets.py

echo "[2/4] icon"
python3 scripts/make_icon.py

if [ "$USE_LLAMA" = "1" ]; then
  echo "[3/4] llama.cpp for PS4"
  bash scripts/build_llama_ps4.sh
else
  echo "[3/4] skipping llama.cpp (USE_LLAMA=$USE_LLAMA -> demo backend)"
fi

echo "[4/4] building PKG"
make -f Makefile.ps4 USE_LLAMA="$USE_LLAMA" pkg

echo ""
echo "Done: $ROOT/build-ps4/dist/PS4LLM.pkg"
