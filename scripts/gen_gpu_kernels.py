#!/usr/bin/env python3
"""Compile the PS4 GCN compute kernels ahead of time.

Sources: src/gpu_selftest.cl   -> src/gpu_kernel_selftest.h
         src/gpu_kernels.cl    -> src/gpu_kernels_ids.h + src/gpu_kernels_gen.h

The PS4 GPU is GCN2 (Bonaire / gfx701).  We use Zig's bundled clang with the
amdgcn target to compile the OpenCL C kernels, then extract the .text bytes
and the .kd metadata (compute register setup) from the ELF object and embed
them in C headers so the console build needs no shader compiler at build time.

Usage:
    python3 scripts/gen_gpu_kernels.py
    ZIG=/path/to/zig python3 scripts/gen_gpu_kernels.py

The generated headers are committed to the repository; re-run this script only
when a kernel or the compiler flags change.
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SELFTEST_SRC = ROOT / "src" / "gpu_selftest.cl"
SELFTEST_OUT = ROOT / "src" / "gpu_kernel_selftest.h"
KERNELS_SRC = ROOT / "src" / "gpu_kernels.cl"
KERNELS_IDS_OUT = ROOT / "src" / "gpu_kernels_ids.h"
KERNELS_OUT = ROOT / "src" / "gpu_kernels_gen.h"

# Fixed order -> the C enum in gpu_kernels_ids.h.  Keep in sync with
# src/gpu_kernels.cl.
KERNEL_ORDER = [
    "k_matvec_f32",
    "k_matvec_f16",
    "k_matvec_q4_0",
    "k_matvec_q8_0",
    "k_rmsnorm",
    "k_rope",
    "k_add",
]

# Flags follow the known-good GCN2 (Bonaire) OpenCL recipe for PS4:
# - amdgcn-amd-amdhsa, mcpu=bonaire
# - global memory through buffer instructions, because FLAT instructions hang
#   the PS4 GPU (-flat-for-global)
# - no ds_read_b128/ds_write_b128 (-enable-ds128) because they misbehave on
#   the PS4 GPU
CLANG_FLAGS = [
    "clang", "-x", "cl", "-cl-std=CL1.2", "-cl-no-stdinc",
    "-target", "amdgcn-amd-amdhsa", "-mcpu=bonaire", "-nogpulib",
    "-O3", "-ffast-math",
    "-Xclang", "-target-feature", "-Xclang", "-flat-for-global",
    "-Xclang", "-target-feature", "-Xclang", "-enable-ds128",
]


def find_zig():
    zig = os.environ.get("ZIG") or shutil.which("zig")
    if not zig:
        for cand in ("C:/Users/Public/ps4tools/zig/zig.exe",):
            if Path(cand).exists():
                zig = cand
                break
    if not zig:
        sys.exit("ERROR: zig not found. Put it on PATH or set ZIG=/path/to/zig")
    return zig


def read_elf(obj: bytes):
    shoff, = struct.unpack_from("<Q", obj, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", obj, 0x3A)
    secs = []
    for i in range(shnum):
        off = shoff + i * shentsize
        name_off, stype, flags, addr, soff, size, link, info, align, entsize = \
            struct.unpack_from("<IIQQQQIIQQ", obj, off)
        secs.append(dict(name_off=name_off, type=stype, offset=soff, size=size,
                         link=link, info=info, entsize=entsize))
    shstr = secs[shstrndx]
    strtab = obj[shstr["offset"]: shstr["offset"] + shstr["size"]]

    def cstr(blob, start):
        end = blob.index(b"\0", start)
        return blob[start:end].decode("ascii", "replace")

    for s in secs:
        s["name"] = cstr(strtab, s["name_off"])
    names = [s["name"] for s in secs]
    sections = {s["name"]: obj[s["offset"]: s["offset"] + s["size"]] for s in secs}

    syms = {}
    for s in secs:
        if s["type"] != 2:  # SHT_SYMTAB
            continue
        stab = secs[s["link"]]
        strdata = obj[stab["offset"]: stab["offset"] + stab["size"]]
        for off in range(s["offset"], s["offset"] + s["size"], 24):
            name_off, info, other, shndx, value, size = struct.unpack_from("<IBBHQQ", obj, off)
            if name_off and shndx < len(secs):
                name = cstr(strdata, name_off)
                syms[name] = (names[shndx], value, size)
    return syms, sections


def read_section_meta(obj: bytes):
    shoff, = struct.unpack_from("<Q", obj, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", obj, 0x3A)
    secs = []
    for i in range(shnum):
        off = shoff + i * shentsize
        name_off, stype, flags, addr, soff, size, link, info, align, entsize = \
            struct.unpack_from("<IIQQQQIIQQ", obj, off)
        secs.append(dict(name_off=name_off, type=stype, offset=soff, size=size))
    shstr = secs[shstrndx]
    strtab = obj[shstr["offset"]: shstr["offset"] + shstr["size"]]
    for s in secs:
        end = strtab.index(b"\0", s["name_off"])
        s["name"] = strtab[s["name_off"]:end].decode("ascii", "replace")
    return secs


def parse_kernel(kname, entry, kd):
    lds, scratch, kernarg_size = struct.unpack_from("<III", kd, 0)
    rsrc1, rsrc2, props = struct.unpack_from("<IIH", kd, 48)
    if scratch:
        raise SystemExit(f"{kname}: needs {scratch} bytes of scratch (spills), not supported")
    if lds > 32768:
        raise SystemExit(f"{kname}: LDS {lds} exceeds PS4 LDS limit")
    sizes = [(0, 4), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2), (6, 1)]
    # user SGPR feature bits used by the kernel descriptor
    user_sgprs = 0
    for bit, size in sizes:
        if props & (1 << bit):
            if bit not in (0, 3, 5):
                raise SystemExit(f"{kname}: wants unsupported user SGPR feature {bit} (props={props:#x})")
            user_sgprs += size
    if user_sgprs != 6:
        raise SystemExit(f"{kname}: expected 6 user SGPRs (kernarg pointer in SGPR4/5), got {user_sgprs}")
    rsrc2 |= ((lds + 511) // 512) << 15
    return dict(name=kname, entry=entry, lds=lds, kernarg_size=kernarg_size,
                rsrc1=rsrc1, rsrc2=rsrc2, props=props, user_sgprs=user_sgprs)


def compile_source(zig, src: Path, tag: str):
    with tempfile.TemporaryDirectory() as td:
        obj_path = Path(td) / f"{tag}.o"
        cmd = [zig] + CLANG_FLAGS + ["-c", str(src), "-o", str(obj_path)]
        print(">", " ".join(cmd))
        subprocess.run(cmd, check=True)
        return obj_path.read_bytes()


def extract_kernels(obj: bytes, expected):
    syms, sections = read_elf(obj)
    text = sections[".text"]
    section_meta = read_section_meta(obj)
    kernels = {}
    for sym, (sec, value, size) in syms.items():
        if not sym.endswith(".kd"):
            continue
        kname = sym[:-3]
        if kname not in syms or syms[kname][0] != ".text":
            raise SystemExit(f"{kname}: kernel symbol not found in .text")
        entry = syms[kname][1]
        if entry % 256:
            raise SystemExit(f"{kname}: entry offset {entry} is not 256-byte aligned")
        kd_sec = syms[sym][0]
        kd_section = next(s for s in section_meta if s["name"] == kd_sec)
        kd = obj[kd_section["offset"] + value:
                 kd_section["offset"] + value + max(size, 64)]
        kernels[kname] = parse_kernel(kname, entry, kd)

    missing = [k for k in expected if k not in kernels]
    extra = [k for k in kernels if k not in expected]
    if missing or extra:
        raise SystemExit(f"kernel mismatch: missing={missing} extra={extra}")
    return text, [kernels[k] for k in expected]


def emit_selftest(text: bytes, k: dict):
    lines = []
    lines.append("/* gpu_kernel_selftest.h - GENERATED by scripts/gen_gpu_kernels.py; do not edit. */")
    lines.append("/* Kernel: %s  (GCN2/gfx701, compiled from src/gpu_selftest.cl) */" % k["name"])
    lines.append("#ifndef PS4LLM_GPU_KERNEL_SELFTEST_H")
    lines.append("#define PS4LLM_GPU_KERNEL_SELFTEST_H")
    lines.append("")
    lines.append("#define GPU_SELFTEST_ENTRY_OFFSET  %uu" % k["entry"])
    lines.append("#define GPU_SELFTEST_RSRC1         0x%08xu" % k["rsrc1"])
    lines.append("#define GPU_SELFTEST_RSRC2         0x%08xu" % k["rsrc2"])
    lines.append("#define GPU_SELFTEST_LDS_BYTES     %uu" % k["lds"])
    lines.append("#define GPU_SELFTEST_KERNARG_SIZE  %uu" % k["kernarg_size"])
    lines.append("#define GPU_SELFTEST_PROPS         0x%04xu" % k["props"])
    lines.append("#define GPU_SELFTEST_USER_SGPRS    %uu" % k["user_sgprs"])
    lines.append("#define GPU_SELFTEST_CODE_SIZE     %uu" % len(text))
    lines.append("")
    lines.append("static const unsigned char gpu_selftest_code[GPU_SELFTEST_CODE_SIZE] = {")
    for i in range(0, len(text), 16):
        chunk = text[i:i + 16]
        lines.append("    " + ", ".join("0x%02x" % b for b in chunk) + ",")
    lines.append("};")
    lines.append("")
    lines.append("#endif /* PS4LLM_GPU_KERNEL_SELFTEST_H */")
    SELFTEST_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def emit_kernels(text: bytes, kernels):
    ids = []
    ids.append("/* gpu_kernels_ids.h - GENERATED by scripts/gen_gpu_kernels.py; do not edit. */")
    ids.append("#ifndef PS4LLM_GPU_KERNELS_IDS_H")
    ids.append("#define PS4LLM_GPU_KERNELS_IDS_H")
    ids.append("")
    ids.append("enum {")
    for i, k in enumerate(kernels):
        ids.append("    GK_%s = %d," % (k["name"][2:].upper(), i))
    ids.append("    GK_COUNT")
    ids.append("};")
    ids.append("")
    ids.append("#endif /* PS4LLM_GPU_KERNELS_IDS_H */")
    KERNELS_IDS_OUT.write_text("\n".join(ids) + "\n", encoding="utf-8")

    out = []
    out.append("/* gpu_kernels_gen.h - GENERATED by scripts/gen_gpu_kernels.py; do not edit. */")
    out.append("/* GCN2/gfx701 machine code for src/gpu_kernels.cl (%d kernels, %d bytes). */"
               % (len(kernels), len(text)))
    out.append("#ifndef PS4LLM_GPU_KERNELS_GEN_H")
    out.append("#define PS4LLM_GPU_KERNELS_GEN_H")
    out.append("")
    out.append("#include \"gpu_kernels.h\"")
    out.append("")
    out.append("#define GPU_KERNELS_CODE_SIZE %uu" % len(text))
    out.append("")
    out.append("static const gpu_kernel_desc gpu_kernel_table[GK_COUNT] = {")
    for k in kernels:
        out.append('    { "%s", %uu, 0x%08xu, 0x%08xu, %uu, %uu, %uu },' % (
            k["name"], k["entry"], k["rsrc1"], k["rsrc2"],
            k["user_sgprs"], k["kernarg_size"], k["lds"]))
    out.append("};")
    out.append("")
    out.append("static const unsigned char gpu_kernels_code[GPU_KERNELS_CODE_SIZE] = {")
    for i in range(0, len(text), 16):
        chunk = text[i:i + 16]
        out.append("    " + ", ".join("0x%02x" % b for b in chunk) + ",")
    out.append("};")
    out.append("")
    out.append("#endif /* PS4LLM_GPU_KERNELS_GEN_H */")
    KERNELS_OUT.write_text("\n".join(out) + "\n", encoding="utf-8")


def main():
    zig = find_zig()

    obj = compile_source(zig, SELFTEST_SRC, "gpu_selftest")
    text, kernels = extract_kernels(obj, ["ps4llm_add_scale"])
    emit_selftest(text, kernels[0])
    print(f"Wrote {SELFTEST_OUT.relative_to(ROOT)}: {len(text)} bytes, "
          f"entry=+{kernels[0]['entry']}, lds={kernels[0]['lds']}")

    obj = compile_source(zig, KERNELS_SRC, "gpu_kernels")
    text, kernels = extract_kernels(obj, KERNEL_ORDER)
    emit_kernels(text, kernels)
    print(f"Wrote {KERNELS_IDS_OUT.relative_to(ROOT)} and {KERNELS_OUT.relative_to(ROOT)}: "
          f"{len(kernels)} kernels, {len(text)} bytes of code")
    for k in kernels:
        print("  %-16s entry=+%-5u rsrc1=%#010x rsrc2=%#010x kernarg=%u lds=%u"
              % (k["name"], k["entry"], k["rsrc1"], k["rsrc2"], k["kernarg_size"], k["lds"]))


if __name__ == "__main__":
    main()
