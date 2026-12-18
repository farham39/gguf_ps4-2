#!/usr/bin/env python3
"""Generates pkg/sce_sys/icon0.png (512x512) - pure Python, no PIL needed."""
import os
import struct
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "pkg", "sce_sys", "icon0.png")

SIZE = 512

FONT = {
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
}


def png_bytes(width, height, rows):
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(r) for r in rows)
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def lerp(a, b, t):
    return a + (b - a) * t


def clamp(v):
    return 0 if v < 0 else (255 if v > 255 else int(v))


def main():
    # background: dark vertical gradient + soft radial blue/purple glow
    bg = bytearray(SIZE * SIZE * 3)
    cx, cy = SIZE * 0.5, SIZE * 0.42
    maxd = SIZE * 0.62
    for y in range(SIZE):
        ty = y / (SIZE - 1)
        base_r = lerp(11, 20, ty)
        base_g = lerp(13, 23, ty)
        base_b = lerp(20, 40, ty)
        for x in range(SIZE):
            dx, dy = x - cx, y - cy
            d = (dx * dx + dy * dy) ** 0.5 / maxd
            g = max(0.0, 1.0 - d)
            g = g * g
            r = base_r + g * lerp(40, 70, 0.5)
            gg = base_g + g * 28
            b = base_b + g * 95
            i = (y * SIZE + x) * 3
            bg[i] = clamp(r)
            bg[i + 1] = clamp(gg)
            bg[i + 2] = clamp(b)

    def blit_text(text, scale, y0):
        gap = scale
        w = len(text) * (5 * scale) + (len(text) - 1) * gap
        x0 = (SIZE - w) // 2
        for ci, ch in enumerate(text):
            glyph = FONT[ch]
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit != "1":
                        continue
                    px = x0 + ci * (5 * scale + gap) + gx * scale
                    for yy in range(y0 + gy * scale, y0 + (gy + 1) * scale):
                        if not (0 <= yy < SIZE):
                            continue
                        row_off = (yy * SIZE) * 3
                        for xx in range(px, px + scale):
                            if not (0 <= xx < SIZE):
                                continue
                            i = row_off + xx * 3
                            ty = (yy - y0) / max(1, 7 * scale)
                            bg[i] = clamp(lerp(255, 150, ty))
                            bg[i + 1] = clamp(lerp(255, 175, ty))
                            bg[i + 2] = clamp(lerp(255, 255, ty))

    blit_text("PS4", 26, 150)
    blit_text("LLM", 9, 372)

    rows = [bg[y * SIZE * 3:(y + 1) * SIZE * 3] for y in range(SIZE)]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        f.write(png_bytes(SIZE, SIZE, rows))
    print("wrote %s (%d bytes)" % (os.path.relpath(OUT, ROOT), os.path.getsize(OUT)))


if __name__ == "__main__":
    main()
