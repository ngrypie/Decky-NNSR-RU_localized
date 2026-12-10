#!/usr/bin/env python3
"""ppm2png.py — минимальный конвертер P6 PPM -> PNG (без зависимостей)."""
import struct
import sys
import zlib


def read_p6(path):
    with open(path, "rb") as f:
        data = f.read()
    pos = 0
    tokens = []
    while len(tokens) < 4:
        while pos < len(data) and data[pos] in b" \t\r\n":
            pos += 1
        if data[pos] == 43 or data[pos] == 35:  # + or #
            while pos < len(data) and data[pos] != 10:
                pos += 1
            continue
        start = pos
        while pos < len(data) and data[pos] not in b" \t\r\n":
            pos += 1
        tokens.append(data[start:pos])
    magic, w, h, maxv = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    assert magic == b"P6", magic
    pos += 1
    raw = data[pos:pos + w * h * 3]
    return w, h, raw


def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    w, h, raw = read_p6(src)
    stride = w * 3
    rawlines = b"".join(b"\x00" + raw[y * stride:(y + 1) * stride] for y in range(h))
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rawlines, 6))
           + chunk(b"IEND", b""))
    with open(dst, "wb") as f:
        f.write(png)
    print(f"{dst} {w}x{h}")


if __name__ == "__main__":
    main()
