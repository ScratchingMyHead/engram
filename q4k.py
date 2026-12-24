#!/usr/bin/env python3
"""Disk-only Q4_K row reader for Glimmer's token_embd.weight.

Reads one row (6656 floats) at a time from the raw dump made by
~/su/wsp/tools/gguf_inspect.py. No GGUF is loaded into memory.
Layout: block_q4_K = half d, half dmin, uint8 scales[12], uint8 qs[128]
(256 weights, 144 bytes).
"""
import struct
from pathlib import Path

QK_K = 256
BLOCK_BYTES = 144
DIM = 6656
BLOCKS_PER_ROW = DIM // QK_K  # 26


def _scale_min(j: int, scales: bytes) -> tuple[int, int]:
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    return ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))


def dequant_block(block: bytes) -> list[float]:
    d, dmin = struct.unpack_from("<ee", block, 0)
    scales = block[4:16]
    qs = block[16:144]
    out = [0.0] * QK_K
    for j in range(4):
        sc, m = _scale_min(2 * j, scales)
        sc2, m2 = _scale_min(2 * j + 1, scales)
        base = j * 32
        for l in range(32):
            q = qs[base + l]
            out[64 * j + l] = d * sc * (q & 0xF) - dmin * m
            out[64 * j + 32 + l] = d * sc2 * (q >> 4) - dmin * m2
    return out


class TokEmbd:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.row_bytes = BLOCKS_PER_ROW * BLOCK_BYTES  # 3744
        self.fh = self.path.open("rb")
        self.n_rows = self.path.stat().st_size // self.row_bytes

    def row(self, token_id: int) -> list[float]:
        self.fh.seek(token_id * self.row_bytes)
        raw = self.fh.read(self.row_bytes)
        out = []
        for b in range(BLOCKS_PER_ROW):
            out.extend(dequant_block(raw[b * BLOCK_BYTES:(b + 1) * BLOCK_BYTES]))
        return out

    def close(self):
        self.fh.close()
