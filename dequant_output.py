#!/usr/bin/env python3
"""Vectorized dequant of Glimmer's Q4_K output.weight raw dump to an f32 .npy
(memory-mappable, shape [202048, 6656]). Disk-only, chunked; no GGUF in RAM.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "output.raw"
OUT = HERE / "data" / "output_f32.npy"
DIM = 6656
QK = 256
BLOCK = 144
NBLK = DIM // QK
ROW_BYTES = NBLK * BLOCK
N_ROWS = RAW.stat().st_size // ROW_BYTES


def dequant_chunk(c: np.ndarray) -> np.ndarray:
    n = c.shape[0]
    # c: [n, 26, 144] uint8 contiguous
    d = np.ascontiguousarray(c[..., 0:2]).view("<f2").astype(np.float32)[..., 0]
    dmin = np.ascontiguousarray(c[..., 2:4]).view("<f2").astype(np.float32)[..., 0]
    scales = c[..., 4:16]
    qs = c[..., 16:144]

    sc = np.empty((n, NBLK, 8), dtype=np.float32)
    m = np.empty((n, NBLK, 8), dtype=np.float32)
    s8 = scales.astype(np.uint16)
    sc[..., :4] = s8[..., :4] & 63
    m[..., :4] = s8[..., 4:8] & 63
    sc[..., 4:] = (s8[..., 8:12] & 0x0F) | ((s8[..., :4] >> 6) << 4)
    m[..., 4:] = (s8[..., 8:12] >> 4) | ((s8[..., 4:8] >> 6) << 4)

    q = qs.reshape(n, NBLK, 4, 32)
    low = q & 0x0F
    high = q >> 4
    qpair = np.stack([low, high], axis=3).reshape(n, NBLK, 8, 32).astype(np.float32)

    vals = d[..., None, None] * sc[..., None] * qpair - dmin[..., None, None] * m[..., None]
    return vals.reshape(n, DIM)


def main():
    out = np.lib.format.open_memmap(OUT, mode="w+", dtype=np.float32, shape=(N_ROWS, DIM))
    raw = np.memmap(RAW, dtype=np.uint8, mode="r", shape=(N_ROWS, ROW_BYTES))
    chunk = 4096
    t0 = time.time()
    for start in range(0, N_ROWS, chunk):
        end = min(start + chunk, N_ROWS)
        c = np.ascontiguousarray(raw[start:end]).reshape(end - start, NBLK, BLOCK)
        out[start:end] = dequant_chunk(c)
        if (start // chunk) % 8 == 0:
            out.flush()
            print(f"{end}/{N_ROWS} rows {time.time()-t0:.1f}s", flush=True)
    out.flush()
    print("wrote", OUT, out.shape, f"{time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
