#!/usr/bin/env python3
"""Write an Engram table file for llama.cpp (ENG1 format).

Usage:
  make_table.py <out.bin> <n_rows> [--scale 0.01] [--seed 1]
  make_table.py <out.bin> --from-zeros <n_rows>   # all-zero table (alpha test)

Rows are small random vectors (seeded) so alpha>0 measurably changes
output while alpha=0 must be bit-identical to stock. Real trained
vectors replace this later; the file format does not change.
"""
import argparse
import random
import struct
import sys

DIM = 6656  # Glimmer hidden size


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("n_rows", nargs="?", type=int, default=1024)
    ap.add_argument("--scale", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--from-zeros", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    data = []
    for _ in range(args.n_rows * DIM):
        data.append(0.0 if args.from_zeros else rng.gauss(0.0, args.scale))
    with open(args.out, "wb") as fh:
        fh.write(struct.pack("<4sII", b"ENG1", args.n_rows, DIM))
        fh.write(struct.pack(f"<{len(data)}f", *data))
    print(f"wrote {args.out}: {args.n_rows} rows x {DIM}, scale={args.scale}, zeros={args.from_zeros}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
