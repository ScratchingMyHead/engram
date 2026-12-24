#!/usr/bin/env python3
"""Build an ENG2 trigger-gated readout table for one stored engram.

This is the interim readout path (no gradients through llama.cpp):
  - table rows are 6656-dim value vectors in Glimmer's final-norm space;
  - row 0 is all zeros (gate shut);
  - an engram's value vector is fitted directly against rows of Glimmer's
    frozen output.weight so that its answer tokens gain logit margin over
    the base model's next-token competitors;
  - trigger tokens from the engram's trigger_phrases map to that row.

The full fixed-size 1024-d W_key / W_val / gate adapter replaces this once
adapter training is wired to a gradient path. Usage:

    python3 build_readout.py --engram <id> --answer BANANA-47 \
        --weights 1.0,0.6,0.82,0.99 --out engram_table_readout.bin
"""
import argparse
import array
import json
import math
import random
import struct
import urllib.request
from pathlib import Path

import numpy as np

from q4k import DIM, TokEmbd
from store import load

HERE = Path(__file__).resolve().parent
OUT_RAW = HERE / "data" / "output.raw"
SERVER = "http://127.0.0.1:8086"


def tokenize(text: str) -> list[int]:
    req = urllib.request.Request(
        SERVER + "/tokenize", data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["tokens"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engram", required=True, help="engram id from engrams.jsonl")
    ap.add_argument("--answer", required=True, help="distinctive answer text to boost")
    ap.add_argument("--weights", default="1.0,0.6,0.82,0.99",
                    help="output-row weights for the answer's tokens")
    ap.add_argument("--suppress", default=".,:,\"",
                    help="single-char tokens to suppress (comma separated)")
    ap.add_argument("--sample", type=int, default=1000)
    ap.add_argument("--out", default=str(HERE / "engram_table_readout.bin"))
    args = ap.parse_args()

    entries = {e["id"]: e for e in load()}
    if args.engram not in entries:
        raise SystemExit(f"unknown engram {args.engram}")
    eng = entries[args.engram]
    if args.answer.rstrip(".") not in eng["text"]:
        raise SystemExit("answer not found in engram text")

    out = TokEmbd(OUT_RAW)
    ans_toks = tokenize(" " + args.answer.rstrip("."))
    weights = [float(x) for x in args.weights.split(",")]
    if len(weights) != len(ans_toks):
        raise SystemExit(f"got {len(ans_toks)} answer tokens {ans_toks}, need {len(weights)} weights")
    specials = [tokenize(c)[-1] for c in args.suppress.split(",") if c]
    if len(specials) != 3:
        specials = (specials + [38, 14, 26])[:3]

    rows = lambda ids: np.stack([np.array(out.row(t), dtype=np.float32) for t in ids])
    random.seed(1)
    samp = random.sample(range(out.n_rows), args.sample)
    mean = rows(samp).mean(axis=0)

    targets = list(weights) + [-0.2, -0.3, -0.3] + [0.0]
    cmat = np.vstack([rows(ans_toks + specials), mean[None, :]])
    v = cmat.T @ np.linalg.solve(cmat @ cmat.T, np.array(targets, dtype=np.float32))
    v = v / math.sqrt(float((v * v).mean()))
    scores = [float(np.dot(rows([t])[0], v)) for t in ans_toks + specials]
    out.close()

    trigs = sorted({t for p in eng["trigger_phrases"] for t in tokenize(p)})
    n_rows = 2
    with open(args.out, "wb") as fh:
        fh.write(b"ENG2" + struct.pack("<III", n_rows, DIM, len(trigs)))
        for t in trigs:
            fh.write(struct.pack("<II", t, 1))
        fh.write(array.array("f", [0.0] * DIM).tobytes())
        fh.write(v.astype(np.float32).tobytes())

    meta = {
        "engram": eng["id"], "text": eng["text"], "answer": args.answer,
        "answer_tokens": ans_toks, "weights": weights,
        "trigger_tokens": trigs, "triggers": eng["trigger_phrases"],
        "n_rows": n_rows, "dim": DIM, "vector_rms": 1.0,
        "scores": {str(t): s for t, s in zip(ans_toks + specials, scores)},
        "out": args.out,
    }
    Path(args.out + ".json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {args.out}: engram={eng['id']} rows={n_rows} triggers={len(trigs)}")
    print("scores:", {k: round(s, 1) for k, s in meta["scores"].items()})


if __name__ == "__main__":
    main()
