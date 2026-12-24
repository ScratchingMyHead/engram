#!/usr/bin/env python3
"""Train an engram table from the store and write it for llama.cpp.

v1 training (no gradients available in llama.cpp):
  - value vector of an engram = mean of Glimmer's own token embeddings of
    the engram's words (distributional representation of the memory),
    RMS-normalised to TARGET_RMS.
  - every token of the engram's trigger phrases is looked up by the
    llama hook as row = token_id % N_ROWS (libstdc++ std::hash<uint64_t>
    is the identity), so those rows get the value vector.
  - rows not claimed by any trigger token are zero (no injection).

The table is retrained from scratch on every invocation; adding one
engram changes only the rows of its trigger tokens plus any hash
collisions with other engrams.
"""
import json
import math
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from q4k import DIM, TokEmbd
from store import load

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TOK_EMBD = DATA / "tok_embd.raw"
TABLE = HERE / "engram_table.bin"
META = HERE / "engram_table.json"
N_ROWS = 4096
TARGET_RMS = 0.6   # residual-stream scale; calibrated by alpha on top
SERVER = "http://127.0.0.1:8086"


def tokenize(text: str) -> list[int]:
    req = urllib.request.Request(
        SERVER + "/tokenize", data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["tokens"]


def norm(vec: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vec) / len(vec))


def value_vector(text: str, emb: TokEmbd) -> list[float]:
    toks = tokenize(text)
    acc = [0.0] * DIM
    n = 0
    for t in toks:
        v = emb.row(t)
        for i in range(DIM):
            acc[i] += v[i]
        n += 1
    if n == 0:
        raise ValueError(f"empty tokenization for {text!r}")
    acc = [x / n for x in acc]
    rms = norm(acc)
    if rms == 0:
        return acc
    k = TARGET_RMS / rms
    return [x * k for x in acc]


def train() -> dict:
    if not TOK_EMBD.exists():
        raise SystemExit(f"missing {TOK_EMBD}; run gguf_inspect --dump-tensor token_embd.weight first")
    emb = TokEmbd(TOK_EMBD)
    rows = [[0.0] * DIM for _ in range(N_ROWS)]
    claimed = {}   # row -> list of (engram_id, token_id, phrase)
    entries = load()
    for e in entries:
        vec = value_vector(e["text"], emb)
        for phrase in e.get("trigger_phrases", []):
            for tok in tokenize(phrase):
                r = tok % N_ROWS
                if rows[r] == [0.0] * DIM:
                    rows[r] = vec
                else:
                    # collision: accumulate (average later) so no memory is lost
                    rows[r] = [a + b for a, b in zip(rows[r], vec)]
                claimed.setdefault(r, []).append({"engram": e["id"], "token": tok, "phrase": phrase})
    # renormalise accumulated rows
    for r, lst in claimed.items():
        if len(lst) > 1:
            rms = norm(rows[r])
            if rms:
                k = TARGET_RMS / rms
                rows[r] = [x * k for x in rows[r]]
    emb.close()

    with open(TABLE, "wb") as fh:
        fh.write(b"ENG1")
        fh.write(__import__("struct").pack("<II", N_ROWS, DIM))
        import array
        for r in rows:
            fh.write(array.array("f", r).tobytes())

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_rows": N_ROWS, "dim": DIM,
        "target_rms": TARGET_RMS,
        "engrams": [e["id"] for e in entries],
        "claimed_rows": {str(k): v for k, v in claimed.items()},
        "n_claimed": len(claimed),
        "collisions": sum(1 for v in claimed.values() if len(v) > 1),
    }
    META.write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    m = train()
    print(f"trained table: {m['n_rows']} rows x {m['dim']}, "
          f"{len(m['engrams'])} engrams, {m['n_claimed']} rows claimed, "
          f"{m['collisions']} collisions -> {TABLE} ({TABLE.stat().st_size/1e6:.1f} MB)")
