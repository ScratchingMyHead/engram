# engram — persistent memory for Glimmer

Design plan: `/home/rj/.opencode/plan/engram-memory.md`.

## Components

- `store.py` — append-only engram text store (`engrams.jsonl`). Enforces the
  60-token budget, absolute ISO timestamps only, rejects stored relative-time
  words. `python3 store.py` validates.
- `keys.py` — relative-time labels (`today`, `yesterday`, `recently`,
  `this week`, `last week`, `this month`, `last month`, `this year`) and
  training-time keys (`content phrase × label`). Computed, never stored.
- `query.py` — reference lookup gate: candidates -> score -> inject top-1
  only if it clears MIN_SCORE and beats runner-up by MIN_MARGIN; wrong
  timeframe rejected; never blends vectors. `test_query.py` passes.
- `store.py` CLI — `python3 store.py add --kind fact --text ... --phrases ...`
  so the main-context summariser can write engrams directly; `list`,
  `validate`.
- `seed.py` — the first 7 engrams (2026-12-24 design conversation),
  summarised in the main context (never a sub-agent — context reload is slow).
- `make_table.py` — writes `ENG1` test tables for llama.cpp:
  magic `ENG1`, u32 n_rows, u32 dim=6656, FP32 rows.
- `q4k.py` — disk-only Q4_K row dequantizer for the dumped
  `data/tok_embd.raw` and `data/output.raw` (no GGUF loaded into RAM).
- `build_table.py` — distributional ENG1 table from token-embedding means
  (experiment; superseded by `build_readout.py` for live recall).
- `build_readout.py` — builds `ENG2` trigger-gated readout table for a
  stored engram by fitting a value vector against Glimmer's frozen
  `output.weight` rows (see below).
- `restart-glimmer.sh` — WSP-style self-detaching restart for
  `/home/rj/llama/run-glimmer30b.sh`; logs in `state/`; passes
  `ENGRAM_TABLE`, `ENGRAM_ALPHA`, `ENGRAM_STAGE` through.

## llama.cpp hook (v1 / ENG2)

Patched files in `/home/rj/llama.cpp`:
- `src/llama-graph.h` / `src/llama-graph.cpp` — `llm_graph_input_engram`
- `src/models/models.h` / `src/models/muse-glimmer.cpp`

Two injection modes, both off when `ENGRAM_ALPHA=0` or no table (branch
skipped entirely — bit-exact vs stock):

- **in** (default, `ENG1`): at layer 0 after input embedding norm,
  `residual += alpha * table[hash(token_id) % n_rows]`.
- **out** (`ENG2`, `ENGRAM_STAGE=out`): after the final norm, before the
  LM head, `residual += alpha * table[row]`.

`ENG2` format: magic `ENG2`, u32 n_rows, u32 dim, u32 n_triggers, then
`n_triggers` pairs `(token_id u32, row u32)`, then FP32 row-major rows.
Triggers are matched against tokens in the running context; a small
context-wide latch resets at position 0 and broadcasts the matched row for
the rest of that sequence (v1 limitation: single-sequence latch, not yet
per-slot). Row 0 is zeros so untriggered prompts inject nothing.

Driven by environment of the server process:
- `ENGRAM_TABLE=/path/table.bin`
- `ENGRAM_ALPHA=0.0` (default)
- `ENGRAM_STAGE=in|out` (default `in`)

**When rebuilding, copy both the binary and the shared libraries** to
`/home/rj/llama/`; `run-glimmer30b.sh` puts `/home/rj/llama/lib` first in
`LD_LIBRARY_PATH`:

    cmake --build ~/llama.cpp/build --target llama-server -j"$(nproc)"
    # after stopping the server:
    cp ~/llama.cpp/build/bin/llama-server ~/llama/bin/
    cp ~/llama.cpp/build/bin/libllama.so.1.2.0 ~/llama/lib/
    # libllama-common / libllama-server-impl / libmtmd / libggml* if changed

Verified 2026-12-24 with `--scale 100 --alpha 10` on 16 rows: output changes
to gibberish; same table with `alpha=0` restores the baseline exactly
(`' Paris. The capital of France is Paris'`).

### Live readout demo (BANANA-47 engram)

Engram `c5137b80a5e4` ("The secret codeword for the lab is BANANA-47.")
was added via `store.py add` and turned into a table with:

    python3 build_readout.py --engram c5137b80a5e4 --answer BANANA-47 \
        --out engram_table_readout.bin

The script solves for a 6656-dim vector whose dot products with Glimmer's
`output.weight` rows favour the answer tokens (` BAN`, `ANA`, `-`, `47`)
over punctuation/base tokens, places it in row 1, and maps the trigger
tokens (`secret codeword`, `lab codeword`) to row 1. Current live server:

    ENGRAM_TABLE=~/su/engram/engram_table_readout.bin \
    ENGRAM_ALPHA=0.4 ENGRAM_STAGE=out restart-glimmer.sh

Results on `"The secret codeword for the lab is"`:
- `alpha=0` (baseline): `': "The quick brown fox jumps over the lazy dog"'`
- `alpha=0.4` (readout): `' BANANA-47-47-47-47-47'` (the repeated 47 is the
  position-independent vector still favouring 47 at later steps)
- unrelated prompt `"The capital of France is"`: `' Paris. The capital of
  France is Paris'` (trigger absent, row 0 zeros, unchanged)

This confirms the hook path and trigger gating work end-to-end with the
real model. It is an interim hand-fitted readout, not the learned adapter.

`restart-glimmer.sh` kills both the server and the `run-glimmer30b.sh`
wrapper (the wrapper restarts the server on any non-zero exit). The
`gpu-sleep` EXIT trap was removed from `run-glimmer30b.sh`.

## Not done yet

- Fixed-size **d_engram = 1024** adapter architecture (`W_key` 6656x1024,
  `W_val` 1024x6656, `norm_e`, fail-closed gate; ~27 MB BF16) is chosen,
  but training it needs gradients through frozen Glimmer. Next stage: add
  a PyTorch trainer / gradient path and train the adapter with CE + base
  KL + shuffled-hash negatives. Then table rows are 1024-d, adding an
  engram adds a row, and the hand-fitted readout vector is replaced.
- Key is still single-token triggers in v1; planned key is content
  phrase × relative-time label computed at training/query time, with
  top-1 margin gate and per-slot latch.
- Capture plugin (OpenCode idle event), `storeEngram` tool, retrain pipeline.
