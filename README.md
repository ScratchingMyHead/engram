# engram — persistent memory for Glimmer

Engram memory for Muse Glimmer 1.5 30B INT4 (Q4_K) via a local llama.cpp
fork, inspired by the DeepSeek-V4.1 Layer-1 Engram graft. Engrams are
conversation snippets/summaries with **absolute timestamps**; relative-time
words (`yesterday`, `recently`, …) are computed only at training/query time,
never stored. Engram text ≤ 60 tokens (chars/4 estimate in `store.py`).

Current state and caveats: see `STATUS.md`. This README describes the
pipeline; `STATUS.md` is the honest snapshot of what works today.

## How it works

A custom engram table is injected at the model's **output hidden state**
(out-stage) by the forked llama.cpp. Each row is keyed by trigger tokens
(content phrases); a learned gate decides per token whether the row's
context-modulated value vector may shift the logits:

```
v_eff(h) = W_val @ (en * (1 + tanh(W_ctx @ rms_norm(h))))
delta    = alpha * gamma * g * v_eff,   g = sigmoid(z) * [sigmoid(z) >= tau]
```

Fixed architecture: `d_model=6656`, `d_engram=1024`. Current table format
is **ENG4** (context-modulated value). `alpha=0` disables the hook
bit-exactly. The launcher (`~/llama/run-glimmer30b.sh`) adds
`--no-cache-prompt` automatically when an engram table is active, because
the trigger latch scans only current ubatch tokens.

## Components

**Hot path (no LLM, no engine dependency)**

- `spool.py` — append-only, lossless spool of full exchanges
  (`spool/spool-YYYYMMDD.jsonl`, global monotonic `seq`). The hot path
  only appends raw turns; summarisation happens later, in the main
  context. CLI: `spool.py append --role user --text …`, `count`,
  `watermark`.

**Text store & query (reference gate, plain Python)**

- `store.py` — append-only engram store (`engrams.jsonl`). Enforces the
  60-token budget, absolute ISO timestamps only, rejects stored
  relative-time words. CLI: `add --kind fact --text … --phrases …`,
  `list`, `validate`.
- `keys.py` — relative-time labels and training-time keys
  (`content phrase × label`). Computed, never stored.
- `query.py` — lookup gate: candidates → score → inject top-1 only if it
  clears MIN_SCORE and beats the runner-up by MIN_MARGIN; wrong timeframe
  rejected; never blends vectors. `test_query.py` passes.

**Training pipeline (daily batch; engine cycled by `run_batch.sh`)**

- `prep_data.py` — builds tokenised prompts, teacher-forcing positions,
  trigger map and `data/adapter_data/{manifest.json,dump_input.txt}`.
  Needs the server on `:8086` (tokenize/detokenize). Currently trains
  the built-in 13-fact set; ingesting `engrams.jsonl` entries is pending.
- `dump_hidden` (+ `.cpp`) — frozen last-token hidden states for the
  manifest, via `llama_get_embeddings_ith`. Engine must be stopped.
- `train_adapter.py --context-mod` — PyTorch adapter trainer; exports
  ENG4 tables, calibrates `tau`, writes `adapter_metrics.json`.
- `batch_plan.py` — metric-driven run controller: reads the previous
  `adapter_metrics.json` + manifest and decides epochs/LR/KL/gate
  weights and the synthetic:real mix (trigger overlaps, `pos_p5`,
  `pos_acc`, gate leaks, shuffled-active rate). Tau is always
  recalibrated. Pure stdlib, unit-tested in `test_offline.py`.
- `run_batch.sh` — self-contained detached job: plan → validate →
  `prep_data` (engine up) → kill engine → dump → train → sanity-check →
  atomic table swap → restart → advance watermark only on success.
  Fail-closed: no pending work → engine untouched; any failure after
  the kill restarts with the previous table. `ENGRAM_BATCH_FORCE=1`
  retrains the current fact set with the planned hyperparameters.
  **Run it from your own console, never from an engine-managed
  session** — stopping the engine stops that session.
- `restart-glimmer.sh` — WSP-style self-detaching restart for the
  Glimmer server (kill → relaunch → health-check `/v1/models`).

**Legacy / experiments**

- `make_table.py`, `q4k.py`, `build_table.py`, `build_readout.py` —
  ENG1/ENG2 prototypes, superseded by the ENG4 adapter. `seed.py` —
  the first 7 engrams from the 2026-12-24 design conversation.

## Pipeline

```
# hot path (any time, engine-independent)
python3 spool.py append --role user --text "…" --exchange <id>

# summarisation: main context only, via store.py add (never a sub-agent)

# daily batch (detached, from your console)
./run_batch.sh --dry-run     # plan + validate, engine untouched
ENGRAM_BATCH_FORCE=1 ./run_batch.sh
```

## Tests

```
python3 test_query.py    # reference lookup gate
python3 test_offline.py  # spool + batch_plan, no engine/GPU/torch
python3 store.py         # store validation
```
