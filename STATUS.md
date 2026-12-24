# Status — 2026-12-24

Personal Engram memory for Muse Glimmer 1.5 30B INT4 (Q4_K) via llama.cpp,
inspired by the DeepSeek-V4.1 Layer-1 Engram graft. Engrams are
conversation snippets/summaries with absolute timestamps; relative-time
words are computed only at training/query time, never stored in text.
Engram text ≤ 60 tokens (chars/4 estimate in `store.py`).

## What works

- **llama.cpp fork support** (`patches/llama.cpp-engram.patch`): custom
  Engram table loader + graph hook for the Muse-Glimmer model. Formats
  ENG1–ENG4; current is **ENG4 (context-modulated value)**:
  `v_eff(h) = W_val @ (en * (1 + tanh(W_ctx @ rms_norm(h))))`, gate
  `sigmoid(z) * [sigmoid(z) >= tau]`, `delta = alpha * gamma * g * v_eff`
  injected after the final norm (out-stage). Fixed `d_model=6656`,
  `d_engram=1024`.
- **Adapter training** (`train_adapter.py --context-mod`): 120 epochs,
  lr 2e-3, KL weight 0.12 on 3340 examples (13 facts, trigger phrases,
  positives + post-answer/continuation negatives + guard states). Final:
  `pos_acc=1.000`, `pos_active=1.000`, `hard_neg_active=0.0`,
  `nonpos_active=0.0`, `shuffled_wrong_active=0.0`, `tau=0.5`,
  `gamma=0.364`. See `adapter_metrics.json`.
- **Verified live** with default speculative decoding and
  `--no-cache-prompt` (launcher adds it when an engram table is active):
  all trigger prompts produce the full stored answer
  (BANANA-47, LEMON-82, COPPER-19, MAPLE-27-ORCHID-9, …); unrelated
  prompts unchanged; shuffled-table lookup is bit-identical to
  `alpha=0` baseline (19/19, with `cache_prompt:false`).
- **Text store / query**: `store.py`, `keys.py`, `query.py`,
  `test_query.py` (passes). `prep_data.py` builds trigger maps and
  manifests; `dump_hidden` dumps frozen last-token hidden states.

## Caveats / known issues

- The model can echo the trigger phrase after an answer, reopening the
  gate; gate closes on trained post-answer suffixes and frozen-base
  continuations, but not on arbitrary self-generated loops. No
  per-request "already answered" suppression yet.
- `cache_prompt` on `/completion` can change results between requests;
  always compare with `cache_prompt:false` (or the launcher's
  `--no-cache-prompt`).
- Everything is synthetic toy facts. No real memory ingestion yet.

## Built since (offline, engine-independent)

- Hot-path spool writer (`spool.py`): append-only, lossless, flocked,
  global `seq` watermark, dedupe on `(role, exchange_id)`. No LLM
  calls in the hot path.
- Daily batch (`run_batch.sh`): self-contained, detached
  (`--detach`), fail-closed. Plan → validate → `prep_data` (engine
  up) → kill → dump → train → sanity-check → atomic swap → restart
  → watermark only on success. `ENGRAM_BATCH_FORCE=1` retrains the
  current fact set; otherwise it only acts on new trainable store
  engrams. Dry-run and detach verified.
- Metric-driven controller (`batch_plan.py`): overlaps, `pos_p5`,
  `pos_acc`, gate leaks and shuffled-active rate → epochs/LR/KL/gate
  weights + synthetic:real mix; tau always recalibrated.
- `test_offline.py` (stdlib only) and README rewritten.
- **Summarisation skill** (`~/.config/opencode/skill/engram-summarise`)
  + `summarise.py` helper: main-context only, idempotent by
  `exchange_id`, engine-independent.
- **`prep_data.py` ingests real `engrams.jsonl` entries** (fact/response
  with trigger phrases): generated prompts, claimed-token filtering,
  hard negatives. Verified live: 8 seed engrams → 7 ingested (1
  skipped, all phrases hit earlier facts' tokens), 20 facts, 16,758
  examples, 0 trigger overlaps.

## Not yet built

- First live `run_batch.sh` cycle on the ingested set (needs a
  detached run while the engine is managed by the script, not by an
  agent session).
- Live verification that long real answers (35–54 tokens) train
  correctly — the previous set was 4–5 token codewords.

## Pipeline (rough)

```
python3 prep_data.py            # needs server on :8086; writes manifest + dump_input
./restart-glimmer.sh --kill-only
LD_LIBRARY_PATH=... ./dump_hidden <gguf> data/adapter_data/hidden < data/adapter_data/dump_input.txt
~/venv/comfy-env/bin/python train_adapter.py --context-mod --epochs 120 --lr 2e-3 --kl-weight 0.12 \
    --out engram_table_eng4.bin --metrics-out adapter_metrics.json --checkpoint data/adapter_checkpoint.pt
ENGRAM_TABLE=$PWD/engram_table_eng4.bin ENGRAM_ALPHA=1.0 ENGRAM_STAGE=out ./restart-glimmer.sh
```

`data/*.npy`, `data/*.raw`, hidden states, checkpoints and runtime logs
are gitignored (regenerable). The llama.cpp patch applies to the local
fork at `~/llama.cpp`; the launcher is `~/llama/run-glimmer30b.sh`.
