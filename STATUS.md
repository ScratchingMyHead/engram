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
  global `seq` watermark. No LLM calls in the hot path.
- Daily batch (`run_batch.sh`): self-contained, detached, fail-closed.
  Plan → validate → `prep_data` (engine up) → kill → dump → train →
  sanity-check → atomic swap → restart → watermark only on success.
  `ENGRAM_BATCH_FORCE=1` retrains the current fact set; otherwise it
  only acts on new trainable store engrams — which `prep_data.py`
  cannot ingest yet, so it currently exits 0 (engine untouched).
  Dry-run verified; full cycle untested (needs engine management).
- Metric-driven controller (`batch_plan.py`): overlaps, `pos_p5`,
  `pos_acc`, gate leaks and shuffled-active rate → epochs/LR/KL/gate
  weights + synthetic:real mix; tau always recalibrated.
- `test_offline.py` (18 checks, stdlib only) and README rewritten.

## Not yet built

- `prep_data.py` ingestion of real `engrams.jsonl` entries (today it
  trains only the built-in 13-fact set) — this is what makes the
  batch retrain on real memories instead of no-oping.
- Summarisation wiring: main-context summariser turning spool records
  into `store.py add` calls (never a sub-agent, never in the hot path).
- First live `run_batch.sh` cycle (needs a detached run while the
  engine is managed by the script, not by an agent session).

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
