#!/bin/bash
# run_batch.sh — self-contained daily batch job. Detached by design:
# it stops the Glimmer engine itself, retrains, swaps the table, and
# restarts the engine. Run it from your own console (or via tmux) when
# you want a retrain cycle; it must NEVER be run from inside the engine
# session it manages — stopping the engine stops that session.
#
# Usage:
#   ./run_batch.sh              # full cycle if work is pending
#   ./run_batch.sh --dry-run    # plan + validate only, engine untouched
#   ./run_batch.sh --detach [--dry-run]   # launch detached (agent-safe):
#                                         # waits 20s, then runs, restarts
#                                         # the engine when done
#   ENGRAM_BATCH_FORCE=1 ./run_batch.sh   # retrain current fact set with
#                                         # the metric-driven plan anyway
#
# Safety invariants:
#   - Single-instance lock (state/batch.lock).
#   - No pending work (no new trainable engrams, no FORCE) -> exit 0
#     WITHOUT touching the engine.
#   - New store engrams that prep_data.py cannot ingest yet -> warn and
#     exit 0, watermark NOT advanced (retry once ingestion lands).
#   - Any failure after the engine is killed restarts the engine with
#     the PREVIOUS table. Watermark advances only after the new table
#     is live and the engine answers /v1/models.
# Env overrides: ENGRAM_PY, ENGRAM_GGUF, ENGRAM_TABLE, ENGRAM_ALPHA,
#                ENGRAM_STAGE, ENGRAM_LD_LIBRARY_PATH.
set -u
set -o pipefail

ENG_DIR="$(cd "$(dirname "$0")" && pwd)"
STATE="$ENG_DIR/state"
LOG="$STATE/batch.log"
LOCK="$STATE/batch.lock"
mkdir -p "$STATE"

PY="${ENGRAM_PY:-$HOME/venv/comfy-env/bin/python}"
GGUF="${ENGRAM_GGUF:-/home/rj/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
TABLE="${ENGRAM_TABLE:-$ENG_DIR/engram_table_eng4.bin}"
ALPHA="${ENGRAM_ALPHA:-1.0}"
STAGE="${ENGRAM_STAGE:-out}"
LD="${ENGRAM_LD_LIBRARY_PATH:-/home/rj/llama/lib:$HOME/venv/comfy-env/lib/python3.12/site-packages/nvidia/cu13/lib}"
DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1

# --detach: re-exec self detached (setsid + nohup), wait 20s so the
# launching session's reply completes, then run for real. Safe to call
# from an agent session: the engine will be stopped by the detached
# instance, but the instance survives and restarts the engine when done.
if [ "${1:-}" = "--detach" ] && [ "${ENGRAM_BATCH_DETACHED:-}" != "1" ]; then
    shift
    # stderr only: log() already appends via tee; redirecting stdout too
    # would duplicate every log line in the file.
    ENGRAM_BATCH_DETACHED=1 setsid nohup bash -c \
        'sleep 20; exec "$@"' _ "$0" "$@" 2>> "$LOG" &
    echo "batch detached (pid $!); it will start in ~20s and restart the engine when done. Watch $LOG"
    exit 0
fi

ts() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(ts)] $*" | tee -a "$LOG"; }
fail() { log "FAIL: $*"; exit 1; }

# Single-instance lock for the whole run.
exec 9>"$LOCK"
flock -n 9 || { log "another batch is already running — exiting"; exit 0; }

ENGINE_DOWN=0
PREV_TABLE=""
COMPLETED=0

restart_with() { # $1 = table path
    log "restarting engine with table $1 (alpha=$ALPHA stage=$STAGE)"
    # CRITICAL: close fd 9 (the locked batch.lock) before spawning the
    # engine, otherwise restart-glimmer.sh -> llama-server inherits the
    # flock and holds batch.lock forever, blocking every later batch run.
    ENGRAM_TABLE="$1" ENGRAM_ALPHA="$ALPHA" ENGRAM_STAGE="$STAGE" \
        "$ENG_DIR/restart-glimmer.sh" >/dev/null 2>&1 9>&- || true
    # restart-glimmer.sh self-detaches and returns immediately; poll health.
    local waited=0
    while [ $waited -lt 600 ]; do
        if curl -sf -m 3 http://127.0.0.1:8086/v1/models >/dev/null 2>&1; then
            log "engine UP with $1 after ~${waited}s"
            return 0
        fi
        sleep 5; waited=$((waited + 5))
    done
    log "engine did not come UP within 600s with $1"
    return 1
}

on_exit() {
    if [ "$COMPLETED" = "1" ]; then return; fi
    if [ "$ENGINE_DOWN" = "1" ] && [ -n "$PREV_TABLE" ]; then
        log "aborted with engine down — restoring previous table $PREV_TABLE"
        restart_with "$PREV_TABLE" || log "WARNING: restore restart failed — engine left down, check $LOG"
    fi
}
trap on_exit EXIT

log "=== batch start (dry_run=$DRY_RUN force=${ENGRAM_BATCH_FORCE:-0}) ==="

# --- Phase 0: what is pending? (pure Python, no engine, no GPU) ----------
# New trainable store entries since watermark? (fact/response with trigger
# phrases; spool records are raw, not yet engrams.)
NEW_ENTRIES=$("$PY" - "$ENG_DIR" <<'EOF' 2>>"$LOG"
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import spool, store
wm = spool.load_watermark()
lines = [l for l in Path(store.STORE).read_text().splitlines() if l.strip()] if store.STORE.exists() else []
trainable = 0
for line in lines[wm["store_offset"]:]:
    try:
        e = json.loads(line)
    except ValueError:
        continue
    if e.get("kind") in ("fact", "response") and e.get("trigger_phrases") and e.get("text", "").strip():
        trainable += 1
print(trainable)
EOF
) || fail "pending-entry check failed"
PENDING_SPOOL=$("$PY" -c "import sys; sys.path.insert(0, '$ENG_DIR'); import spool; print(spool.count_since(spool.load_watermark()['spool_seq']))" 2>>"$LOG") \
    || fail "pending-spool check failed"
log "new trainable store entries since watermark: $NEW_ENTRIES (spool pending: $PENDING_SPOOL)"

# Metric-driven plan from the previous run's metrics + this manifest.
PLAN_JSON=$("$PY" "$ENG_DIR/batch_plan.py" --pending "$PENDING_SPOOL" --new-facts "$NEW_ENTRIES" 2>>"$LOG") \
    || fail "batch_plan.py failed"
log "plan: $(echo "$PLAN_JSON" | "$PY" -c 'import json,sys; p=json.load(sys.stdin); print({k:p[k] for k in ("epochs","lr","kl_weight","gate_weight","contrast_weight","skip")})')"

if [ "$DRY_RUN" = "1" ]; then
    log "dry-run: would retrain if new trainable entries exist or ENGRAM_BATCH_FORCE=1"
    exit 0
fi

if [ "$NEW_ENTRIES" = "0" ] && [ "${ENGRAM_BATCH_FORCE:-0}" != "1" ]; then
    log "nothing to do — engine untouched"
    exit 0
fi

# --- Phase A: engine still up — prep_data.py needs /tokenize --------------
log "phase A: prep_data.py (engine up)"
"$PY" "$ENG_DIR/prep_data.py" >>"$LOG" 2>&1 || fail "prep_data.py failed (engine untouched)"

# --- Phase B: engine down — dump hidden states, train, swap ---------------
PREV_TABLE="$TABLE"
[ -f "$TABLE" ] && cp -f "$TABLE" "$STATE/engram_table_eng4.prev.bin" && log "backed up previous table to $STATE/engram_table_eng4.prev.bin"

log "phase B: killing engine (pid before: $(pgrep -f "llama/bin/llama-server -m /home/rj/models/Muse-Glimmer" | tr '\n' ','))"
"$ENG_DIR/restart-glimmer.sh" --kill-only >>"$LOG" 2>&1 || true
waited=0
while ss -ltn 2>/dev/null | grep -q ':8086 ' && [ $waited -lt 90 ]; do sleep 1; waited=$((waited+1)); done
if ss -ltn 2>/dev/null | grep -q ':8086 '; then
    log "WARNING: port 8086 still listening after kill wait"
else
    log "port 8086 free after ~${waited}s"
fi
ENGINE_DOWN=1
log "engine down after ~${waited}s"

log "phase B: incremental hidden-state dump (cache by token-prefix hash)"
CACHE_DIR="$ENG_DIR/data/adapter_data/hidden/cache"
mkdir -p "$CACHE_DIR" "$ENG_DIR/data/adapter_data/hidden"
REDUCE="$ENG_DIR/data/adapter_data/dump_input.reduce.txt"
: > "$REDUCE"
SKIPPED=0; TODO=0
while IFS='|' read -r fname toks; do
    [ -z "$fname" ] && continue
    h=$(printf '%s' "$toks" | sha256sum | cut -d' ' -f1)
    cached="$CACHE_DIR/$h.bin"
    if [ -f "$cached" ]; then
        cp -f "$cached" "$ENG_DIR/data/adapter_data/hidden/$fname"
        SKIPPED=$((SKIPPED+1))
    else
        echo "$fname|$toks" >> "$REDUCE"
        TODO=$((TODO+1))
    fi
done < "$ENG_DIR/data/adapter_data/dump_input.txt"
log "hidden cache: $SKIPPED reused, $TODO to dump"
if [ "$TODO" -gt 0 ]; then
    LD_LIBRARY_PATH="$LD" "$ENG_DIR/dump_hidden" "$GGUF" "$ENG_DIR/data/adapter_data/hidden" \
        < "$REDUCE" >>"$LOG" 2>&1 \
        || fail "dump_hidden failed"
    # cache newly dumped states for the next cycle
    while IFS='|' read -r fname toks; do
        [ -z "$fname" ] && continue
        h=$(printf '%s' "$toks" | sha256sum | cut -d' ' -f1)
        cp -f "$ENG_DIR/data/adapter_data/hidden/$fname" "$CACHE_DIR/$h.bin"
    done < "$REDUCE"
fi
NDUMPED=$(ls "$ENG_DIR/data/adapter_data/hidden/h_"*.bin 2>/dev/null | wc -l)
log "dumped $TODO new hidden states ($SKIPPED reused); $NDUMPED total on disk"
[ "$NDUMPED" -gt 0 ] || fail "no hidden states on disk"
rm -f "$REDUCE"

log "phase B: training adapter (plan hyperparams)"
"$PY" "$ENG_DIR/train_adapter.py" --context-mod \
    --epochs "$("$PY" -c "import json,sys; print(json.loads(sys.argv[1])['epochs'])" "$PLAN_JSON")" \
    --lr "$("$PY" -c "import json,sys; print(json.loads(sys.argv[1])['lr'])" "$PLAN_JSON")" \
    --kl-weight "$("$PY" -c "import json,sys; print(json.loads(sys.argv[1])['kl_weight'])" "$PLAN_JSON")" \
    --gate-weight "$("$PY" -c "import json,sys; print(json.loads(sys.argv[1])['gate_weight'])" "$PLAN_JSON")" \
    --contrast-weight "$("$PY" -c "import json,sys; print(json.loads(sys.argv[1])['contrast_weight'])" "$PLAN_JSON")" \
    --out "$STATE/engram_table_eng4.new.bin" \
    --metrics-out "$STATE/adapter_metrics.new.json" \
    --checkpoint "$STATE/adapter_checkpoint.new.pt" >>"$LOG" 2>&1 \
    || fail "train_adapter.py failed"

log "phase B: sanity-checking new table"
"$PY" - "$STATE/engram_table_eng4.new.bin" "$STATE/adapter_metrics.new.json" <<'EOF' || fail "new table failed sanity check"
import json, struct, sys
blob = open(sys.argv[1], "rb").read(4)
assert blob == b"ENG4", f"bad magic {blob!r}"
m = json.load(open(sys.argv[2]))
assert m["pos_acc_soft"] >= 0.999, f"pos_acc_soft={m['pos_acc_soft']}"
assert m["shuffled_wrong_active_rate"] <= 0.01, f"shuffled_active={m['shuffled_wrong_active_rate']}"
print(f"sanity OK: pos_acc={m['pos_acc_soft']} shuffled_active={m['shuffled_wrong_active_rate']} tau={m['tau']}")
EOF

log "phase B: atomic swap"
mv -f "$STATE/engram_table_eng4.new.bin" "$TABLE"
cp -f "$STATE/adapter_metrics.new.json" "$ENG_DIR/adapter_metrics.json" 2>/dev/null || true

restart_with "$TABLE" || fail "engine did not come up with new table"

log "advancing watermark"
"$PY" - "$ENG_DIR" <<'EOF' || fail "watermark advance failed"
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import spool, store
recs = spool.read_since(0)
spool.save_watermark(max((r["seq"] for r in recs), default=0),
                     len(store.load()))
print("watermark advanced")
EOF

COMPLETED=1
log "=== batch complete ==="
