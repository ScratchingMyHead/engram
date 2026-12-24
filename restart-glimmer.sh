#!/bin/bash
# restart-glimmer.sh — kill the Glimmer llama-server and relaunch it via
# /home/rj/llama/run-glimmer30b.sh, following ~/su/wsp/restart-model.sh:
# self-detaches (setsid + nohup) so it survives the model process dying,
# TERM-then-KILL, waits for the port and VRAM to free, health-checks
# /v1/models, and logs phases to state/restart-status.txt.
#
# Usage:
#   ./restart-glimmer.sh            # kill + relaunch
#   ./restart-glimmer.sh --dry-run  # show what would be killed, kill nothing
#   ./restart-glimmer.sh --kill-only
# Env: ENGRAM_TABLE / ENGRAM_ALPHA are passed through to the launch script
#      (set them in the environment of this script, or export before calling).
set -u

STATE=/home/rj/su/engram/state
LOG=$STATE/restart.log
STATUS=$STATE/restart-status.txt
LAUNCH=/home/rj/llama/run-glimmer30b.sh
# Kill both the server and its run-glimmer30b.sh wrapper (the wrapper's
# restart loop relaunches the server on any non-zero exit).
SERVER_PATTERN="llama/bin/llama-server -m /home/rj/models/Muse-Glimmer"
WRAPPER_PATTERN="run-glimmer30b\.sh"
PORT=8086
MAX_STARTUP_WAIT=600

ts() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(ts)] $*" >> "$LOG"; }
status() { echo "$(ts) | $1 | $2" >> "$STATUS"; log "PHASE $1: $2"; }
mkdir -p "$STATE"

if [ "${ENGRAM_RESTART_DETACHED:-}" != "1" ]; then
    log "detaching and re-executing (ENGRAM_TABLE=${ENGRAM_TABLE:-} ENGRAM_ALPHA=${ENGRAM_ALPHA:-})"
    ENGRAM_RESTART_DETACHED=1 setsid nohup env ENGRAM_TABLE="${ENGRAM_TABLE:-}" ENGRAM_ALPHA="${ENGRAM_ALPHA:-}" ENGRAM_STAGE="${ENGRAM_STAGE:-}" \
        "$0" "$@" >> "$LOG" 2>&1 &
    exit 0
fi

DRY_RUN=0; KILL_ONLY=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1
[ "${1:-}" = "--kill-only" ] && KILL_ONLY=1
status START "restart requested (dry_run=$DRY_RUN kill_only=$KILL_ONLY)"

SERVER_PIDS=$(pgrep -f "$SERVER_PATTERN" 2>/dev/null || true)
if [ -z "$SERVER_PIDS" ]; then
    status FIND "no running server found (pattern: $SERVER_PATTERN)"
else
    status FIND "server pids: $(echo $SERVER_PIDS | tr '\n' ' ')"
fi

if [ "$DRY_RUN" = "1" ]; then
    for pid in $SERVER_PIDS; do ps -o pid,ppid,pgid,etime,cmd -p "$pid" 2>/dev/null; done
    status DRYRUN "done, nothing killed"; exit 0
fi

if [ -n "$SERVER_PIDS" ] || [ -n "$(pgrep -f "$WRAPPER_PATTERN" 2>/dev/null || true)" ]; then
    # TERM the whole process group (server + wrapper), then the wrapper itself.
    PGIDS=$(for pid in $SERVER_PIDS $(pgrep -f "$WRAPPER_PATTERN" 2>/dev/null); do ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' '; done | sort -u)
    log "sending TERM to pgids: $PGIDS"
    for pgid in $PGIDS; do kill -TERM "-$pgid" 2>/dev/null; done
    waited=0
    while [ $waited -lt 30 ]; do
        [ -z "$(pgrep -f "$SERVER_PATTERN" 2>/dev/null)" ] && [ -z "$(pgrep -f "$WRAPPER_PATTERN" 2>/dev/null)" ] && ! ss -ltn 2>/dev/null | grep -q ":$PORT " && break
        sleep 0.5; waited=$((waited+1))
    done
    STILL="$(pgrep -f "$SERVER_PATTERN" 2>/dev/null || true) $(pgrep -f "$WRAPPER_PATTERN" 2>/dev/null || true)"
    [ -n "$STILL" ] && { log "KILLing stragglers: $STILL"; kill -KILL $STILL 2>/dev/null; sleep 2; }
    waited=0
    while ss -ltn 2>/dev/null | grep -q ":$PORT " && [ $waited -lt 60 ]; do sleep 0.5; waited=$((waited+1)); done
    status KILLED "server terminated, port $PORT free"
else
    status KILLED "no server was running"
fi

[ "$KILL_ONLY" = "1" ] && { status DONE "--kill-only"; exit 0; }

if command -v nvidia-smi >/dev/null 2>&1; then
    waited=0
    while [ $waited -lt 60 ]; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
        [ -z "$used" ] && break; [ "$used" -lt 2048 ] && break
        sleep 1; waited=$((waited+1))
    done
    status GPU "vram used=${used:-?}MiB after ~${waited}s"
fi

[ -x "$LAUNCH" ] || { status FAIL "launch script missing/not executable: $LAUNCH"; exit 1; }
START_EPOCH=$(date +%s)
# run-glimmer30b.sh loops internally on non-zero exits; run it detached.
setsid nohup env ENGRAM_TABLE="${ENGRAM_TABLE:-}" ENGRAM_ALPHA="${ENGRAM_ALPHA:-}" ENGRAM_STAGE="${ENGRAM_STAGE:-}" \
    "$LAUNCH" >> "$LOG" 2>&1 &
status LAUNCHED "$LAUNCH (ENGRAM_TABLE=${ENGRAM_TABLE:-} ENGRAM_ALPHA=${ENGRAM_ALPHA:-})"

UP=0
while [ $(( $(date +%s) - START_EPOCH )) -lt $MAX_STARTUP_WAIT ]; do
    if curl -s -m 3 -o /dev/null "http://127.0.0.1:$PORT/v1/models" 2>/dev/null; then UP=1; break; fi
    sleep 5
done
if [ "$UP" = "1" ]; then
    status UP "model serving on port $PORT after $(( $(date +%s) - START_EPOCH ))s"
else
    status FAIL "model did not come up within ${MAX_STARTUP_WAIT}s — check $LOG"
    exit 1
fi
