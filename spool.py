#!/usr/bin/env python3
"""Hot-path spool: append-only, lossless record of full exchanges.

The hot path does NOT summarise. It only appends raw turns here, in
microseconds, with no LLM calls and no engine dependency. Summarisation
runs later in the main context; training runs in the daily batch
(see run_batch.sh).

Layout: spool/spool-YYYYMMDD.jsonl, one JSON object per line:

    {"seq": 1, "timestamp": "2026-12-24T16:30:00+00:00", "session": "...",
     "exchange_id": "...", "role": "user"|"assistant", "text": "<verbatim>",
     "source": "..."}

`seq` is a global, monotonically increasing integer across day files, so
the batch watermark is a single number: everything with seq > watermark
is unprocessed. Appends are serialised with an flock on a sidecar lock
file, so concurrent writers cannot interleave lines.
"""
import argparse
import fcntl
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPOOL_DIR = HERE / "spool"
LOCK_FILE = SPOOL_DIR / ".lock"
ROLES = ("user", "assistant")


def append_turn(role: str, text: str, exchange_id: str | None = None,
                session: str | None = None, timestamp: str | None = None,
                source: str = "hot-path", spool_dir: Path | None = None) -> dict:
    """Append one raw turn verbatim. No summarisation, no truncation."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    if not text or not text.strip():
        raise ValueError("empty turn")
    ts = datetime.fromisoformat(timestamp) if timestamp else datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    d = spool_dir or SPOOL_DIR
    d.mkdir(parents=True, exist_ok=True)
    lock_path = (d / ".lock") if spool_dir else LOCK_FILE
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        eid = exchange_id or uuid.uuid4().hex[:12]
        # Dedupe on (role, exchange_id): plugin instances can double-deliver
        # the same event (e.g. one instance per loaded location). First
        # write wins; a re-delivery returns the existing record unchanged.
        existing = _find_existing(d, role, eid)
        if existing is not None:
            fcntl.flock(lock, fcntl.LOCK_UN)
            return existing
        rec = {
            "seq": _next_seq_for(d),
            "timestamp": ts.astimezone(timezone.utc).isoformat(),
            "session": session or "",
            "exchange_id": eid,
            "role": role,
            "text": text,  # verbatim, never summarised or truncated
            "source": source,
        }
        with (d / f"spool-{ts.strftime('%Y%m%d')}.jsonl").open("a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
        fcntl.flock(lock, fcntl.LOCK_UN)
    return rec


def _find_existing(d: Path, role: str, exchange_id: str) -> dict | None:
    """Existing record with this (role, exchange_id), under the caller lock."""
    for path in sorted(d.glob("spool-*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("role") == role and rec.get("exchange_id") == exchange_id:
                return rec
    return None


def _next_seq_for(d: Path) -> int:
    """Next global seq, computed under the caller's lock."""
    best = 0
    for path in sorted(d.glob("spool-*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    best = max(best, int(json.loads(line)["seq"]))
                except (ValueError, KeyError):
                    continue
    return best + 1


def read_since(after_seq: int = 0, spool_dir: Path | None = None) -> list[dict]:
    """All records with seq > after_seq, in seq order."""
    d = spool_dir or SPOOL_DIR
    if not d.exists():
        return []
    out = []
    for path in sorted(d.glob("spool-*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if int(rec["seq"]) > after_seq:
                out.append(rec)
    out.sort(key=lambda r: int(r["seq"]))
    return out


def count_since(after_seq: int = 0, spool_dir: Path | None = None) -> int:
    return len(read_since(after_seq, spool_dir))


def watermark_path(state_dir: Path | None = None) -> Path:
    return (state_dir or (HERE / "state")) / "watermark.json"


def load_watermark(state_dir: Path | None = None) -> dict:
    p = watermark_path(state_dir)
    if not p.exists():
        return {"spool_seq": 0, "store_offset": 0}
    data = json.loads(p.read_text())
    return {"spool_seq": int(data.get("spool_seq", 0)),
            "store_offset": int(data.get("store_offset", 0))}


def save_watermark(spool_seq: int, store_offset: int, state_dir: Path | None = None) -> None:
    p = watermark_path(state_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(
        {"spool_seq": spool_seq, "store_offset": store_offset}, indent=2))
    tmp.replace(p)  # atomic rename: never leave a half-written watermark


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Engram hot-path spool (append-only)")
    sub = ap.add_subparsers(dest="cmd")
    a = sub.add_parser("append", help="append one raw turn")
    a.add_argument("--role", required=True, choices=list(ROLES))
    a.add_argument("--text", required=True)
    a.add_argument("--exchange", default=None)
    a.add_argument("--session", default=None)
    a.add_argument("--timestamp", default=None)
    a.add_argument("--source", default="hot-path")
    sub.add_parser("count", help="print number of unprocessed records")
    sub.add_parser("watermark", help="print current watermark")
    args = ap.parse_args()
    if args.cmd == "append":
        rec = append_turn(args.role, args.text, exchange_id=args.exchange,
                          session=args.session, timestamp=args.timestamp,
                          source=args.source)
        print(rec["seq"], rec["role"], repr(rec["text"][:60]))
    elif args.cmd == "count":
        print(count_since(load_watermark()["spool_seq"]))
    elif args.cmd == "watermark":
        print(json.dumps(load_watermark(), indent=2))
    else:
        ap.print_help()
        sys.exit(2)
