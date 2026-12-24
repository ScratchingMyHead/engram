#!/usr/bin/env python3
"""Engram text store (source of truth). Vectors live elsewhere (see README).

Append-only JSONL at engrams.jsonl. Relative-time words are NEVER stored;
they are computed at training/lookup time from `timestamp` (see keys.py).
"""
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
STORE = HERE / "engrams.jsonl"
MAX_TOKENS = 60


def est_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token). Conservative enough for a
    60-token budget; the adapter training step can recount exactly."""
    return max(1, -(-len(text) // 4))


def add(kind: str, text: str, exchange_id: str | None = None,
        trigger_phrases: list[str] | None = None,
        timestamp: str | None = None, source: str = "") -> dict:
    if kind not in ("query", "response", "fact"):
        raise ValueError(f"kind must be query|response|fact, got {kind!r}")
    text = text.strip()
    if not text:
        raise ValueError("empty engram text")
    if est_tokens(text) > MAX_TOKENS:
        raise ValueError(
            f"engram is {est_tokens(text)} tokens (est), over {MAX_TOKENS} — summarise first")
    entry = {
        "id": uuid.uuid4().hex[:12],
        "exchange_id": exchange_id or uuid.uuid4().hex[:12],
        "kind": kind,
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "text": text,
        "trigger_phrases": [p.strip().lower() for p in (trigger_phrases or []) if p.strip()],
        "source": source,
        "vectors": [],  # filled by adapter training, not by the store
    }
    with STORE.open("a") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def load() -> list[dict]:
    if not STORE.exists():
        return []
    return [json.loads(line) for line in STORE.read_text().splitlines() if line.strip()]


def validate() -> list[str]:
    problems = []
    seen = set()
    for e in load():
        if e["id"] in seen:
            problems.append(f"duplicate id {e['id']}")
        seen.add(e["id"])
        if est_tokens(e["text"]) > MAX_TOKENS:
            problems.append(f"{e['id']}: over token budget")
        try:
            datetime.fromisoformat(e["timestamp"])
        except ValueError:
            problems.append(f"{e['id']}: bad timestamp {e['timestamp']!r}")
        if re.search(r"\b(yesterday|today|recently|last week|this week|last month)\b",
                     e["text"], re.I):
            problems.append(f"{e['id']}: relative-time word stored in text")
    return problems


if __name__ == "__main__":
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="Engram store (source of truth)")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list")
    sub.add_parser("validate")
    a = sub.add_parser("add", help="add an engram summarised in the main context")
    a.add_argument("--kind", required=True, choices=["query", "response", "fact"])
    a.add_argument("--text", required=True, help="<=60 tokens; verbatim or summary")
    a.add_argument("--phrases", default="", help="comma-separated trigger phrases")
    a.add_argument("--exchange", default=None)
    a.add_argument("--timestamp", default=None, help="absolute ISO timestamp (driver-supplied)")
    a.add_argument("--source", default="main context")
    args = ap.parse_args()
    if args.cmd == "add":
        try:
            e = add(args.kind, args.text, exchange_id=args.exchange,
                    trigger_phrases=[p for p in args.phrases.split(",") if p.strip()],
                    timestamp=args.timestamp, source=args.source)
        except ValueError as exc:
            print("rejected:", exc)
            sys.exit(2)
        print("stored", e["id"], "tokens(est)", est_tokens(e["text"]))
        sys.exit(0)
    if args.cmd == "list":
        for e in load():
            print(e["id"], e["timestamp"], e["kind"], "|", e["text"])
        sys.exit(0)
    print(f"engrams: {len(load())}")
    problems = validate()
    for p in problems:
        print("PROBLEM:", p)
    sys.exit(1 if problems else 0)
