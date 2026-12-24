#!/usr/bin/env python3
"""Summarisation helper: group unprocessed spool records into exchanges.

Reads the spool since a seq (default: the batch watermark) and prints
one block per exchange, in seq order:

    ## exchange <user-message exchange_id>  (seq 12-14, session ses_…)
       user @ <ISO timestamp>: <text>
       assistant @ <ISO timestamp>: <text>
       …

A block is marked "[already engrammed]" when engrams.jsonl already has
an entry with this exchange_id — re-running the skill must not duplicate
engrams. The batch watermark only advances after a successful retrain,
so the skill tracks progress by exchange_id, not by seq.

This helper does NOT summarise: drafting engrams is a main-context job
(see the engram-summarise skill). It just lays out the raw material.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import spool  # noqa: E402


def engrammed_ids(store_path: Path) -> set[str]:
    if not store_path.exists():
        return set()
    ids = set()
    for line in store_path.read_text().splitlines():
        if line.strip():
            try:
                ids.add(json.loads(line)["exchange_id"])
            except (ValueError, KeyError):
                continue
    return ids


def group_exchanges(records: list[dict]) -> list[dict]:
    """Split a seq-ordered record list into exchanges.

    A `user` record starts a new exchange; following `assistant` records
    belong to it. Leading assistant records (no preceding user turn in
    the window) form their own exchange keyed by their first record.
    """
    exchanges = []
    current = None
    for rec in records:
        # Drop exact-duplicate consecutive turns (double-delivered events
        # from pre-dedupe spool writes). Genuine repeats are rare and the
        # agent can recover them from the raw spool if it matters.
        if current and current["turns"] and current["turns"][-1]["role"] == rec["role"] \
                and current["turns"][-1]["text"] == rec["text"]:
            continue
        if rec["role"] == "user":
            current = {"exchange_id": rec["exchange_id"],
                       "session": rec.get("session", ""),
                       "turns": [rec]}
            exchanges.append(current)
        elif current is None:
            current = {"exchange_id": rec["exchange_id"],
                       "session": rec.get("session", ""),
                       "turns": [rec]}
            exchanges.append(current)
        else:
            current["turns"].append(rec)
    return exchanges


def render(exchanges: list[dict], done: set[str]) -> str:
    out = []
    for ex in exchanges:
        seqs = [t["seq"] for t in ex["turns"]]
        mark = " [already engrammed]" if ex["exchange_id"] in done else ""
        out.append(f"## exchange {ex['exchange_id']} "
                   f"(seq {min(seqs)}-{max(seqs)}, session {ex['session']}){mark}")
        for t in ex["turns"]:
            out.append(f"   {t['role']} @ {t['timestamp']}: {t['text']}")
        out.append("")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Lay out unprocessed spool exchanges")
    ap.add_argument("--since", type=int, default=None,
                    help="spool seq (default: batch watermark)")
    ap.add_argument("--spool-dir", type=Path, default=None)
    ap.add_argument("--store", type=Path, default=HERE / "engrams.jsonl")
    args = ap.parse_args()
    since = args.since if args.since is not None else spool.load_watermark()["spool_seq"]
    records = spool.read_since(since, args.spool_dir)
    if not records:
        print(f"no spool records after seq {since}")
        return 0
    exchanges = group_exchanges(records)
    done = engrammed_ids(args.store)
    print(f"{len(exchanges)} exchange(s), {len(records)} record(s), after seq {since}:")
    print()
    print(render(exchanges, done), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
