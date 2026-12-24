#!/usr/bin/env python3
"""Tests for the reference lookup gate."""
from datetime import datetime, timezone

from query import lookup
from store import load

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)


def test_seeded_queries():
    fixtures = [
        ("what did we decide about the 6656 hidden size", "6656"),
        ("how does the gate handle collisions and shuffled lookups", "gate"),
        ("why is summarisation in the main context not a sub-agent", "sub-agent"),
        ("what llama change is needed for basalt style injection", "llama"),
        ("what is the capture rule for query and response engrams", "capture rule"),
    ]
    for q, kind in fixtures:
        r = lookup(q, now=NOW)
        assert r["inject"], f"expected a hit for {q!r}: {r}"
    print("seeded queries: OK")


def test_glue_query_no_hit():
    for q in ["ok", "yes go ahead", "what about the other thing", "thanks"]:
        r = lookup(q, now=NOW)
        assert r["inject"] is None, f"glue query {q!r} fired {r}"
    print("glue queries: OK (gate shut)")


def test_time_words_and_ties():
    # Two engrams same day, same phrase: tie must keep the gate shut.
    now = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    base = {"kind": "fact", "timestamp": "2026-12-23T10:00:00+00:00",
            "trigger_phrases": ["paint doors", "varnish"], "text": "Painted doors."}
    store = [
        {**base, "id": "a", "text": "Varnished the door yesterday."},
        {**base, "id": "b", "text": "Painted the other door yesterday."},
    ]
    r = lookup("what did I do with the paint doors yesterday", now=now, store=store)
    assert r["inject"] is None and "tie" in r["reason"], r
    print("collision tie: OK (gate shut)")


def test_wrong_timeframe_rejected():
    store = load()
    # All seeded engrams are dated today; asking 'last month' must not hit.
    r = lookup("what did we decide last month about the gate", now=NOW, store=store)
    assert r["inject"] is None, r
    print("wrong timeframe: OK (rejected)")


if __name__ == "__main__":
    test_seeded_queries()
    test_glue_query_no_hit()
    test_time_words_and_ties()
    test_wrong_timeframe_rejected()
    print("all lookup tests passed")
