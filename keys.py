#!/usr/bin/env python3
"""Relative-time labels and training-time keys. Computed, never stored.

Key = content phrase x relative-time label. Regenerated on every retrain,
so a memory keyed 'yesterday' today is keyed 'recently' / 'this week'
tomorrow without touching the stored engram.
"""
import re
from datetime import datetime, timezone

# An engram's trigger phrases, crossed with these labels, form its keys.
# A phrase can also be matched bare (no time label) when it is distinctive;
# time labels alone are too broad to key on their own.
STOP = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of",
    "and", "or", "in", "on", "at", "for", "with", "that", "this", "it", "as",
    "by", "from", "we", "you", "i", "my", "our", "your", "they", "them", "he",
    "she", "his", "her", "its", "not", "no", "but", "so", "if", "then", "than",
    "do", "does", "did", "can", "could", "would", "should", "will", "just",
    "have", "has", "had", "about", "what", "when", "where", "which", "who",
}


def relative_labels(timestamp: str, now: datetime | None = None) -> list[str]:
    ts = datetime.fromisoformat(timestamp)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    days = max(0, (now.date() - ts.date()).days)
    labels = []
    if days == 0:
        labels.append("today")
    elif days == 1:
        labels.append("yesterday")
    if days <= 7:
        labels.extend(["recently", "this week"])
    elif days <= 14:
        labels.append("last week")
    if days <= 31:
        labels.append("this month")
    elif days <= 62:
        labels.append("last month")
    if days <= 366:
        labels.append("this year")
    return labels


def build_keys(entry: dict, now: datetime | None = None) -> list[str]:
    """Training-time keys for one stored engram: phrase x label."""
    labels = relative_labels(entry["timestamp"], now)
    keys = []
    for phrase in entry.get("trigger_phrases", []):
        for label in labels:
            keys.append(f"{phrase} {label}")
    return keys


def tokenize(text: str) -> set[str]:
    """Lowercase content tokens, light stemming so 'painting' hits 'paint'."""
    toks = set()
    for w in re.findall(r"[a-z0-9][a-z0-9'-]+", text.lower()):
        if w in STOP or len(w) < 3:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                toks.add(w[: -len(suf)])
                break
        toks.add(w)
    return toks


def active_labels(now: datetime | None = None) -> list[str]:
    """Labels a user query could reasonably use, longest temporal window."""
    return ["today", "yesterday", "recently", "this week", "last week",
            "this month", "last month", "this year"]


def query_labels(query: str) -> list[str]:
    """Relative-time labels mentioned in the user's query."""
    q = " " + query.lower() + " "
    mapping = {
        "today": "today", "yesterday": "yesterday", "recently": "recently",
        "this week": "this week", "last week": "last week",
        "this month": "this month", "last month": "last month",
        "this year": "this year", "lately": "recently",
    }
    return [label for needle, label in mapping.items() if needle in q]
