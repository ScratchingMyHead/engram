#!/usr/bin/env python3
"""Query-time lookup: candidates -> scores -> top-1 with runner-up margin.

Rule (from the plan):
  - Every engram whose content overlaps the query is a candidate.
  - Time agreement: if the query names a relative-time word, an engram
    whose key carries that label scores higher; if the query names none,
    time is neutral.
  - Inject top-1 only if it beats the runner-up by MIN_MARGIN and clears
    MIN_SCORE. Otherwise return None (gate shut, alpha = 0).
  - Never blend vectors.

This is the reference gate logic the llama.cpp hook / adapter training
will follow; it is plain Python so it can be tested without a GPU.
"""
import math
import sys
from datetime import datetime, timezone

from keys import query_labels, relative_labels, tokenize
from store import load

MIN_SCORE = 0.34   # >= ~1/3 of the query's content tokens match
MIN_MARGIN = 0.15  # top must beat runner-up by this much

# Two-pass: phrase overlap is scored against trigger phrases first, then
# fall back to full text tokens. A phrase match counts double.
def score(entry: dict, q_tokens: set[str], labels: list[str],
          now: datetime | None = None) -> float:
    if not q_tokens:
        return 0.0
    entry_labels = relative_labels(entry["timestamp"], now)

    phrase_tokens = set()
    for p in entry.get("trigger_phrases", []):
        phrase_tokens |= tokenize(p)
    text_tokens = tokenize(entry["text"])
    hit = phrase_tokens & q_tokens
    fallback = (text_tokens & q_tokens) - hit

    # content coverage relative to the query
    content = (2.0 * len(hit) + min(len(fallback), 2)) / (2.0 * max(1, len(q_tokens)))

    # time agreement: query asks a time word that the engram supports
    if labels:
        overlap = set(labels) & set(entry_labels)
        if not overlap:
            return 0.0  # wrong timeframe: candidate rejected, not just down-ranked
        content *= 1.0 + 0.15 * len(overlap)
    return min(1.0, content)


def lookup(query: str, now: datetime | None = None, store: list[dict] | None = None):
    now = now or datetime.now(timezone.utc)
    q_tokens = tokenize(query)
    labels = query_labels(query)
    scored = []
    for e in (store if store is not None else load()):
        s = score(e, q_tokens, labels, now)
        if s > 0.0:
            scored.append((s, e))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return {"inject": None, "reason": "no candidates"}
    top_s, top = scored[0]
    runner_s = scored[1][0] if len(scored) > 1 else 0.0
    if top_s < MIN_SCORE:
        return {"inject": None, "reason": f"top score {top_s:.2f} < {MIN_SCORE}",
                "candidates": len(scored)}
    if top_s - runner_s < MIN_MARGIN:
        return {"inject": None,
                "reason": f"margin {top_s - runner_s:.2f} < {MIN_MARGIN} (tie)",
                "candidates": len(scored),
                "top": [(round(s, 2), e["id"]) for s, e in scored[:3]]}
    return {"inject": top["id"], "text": top["text"], "score": round(top_s, 2),
            "margin": round(top_s - runner_s, 2), "candidates": len(scored)}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "what did we decide about the relative time words"
    print(lookup(q))
