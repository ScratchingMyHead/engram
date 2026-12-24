#!/usr/bin/env python3
"""Idle-triggered engram summarisation batch (main context, no sub-agent).

Reads unengrammed spool exchanges since the summarise watermark, asks
Glimmer (direct HTTP /completion) to draft a <=60-token engram for each,
writes them to engrams.jsonl via store.add, and advances the summarise
watermark. Aborts on any failure; retries on the next idle period.

Config comes from engram_config.json (idle_threshold_minutes, batch_size,
glimmer_url, max_engram_tokens).
"""
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import spool
import summarise
import store

CONFIG_PATH = HERE / "engram_config.json"
SUMMARISE_WATERMARK_PATH = HERE / "state" / "summarise_watermark.json"

DEFAULT_CONFIG = {
    "idle_threshold_minutes": 10,
    "batch_size": 5,
    "glimmer_url": "http://127.0.0.1:8086",
    "max_engram_tokens": 60,
}


def load_config():
    try:
        return {**DEFAULT_CONFIG, **json.loads(CONFIG_PATH.read_text())}
    except (FileNotFoundError, ValueError):
        return dict(DEFAULT_CONFIG)


def load_summarise_watermark():
    try:
        return int(json.loads(SUMMARISE_WATERMARK_PATH.read_text()).get("spool_seq", 0))
    except (FileNotFoundError, ValueError):
        return 0


def save_summarise_watermark(seq):
    SUMMARISE_WATERMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SUMMARISE_WATERMARK_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"spool_seq": seq}, indent=2))
    tmp.replace(SUMMARISE_WATERMARK_PATH)


CHAT_TEMPLATE_JUNK = [
    "<|start|>", "<|end|>",
    "assistant to=user", "user to=assistant",
    "<|message|>", "<|/message|>",
    "<|assistant|>", "<|user|>",
    "<|system|>",
]

def strip_junk(text: str) -> str:
    """Remove chat-template tokens and other artifacts from model output."""
    for junk in CHAT_TEMPLATE_JUNK:
        text = text.replace(junk, "")
    # Collapse whitespace
    return " ".join(text.split()).strip()


def call_glimmer(glimmer_url, prompt, n_predict=48, temperature=0.2):
    """Call Glimmer via /completion and return the generated text."""
    payload = {
        "prompt": prompt,
        "temperature": temperature,
        "n_predict": n_predict,
        "stop": ["\n\n", "User:", "Assistant:", "<|start|>", "<|end|>", "<|message|>", "<|/message|>"],
    }
    req = urllib.request.Request(
        f"{glimmer_url}/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    return strip_junk(data.get("content", "").strip())


STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "when", "where", "what", "who",
    "whom", "whose", "why", "how", "i", "you", "he", "she", "it", "we", "they",
    "me", "him", "her", "us", "them", "my", "your", "his", "her", "its", "our",
    "their", "mine", "yours", "hers", "ours", "theirs", "this", "that", "these",
    "those", "here", "there", "now", "then", "just", "only", "also", "even",
    "still", "already", "yet", "ever", "never", "always", "often", "sometimes",
}


def draft_engram(glimmer_url, exchange):
    """Draft a single engram for one exchange via Glimmer.

    Encourages date-centric summaries when the exchange is about an event,
    visit, or meeting — the date becomes the answer text, content words
    become trigger phrases.
    """
    # Timestamps are metadata; keep them out of the prompt so the model
    # doesn't latch onto "today's" date instead of an event date.
    lines = []
    for t in exchange["turns"]:
        lines.append(f"{t['role']}: {t['text']}")
    exchange_text = "\n".join(lines)

    prompt = f"""<|start|>assistant to=user<|message|>You are an engram summariser. Read the exchange and output ONLY the engram summary text — no preamble, no labels, no quotes.

Rules:
- Max 60 tokens (~240 chars).
- Absolute dates only (e.g. "2026-12-20"). Never relative-time words like "yesterday", "recently", "last week".
- If the exchange describes an event, visit, or meeting where a specific date is mentioned IN THE CONVERSATION TEXT, output JUST that date in ISO format.
- Do NOT output today's date just because the conversation happened today.
- Otherwise, write a one-sentence summary of what was discussed.

Exchange:
{exchange_text}

Summary:<|/message|><|start|>assistant to=user<|message|>"""

    raw = call_glimmer(glimmer_url, prompt, n_predict=48, temperature=0.2)
    # Take everything after the last assistant marker, before any template junk
    marker = "<|message|>"
    idx = raw.rfind(marker)
    if idx >= 0:
        raw = raw[idx + len(marker):]
    # Strip any trailing template tokens
    for junk in ["<|start|>", "<|end|>", "<|/message|>", "<|assistant|>", "<|user|>"]:
        raw = raw.replace(junk, "")
    return strip_junk(raw)


def extract_trigger_phrases(exchange):
    """Extract content trigger phrases from the user turn(s) in an exchange.

    Filters out stop words and question words so triggers are content
    (e.g. "gray cat", "cat visit") not function words (e.g. "when", "did").
    """
    phrases = []
    seen = set()
    for t in exchange["turns"]:
        if t["role"] != "user":
            continue
        text = t["text"].strip()
        words = [w.strip(".,!?:;\"'()[]{}").lower() for w in text.split()]
        content = [w for w in words if w and w not in STOP_WORDS and len(w) >= 3]
        # Bigrams
        for i in range(len(content) - 1):
            phrase = f"{content[i]} {content[i+1]}"
            if phrase not in seen and len(phrase) <= 40:
                phrases.append(phrase)
                seen.add(phrase)
        # Singles
        for w in content:
            if w not in seen and len(w) <= 20:
                phrases.append(w)
                seen.add(w)
        break  # just the first user turn
    return phrases[:6]


def main():
    config = load_config()
    batch_size = config.get("batch_size", 5)
    glimmer_url = config.get("glimmer_url", "http://127.0.0.1:8086")

    watermark = load_summarise_watermark()
    records = spool.read_since(watermark)
    if not records:
        print("no new spool records since summarise watermark")
        return 0

    exchanges = summarise.group_exchanges(records)
    done = summarise.engrammed_ids(store.STORE)

    pending = [ex for ex in exchanges if ex["exchange_id"] not in done]
    if not pending:
        print("no unengrammed exchanges")
        return 0

    batch = pending[:batch_size]
    print(f"{len(pending)} pending exchange(s), processing batch of {len(batch)}")

    for ex in batch:
        try:
            text = draft_engram(glimmer_url, ex)
            if not text:
                print(f"skipping {ex['exchange_id']}: empty engram from model")
                continue
            if store.est_tokens(text) > store.MAX_TOKENS:
                print(f"skipping {ex['exchange_id']}: engram too long "
                      f"({store.est_tokens(text)} est tokens, max {store.MAX_TOKENS})")
                continue
            phrases = extract_trigger_phrases(ex)
            kind = "response" if any(t["role"] == "assistant" for t in ex["turns"]) else "query"
            e = store.add(kind, text, exchange_id=ex["exchange_id"],
                         trigger_phrases=phrases, source="summarise_batch")
            print(f"stored {e['id']} ({store.est_tokens(text)} est tokens, {kind}) "
                  f"for exchange {ex['exchange_id']}")
        except Exception as exc:
            print(f"FAILED on exchange {ex['exchange_id']}: {exc}")
            print("aborting — will retry on next idle period")
            return 1

    # Advance watermark past the whole batch so we never get stuck on
    # exchanges the model can't summarise within the token budget.
    batch_max_seq = max(t["seq"] for ex in batch for t in ex["turns"])
    save_summarise_watermark(batch_max_seq)
    print(f"advanced summarise watermark to seq {batch_max_seq}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
