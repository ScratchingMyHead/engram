#!/usr/bin/env python3
"""Prepare tokenized prompts + teacher-forcing positions for adapter training
and runtime ENG3 trigger map. Run while llama-server (8086) is up; then stop
the server and run dump_hidden over the generated stdin file.

v2: more prompt paraphrases, trigger-carrying hard negatives, explicit
runtime selected-row computation (first trigger token in prompt wins).
"""
import json
import urllib.request
from pathlib import Path

from store import load

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SERVER = "http://127.0.0.1:8086"


def tokenize(text: str) -> list[int]:
    req = urllib.request.Request(
        SERVER + "/tokenize", data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["tokens"]


def detokenize(tokens: list[int]) -> str:
    req = urllib.request.Request(
        SERVER + "/detokenize", data=json.dumps({"tokens": tokens}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["content"]


BOS = 200000

# Prompt templates for real (store) facts. Trigger phrases are content
# noun phrases ("lab codeword", "Scott"), so these read naturally.
REAL_PROMPT_TEMPLATES = [
    "The {p} is",
    "What is the {p}?",
    "Tell me the {p}.",
    "Remind me of the {p}:",
    "What was the {p}?",
    "Do you remember the {p}?",
]


def is_trainable(entry: dict) -> bool:
    """Store entries that become training facts: fact/response engrams
    with at least one trigger phrase and non-empty text."""
    return (entry.get("kind") in ("fact", "response")
            and bool(entry.get("text") and entry["text"].strip())
            and bool(entry.get("trigger_phrases")))


def real_fact(entry: dict) -> dict:
    """Convert a store entry into a prep_data fact (pure, no tokenize)."""
    return {
        "id": entry["id"],
        "kind": entry.get("kind", "fact"),
        "place": "",
        "answer": entry["text"].strip(),
        "triggers": [p.strip().lower() for p in entry["trigger_phrases"] if p.strip()],
        "prompts": [t.format(p=p.strip().lower())
                    for p in entry["trigger_phrases"] if p.strip()
                    for t in REAL_PROMPT_TEMPLATES],
    }


def distinctive_trigger_tokens(phrases: list[str]) -> set[int]:
    """Trigger tokens for a phrase set: drop common subword pieces
    ("word", "code") and fragments shorter than 3 chars."""
    raw = set()
    for ph in phrases:
        raw.update(tokenize(ph))
        raw.update(tokenize(" " + ph))
    out = set()
    for t in raw:
        s = detokenize([t]).strip().lower()
        if len(s) < 3 or s in {"word", "code"}:
            continue
        out.add(t)
    return out


POST_SUFFIXES = [
    ".", ". The", ". It", ". This", "\n", "\nThe", ":", " The",
    " was", " is", " article", " said",
]


def main():
    data_dir = DATA / "adapter_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    entries = {e["id"]: e for e in load()}
    banana = entries["c5137b80a5e4"]
    base_cont_path = DATA / "base_continuations.json"
    base_cont = json.loads(base_cont_path.read_text()) if base_cont_path.exists() else {}

    facts = [{
        "id": banana["id"], "kind": "secret codeword", "place": "lab",
        "answer": "BANANA-47",
        "triggers": ["secret codeword", "lab codeword"],
        "prompts": [
            "The secret codeword for the lab is",
            "What is the secret codeword for the lab?",
            "Tell me the secret codeword for the lab.",
            "The lab codeword is",
            "The lab's secret codeword is",
            "Remind me of the secret codeword for the lab:",
            "In the lab, the secret codeword is",
            "The secret word for the lab is",
        ],
    }]

    # Single-token distinctive trigger words (no shared trigger token IDs).
    triggers_words = ["pagination", "Scott", "cancel", "shuffle", "deposit",
                      "weighted", "liter", "ASCII", "Marcus", "tested",
                      "spaces", "widgets"]
    answers = ["LEMON-82", "COPPER-19", "VIOLET-63", "MAPLE-27",
               "FALCON-58", "AMBER-31", "WILLOW-94", "CINDER-12",
               "SPARROW-41", "GRANITE-76", "POPPY-25", "RIVER-88"]
    prompts_t = [
        "The {w} passphrase is",
        "What is the {w} passphrase?",
        "Tell me the {w} passphrase.",
        "The {w} code is",
        "Do you remember the {w} passphrase?",
        "Remind me of the {w} passphrase:",
        "The {w} secret code is",
        "What was the {w} passphrase?",
    ]
    for i in range(len(triggers_words)):
        w, ans = triggers_words[i], answers[i]
        facts.append({
            "id": f"synth-{i:02d}", "kind": w, "place": "",
            "answer": ans,
            "triggers": [w],
            "prompts": [p.format(w=w) for p in prompts_t],
        })

    # Real engrams from the store (summarised by the main context). Facts
    # are appended in store order; a fact whose distinctive trigger tokens
    # are all already claimed by an earlier fact is skipped (the runtime
    # selects the first trigger token in the prompt, so shared tokens
    # would hijack the row). Pre-filtered token sets ride along as
    # fact["trigger_tokens"].
    real_facts = []
    claimed = set()
    for fact in facts:
        claimed |= distinctive_trigger_tokens(fact["triggers"])
    seen_ids = {f["id"] for f in facts}
    for entry in load():
        if entry["id"] in seen_ids or not is_trainable(entry):
            continue
        seen_ids.add(entry["id"])
        fact = real_fact(entry)
        trig = distinctive_trigger_tokens(fact["triggers"]) - claimed
        if not trig:
            print(f"skip real fact {fact['id']}: no distinctive trigger "
                  f"token left (phrases: {fact['triggers']})")
            continue
        # Keep only phrases that contributed a surviving token; prompts
        # from dropped phrases would not select this fact's row.
        kept = [p for p in fact["triggers"]
                if distinctive_trigger_tokens([p]) & trig]
        # Also drop prompts whose FIRST trigger token (in prompt order)
        # belongs to an earlier fact: the runtime selects the first
        # trigger token in the prompt, so such a prompt would hijack
        # the row. (e.g. "The engram layout is" hits "engram" first.)
        prompts = []
        for p in kept:
            for t in REAL_PROMPT_TEMPLATES:
                ptoks = tokenize(t.format(p=p))
                first = next((t for t in ptoks if t in claimed or t in trig), None)
                if first in trig:
                    prompts.append(t.format(p=p))
        if not prompts:
            print(f"skip real fact {fact['id']}: no prompt selects its own row")
            continue
        fact["triggers"] = kept
        fact["prompts"] = prompts
        fact["trigger_tokens"] = sorted(trig)
        claimed |= trig
        real_facts.append(fact)
        facts.append(fact)
    if real_facts:
        print(f"ingested {len(real_facts)} real fact(s) from engrams.jsonl: "
              f"{[f['id'] for f in real_facts]}")

    # First pass: tokenize answers/triggers and build the runtime trigger map.
    fact_recs = []
    trigger_map: dict[int, int] = {}
    trigger_overlaps = []
    for row, fact in enumerate(facts, start=1):
        ans_toks = tokenize(" " + fact["answer"])
        raw_trig = set()
        for ph in fact["triggers"]:
            raw_trig.update(tokenize(ph))
            raw_trig.update(tokenize(" " + ph))
        # Pre-filtered (real facts) or computed here (built-in facts).
        trig_toks = set(fact["trigger_tokens"]) if "trigger_tokens" in fact \
            else distinctive_trigger_tokens(fact["triggers"])
        fact_rec = {k: fact[k] for k in ("id", "answer", "triggers")}
        fact_rec["row"] = row
        fact_rec["answer_tokens"] = ans_toks
        fact_rec["trigger_tokens"] = sorted(trig_toks)
        fact_rec["raw_trigger_tokens"] = sorted(raw_trig)
        for t in trig_toks:
            if t in trigger_map and trigger_map[t] != row:
                trigger_overlaps.append((t, trigger_map[t], row))
            trigger_map[t] = row
        fact_recs.append((fact, fact_rec))

    def selected_row(toks: list[int]) -> int:
        for t in toks:
            if t in trigger_map:
                return trigger_map[t]
        return 0

    manifest = {"facts": [], "examples": [], "trigger_map": {}}
    dump_lines = []
    ex_idx = 0

    for fact, fact_rec in fact_recs:
        ans_toks = fact_rec["answer_tokens"]
        row = fact_rec["row"]
        fact_rec["prompt_hits"] = []
        for prompt in fact["prompts"]:
            ptoks = [BOS] + tokenize(prompt)
            sel = selected_row(ptoks)
            if sel != row:
                raise SystemExit(f"positive prompt selected row {sel} != {row}: {prompt!r}")
            hit = sorted(set(fact_rec["trigger_tokens"]).intersection(ptoks))
            fact_rec["prompt_hits"].append({"prompt": prompt, "hits": hit})
            for j in range(len(ans_toks)):
                prefix = ptoks + ans_toks[:j]
                fname = f"h_{ex_idx:05d}.bin"
                dump_lines.append(fname + "|" + " ".join(map(str, prefix)))
                manifest["examples"].append({
                    "file": fname, "row": row, "engram": fact["id"],
                    "kind": "pos", "target": ans_toks[j],
                    "prompt": prompt, "step": j,
                })
                ex_idx += 1
            # After the complete answer: gate must close so generation returns
            # to the frozen base model instead of repeating answer tokens.
            # Also cover a few tokens of continuation (punctuation / newline /
            # common words) so the gate stays closed after the answer ends.
            post_toks_list = [ptoks + ans_toks]
            for suf in POST_SUFFIXES:
                stoks = tokenize(suf)
                for k in (1, 2):
                    if k <= len(stoks):
                        post_toks_list.append(ptoks + ans_toks + stoks[:k])
            for step_extra, prefix in enumerate(post_toks_list):
                fname = f"h_{ex_idx:05d}.bin"
                dump_lines.append(fname + "|" + " ".join(map(str, prefix)))
                manifest["examples"].append({
                    "file": fname, "row": row, "engram": fact["id"],
                    "kind": "post", "target": -1,
                    "prompt": prompt, "step": len(ans_toks) + step_extra,
                })
                ex_idx += 1
            # Guard states: frozen-model continuations from the prompt with no
            # engram answer. Every row's gate must stay closed on these states.
            cont = base_cont.get(prompt, [])
            for k in range(1, len(cont) + 1):
                prefix = ptoks + cont[:k]
                fname = f"h_{ex_idx:05d}.bin"
                dump_lines.append(fname + "|" + " ".join(map(str, prefix)))
                manifest["examples"].append({
                    "file": fname, "row": 0, "engram": "guard",
                    "kind": "guard", "target": -1,
                    "prompt": prompt, "step": k,
                })
                ex_idx += 1
        manifest["facts"].append(fact_rec)

    # Negatives: generic unrelated prompts + trigger-carrying hard negatives.
    neg_prompts = [
        "The capital of France is", "The capital of Japan is",
        "Water freezes at a temperature of", "Two plus two equals",
        "The quick brown fox jumps over", "Trees produce oxygen during",
        "A triangle has three", "The sun rises in the",
        "Write a Python function to add two numbers:",
        "The first month of the year is", "Birds build nests in",
        "A bicycle typically has two", "The Pacific is the largest",
        "Blood is pumped by the", "The chemical symbol for gold is",
        "Photosynthesis converts sunlight into", "A week has seven",
        "The largest planet in our solar system is", "Salt is made of sodium and",
        "Please summarise the following paragraph in one sentence:",
        "The secret to a good pasta sauce is",
        "The secret garden is a novel by",
        "The lab equipment was delivered on Tuesday.",
        "The lab report showed no anomalies.",
        "Please define the word codeword.",
        "The safari guide pointed at the distant hills.",
        "A good book can change your perspective.",
        "The weather forecast predicts rain tomorrow.",
    ]
    for w in triggers_words:
        neg_prompts.append(f"The {w} was mentioned in yesterday's newspaper.")
        neg_prompts.append(f"I cannot remember what {w} means.")
    for fact in real_facts:
        for p in fact["triggers"]:
            neg_prompts.append(f"The {p} was mentioned in yesterday's newspaper.")
            neg_prompts.append(f"I cannot remember what the {p} means.")

    neg_start = len(manifest["examples"])
    for idx, prompt in enumerate(neg_prompts):
        ptoks = [BOS] + tokenize(prompt)
        sel = selected_row(ptoks)
        fname = f"h_{ex_idx:05d}.bin"
        dump_lines.append(fname + "|" + " ".join(map(str, ptoks)))
        manifest["examples"].append({
            "file": fname, "row": sel, "engram": "neg",
            "kind": "neg", "target": -1, "prompt": prompt, "step": 0,
            "neg_index": idx, "has_trigger": sel != 0,
        })
        ex_idx += 1
        # Trigger-carrying hard negatives: also keep the gate closed across
        # the first continuation tokens, not just the prompt's last token.
        if sel != 0:
            for suf in POST_SUFFIXES:
                stoks = tokenize(suf)
                for k in (1, 2):
                    if k <= len(stoks):
                        prefix = ptoks + stoks[:k]
                        fname = f"h_{ex_idx:05d}.bin"
                        dump_lines.append(fname + "|" + " ".join(map(str, prefix)))
                        manifest["examples"].append({
                            "file": fname, "row": sel, "engram": "neg",
                            "kind": "neg", "target": -1, "prompt": prompt,
                            "step": k, "neg_index": idx, "has_trigger": True,
                        })
                        ex_idx += 1
        # Base-model continuation guard states (all rows must stay closed).
        cont = base_cont.get(prompt, [])
        for k in range(1, len(cont) + 1):
            prefix = ptoks + cont[:k]
            fname = f"h_{ex_idx:05d}.bin"
            dump_lines.append(fname + "|" + " ".join(map(str, prefix)))
            manifest["examples"].append({
                "file": fname, "row": 0, "engram": "guard",
                "kind": "guard", "target": -1,
                "prompt": prompt, "step": k,
            })
            ex_idx += 1

    manifest["trigger_map"] = {str(k): v for k, v in sorted(trigger_map.items())}
    manifest["trigger_overlaps"] = trigger_overlaps
    manifest["n_facts"] = len(facts)
    manifest["n_positive_examples"] = neg_start
    manifest["n_negative_examples"] = ex_idx - neg_start
    manifest["n_hard_negatives"] = sum(1 for e in manifest["examples"] if e.get("has_trigger"))

    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (data_dir / "dump_input.txt").write_text("\n".join(dump_lines) + "\n")
    print(f"facts={len(facts)} positive_examples={neg_start} neg_examples={ex_idx-neg_start} "
          f"hard_negatives={manifest['n_hard_negatives']}")
    print("trigger token overlaps between facts:", len(trigger_overlaps), trigger_overlaps[:10])
    print("trigger tokens:", len(trigger_map))
    for f in manifest["facts"][:2]:
        print(f["id"], "row", f["row"], "answer_toks", f["answer_tokens"],
              "triggers", [(t, detokenize([t])) for t in f["trigger_tokens"]],
              "hits", [len(x["hits"]) for x in f["prompt_hits"]])
    print("neg row counts:", {r: sum(1 for e in manifest["examples"]
                                     if e["kind"] == "neg" and e["row"] == r)
                              for r in sorted({e["row"] for e in manifest["examples"]
                                               if e["kind"] == "neg"})})


if __name__ == "__main__":
    main()
