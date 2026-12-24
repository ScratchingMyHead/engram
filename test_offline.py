#!/usr/bin/env python3
"""Offline tests: spool + batch_plan. No engine, no GPU, no torch.
Run: python3 test_offline.py"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


spool = load("spool")
plan = load("batch_plan")
summarise = load("summarise")
prep = load("prep_data")

failures = []


def check(name, cond, detail=""):
    print(("PASS" if cond else "FAIL"), name, detail)
    if not cond:
        failures.append(name)


with tempfile.TemporaryDirectory() as td:
    d = Path(td) / "spool"
    r1 = spool.append_turn("user", "hello there", spool_dir=d)
    r2 = spool.append_turn("assistant", "hi! yesterday we talked", spool_dir=d,
                           timestamp="2026-12-24T10:00:00+00:00")
    r3 = spool.append_turn("user", "third", spool_dir=d)
    check("seq monotonic", (r1["seq"], r2["seq"], r3["seq"]) == (1, 2, 3),
          f"got {(r1['seq'], r2['seq'], r3['seq'])}")
    check("verbatim, no summarisation", r2["text"] == "hi! yesterday we talked")
    check("read_since(0) returns all", len(spool.read_since(0, d)) == 3)
    check("read_since(1) returns tail", [r["seq"] for r in spool.read_since(1, d)] == [2, 3])
    check("day file named by date", (d / "spool-20261224.jsonl").exists())
    try:
        spool.append_turn("system", "nope", spool_dir=d)
        check("bad role rejected", False)
    except ValueError:
        check("bad role rejected", True)
    try:
        spool.append_turn("user", "   ", spool_dir=d)
        check("empty turn rejected", False)
    except ValueError:
        check("empty turn rejected", True)
    # dedupe: same (role, exchange_id) twice -> one record, same seq
    dup = spool.append_turn("user", "hello there", exchange_id=r1["exchange_id"],
                            spool_dir=d)
    check("duplicate (role, exchange_id) deduped", dup["seq"] == r1["seq"]
          and len(spool.read_since(0, d)) == 3, f"dup seq={dup['seq']}")
    other = spool.append_turn("assistant", "hello there",
                              exchange_id=r1["exchange_id"], spool_dir=d)
    check("same id, different role is a new record", other["seq"] == 4)
    # watermark roundtrip
    spool.save_watermark(2, 5, state_dir=Path(td) / "state")
    check("watermark roundtrip", spool.load_watermark(Path(td) / "state") == {"spool_seq": 2, "store_offset": 5})
    check("count_since", spool.count_since(2, d) == 2)


def mk_metrics(**over):
    m = {"n_facts": 13, "pos_acc_soft": 1.0, "pos_acc_hard_gate": 1.0,
         "shuffled_wrong_active_rate": 0.0,
         "gate_scores": {"pos_p5": 0.93, "allneg_max": 0.35, "wrong_max": 0.26}}
    m.update(over)
    return m


MAN = {"n_facts": 13, "trigger_overlaps": 0}

p = plan.plan_run(mk_metrics(), MAN, pending_spool=10, new_facts=0)
check("no new facts -> skip", p["skip"] is True)
p = plan.plan_run(mk_metrics(), MAN, pending_spool=10, new_facts=3)
check("base plan sane", p["epochs"] == 80 + 3 * 13 and p["lr"] == 2e-3 and p["skip"] is False,
      f"epochs={p['epochs']} lr={p['lr']}")
check("small batch -> 0.75 synthetic", p["synthetic_fraction"] == 0.75)
p = plan.plan_run(mk_metrics(), {**MAN, "trigger_overlaps": 2}, 0, 20)
check("trigger overlaps -> stronger gate", p["gate_weight"] == 1.5 and p["contrast_weight"] == 0.75 and p["epochs"] > 80 + 3 * 13)
check("large batch -> 0.5 synthetic", p["synthetic_fraction"] == 0.5)
p = plan.plan_run(mk_metrics(gate_scores={"pos_p5": 0.80, "allneg_max": 0.1, "wrong_max": 0.1}), MAN, 0, 5)
check("low pos_p5 -> higher lr", p["lr"] == 2.5e-3)
p = plan.plan_run(mk_metrics(gate_scores={"pos_p5": 0.99, "allneg_max": 0.45, "wrong_max": 0.1}), MAN, 0, 5)
check("gate leak -> stronger gate + KL", p["gate_weight"] == 1.5 and p["kl_weight"] == 0.15)
p = plan.plan_run(mk_metrics(pos_acc_soft=0.97), MAN, 0, 5)
check("pos_acc < 1 -> +epochs", p["epochs"] >= 80 + 3 * 13 + 30)
check("tau always recalibrated", all(plan.plan_run(mk_metrics(), MAN, 0, n)["recalibrate_tau"] for n in (1, 5, 20)))

# --- summarise.py grouping ------------------------------------------------
def rec(seq, role, eid, text="x"):
    return {"seq": seq, "role": role, "exchange_id": eid,
            "session": "ses_1", "timestamp": "2026-12-24T00:00:00+00:00", "text": text}

exs = summarise.group_exchanges([
    rec(1, "user", "ses_1:u1", "q1"), rec(2, "assistant", "ses_1:a1:0", "ans part 1"),
    rec(3, "assistant", "ses_1:a1:1", "ans part 2"), rec(4, "user", "ses_1:u2", "q2"),
    rec(5, "assistant", "ses_1:a2:0", "ans"),
])
check("grouping splits on user turns", len(exs) == 2 and exs[0]["exchange_id"] == "ses_1:u1"
      and len(exs[0]["turns"]) == 3 and len(exs[1]["turns"]) == 2)
exs = summarise.group_exchanges([rec(1, "assistant", "ses_1:a0:0", "orphan")])
check("leading assistant forms its own exchange", len(exs) == 1 and exs[0]["exchange_id"] == "ses_1:a0:0")
with tempfile.TemporaryDirectory() as td:
    sp = Path(td) / "engrams.jsonl"
    sp.write_text(json.dumps({"exchange_id": "ses_1:u1", "kind": "response"}) + "\n")
    check("engrammed_ids finds stored exchange", summarise.engrammed_ids(sp) == {"ses_1:u1"})
    check("engrammed_ids missing file -> empty", summarise.engrammed_ids(Path(td) / "nope.jsonl") == set())
    out = summarise.render(exs, {"ses_1:a0:0"})
    check("render marks engrammed exchanges", "[already engrammed]" in out)
    exs = summarise.group_exchanges([
        rec(1, "user", "ses_1:u1", "q"), rec(2, "assistant", "ses_1:a1:0", "same"),
        rec(3, "assistant", "ses_1:a1:0", "same"), rec(4, "assistant", "ses_1:a1:1", "next"),
    ])
    check("consecutive duplicate turns deduped", len(exs[0]["turns"]) == 3)

# --- prep_data.py real-fact conversion (pure parts) -----------------------
entry = {"id": "abc123", "kind": "fact", "text": "The lab codeword is BANANA-47.",
         "trigger_phrases": ["lab codeword", "secret codeword"]}
check("trainable: fact with phrases", prep.is_trainable(entry) is True)
check("not trainable: query kind", prep.is_trainable({**entry, "kind": "query"}) is False)
check("not trainable: no phrases", prep.is_trainable({**entry, "trigger_phrases": []}) is False)
check("not trainable: blank text", prep.is_trainable({**entry, "text": "  "}) is False)
f = prep.real_fact(entry)
check("real_fact answer/prompts", f["answer"] == entry["text"] and f["id"] == "abc123"
      and len(f["prompts"]) == 12 and f["prompts"][0] == "The lab codeword is"
      and f["prompts"][1] == "What is the lab codeword?")

print()
print("FAILURES:", failures if failures else "none")
sys.exit(1 if failures else 0)
