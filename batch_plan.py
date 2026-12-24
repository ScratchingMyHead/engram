#!/usr/bin/env python3
"""Metric-driven training-run controller.

Reads the previous run's adapter_metrics.json + the new manifest and
decides the next run's hyperparameters. No fixed recipe: coverage,
collision rate, gate separation and KL all feed the decision, and tau
is always recalibrated by train_adapter.py (never carried over).

Rules (each appends a human-readable reason):
  base:            epochs = clamp(80 + 3*n_facts, 80, 180), lr 2e-3,
                   kl_weight 0.12, gate_weight 1.0, contrast_weight 0.5
  trigger overlap  > 0:   collision risk — gate_weight 1.5,
                           contrast_weight 0.75, epochs +20
  pos_p5 < 0.90:           positives not opening cleanly — lr 2.5e-3,
                           epochs +20
  pos_acc < 1.0:           epochs +30, lr 2.5e-3
  allneg_max > 0.40 or wrong_max > 0.30:
                           gate leaks — gate_weight 1.5,
                           contrast_weight 0.75, epochs +30, kl 0.15
  shuffled_wrong_active_rate > 0.01:
                           shuffled lookups leak — gate_weight 1.5,
                           contrast_weight 0.75
  new_facts == 0:          nothing new to learn — skip retrain entirely
  synthetic:real mix:      <=5 new facts -> 0.75 synthetic,
                           <=15 -> 0.6, else 0.5 (synthetic fill is
                           prep_data's job; this is the target ratio)

Output is JSON: hyperparameters + reasons + "skip" flag.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def plan_run(metrics: dict | None, manifest: dict | None,
             pending_spool: int = 0, new_facts: int = 0) -> dict:
    m = metrics or {}
    man = manifest or {}
    reasons = []
    plan = {
        "epochs": 60,
        "lr": 2e-3,
        "kl_weight": 0.12,
        "gate_weight": 1.0,
        "contrast_weight": 0.5,
        "context_mod": True,
        "recalibrate_tau": True,
        "synthetic_fraction": 0.6,
        "skip": False,
        "reasons": reasons,
    }

    if new_facts <= 0:
        plan["skip"] = True
        reasons.append("no new engrams since watermark — nothing to retrain")
        return plan

    n_facts = int(man.get("n_facts") or m.get("n_facts") or 0)
    plan["epochs"] = max(40, min(60, 60 + 3 * n_facts))
    reasons.append(f"base epochs {plan['epochs']} (60 + 3*{n_facts} facts, capped at 60)")

    overlaps = int(man.get("trigger_overlaps") or 0)
    if overlaps > 0:
        plan["gate_weight"] = 1.5
        plan["contrast_weight"] = 0.75
        plan["epochs"] += 10
        reasons.append(f"{overlaps} trigger-token overlap(s) — stronger gate/contrast, +10 epochs")

    gs = m.get("gate_scores", {}) or {}
    pos_p5 = gs.get("pos_p5")
    if pos_p5 is not None and pos_p5 < 0.90:
        plan["lr"] = 2.5e-3
        plan["epochs"] += 10
        reasons.append(f"pos_p5={pos_p5:.3f} < 0.90 — higher lr, +10 epochs")

    if m.get("pos_acc_soft", 1.0) < 1.0 or m.get("pos_acc_hard_gate", 1.0) < 1.0:
        plan["lr"] = 2.5e-3
        plan["epochs"] += 15
        reasons.append("previous pos_acc < 1.0 — +15 epochs, higher lr")

    if gs.get("allneg_max", 0.0) > 0.40 or gs.get("wrong_max", 0.0) > 0.30:
        plan["gate_weight"] = 1.5
        plan["contrast_weight"] = 0.75
        plan["kl_weight"] = 0.15
        plan["epochs"] += 15
        reasons.append(f"gate leak (allneg_max={gs.get('allneg_max')}, "
                       f"wrong_max={gs.get('wrong_max')}) — stronger gate/contrast, higher KL, +30 epochs")

    if m.get("shuffled_wrong_active_rate", 0.0) > 0.01:
        plan["gate_weight"] = 1.5
        plan["contrast_weight"] = 0.75
        reasons.append(f"shuffled_wrong_active_rate={m['shuffled_wrong_active_rate']} > 0.01 — stronger gate/contrast")

    plan["epochs"] = min(120, plan["epochs"])
    if new_facts <= 5:
        plan["synthetic_fraction"] = 0.75
    elif new_facts <= 15:
        plan["synthetic_fraction"] = 0.6
    else:
        plan["synthetic_fraction"] = 0.5
    reasons.append(f"{new_facts} new fact(s) ({pending_spool} spool records) — "
                   f"synthetic_fraction={plan['synthetic_fraction']}")
    return plan


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Metric-driven training-run plan")
    ap.add_argument("--metrics", default=str(HERE / "adapter_metrics.json"))
    ap.add_argument("--manifest", default=str(HERE / "data/adapter_data/manifest.json"))
    ap.add_argument("--pending", type=int, default=0)
    ap.add_argument("--new-facts", type=int, default=None,
                    help="new engrams since watermark (default: infer from manifest vs metrics)")
    args = ap.parse_args()
    metrics = json.loads(Path(args.metrics).read_text()) if Path(args.metrics).exists() else None
    manifest = json.loads(Path(args.manifest).read_text()) if Path(args.manifest).exists() else None
    new_facts = args.new_facts
    if new_facts is None:
        if manifest and metrics:
            new_facts = max(0, int(manifest.get("n_facts", 0)) - int(metrics.get("n_facts", 0)))
        else:
            new_facts = 0
    print(json.dumps(plan_run(metrics, manifest, args.pending, new_facts), indent=2))
    sys.exit(0)
