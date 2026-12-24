#!/usr/bin/env python3
"""Train the fixed-architecture Glimmer Engram adapter on dumped hidden states.

Architecture (from the DeepSeek-V4.1 Layer-1 Engram graft):
  e[row]       1024-d engram row
  e_norm       RMSNorm(e, norm_e)
  k = W_key e_norm          [6656]
  v = W_val e_norm          [6656]
  z = (RMSNorm(h,norm_h) . RMSNorm(k,norm_k))/sqrt(6656) + gate_bias
  g = sigmoid(z) * [z >= logit(tau)]        (fail-closed gate at inference)
  delta = alpha * gamma * g * v
  logits = softcap((h + delta) @ output.weight^T * logit_scale)

Training runs on frozen final-norm hidden states + frozen output head
(dequantized from the GGUF on disk), so gradients never need to flow through
the 30B model. Loss = CE(answer token) + KL(base || adapted) + gate BCE +
shuffled-row logit contrast. Exports ENG3 with rows pre-folded to
(k_final, v); adding an engram adds a row.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
AD = DATA / "adapter_data"
LOGIT_SCALE = 0.1961161345243454
SOFTCAP = 20.0
D_MODEL = 6656
D_ENGRAM = 1024
EPS = 1e-5


def rms_norm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS) * w


class Adapter(torch.nn.Module):
    def __init__(self, n_rows: int, d_model: int = D_MODEL, d_engram: int = D_ENGRAM,
                 context_mod: bool = False):
        super().__init__()
        self.n_rows = n_rows
        self.d_model = d_model
        self.d_engram = d_engram
        self.context_mod = context_mod
        self.e = torch.nn.Parameter(torch.randn(n_rows, d_engram) * 0.5)
        with torch.no_grad():
            self.e[0].zero_()
        self.norm_e = torch.nn.Parameter(torch.ones(d_engram))
        self.norm_h = torch.nn.Parameter(torch.ones(d_model))
        self.norm_k = torch.nn.Parameter(torch.ones(d_model))
        self.w_key = torch.nn.Parameter(torch.randn(d_model, d_engram) / math.sqrt(d_engram))
        self.w_val = torch.nn.Parameter(torch.randn(d_model, d_engram) / math.sqrt(d_engram))
        self.gate_bias = torch.nn.Parameter(torch.zeros(()))
        self.gamma = torch.nn.Parameter(torch.ones(()))
        if context_mod:
            self.w_ctx = torch.nn.Parameter(torch.zeros(d_engram, d_model))

    def kv(self, rows, h=None):
        en = rms_norm(self.e[rows], self.norm_e)
        k = F.linear(en, self.w_key)
        if self.context_mod and h is not None:
            hn = rms_norm(h, self.norm_h)
            ctx = torch.tanh(F.linear(hn, self.w_ctx))
            v = F.linear(en * (1.0 + ctx), self.w_val)
        else:
            v = F.linear(en, self.w_val)
        return k, v

    def gate_logit(self, h, k):
        hn = rms_norm(h, self.norm_h)
        kn = rms_norm(k, self.norm_k)
        return (hn * kn).sum(dim=-1) / math.sqrt(self.d_model) + self.gate_bias

    def gate_logits_all(self, h):
        # [batch, n_rows-1] gate logits for rows 1..n_rows-1 (row 0 is unused)
        en = rms_norm(self.e[1:], self.norm_e)
        k = F.linear(en, self.w_key)
        hn = rms_norm(h, self.norm_h)
        kn = rms_norm(k, self.norm_k)
        return (hn @ kn.T) / math.sqrt(self.d_model) + self.gate_bias

    def delta_from_kv(self, z, v):
        g = torch.sigmoid(z)
        return self.gamma * g.unsqueeze(-1) * v, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--kl-weight", type=float, default=0.12)
    ap.add_argument("--gate-weight", type=float, default=1.0)
    ap.add_argument("--contrast-weight", type=float, default=0.5)
    ap.add_argument("--contrast-margin", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE / "engram_table_eng3.bin")
    ap.add_argument("--metrics-out", type=Path, default=HERE / "adapter_metrics.json")
    ap.add_argument("--checkpoint", type=Path, default=DATA / "adapter_checkpoint.pt")
    ap.add_argument("--context-mod", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--base-pre-cache", type=Path, default=DATA / "adapter_data" / "base_pre_cache.npy",
                    help="mmap file for precomputed base pre-softcap logits (H_t @ Wout.T * LOGIT_SCALE). "
                         "Computed once if missing, reused every epoch to avoid recomputing the matmul.")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    print("device", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    manifest = json.loads((AD / "manifest.json").read_text())
    examples = manifest["examples"]
    n_facts = manifest["n_facts"]

    H = np.stack([np.fromfile(AD / "hidden" / e["file"], dtype=np.float32)
                  for e in examples]).astype(np.float32)
    H_t = torch.from_numpy(H).to(device)
    rows = torch.tensor([e["row"] for e in examples], dtype=torch.long, device=device)
    targets = torch.tensor([e["target"] if e["target"] >= 0 else 0 for e in examples],
                           dtype=torch.long, device=device)
    is_pos = torch.tensor([e["kind"] == "pos" for e in examples], dtype=torch.bool, device=device)
    is_neg = ~is_pos
    # All examples train the gate (guard/negative hidden states must close all rows);
    # row-0 examples have zero injection so they only affect the gate.
    is_train = torch.ones_like(is_pos, dtype=torch.bool)
    train_idx = torch.nonzero(is_train, as_tuple=False).squeeze(-1)
    pos_idx = torch.nonzero(is_pos, as_tuple=False).squeeze(-1)
    neg_idx = torch.nonzero(is_neg, as_tuple=False).squeeze(-1)
    hard_neg_idx = torch.nonzero(is_neg & (rows > 0), as_tuple=False).squeeze(-1)
    print(f"examples={len(examples)} train={len(train_idx)} pos={len(pos_idx)} "
          f"neg={len(neg_idx)} hard_neg={len(hard_neg_idx)}")

    # Frozen output head, dequantized on disk from the GGUF.
    print("loading output head ...", flush=True)
    w_np = np.load(DATA / "output_f32.npy", mmap_mode="r")
    assert w_np.shape == (202048, D_MODEL), w_np.shape
    Wout = torch.from_numpy(np.ascontiguousarray(w_np)).to(device)
    vocab = Wout.shape[0]

    def head_pre(h):
        # returns pre-softcap logits already multiplied by logit_scale
        return (h @ Wout.T) * LOGIT_SCALE

    def softcap(pre):
        return SOFTCAP * torch.tanh(pre / SOFTCAP)

    # --- Precompute base pre-softcap logits (H_t @ Wout.T * LOGIT_SCALE) ---
    # Done once to a memmap file; every epoch reads chunks from it instead of
    # recomputing the [6656, 202048] matmul per batch. ~13.5 GB for 16k examples
    # but avoids N epochs × N batches of redundant matmul work.
    base_pre_cache_path = Path(args.base_pre_cache)
    base_pre_cache_path.parent.mkdir(parents=True, exist_ok=True)
    if base_pre_cache_path.exists():
        print(f"loading base pre-softcap logits cache from {base_pre_cache_path} ...", flush=True)
        base_pre_mmap = np.load(base_pre_cache_path, mmap_mode="r")
        assert base_pre_mmap.shape == (len(examples), vocab), \
            f"cache shape {base_pre_mmap.shape} != expected ({len(examples)}, {vocab})"
    else:
        print(f"computing base pre-softcap logits cache -> {base_pre_cache_path} ...", flush=True)
        base_pre_mmap = np.lib.format.open_memmap(
            base_pre_cache_path, mode="w+", dtype=np.float32,
            shape=(len(examples), vocab))
        with torch.no_grad():
            for s in range(0, len(examples), 64):
                e = min(s + 64, len(examples))
                base_pre_mmap[s:e] = head_pre(H_t[s:e]).cpu().numpy()
        base_pre_mmap.flush()
        print(f"base pre-softcap logits cache written ({base_pre_cache_path.stat().st_size / 1e9:.1f} GB)",
              flush=True)

    def get_base_pre(indices):
        """Base pre-softcap logits for example indices, as a CUDA tensor."""
        return torch.from_numpy(np.ascontiguousarray(base_pre_mmap[indices])).to(device)

    # Base top-1 only, computed from the cache in chunks.
    print("computing base top-1 (chunked) ...", flush=True)
    base_top1 = torch.empty(len(examples), dtype=torch.long, device=device)
    with torch.no_grad():
        for s in range(0, len(examples), 64):
            e = min(s + 64, len(examples))
            base_top1[s:e] = softcap(get_base_pre(range(s, e))).argmax(dim=-1)
    print(f"base target top1 on positives: {float((base_top1[pos_idx] == targets[pos_idx]).float().mean()):.3f}")

    def adapted_pos_accuracy(delta):
        """Top-1 accuracy on positives for adapted logits, chunked."""
        hits = 0
        total = 0
        with torch.no_grad():
            for s in range(0, len(examples), 256):
                e = min(s + 256, len(examples))
                logits = softcap(get_base_pre(range(s, e)) + (delta[s:e] @ Wout.T) * LOGIT_SCALE)
                m = is_pos[s:e]
                if bool(m.any()):
                    hits += int((logits.argmax(-1)[m] == targets[s:e][m]).sum())
                    total += int(m.sum())
        return hits / max(1, total)

    model = Adapter(n_rows=n_facts + 1, context_mod=args.context_mod).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, (len(train_idx) + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * steps_per_epoch))

    # Wrong-row mapping for shuffled contrast.
    wrong_row = torch.remainder(rows, n_facts) + 1
    wrong_row = torch.where(wrong_row == rows, torch.remainder(rows, n_facts) + 2, wrong_row)
    # keep in 1..n_facts
    wrong_row = ((wrong_row - 1) % n_facts) + 1
    wrong_row = torch.where(wrong_row == rows, ((rows) % n_facts) + 1, wrong_row)

    nonpos_idx = torch.nonzero(~is_pos, as_tuple=False).squeeze(-1)

    def evaluate():
        model.eval()
        with torch.no_grad():
            k, v = model.kv(rows, H_t)
            z = model.gate_logit(H_t, k)
            z = torch.where(rows > 0, z, torch.full_like(z, -30.0))
            delta, g = model.delta_from_kv(z, v)
            delta = torch.where((rows > 0).unsqueeze(-1), delta, torch.zeros_like(delta))
            acc = adapted_pos_accuracy(delta)
            g_all = torch.sigmoid(model.gate_logits_all(H_t))  # [N, R-1]
            gp = g_all[pos_idx, rows[pos_idx] - 1]
            g_wrong = g_all[pos_idx, wrong_row[pos_idx] - 1]
            neg_mask = torch.ones_like(g_all, dtype=torch.bool)
            neg_mask[pos_idx, rows[pos_idx] - 1] = False
            gn = g_all[neg_mask]
            return {
                "pos_top1": acc,
                "gp": gp,
                "gn": gn,
                "g_wrong": g_wrong,
                "g_all": g_all,
            }

    def calibrate_tau(g_pos, g_neg):
        # pick threshold that keeps negatives closed while opening positives.
        # Scores are sigmoid gate outputs; hard gate is g >= tau.
        p = g_pos.detach().float().cpu().numpy()
        n = g_neg.detach().float().cpu().numpy()
        p_sorted = np.sort(p)
        n_sorted = np.sort(n)
        best = None
        for tau in np.unique(np.concatenate([p_sorted, n_sorted, [0.5]])):
            fp = float((n >= tau).mean())
            fn = float((p < tau).mean())
            # fail-closed: false openings are weighted more heavily
            score = 5.0 * fp + fn + 1e-6
            if best is None or score < best[0]:
                best = (score, float(tau), fp, fn)
        return best[1], best[2], best[3]

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = train_idx[torch.randperm(len(train_idx), device=device)]
        ep_loss = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "gate": 0.0, "contrast": 0.0}
        nb = 0
        for s in range(0, len(perm), args.batch_size):
            idx = perm[s:s + args.batch_size]
            h = H_t[idx]
            r = rows[idx]
            tgt = targets[idx]
            pos_mask = is_pos[idx]
            neg_mask = ~pos_mask

            k, v = model.kv(r, h)
            z = model.gate_logit(h, k)
            z_safe = torch.where(r > 0, z, torch.full_like(z, -30.0))
            delta, g = model.delta_from_kv(z_safe, v)
            delta = torch.where((r > 0).unsqueeze(-1), delta, torch.zeros_like(delta))

            # adapted logits (full vocab) for positives + hard negatives,
            # computed for this batch only — no global logits cache.
            pre_b = head_pre(h)
            adapt_logits = softcap(pre_b + (delta @ Wout.T) * LOGIT_SCALE)
            logp_adapt = F.log_softmax(adapt_logits, dim=-1)
            logp_base = F.log_softmax(softcap(pre_b), dim=-1)
            p_base = logp_base.exp()
            kl_per = (p_base * (logp_base - logp_adapt)).sum(dim=-1)
            kl_loss = (kl_per * torch.where(pos_mask, torch.ones_like(kl_per),
                                             torch.full_like(kl_per, 2.0))).sum() / max(1, len(idx))

            # CE only on positives
            if pos_mask.any():
                ce_loss = F.cross_entropy(adapt_logits[pos_mask], tgt[pos_mask])
            else:
                ce_loss = torch.zeros((), device=device)

            # Pairwise gate BCE over ALL rows 1..n_facts: the true row opens (1)
            # only on positive answer examples; every wrong row, hard negative,
            # post-answer state, and guard state must stay closed (0).
            z_all = model.gate_logits_all(h)  # [B, n_facts]
            y_all = torch.zeros_like(z_all)
            if pos_mask.any():
                pi = torch.nonzero(pos_mask, as_tuple=False).squeeze(-1)
                y_all[pi, r[pi] - 1] = 1.0
                wr = wrong_row[idx[pos_mask]]
                kw, vw = model.kv(wr, h[pos_mask])
                zw = model.gate_logit(h[pos_mask], kw)
                _, g_w = model.delta_from_kv(zw, vw)
                dw = model.gamma * g_w.unsqueeze(-1) * vw
                w_t = Wout[tgt[pos_mask]]
                # target-column base pre-activation, without full logits
                base_tgt = (h[pos_mask] * w_t).sum(-1) * LOGIT_SCALE
                pre_r = base_tgt + (delta[pos_mask] * w_t).sum(-1) * LOGIT_SCALE
                pre_w = base_tgt + (dw * w_t).sum(-1) * LOGIT_SCALE
                lr = softcap(pre_r)
                lw = softcap(pre_w)
                # non-saturating softplus contrast: right target logit > wrong by margin
                contrast = F.softplus(-(lr - lw - args.contrast_margin)).mean()
            else:
                contrast = torch.zeros((), device=device)
            gate_loss = F.binary_cross_entropy_with_logits(
                z_all, y_all, pos_weight=torch.tensor(6.0, device=device))

            loss = ce_loss + args.kl_weight * kl_loss + args.gate_weight * gate_loss + args.contrast_weight * contrast
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            ep_loss["loss"] += float(loss.item())
            ep_loss["ce"] += float(ce_loss.item())
            ep_loss["kl"] += float(kl_loss.item())
            ep_loss["gate"] += float(gate_loss.item())
            ep_loss["contrast"] += float(contrast.item())
            nb += 1

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            ev = evaluate()
            gp, gn, gw = ev["gp"], ev["gn"], ev["g_wrong"]
            tau, fp, fn = calibrate_tau(gp, gn)
            print(f"ep {epoch:3d} loss {ep_loss['loss']/nb:.3f} ce {ep_loss['ce']/nb:.3f} "
                  f"kl {ep_loss['kl']/nb:.3f} gate {ep_loss['gate']/nb:.3f} "
                  f"ctr {ep_loss['contrast']/nb:.3f} | pos@{tau:.3f} "
                  f"p5={float(torch.quantile(gp,0.05)):.3f} p50={float(gp.median()):.3f} "
                  f"| wrong_p95={float(torch.quantile(gw,0.95)):.3f} neg_p95={float(torch.quantile(gn,0.95)):.3f} maxneg={float(gn.max()):.3f} "
                  f"| acc={ev['pos_top1']:.3f} fp={fp:.5f} fn={fn:.3f} [{time.time()-t0:.0f}s]",
                  flush=True)

    ev = evaluate()
    gp, gn, gw = ev["gp"], ev["gn"], ev["g_wrong"]
    tau, fp, fn = calibrate_tau(gp, gn)

    model.eval()
    with torch.no_grad():
        # gate active at tau across all (example, row) pairs
        with torch.no_grad():
            g_all = ev["g_all"]
            active_all = g_all >= tau
            pos_active = float(active_all[pos_idx, rows[pos_idx] - 1].float().mean())
            wrong_active = float(active_all[pos_idx, wrong_row[pos_idx] - 1].float().mean())
            neg_active = float(active_all[nonpos_idx].float().mean()) if len(nonpos_idx) else 0.0
            hard_neg_pairs = g_all[hard_neg_idx] if len(hard_neg_idx) else g_all[:0]
            hard_neg_active = float((hard_neg_pairs >= tau).float().mean()) if len(hard_neg_idx) else 0.0

            # recompute full-dataset adapted logits/gates for the final report
            k, v = model.kv(rows, H_t)
            z = model.gate_logit(H_t, k)
            z = torch.where(rows > 0, z, torch.full_like(z, -30.0))
            active = (torch.sigmoid(z) >= tau) & (rows > 0)
            delta, g = model.delta_from_kv(z, v)
            delta = torch.where((rows > 0).unsqueeze(-1), delta, torch.zeros_like(delta))

        # export table
        en = rms_norm(model.e, model.norm_e)
        k_all = F.linear(en, model.w_key)
        kn = rms_norm(k_all, model.norm_k)
        k_final = model.norm_h.unsqueeze(0) * kn
        k_final[0].zero_()
        k_final = k_final.detach().float().cpu().numpy()
        en_np = en.detach().float().cpu().numpy().copy()
        en_np[0] = 0.0
        gamma = float(model.gamma.item())
        gate_bias = float(model.gate_bias.item())

        trig_map = {int(k): int(v) for k, v in manifest["trigger_map"].items()}
        triggers = sorted(trig_map.items())
        out = Path(args.out)
        if args.context_mod:
            # ENG4: context-modulated value. v(h) = W_val (en * (1 + tanh(W_ctx hn)))
            # norm_h is folded into W_ctx columns so runtime only needs raw RMSNorm(h).
            w_ctx = (model.w_ctx.detach().float() * model.norm_h.detach().float().unsqueeze(0)).cpu().numpy()
            w_val = model.w_val.detach().float().cpu().numpy()
            with out.open("wb") as fh:
                fh.write(b"ENG4")
                fh.write(np.uint32(n_facts + 1).tobytes())
                fh.write(np.uint32(D_MODEL).tobytes())
                fh.write(np.uint32(D_ENGRAM).tobytes())
                fh.write(np.uint32(len(triggers)).tobytes())
                for tok, row in triggers:
                    fh.write(np.uint32(tok).tobytes())
                    fh.write(np.uint32(row).tobytes())
                fh.write(np.float32(gate_bias).tobytes())
                fh.write(np.float32(gamma).tobytes())
                fh.write(np.float32(tau).tobytes())
                fh.write(w_ctx.astype("<f4").tobytes())
                fh.write(w_val.astype("<f4").tobytes())
                fh.write(k_final.astype("<f4").tobytes())
                fh.write(en_np.astype("<f4").tobytes())
            print("wrote", out, out.stat().st_size, "bytes (ENG4)")
        else:
            v_all = F.linear(en, model.w_val)
            v_final = v_all.clone()
            v_final[0].zero_()
            v_final = v_final.detach().float().cpu().numpy()
            with out.open("wb") as fh:
                fh.write(b"ENG3")
                fh.write(np.uint32(n_facts + 1).tobytes())
                fh.write(np.uint32(D_MODEL).tobytes())
                fh.write(np.uint32(len(triggers)).tobytes())
                for tok, row in triggers:
                    fh.write(np.uint32(tok).tobytes())
                    fh.write(np.uint32(row).tobytes())
                fh.write(np.float32(gate_bias).tobytes())
                fh.write(np.float32(gamma).tobytes())
                fh.write(np.float32(tau).tobytes())
                for r in range(n_facts + 1):
                    fh.write(k_final[r].astype("<f4").tobytes())
                    fh.write(v_final[r].astype("<f4").tobytes())
            print("wrote", out, out.stat().st_size, "bytes (ENG3)")

        # final accuracy + target logit margin on positives (chunked)
        acc = adapted_pos_accuracy(delta)
        base_acc = float((base_top1[pos_idx] == targets[pos_idx]).float().mean())
        # active-gated logits too
        active_delta = delta * active.unsqueeze(-1).float()
        acc_hard = adapted_pos_accuracy(active_delta)
        print(f"final: tau={tau:.4f} gamma={gamma:.4f} bias={gate_bias:.4f} "
              f"pos_acc={acc:.3f} hard_gate_acc={acc_hard:.3f} base_acc={base_acc:.3f} "
              f"pos_active={pos_active:.3f} hardneg_active={hard_neg_active:.4f} "
              f"nonpos_active={neg_active:.5f} wrong_active={wrong_active:.5f}")

        metrics = {
            "n_facts": n_facts,
            "n_positive_examples": int(len(pos_idx)),
            "n_negative_examples": int(len(neg_idx)),
            "n_hard_negatives": int(len(hard_neg_idx)),
            "n_engram_rows": n_facts + 1,
            "trigger_overlaps": manifest.get("trigger_overlaps", []),
            "tau": tau,
            "gamma": gamma,
            "gate_bias": gate_bias,
            "pos_acc_soft": acc,
            "pos_acc_hard_gate": acc_hard,
            "base_pos_acc": base_acc,
            "pos_active_rate": pos_active,
            "hard_neg_active_rate": hard_neg_active,
            "nonpos_active_rate": neg_active,
            "shuffled_wrong_active_rate": wrong_active,
            "gate_scores": {
                "pos_min": float(gp.min()), "pos_p5": float(torch.quantile(gp, 0.05)),
                "pos_p50": float(gp.median()), "pos_max": float(gp.max()),
                "wrong_p95": float(torch.quantile(gw, 0.95)), "wrong_max": float(gw.max()),
                "allneg_p95": float(torch.quantile(gn, 0.95)), "allneg_max": float(gn.max()),
            },
            "calibration": {"fp_rate": fp, "fn_rate": fn},
            "out": str(out),
            "epochs": args.epochs,
            "lr": args.lr,
            "kl_weight": args.kl_weight,
            "gate_weight": args.gate_weight,
            "contrast_weight": args.contrast_weight,
            "contrast_margin": args.contrast_margin,
        }
        Path(args.metrics_out).write_text(json.dumps(metrics, indent=2))
        torch.save({
            "state_dict": model.state_dict(),
            "n_facts": n_facts,
            "tau": tau,
            "args": vars(args),
            "metrics": metrics,
        }, args.checkpoint)
        print("wrote", args.metrics_out, args.checkpoint)


if __name__ == "__main__":
    main()
