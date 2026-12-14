"""Fast GPU pass to measure exact Teacher-Forced Head 1..4 Top-1 diagnostic accuracy.

Appends ``teacher_forced_diagnostic_per_head_top1_accuracy`` and
``teacher_forced_diagnostic_mean_future_top1_accuracy`` directly into each
Seq-MTP checkpoint's existing ``mtp_eval.json`` (strictly tagged as training
diagnostic only — never mixed with free-running evaluation metrics).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import build_model_from_config
from src.data.wikitext103 import PackedBlockDataset
from src.models.losses import compute_chain_valid_mask, compute_shifted_masked_ce
from src.utils.reproducibility import get_device, load_yaml, resolve_amp_dtype, save_json

TARGETS = {
    "seq_mtp_seed42": (
        "configs/improved_mtp.yaml",
        "checkpoints/phase2/seq_mtp_seed42/best.pt",
        "results/phase2/seq_mtp_seed42/mtp_eval.json",
    ),
    "seq_mtp_no_cond_seed42": (
        "configs/ablations/seq_mtp_no_cond.yaml",
        "checkpoints/phase2/seq_mtp_no_cond_seed42/best.pt",
        "results/phase2/seq_mtp_no_cond_seed42/mtp_eval.json",
    ),
    "seq_mtp_tied_seed42": (
        "configs/ablations/seq_mtp_tied.yaml",
        "checkpoints/phase2/seq_mtp_tied_seed42/best.pt",
        "results/phase2/seq_mtp_tied_seed42/mtp_eval.json",
    ),
    "seq_mtp_seed123": (
        "configs/improved_mtp.yaml",
        "checkpoints/phase2/seq_mtp_seed123/best.pt",
        "results/phase2/seq_mtp_seed123/mtp_eval.json",
    ),
    "seq_mtp_seed456": (
        "configs/improved_mtp.yaml",
        "checkpoints/phase2/seq_mtp_seed456/best.pt",
        "results/phase2/seq_mtp_seed456/mtp_eval.json",
    ),
}


@torch.no_grad()
def eval_tf_top1(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> Tuple[Dict[str, float], Dict[str, float], float]:
    model.eval()
    num_heads = int(getattr(model, "num_heads", 4))
    use_amp = device.type == "cuda" and amp_dtype is not None
    nll_sums = {i: 0.0 for i in range(1, num_heads + 1)}
    correct_counts = {i: 0 for i in range(1, num_heads + 1)}
    token_counts = {i: 0 for i in range(1, num_heads + 1)}

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        seq_len = input_ids.size(1)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            h_prev = model.get_backbone_hidden(input_ids=input_ids, attention_mask=attention_mask)
            logits_1 = model.model.lm_head(h_prev)

        loss_1, valid_1 = compute_shifted_masked_ce(
            logits_1, input_ids, offset=1, attention_mask=attention_mask, require_contiguous_valid=True
        )
        m1 = compute_chain_valid_mask(attention_mask, offset=1)
        c1 = int(((logits_1[:, :-1, :].argmax(dim=-1) == input_ids[:, 1:]) & m1).sum().item())
        n1 = int(valid_1.item())
        nll_sums[1] += float(loss_1.item()) * n1
        correct_counts[1] += c1
        token_counts[1] += n1
        del logits_1

        for offset in range(2, num_heads + 1):
            valid_len = seq_len - offset
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                h_in = h_prev[:, :valid_len, :]
                cond_ids = None if getattr(model, "zero_cond", False) else input_ids[:, offset - 1 : offset - 1 + valid_len]
                h_i = model.step_head(h_in, cond_ids, offset=offset)
                logits_i = model.model.lm_head(h_i)

            loss_i, valid_i = compute_shifted_masked_ce(
                logits_i, input_ids, offset=offset, attention_mask=attention_mask, require_contiguous_valid=True
            )
            mi = compute_chain_valid_mask(attention_mask, offset=offset)
            ci = int(((logits_i[:, :valid_len, :].argmax(dim=-1) == input_ids[:, offset:]) & mi).sum().item())
            ni = int(valid_i.item())
            nll_sums[offset] += float(loss_i.item()) * ni
            correct_counts[offset] += ci
            token_counts[offset] += ni
            h_prev = h_i
            del logits_i

    losses = {f"head_{h}": round(nll_sums[h] / max(1, token_counts[h]), 6) for h in range(1, num_heads + 1)}
    accs = {f"head_{h}": round(correct_counts[h] / max(1, token_counts[h]), 6) for h in range(1, num_heads + 1)}
    mean_fut = round(sum(correct_counts[h] / max(1, token_counts[h]) for h in range(2, num_heads + 1)) / (num_heads - 1), 6)
    return losses, accs, mean_fut


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect exact Teacher-Forced Top-1 diagnostic accuracy.")
    parser.add_argument("--keys", nargs="+", required=True, choices=list(TARGETS.keys()))
    args = parser.parse_args()

    device = get_device()
    amp_dtype, _ = resolve_amp_dtype("auto", device=device)

    val_ds = PackedBlockDataset("data/wikitext103_smollm2/val_blocks.npy")
    test_ds = PackedBlockDataset("data/wikitext103_smollm2/test_blocks.npy")
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)

    for key in args.keys:
        cfg_path, ckpt_path, eval_path = TARGETS[key]
        t0 = time.perf_counter()
        with open(eval_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        cfg = load_yaml(cfg_path)
        model = build_model_from_config(cfg).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

        val_loss, val_acc, val_mean = eval_tf_top1(model, val_loader, device, amp_dtype)
        test_loss, test_acc, test_mean = eval_tf_top1(model, test_loader, device, amp_dtype)

        data["free_running_validation"]["teacher_forced_diagnostic_per_head_top1_accuracy"] = val_acc
        data["free_running_validation"]["teacher_forced_diagnostic_mean_future_top1_accuracy"] = val_mean
        data["free_running_test"]["teacher_forced_diagnostic_per_head_top1_accuracy"] = test_acc
        data["free_running_test"]["teacher_forced_diagnostic_mean_future_top1_accuracy"] = test_mean
        save_json(data, eval_path)

        dt = time.perf_counter() - t0
        print(
            f"[TF Diag] {key}: test TF loss={test_loss} | test TF acc={test_acc} | mean_fut={test_mean*100:.2f}% ({dt:.1f}s)",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
