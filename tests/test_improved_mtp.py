"""Phase 2A Verification Suite for Causal Sequential MTP (Seq-MTP) & Self-Speculative Eval.

Verifies all mandatory mathematical, causal, architectural, and decoding invariants:
  1. Zero future-token leakage:
       - Perturbing x_{t+i} (and any x_s for s >= t+i) leaves z_t^{(i)} bit-identical
         across all 3 modes (full, no_cond, tied).
       - Perturbing x_{t+i-1} changes z_t^{(i)} in full/tied and leaves it bit-identical
         in no_cond.
       - Free-running evaluation leaves all heads 1..4 bit-identical when x_{t+1:} changes.
  2. Tail + padding cumulative valid-position masking (v_{b,t}^{(i)} = prod_{j=0}^{i} m_{b,t+j}):
       - Tail, right-pad, and internal-pad positions yield exact 0.0 loss delta & 0.0 grad.
  3. Gradient flow & checkpointed == plain exact gradient parity across all 3 modes.
  4. Zero auxiliary weight parity with BaseNTPModel (proves no double-norm on Head 1).
  5. Exact 5-model parameter assertions:
       - params(no_cond) == params(full) to the exact integer
       - params(tied) < params(std_mtp)
  6. Self-speculative greedy decoding with DynamicCache rollback:
       - 100% exact token-for-token parity with standard greedy Head-1 decoding for
         Standard MTP and all 3 Seq-MTP modes, with tau in [1.0, 4.0].
"""

from __future__ import annotations

import copy

import pytest
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import LlamaConfig

from src.evaluation.mtp_eval import (
    benchmark_self_speculative_decoding,
    evaluate_free_running_mtp,
    greedy_decode_head1,
    self_speculative_decode_greedy,
)
from src.models.base_ntp import BaseNTPModel
from src.models.improved_mtp import SeqMTPModel
from src.models.losses import compute_chain_valid_mask, compute_shifted_masked_ce
from src.models.standard_mtp import StandardMTPModel


def _tiny_llama_config() -> LlamaConfig:
    return LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )


class _TinyBatchDataset(Dataset):
    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask

    def __len__(self) -> int:
        return int(self.input_ids.size(0))

    def __getitem__(self, idx: int):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }


@pytest.mark.parametrize("mode", ["full", "no_cond", "tied"])
def test_zero_future_token_leakage_and_conditioning_sensitivity(mode: str) -> None:
    """Perturbing x_{t+i} leaves z_t^(i) bit-identical; x_{t+i-1} affects full/tied only."""
    torch.manual_seed(17)
    cfg = _tiny_llama_config()
    model = SeqMTPModel(
        num_heads=4,
        mode=mode,
        from_config_only=True,
        config_override=cfg,
    ).eval()

    B, L = 2, 14
    input_ids = torch.randint(0, cfg.vocab_size, (B, L))
    attention_mask = torch.ones((B, L), dtype=torch.long)

    base_tf = model.predict_all_heads(input_ids, attention_mask, teacher_forced=True)
    t = 3

    # 1. Teacher-forced strict causality: perturbing target x_{t+i} (and all s >= t+i)
    #    must leave z_t^{(i)} BIT-IDENTICAL for every head i in {1, 2, 3, 4}.
    for offset in (1, 2, 3, 4):
        perturbed_future = input_ids.clone()
        perturbed_future[:, t + offset :] = (perturbed_future[:, t + offset :] + 1) % cfg.vocab_size
        tf_pert = model.predict_all_heads(perturbed_future, attention_mask, teacher_forced=True)
        assert torch.equal(base_tf[offset][:, t, :], tf_pert[offset][:, t, :]), (
            f"Future-token leakage detected in mode={mode} at head={offset}, t={t}!"
        )

    # 2. Conditioning sensitivity: perturbing x_{t+i-1} for i in {2, 3, 4} MUST change
    #    z_t^{(i)} in full/tied and MUST leave z_t^{(i)} BIT-IDENTICAL in no_cond.
    for offset in (2, 3, 4):
        perturbed_cond = input_ids.clone()
        perturbed_cond[:, t + offset - 1] = (perturbed_cond[:, t + offset - 1] + 7) % cfg.vocab_size
        tf_cond = model.predict_all_heads(perturbed_cond, attention_mask, teacher_forced=True)
        max_diff = (base_tf[offset][:, t, :] - tf_cond[offset][:, t, :]).abs().max().item()
        if mode == "no_cond":
            assert torch.equal(base_tf[offset][:, t, :], tf_cond[offset][:, t, :]), (
                f"no_cond leaked conditioning token x_{{t+{offset-1}}} (max_diff={max_diff})"
            )
        else:
            assert max_diff > 1e-4, (
                f"mode={mode} head={offset} failed to condition on x_{{t+{offset-1}}} (max_diff={max_diff})"
            )

    # 3. Free-running zero-leakage: perturbing ANY token strictly after t (x_{t+1:})
    #    must leave ALL free-running heads 1..4 at position t BIT-IDENTICAL.
    base_fr = model.predict_all_heads(input_ids, attention_mask, teacher_forced=False)
    perturbed_after_t = input_ids.clone()
    perturbed_after_t[:, t + 1 :] = (perturbed_after_t[:, t + 1 :] + 3) % cfg.vocab_size
    fr_pert = model.predict_all_heads(perturbed_after_t, attention_mask, teacher_forced=False)
    for offset in (1, 2, 3, 4):
        assert torch.equal(base_fr[offset][:, t, :], fr_pert[offset][:, t, :]), (
            f"Free-running leakage at mode={mode}, head={offset}, t={t}!"
        )


def test_chain_valid_mask_tail_and_padding_zero_loss_and_grad() -> None:
    """Cumulative mask v_{b,t}^{(i)} = prod_{j=0}^{i} m_{b,t+j} zeroes tail + pad loss & grad."""
    B, L, V = 2, 10, 24
    torch.manual_seed(23)
    input_ids = torch.randint(0, V, (B, L))
    # Row 0: 6 valid tokens (0..5), 4 right pads (6..9)
    # Row 1: internal pad at index 4 + right pad at index 9
    # Notice for Row 1, t=3, offset=2: m[3]=1, m[4]=0, m[5]=1 -> MUST BE INVALID under chain mask!
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 1, 1, 1, 1, 0],
        ],
        dtype=torch.long,
    )

    for offset in (1, 2, 3, 4):
        logits = torch.randn((B, L, V), requires_grad=True)
        loss, n_valid = compute_shifted_masked_ce(
            logits=logits,
            input_ids=input_ids,
            offset=offset,
            attention_mask=attention_mask,
            require_contiguous_valid=True,
        )

        # Manual exact cumulative product mask: all j in 0..offset must have m[b, t+j] == 1.
        expected_valid = torch.zeros((B, L), dtype=torch.bool)
        for b in range(B):
            for t in range(L - offset):
                if all(int(attention_mask[b, t + j].item()) == 1 for j in range(offset + 1)):
                    expected_valid[b, t] = True

        chain_mask = compute_chain_valid_mask(attention_mask, offset=offset)
        assert torch.equal(chain_mask, expected_valid[:, : L - offset])
        assert int(n_valid.item()) == int(expected_valid.sum().item())

        # Explicitly verify internal-pad exclusion on Row 1 when offset >= 2.
        if offset >= 2:
            assert not bool(expected_valid[1, 3].item())

        # Perturbing all invalid positions (tail + padded) must change loss by exact 0.0.
        perturbed = logits.detach().clone()
        perturbed[~expected_valid] += 999.0
        loss_p, n_valid_p = compute_shifted_masked_ce(
            logits=perturbed,
            input_ids=input_ids,
            offset=offset,
            attention_mask=attention_mask,
            require_contiguous_valid=True,
        )
        assert int(n_valid_p.item()) == int(n_valid.item())
        assert torch.allclose(loss, loss_p, atol=0.0, rtol=0.0)

        # Backward: every invalid position must receive exact 0.0 gradient.
        loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()
        assert torch.all(logits.grad[~expected_valid] == 0.0), (
            f"Gradient leaked to tail/padded position for offset={offset}"
        )
        assert torch.all(logits.grad[expected_valid].abs().sum(dim=-1) > 0.0)


@pytest.mark.parametrize("mode", ["full", "no_cond", "tied"])
@pytest.mark.parametrize("checkpoint_head_loss", [False, True])
def test_seq_mtp_gradient_flow_all_three_modes(mode: str, checkpoint_head_loss: bool) -> None:
    """Confirm clean finite gradient flow across backbone and sequential stages in all 3 modes."""
    torch.manual_seed(42)
    cfg = _tiny_llama_config()
    d = cfg.hidden_size
    model = SeqMTPModel(
        num_heads=4,
        loss_weights=[1.0, 0.5, 0.25, 0.125],
        normalize_weights=True,
        checkpoint_head_loss=checkpoint_head_loss,
        mode=mode,
        from_config_only=True,
        config_override=cfg,
    ).train()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[0, 12:] = 0

    out = model(input_ids=input_ids, attention_mask=attention_mask, return_logits=False)
    assert torch.isfinite(out.loss)
    assert set(out.head_losses.keys()) == {1, 2, 3, 4}

    expected_total = sum(w * out.head_losses[i] for i, w in enumerate(model.loss_weights, start=1))
    assert torch.allclose(out.loss.detach(), expected_total, atol=1e-6, rtol=1e-5)

    out.loss.backward()

    issues = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            issues.append(f"{name}: None")
            continue
        if not torch.isfinite(param.grad).all():
            issues.append(f"{name}: non-finite")
            continue

        if mode == "no_cond" and name.endswith(".norm_e.weight"):
            # Zeroed conditioning slice must produce exact 0 gradient on norm_e.
            if not torch.all(param.grad == 0.0):
                issues.append(f"{name}: expected zero grad in no_cond")
            continue

        if param.grad.abs().sum().item() == 0.0:
            issues.append(f"{name}: all-zero")

        if mode == "no_cond" and name.endswith(".proj.weight"):
            # Right half (embedding slice) receives exact zero grad; left half receives non-zero grad.
            assert torch.all(param.grad[:, d:] == 0.0)
            assert param.grad[:, :d].abs().sum().item() > 0.0

    assert not issues, f"Gradient flow issues in mode={mode}, ckpt={checkpoint_head_loss}: {issues}"


@pytest.mark.parametrize("mode", ["full", "no_cond", "tied"])
def test_seq_mtp_checkpointed_matches_plain_exactly(mode: str) -> None:
    """Checkpointed head loss (use_reentrant=False) must match uncheckpointed grads exactly."""
    torch.manual_seed(99)
    cfg = _tiny_llama_config()
    m_plain = SeqMTPModel(
        num_heads=4,
        loss_weights=[1.0, 0.5, 0.25, 0.125],
        checkpoint_head_loss=False,
        mode=mode,
        from_config_only=True,
        config_override=cfg,
    ).train()
    m_ckpt = copy.deepcopy(m_plain)
    m_ckpt.checkpoint_head_loss = True

    input_ids = torch.randint(0, cfg.vocab_size, (2, 14))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, 10:] = 0

    out_plain = m_plain(input_ids, attention_mask)
    out_ckpt = m_ckpt(input_ids, attention_mask)
    assert torch.allclose(out_plain.loss, out_ckpt.loss, atol=1e-6, rtol=1e-5)

    out_plain.loss.backward()
    out_ckpt.loss.backward()
    for (n1, p1), (n2, p2) in zip(m_plain.named_parameters(), m_ckpt.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5), (
            f"Checkpointed vs. plain grad mismatch on {n1} (mode={mode})"
        )


@pytest.mark.parametrize("mode", ["full", "no_cond", "tied"])
def test_seq_mtp_zero_aux_weights_exact_parity_with_base_ntp(mode: str) -> None:
    """SeqMTP(w=[1,0,0,0]) must match BaseNTPModel logits, loss, and backbone grads."""
    torch.manual_seed(123)
    cfg = _tiny_llama_config()
    base = BaseNTPModel(from_config_only=True, config_override=cfg).train()
    seq = SeqMTPModel(
        num_heads=4,
        loss_weights=[1.0, 0.0, 0.0, 0.0],
        normalize_weights=True,
        checkpoint_head_loss=False,
        mode=mode,
        from_config_only=True,
        config_override=cfg,
    ).train()
    seq.model.load_state_dict(base.model.state_dict())

    input_ids = torch.randint(0, cfg.vocab_size, (2, 12))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[0, 9:] = 0

    base_out = base(input_ids, attention_mask, return_logits=True)
    seq_out = seq(input_ids, attention_mask, return_logits=True)

    assert torch.allclose(seq_out.head1_logits, base_out.head1_logits, atol=1e-6, rtol=1e-5)
    assert torch.allclose(seq_out.loss, base_out.loss, atol=1e-6, rtol=1e-5)

    base_out.loss.backward()
    seq_out.loss.backward()
    for (nb, pb), (ns, ps) in zip(base.model.named_parameters(), seq.model.named_parameters()):
        assert nb == ns
        assert torch.allclose(ps.grad, pb.grad, atol=1e-6, rtol=1e-5), f"Backbone grad mismatch on {nb}"
    for name, p in seq.seq_stages.named_parameters():
        assert p.grad is None, f"Zero-weighted SeqMTP stage param {name} should have None grad"


def test_five_model_exact_parameter_assertions_and_lr_groups() -> None:
    """Verify params(no_cond) == params(full), params(tied) < params(std_mtp), and LR groups."""
    cfg = _tiny_llama_config()
    d = cfg.hidden_size

    base = BaseNTPModel(from_config_only=True, config_override=cfg)
    std = StandardMTPModel(num_heads=4, from_config_only=True, config_override=cfg)
    full = SeqMTPModel(num_heads=4, mode="full", from_config_only=True, config_override=cfg)
    no_cond = SeqMTPModel(num_heads=4, mode="no_cond", from_config_only=True, config_override=cfg)
    tied = SeqMTPModel(num_heads=4, mode="tied", from_config_only=True, config_override=cfg)

    p_base = base.count_parameters()
    p_std = std.count_parameters()
    p_full = full.count_parameters()
    p_no_cond = no_cond.count_parameters()
    p_tied = tied.count_parameters()

    # Exact closed-form checks.
    assert p_std["mtp_head_total"] == 3 * (2 * d * d + 2 * d)
    assert p_full["mtp_head_total"] == 3 * (4 * d * d + 4 * d)
    assert p_no_cond["mtp_head_total"] == 3 * (4 * d * d + 4 * d)
    assert p_tied["mtp_head_total"] == 1 * (4 * d * d + 4 * d)

    # Mandatory architectural parameter assertions.
    assert p_no_cond["total"] == p_full["total"]
    assert p_no_cond["mtp_head_total"] == p_full["mtp_head_total"]
    assert p_tied["total"] < p_std["total"]
    assert p_tied["mtp_head_total"] < p_std["mtp_head_total"]

    # LR group verification on SeqMTPModel.
    groups = full.parameter_groups(backbone_lr=5e-5, head_lr=2e-4, weight_decay=0.01)
    by_name = {g["group_name"]: g for g in groups}
    assert by_name["backbone_decay"]["lr"] == 5e-5
    assert by_name["backbone_decay"]["weight_decay"] == 0.01
    assert by_name["backbone_no_decay"]["lr"] == 5e-5
    assert by_name["backbone_no_decay"]["weight_decay"] == 0.0
    assert by_name["mtp_head_decay"]["lr"] == 2e-4
    assert by_name["mtp_head_decay"]["weight_decay"] == 0.01
    assert by_name["mtp_head_no_decay"]["lr"] == 2e-4
    assert by_name["mtp_head_no_decay"]["weight_decay"] == 0.0


@pytest.mark.parametrize("variant", ["std_mtp", "seq_full", "seq_no_cond", "seq_tied"])
def test_free_running_eval_and_self_speculative_greedy_parity(variant: str) -> None:
    """Verify free-running eval structure and 100% exact greedy self-speculative parity."""
    torch.manual_seed(314)
    cfg = _tiny_llama_config()
    if variant == "std_mtp":
        model = StandardMTPModel(num_heads=4, from_config_only=True, config_override=cfg).eval()
    else:
        mode = variant.replace("seq_", "")
        model = SeqMTPModel(num_heads=4, mode=mode, from_config_only=True, config_override=cfg).eval()

    # 1. Free-running evaluator check on tiny dataset.
    ids = torch.randint(0, cfg.vocab_size, (4, 16))
    mask = torch.ones_like(ids)
    loader = DataLoader(_TinyBatchDataset(ids, mask), batch_size=2, shuffle=False)
    fr = evaluate_free_running_mtp(model, loader, device=torch.device("cpu"), amp_dtype=None)
    assert fr["evaluation_mode"] == "free_running_zero_leakage"
    assert set(fr["free_running_per_head_top1_accuracy"].keys()) == {"head_1", "head_2", "head_3", "head_4"}
    assert "free_running_mean_future_top1_accuracy" in fr
    if variant.startswith("seq_"):
        assert "teacher_forced_diagnostic_per_head_loss" in fr

    # 2. Greedy self-speculative decoding parity with DynamicCache.crop() rollback.
    prompts = [
        torch.randint(0, cfg.vocab_size, (1, 10)),
        torch.randint(0, cfg.vocab_size, (1, 12)),
        torch.randint(0, cfg.vocab_size, (1, 8)),
    ]
    for prompt in prompts:
        greedy_toks, _ = greedy_decode_head1(model, prompt, max_new_tokens=18, amp_dtype=None)
        spec_toks, spec_stats = self_speculative_decode_greedy(model, prompt, max_new_tokens=18, amp_dtype=None)
        assert spec_toks == greedy_toks, f"Parity mismatch for {variant}: {spec_toks} != {greedy_toks}"
        assert 1.0 <= spec_stats["mean_acceptance_length"] <= 4.0
        assert spec_stats["per_depth_acceptance_rate"]["depth_1"] == 1.0

    bench = benchmark_self_speculative_decoding(
        model=model,
        prompts=prompts,
        device=torch.device("cpu"),
        max_new_tokens=15,
        amp_dtype=None,
        warmup_prompts=1,
        strict_parity=True,
    )
    assert bench["exact_parity_prompt_rate"] == 1.0
    assert bench["exact_parity_token_rate"] == 1.0
    assert 1.0 <= bench["mean_acceptance_length_tau"] <= 4.0
    assert bench["per_depth_acceptance_rate"]["depth_1"] == 1.0
