"""Causal Sequential Multi-Token Prediction (Seq-MTP) model (DeepSeek-V3 & EAGLE inspired).

Mathematical formulation:
  Given input sequence ``x = (x_0, ..., x_{L-1})`` with attention mask ``m``:
    1. Shared causal Transformer trunk computes already-normalized hidden states
       ``h^{(1)} = model.model(x, m).last_hidden_state`` (shape ``[B, L, d]``).
    2. Head 1 (offset ``i = 1``, NO double-norm) feeds ``h^{(1)}`` directly into
       the shared tied unembedding matrix ``W_U``:
           ``z_t^{(1)} = W_U h_t^{(1)}``
       guaranteeing exact initialization parity with ``BaseNTPModel`` and
       ``StandardMTPModel``.
    3. Sequential causal heads ``i in {2, ..., k}`` fuse the previous depth's
       hidden state ``h_t^{(i-1)}`` with the shared token embedding
       ``Emb(x_{t+i-1})`` via:
           ``u_t^{(i)} = W_{proj,i}([RMSNorm(h_t^{(i-1)}); RMSNorm(Emb(x_{t+i-1}))])``
           ``h_t^{(i)} = MTPBlock_i(u_t^{(i)}),   z_t^{(i)} = W_U h_t^{(i)}``
       reusing the exact locked ``MTPResidualBlock`` from ``src/models/mtp_blocks.py``
       (no redundant extra ``RMSNorm`` after ``MTPResidualBlock``).
    4. Enforces strict causality and cumulative valid-position masking:
           ``v_{b,t}^{(i)} = prod_{j=0}^{i} m_{b,t+j}``
       (tail positions ``t + i >= L`` and padded source/intermediate/target pairs
       map to ``ignore_index = -100`` and contribute exact zero loss & gradient).
    5. Supports three controlled modes sharing identical code:
       - ``"full"``: Independent ``(W_proj,i, MTPBlock_i)`` per depth ``i = 2..k``.
       - ``"no_cond"``: Ablation 1 — exact same parameter count as ``"full"``,
         zeroing out the ``Emb(x_{t+i-1})`` conditioning slice.
       - ``"tied"``: Ablation 2 — shares ONE ``(W_proj, MTPBlock)`` stage across
         all depths ``i = 2..k`` (~1.33M extra params, fewer than Standard MTP).
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig

from .base_ntp import BaseNTPModel, LMOutput
from .losses import compute_shifted_masked_ce
from .mtp_blocks import MTPResidualBlock

VALID_SEQ_MTP_MODES = ("full", "no_cond", "tied")


class SeqMTPStage(nn.Module):
    """Single causal sequential fusion + residual transformation stage for depth ``i >= 2``.

    Computes:
        ``u = W_proj([RMSNorm_h(h_prev); RMSNorm_e(token_emb)])``
        ``h_out = MTPResidualBlock(u)``

    Parameter count for hidden size ``d``:
      - ``norm_h``: ``d``
      - ``norm_e``: ``d``
      - ``proj`` (``2d -> d``, no bias): ``2 * d^2``
      - ``block`` (``MTPResidualBlock``): ``2 * d^2 + 2 * d``
      - Total: ``4 * d^2 + 4 * d`` (``1,329,408`` params for ``d = 576``).
    """

    def __init__(self, hidden_size: int, rms_norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.norm_h = nn.RMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.norm_e = nn.RMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.proj = nn.Linear(2 * self.hidden_size, self.hidden_size, bias=False)
        self.block = MTPResidualBlock(self.hidden_size, rms_norm_eps=rms_norm_eps)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)

    def forward(
        self,
        h_prev: torch.Tensor,
        token_emb: torch.Tensor | None = None,
        zero_cond: bool = False,
    ) -> torch.Tensor:
        """Fuse previous hidden state with conditioning token embedding.

        Args:
            h_prev: Previous depth hidden state ``h^{(i-1)}`` of shape ``[B, T, d]``.
            token_emb: Shared token embeddings ``Emb(x_{t+i-1})`` of shape ``[B, T, d]``.
                Ignored when ``zero_cond=True``.
            zero_cond: If True (Ablation 1), zeroes out the token embedding slice while
                preserving the exact parameter count and module structure.
        """
        if not torch.is_autocast_enabled():
            target_dtype = self.proj.weight.dtype
            if h_prev.dtype != target_dtype:
                h_prev = h_prev.to(target_dtype)
            if token_emb is not None and token_emb.dtype != target_dtype:
                token_emb = token_emb.to(target_dtype)

        h_norm = self.norm_h(h_prev)
        if zero_cond:
            # Zero out conditioning slice strictly; pass zeros through norm_e so
            # parameter structure matches "full" to the exact integer with zero leakage.
            e_norm = self.norm_e(torch.zeros_like(h_norm))
        else:
            if token_emb is None:
                raise ValueError("token_emb must be provided when zero_cond=False")
            e_norm = self.norm_e(token_emb)
        fused = torch.cat([h_norm, e_norm], dim=-1)
        u = self.proj(fused)
        return self.block(u)


class SeqMTPModel(BaseNTPModel):
    """Causal Sequential Multi-Token Prediction model (``full``, ``no_cond``, ``tied``)."""

    def __init__(
        self,
        pretrained_name: str = "HuggingFaceTB/SmolLM2-135M",
        num_heads: int = 4,
        loss_weights: Sequence[float] = (1.0, 0.5, 0.25, 0.125),
        normalize_weights: bool = True,
        checkpoint_head_loss: bool = True,
        mode: str = "full",
        from_config_only: bool = False,
        config_override: AutoConfig | None = None,
        local_model_dir: str | None = None,
    ) -> None:
        super().__init__(
            pretrained_name=pretrained_name,
            from_config_only=from_config_only,
            config_override=config_override,
            local_model_dir=local_model_dir,
        )
        if num_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {num_heads}")
        if len(loss_weights) != num_heads:
            raise ValueError(
                f"len(loss_weights) ({len(loss_weights)}) must equal num_heads ({num_heads})"
            )
        if any(w < 0.0 for w in loss_weights):
            raise ValueError(f"loss_weights must be non-negative, got {loss_weights}")
        if mode not in VALID_SEQ_MTP_MODES:
            raise ValueError(f"mode must be one of {VALID_SEQ_MTP_MODES}, got {mode!r}")

        self.num_heads = int(num_heads)
        self.mode = str(mode)
        self.zero_cond = self.mode == "no_cond"
        self.raw_loss_weights = [float(w) for w in loss_weights]
        self.normalize_weights = bool(normalize_weights)
        self.checkpoint_head_loss = bool(checkpoint_head_loss)

        weight_sum = sum(self.raw_loss_weights)
        if weight_sum <= 0.0:
            raise ValueError("Sum of loss_weights must be strictly positive.")
        if self.normalize_weights:
            self.loss_weights = [w / weight_sum for w in self.raw_loss_weights]
        else:
            self.loss_weights = list(self.raw_loss_weights)

        rms_eps = float(getattr(self.config, "rms_norm_eps", 1e-5))
        if self.num_heads == 1:
            num_stages = 0
        elif self.mode == "tied":
            # Ablation 2: share ONE W_proj + MTPResidualBlock across depths i = 2..k.
            num_stages = 1
        else:
            # "full" and "no_cond": independent stage per depth i = 2..k (exact param match).
            num_stages = self.num_heads - 1

        self.seq_stages = nn.ModuleList(
            [SeqMTPStage(self.hidden_size, rms_norm_eps=rms_eps) for _ in range(num_stages)]
        )

    def _get_stage(self, offset: int) -> SeqMTPStage:
        """Return the ``SeqMTPStage`` assigned to horizon ``offset >= 2``."""
        if offset < 2 or offset > self.num_heads:
            raise ValueError(f"offset must be in [2, {self.num_heads}], got {offset}")
        if self.mode == "tied":
            return self.seq_stages[0]
        return self.seq_stages[offset - 2]

    def step_head(
        self,
        h_prev: torch.Tensor,
        cond_token_ids: torch.Tensor | None,
        offset: int,
    ) -> torch.Tensor:
        """Advance sequential hidden representation from depth ``offset - 1`` to ``offset``.

        Args:
            h_prev: Hidden states ``h^{(offset - 1)}`` of shape ``[B, T, d]``.
            cond_token_ids: Conditioning token IDs of shape ``[B, T]`` (ground-truth
                ``x_{t + offset - 1}`` during teacher-forced training, or the model's
                own greedy draft ``x_hat_{t + offset - 1}`` during free-running eval
                and self-speculative decoding). May be ``None`` when ``mode == "no_cond"``.
            offset: Target horizon depth ``i in {2, ..., k}``.

        Returns:
            Next-depth hidden states ``h^{(offset)}`` of shape ``[B, T, d]``.
        """
        stage = self._get_stage(offset)
        if self.zero_cond:
            cond_emb = None
        else:
            if cond_token_ids is None:
                raise ValueError("cond_token_ids must be provided when mode != 'no_cond'")
            cond_emb = self.model.get_input_embeddings()(cond_token_ids)
        return stage(h_prev, token_emb=cond_emb, zero_cond=self.zero_cond)

    def _head_ce_from_hidden(
        self,
        head_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        offset: int,
        attention_mask: torch.Tensor | None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project head hidden states through shared lm_head and compute chain-masked CE."""
        logits = self.model.lm_head(head_hidden)
        return compute_shifted_masked_ce(
            logits=logits,
            input_ids=input_ids,
            offset=offset,
            attention_mask=attention_mask,
            require_contiguous_valid=True,
        )

    def _compute_head_loss(
        self,
        head_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        offset: int,
        attention_mask: torch.Tensor | None,
        return_logits: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compute per-head CE sequentially with optional non-reentrant checkpointing."""
        if return_logits or not (self.checkpoint_head_loss and torch.is_grad_enabled()):
            logits = self.model.lm_head(head_hidden)
            loss, n_valid = compute_shifted_masked_ce(
                logits=logits,
                input_ids=input_ids,
                offset=offset,
                attention_mask=attention_mask,
                require_contiguous_valid=True,
            )
            return loss, n_valid, (logits if return_logits else None)

        def _ckpt_fn(h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            return self._head_ce_from_hidden(h, input_ids, offset, attention_mask)

        loss, n_valid = checkpoint(_ckpt_fn, head_hidden, use_reentrant=False)
        return loss, n_valid, None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_logits: bool = False,
    ) -> LMOutput:
        """Teacher-forced causal sequential forward pass across heads ``1 .. k``.

        For each depth ``i >= 2``, source position ``t in {0, ..., L - 1 - i}`` fuses
        ``h_t^{(i-1)}`` with ``Emb(x_{t+i-1})`` to predict ``x_{t+i}`` under the
        strict cumulative mask ``v_{b,t}^{(i)} = prod_{j=0}^{i} m_{b,t+j}``.

        Note: Teacher-forced Head 2..k losses returned in ``head_losses`` are logged
        strictly as training diagnostics. All Phase 2 model comparisons use
        free-running autoregressive-draft evaluation in ``src/evaluation/mtp_eval.py``.
        """
        hidden_states = self.get_backbone_hidden(input_ids=input_ids, attention_mask=attention_mask)
        seq_len = input_ids.size(1)

        total_loss: torch.Tensor | None = None
        head_losses: Dict[int, torch.Tensor] = {}
        num_valid_tokens: Dict[int, torch.Tensor] = {}
        head1_logits: torch.Tensor | None = None

        # Head 1 (offset = +1): direct shared lm_head on already-normalized hidden_states.
        w1 = self.loss_weights[0]
        if w1 > 0.0 or return_logits:
            loss_1, n_valid_1, head1_logits = self._compute_head_loss(
                head_hidden=hidden_states,
                input_ids=input_ids,
                offset=1,
                attention_mask=attention_mask,
                return_logits=return_logits,
            )
        else:
            with torch.no_grad():
                loss_1, n_valid_1, _ = self._compute_head_loss(
                    head_hidden=hidden_states,
                    input_ids=input_ids,
                    offset=1,
                    attention_mask=attention_mask,
                    return_logits=False,
                )
        head_losses[1] = loss_1.detach()
        num_valid_tokens[1] = n_valid_1.detach()
        if w1 > 0.0:
            total_loss = w1 * loss_1

        # Sequential causal heads i = 2 .. k.
        h_prev = hidden_states
        for offset in range(2, self.num_heads + 1):
            w_i = self.loss_weights[offset - 1]
            need_downstream_grad = any(w > 0.0 for w in self.loss_weights[offset - 1 :])
            valid_len = seq_len - offset

            if valid_len <= 0:
                zero = hidden_states.sum() * 0.0
                zero_n = torch.tensor(0, dtype=torch.long, device=input_ids.device)
                head_losses[offset] = zero.detach().float()
                num_valid_tokens[offset] = zero_n
                if w_i > 0.0:
                    total_loss = zero.float() * w_i if total_loss is None else total_loss + w_i * zero.float()
                continue

            h_in = h_prev[:, :valid_len, :]
            cond_ids = None if self.zero_cond else input_ids[:, offset - 1 : offset - 1 + valid_len]

            if need_downstream_grad:
                h_i = self.step_head(h_in, cond_ids, offset=offset)
                if w_i > 0.0:
                    loss_i, n_valid_i, _ = self._compute_head_loss(
                        head_hidden=h_i,
                        input_ids=input_ids,
                        offset=offset,
                        attention_mask=attention_mask,
                        return_logits=False,
                    )
                    total_loss = loss_i * w_i if total_loss is None else total_loss + w_i * loss_i
                else:
                    with torch.no_grad():
                        loss_i, n_valid_i, _ = self._compute_head_loss(
                            head_hidden=h_i,
                            input_ids=input_ids,
                            offset=offset,
                            attention_mask=attention_mask,
                            return_logits=False,
                        )
            else:
                # All weights from `offset` onward are zero: log diagnostics without altering grads.
                with torch.no_grad():
                    h_i = self.step_head(h_in, cond_ids, offset=offset)
                    loss_i, n_valid_i, _ = self._compute_head_loss(
                        head_hidden=h_i,
                        input_ids=input_ids,
                        offset=offset,
                        attention_mask=attention_mask,
                        return_logits=False,
                    )

            head_losses[offset] = loss_i.detach()
            num_valid_tokens[offset] = n_valid_i.detach()
            h_prev = h_i

        assert total_loss is not None
        return LMOutput(
            loss=total_loss,
            head_losses=head_losses,
            num_valid_tokens=num_valid_tokens,
            head1_logits=head1_logits,
        )

    @torch.no_grad()
    def predict_all_heads(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        teacher_forced: bool = False,
    ) -> Dict[int, torch.Tensor]:
        """Return per-head logits ``{1: [B, L, V], ..., k: [B, L_i, V]}``.

        Defaults to **free-running** (``teacher_forced=False``), where depth ``i >= 2``
        consumes the model's own greedy prediction ``argmax z_t^{(i-1)}`` so zero future
        ground-truth tokens beyond ``x_{\\le t}`` are ever accessed.
        When ``teacher_forced=True`` (used for causality/leakage unit tests and
        training diagnostics), depth ``i >= 2`` conditions on ``x_{t+i-1}`` over valid
        positions ``t = 0 .. L - 1 - i`` (shape ``[B, L - i, V]``).
        """
        hidden_states = self.get_backbone_hidden(input_ids=input_ids, attention_mask=attention_mask)
        seq_len = input_ids.size(1)

        logits_1 = self.model.lm_head(hidden_states)
        out: Dict[int, torch.Tensor] = {1: logits_1}

        h_prev = hidden_states
        prev_preds = logits_1.argmax(dim=-1)
        for offset in range(2, self.num_heads + 1):
            if teacher_forced:
                valid_len = seq_len - offset
                if valid_len <= 0:
                    out[offset] = torch.empty(
                        (input_ids.size(0), 0, self.vocab_size),
                        dtype=logits_1.dtype,
                        device=logits_1.device,
                    )
                    continue
                h_in = h_prev[:, :valid_len, :]
                cond_ids = None if self.zero_cond else input_ids[:, offset - 1 : offset - 1 + valid_len]
                h_i = self.step_head(h_in, cond_ids, offset=offset)
                logits_i = self.model.lm_head(h_i)
                out[offset] = logits_i
                h_prev = h_i
            else:
                h_i = self.step_head(h_prev, prev_preds, offset=offset)
                logits_i = self.model.lm_head(h_i)
                out[offset] = logits_i
                h_prev = h_i
                prev_preds = logits_i.argmax(dim=-1)
        return out

    def count_parameters(self) -> Dict[str, Any]:
        """Exact deduplicated parameter breakdown separating backbone vs. Seq-MTP heads."""
        backbone_ptrs = set()
        backbone_total = 0
        backbone_trainable = 0
        for p in self.model.parameters():
            ptr = p.data_ptr()
            if ptr in backbone_ptrs:
                continue
            backbone_ptrs.add(ptr)
            backbone_total += p.numel()
            if p.requires_grad:
                backbone_trainable += p.numel()

        mtp_ptrs = set()
        mtp_total = 0
        mtp_trainable = 0
        for p in self.seq_stages.parameters():
            ptr = p.data_ptr()
            if ptr in mtp_ptrs or ptr in backbone_ptrs:
                continue
            mtp_ptrs.add(ptr)
            mtp_total += p.numel()
            if p.requires_grad:
                mtp_trainable += p.numel()

        total = backbone_total + mtp_total
        trainable = backbone_trainable + mtp_trainable
        overhead_pct = 100.0 * mtp_total / max(1, backbone_total)
        return {
            "total": int(total),
            "trainable": int(trainable),
            "backbone_total": int(backbone_total),
            "mtp_head_total": int(mtp_total),
            "overhead_pct_vs_base": round(overhead_pct, 4),
        }

    def parameter_groups(
        self,
        backbone_lr: float,
        head_lr: float,
        weight_decay: float,
    ) -> List[Dict[str, Any]]:
        """Assign ``backbone_lr`` to pretrained trunk and ``head_lr`` to Seq-MTP stages."""
        backbone_decay: List[nn.Parameter] = []
        backbone_no_decay: List[nn.Parameter] = []
        head_decay: List[nn.Parameter] = []
        head_no_decay: List[nn.Parameter] = []
        seen_ptrs = set()

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            ptr = param.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)

            is_no_decay = param.ndim < 2 or "norm" in name.lower() or name.endswith(".bias")
            is_head = name.startswith("seq_stages.")

            if is_head:
                (head_no_decay if is_no_decay else head_decay).append(param)
            else:
                (backbone_no_decay if is_no_decay else backbone_decay).append(param)

        groups: List[Dict[str, Any]] = []
        if backbone_decay:
            groups.append({"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay, "group_name": "backbone_decay"})
        if backbone_no_decay:
            groups.append({"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0, "group_name": "backbone_no_decay"})
        if head_decay:
            groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay, "group_name": "mtp_head_decay"})
        if head_no_decay:
            groups.append({"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0, "group_name": "mtp_head_no_decay"})
        return groups


# Alias preserving doc references to ImprovedMTPModel.
ImprovedMTPModel = SeqMTPModel
