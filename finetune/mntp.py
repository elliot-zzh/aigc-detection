"""Stage-1 LLM2Vec Masked Next Token Prediction (MNTP) adaptation module.

Following LLM2Vec (BehnamGhader et al., 2024):
- Remove causal attention mask so every token attends bidirectionally.
- Randomly mask content tokens at position `t` (with `t >= 1`).
- Predict the original token at position `t` from the *previous* hidden state `h_{t-1}`
  via a tied or linear LM head, computing cross-entropy only on masked positions.
"""

from __future__ import annotations

import inspect
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from finetune.config import MNTPConfig, ModelConfig
from finetune.model import (
    _unwrap_encoder,
    apply_lora_if_enabled,
    detect_backbone_type,
    enable_bidirectional_attention,
    load_hf_backbone,
    prepare_attention_mask_for_encoder,
    _resolve_mask_dtype,
)


def apply_mntp_mask(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    content_mask: Optional[torch.Tensor] = None,
    mask_token_id: int,
    vocab_size: int,
    mask_prob: float = 0.2,
    replace_prob: float = 0.8,
    random_prob: float = 0.1,
    ignore_index: int = -100,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply MNTP masking and return `(masked_input_ids [B, L], shifted_labels [B, L])`.

    If token at position `t >= 1` is selected for masking:
    - `masked_input_ids[b, t]` is replaced by `mask_token_id` (prob `replace_prob`),
      a random token ID in `[0, vocab_size)` (prob `random_prob`), or kept unchanged.
    - `shifted_labels[b, t - 1] = input_ids[b, t]` so the LM head at position `t - 1`
      predicts the masked token `t` from hidden state `h_{t-1}`.
    """
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids [B, L], got shape {tuple(input_ids.shape)}.")
    bsz, seq_len = input_ids.shape
    device = input_ids.device

    eligible = attention_mask > 0
    if content_mask is not None:
        eligible = eligible & (content_mask > 0.5)
    # Position 0 has no preceding hidden state h_{t-1}.
    if seq_len > 0:
        eligible[:, 0] = False

    rand = torch.rand((bsz, seq_len), device=device, generator=generator)
    selected = eligible & (rand < float(mask_prob))

    # Guarantee at least one masked token per row if eligible tokens exist (small-batch stability).
    has_eligible = eligible.any(dim=1)
    none_selected = ~selected.any(dim=1)
    need_one = has_eligible & none_selected
    if bool(need_one.any().item()):
        for row_idx in torch.nonzero(need_one, as_tuple=False).squeeze(-1).tolist():
            cand = torch.nonzero(eligible[row_idx], as_tuple=False).squeeze(-1)
            pick = cand[int(cand.numel() // 2)]
            selected[row_idx, pick] = True

    masked_ids = input_ids.clone()
    op_draw = torch.rand((bsz, seq_len), device=device, generator=generator)
    use_mask = selected & (op_draw < float(replace_prob))
    use_rand = selected & (op_draw >= float(replace_prob)) & (op_draw < float(replace_prob + random_prob))

    masked_ids = torch.where(use_mask, torch.full_like(masked_ids, int(mask_token_id)), masked_ids)
    if bool(use_rand.any().item()):
        rand_tokens = torch.randint(
            0,
            max(1, int(vocab_size)),
            (bsz, seq_len),
            device=device,
            dtype=input_ids.dtype,
            generator=generator,
        )
        masked_ids = torch.where(use_rand, rand_tokens, masked_ids)

    # Shifted labels: target token at `t` is predicted from position `t - 1`.
    labels = torch.full((bsz, seq_len), int(ignore_index), dtype=torch.long, device=device)
    if seq_len > 1:
        shifted_sel = selected[:, 1:]
        labels[:, :-1] = torch.where(shifted_sel, input_ids[:, 1:], labels[:, :-1])

    return masked_ids, labels


class MNTPModel(nn.Module):
    """Bidirectional backbone + LM head for Stage-1 LLM2Vec MNTP adaptation."""

    def __init__(
        self,
        model_cfg: Optional[ModelConfig] = None,
        mntp_cfg: Optional[MNTPConfig] = None,
        *,
        encoder: Optional[nn.Module] = None,
        vocab_size: Optional[int] = None,
        hidden_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.model_cfg = model_cfg or ModelConfig(backbone_type="llm2vec")
        self.mntp_cfg = mntp_cfg or MNTPConfig()

        if encoder is None:
            encoder = load_hf_backbone(self.model_cfg)

        self.backbone_type = detect_backbone_type(encoder, self.model_cfg.backbone_type)
        self.is_llm2vec = self.backbone_type == "llm2vec"
        self.bidirectional = bool(self.model_cfg.enable_bidirectional) if self.is_llm2vec else True
        self.n_unmasked_attn_modules = 0
        if self.is_llm2vec and self.bidirectional:
            self.n_unmasked_attn_modules = enable_bidirectional_attention(encoder)

        if self.model_cfg.gradient_checkpointing and hasattr(encoder, "gradient_checkpointing_enable"):
            encoder.gradient_checkpointing_enable()

        encoder = apply_lora_if_enabled(encoder, self.model_cfg)
        self.encoder = encoder

        unwrapped = _unwrap_encoder(encoder)
        enc_cfg = getattr(unwrapped, "config", None)
        resolved_hidden = hidden_size or getattr(enc_cfg, "hidden_size", None)
        resolved_vocab = vocab_size or getattr(enc_cfg, "vocab_size", None)
        if resolved_hidden is None or resolved_vocab is None:
            raise ValueError("Could not infer `hidden_size` / `vocab_size` from encoder config.")
        self.hidden_size = int(resolved_hidden)
        self.vocab_size = int(resolved_vocab)

        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)
        if self.mntp_cfg.tie_lm_head:
            emb = unwrapped.get_input_embeddings() if hasattr(unwrapped, "get_input_embeddings") else None
            if emb is not None and isinstance(emb, nn.Embedding) and emb.weight.shape == self.lm_head.weight.shape:
                self.lm_head.weight = emb.weight

        try:
            sig = inspect.signature(unwrapped.forward)
            self._accepts_use_cache = "use_cache" in sig.parameters
        except (TypeError, ValueError):
            self._accepts_use_cache = False

    def encode_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask_dtype = _resolve_mask_dtype(self.encoder, input_ids.device)
        prepared_mask = prepare_attention_mask_for_encoder(
            self.encoder,
            attention_mask,
            is_llm2vec=self.is_llm2vec,
            bidirectional=self.bidirectional,
            dtype=mask_dtype,
        )
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": prepared_mask,
        }
        if self._accepts_use_cache and self.is_llm2vec:
            kwargs["use_cache"] = False
        outputs = self.encoder(**kwargs)
        if hasattr(outputs, "last_hidden_state"):
            return outputs.last_hidden_state
        if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
            return outputs[0]
        raise TypeError(f"Unsupported encoder output type: {type(outputs)!r}")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Run bidirectional MNTP pass; compute cross-entropy only on `labels != ignore_index`."""
        hidden = self.encode_hidden(input_ids, attention_mask)
        logits = self.lm_head(hidden)  # [B, L, V]
        out: dict[str, torch.Tensor] = {"logits": logits}

        if labels is not None:
            flat_logits = logits.reshape(-1, self.vocab_size).float()
            flat_labels = labels.reshape(-1)
            ignore_idx = int(self.mntp_cfg.ignore_index)
            n_masked = (flat_labels != ignore_idx).sum()
            if int(n_masked.item()) == 0:
                loss = flat_logits.sum() * 0.0
            else:
                loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=ignore_idx)
            out["loss"] = loss
            out["n_masked"] = n_masked
        return out

    def encoder_state_dict(self) -> dict[str, torch.Tensor]:
        """Return state dict of the unwrapped encoder for Stage-2 finetuning handoff."""
        return _unwrap_encoder(self.encoder).state_dict()
