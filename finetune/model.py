"""Dual-signal detector supporting modern encoders (ModernBERT/GTE/XLM-R) and LLM2Vec."""

from __future__ import annotations

import inspect
from typing import Any, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from finetune.config import BackboneType, LossConfig, ModelConfig

_CAUSAL_CLASS_HINTS = (
    "qwen3",
    "qwen2",
    "llama",
    "mistral",
    "gemma3",
    "gemma2",
    "gemma",
    "phi",
    "gpt",
    "causal",
)
_ENCODER_CLASS_HINTS = (
    "modernbert",
    "xlmroberta",
    "xlm-roberta",
    "roberta",
    "bert",
    "deberta",
    "gte",
    "eurobert",
    "mmbert",
    "bge",
)


def _unwrap_encoder(module: nn.Module) -> nn.Module:
    """Return the underlying HF model when wrapped by PEFT."""
    base = getattr(module, "base_model", None)
    inner = getattr(base, "model", None)
    if isinstance(inner, nn.Module):
        return inner
    return module


def detect_backbone_type(
    encoder_or_name: nn.Module | str,
    requested: BackboneType = "auto",
) -> Literal["encoder", "llm2vec"]:
    """Resolve whether a backbone is a native bidirectional encoder or a causal LLM2Vec backbone."""
    if requested in ("encoder", "llm2vec"):
        return requested

    candidates: list[str] = []
    if isinstance(encoder_or_name, str):
        candidates.append(encoder_or_name.lower())
    else:
        unwrapped = _unwrap_encoder(encoder_or_name)
        candidates.append(type(unwrapped).__name__.lower())
        cfg = getattr(unwrapped, "config", None)
        if cfg is not None:
            model_type = getattr(cfg, "model_type", None)
            if isinstance(model_type, str):
                candidates.append(model_type.lower())
            name_or_path = getattr(cfg, "_name_or_path", None)
            if isinstance(name_or_path, str):
                candidates.append(name_or_path.lower())

    blob = " ".join(candidates)
    if any(hint in blob for hint in _ENCODER_CLASS_HINTS):
        return "encoder"
    if any(hint in blob for hint in _CAUSAL_CLASS_HINTS):
        return "llm2vec"
    return "encoder"


def enable_bidirectional_attention(encoder: nn.Module) -> int:
    """Convert a causal HF decoder backbone into a single-pass bidirectional encoder in-place.

    Does NOT monkey-patch any global `transformers` classes:
    - Sets `use_cache = False` on the instance config (and PEFT base config if wrapped).
    - Sets `is_causal = False` on every attention submodule that exposes it.

    Returns the number of attention modules switched from causal to bidirectional.
    """
    unwrapped = _unwrap_encoder(encoder)
    for mod in (encoder, unwrapped):
        cfg = getattr(mod, "config", None)
        if cfg is not None and hasattr(cfg, "use_cache"):
            cfg.use_cache = False

    n_unmasked = 0
    for submodule in unwrapped.modules():
        if hasattr(submodule, "is_causal"):
            submodule.is_causal = False
            n_unmasked += 1
    return n_unmasked


def build_bidirectional_attention_mask(
    attention_mask: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build an explicit 4D additive bidirectional attention mask `[B, 1, L, L]`.

    Valid key positions carry `0.0`; padded key positions carry a finite dtype-safe
    negative floor (`-1e4` for fp16/bf16, `-1e9` for fp32) for PyTorch and ONNX stability.
    """
    if attention_mask.ndim != 2:
        raise ValueError(
            f"Expected 2D attention_mask [B, L], got shape {tuple(attention_mask.shape)}."
        )
    bsz, seq_len = attention_mask.shape
    key_mask = attention_mask[:, None, None, :].to(dtype=dtype)  # [B, 1, 1, L]
    floor = -1e4 if dtype in (torch.float16, torch.bfloat16) else -1e9
    additive = (1.0 - key_mask) * floor
    return additive.expand(bsz, 1, seq_len, seq_len)


def prepare_attention_mask_for_encoder(
    encoder: nn.Module,
    attention_mask: torch.Tensor,
    *,
    is_llm2vec: bool,
    bidirectional: bool,
    dtype: torch.dtype,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Return either the raw 2D mask (native encoder/causal) or explicit 4D bidirectional mask.

    In `transformers >= 5.x`, decoder models such as `Qwen3Model` accept a dict mapping
    each entry of `config.layer_types` (e.g. `"full_attention"`, `"sliding_attention"`)
    directly to a pre-built 4D additive mask, bypassing causal mask construction without
    any global monkey-patching. Older decoder models accept a 4D tensor directly.
    """
    if not (is_llm2vec and bidirectional):
        return attention_mask

    mask_4d = build_bidirectional_attention_mask(attention_mask, dtype=dtype)
    unwrapped = _unwrap_encoder(encoder)
    cfg = getattr(unwrapped, "config", None)
    layer_types = getattr(cfg, "layer_types", None) if cfg is not None else None
    if isinstance(layer_types, (list, tuple)) and len(layer_types) > 0:
        mapping: dict[str, torch.Tensor] = {str(lt): mask_4d for lt in layer_types}
        mapping.setdefault("full_attention", mask_4d)
        if getattr(unwrapped, "has_sliding_layers", False):
            mapping.setdefault("sliding_attention", mask_4d)
        return mapping
    return mask_4d


def _find_transformer_layers(encoder: nn.Module) -> Optional[nn.ModuleList]:
    """Locate the main block list across ModernBERT, Qwen3, GTE, and XLM-R backbones."""
    candidates = [
        ("layers",),                                    # ModernBERT, Qwen3, Qwen2, Llama, Gemma3
        ("encoder", "layer"),                           # BERT, XLM-RoBERTa, BGE-M3, DeBERTa-v2
        ("model", "layers"),                            # Wrapped CausalLM backbones
        ("transformer", "layer"),
        ("base_model", "model", "layers"),              # PEFT-wrapped ModernBERT/Qwen3
        ("base_model", "model", "encoder", "layer"),    # PEFT-wrapped BERT/XLM-R
    ]
    for path in candidates:
        obj: Any = encoder
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, nn.ModuleList):
            return obj
    return None


def _freeze_encoder(encoder: nn.Module, cfg: ModelConfig) -> None:
    unwrapped = _unwrap_encoder(encoder)
    if cfg.freeze_embeddings:
        emb = getattr(unwrapped, "embeddings", None) or getattr(unwrapped, "embed_tokens", None)
        if emb is not None:
            for p in emb.parameters():
                p.requires_grad = False

    if cfg.freeze_encoder_layers > 0:
        layers = _find_transformer_layers(unwrapped)
        if layers is not None:
            n_freeze = min(int(cfg.freeze_encoder_layers), len(layers))
            for layer in layers[:n_freeze]:
                for p in layer.parameters():
                    p.requires_grad = False


def apply_lora_if_enabled(encoder: nn.Module, cfg: ModelConfig) -> nn.Module:
    """Apply LoRA adapters via `peft` when `cfg.use_lora=True`."""
    if not cfg.use_lora:
        return encoder
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "LoRA requires the optional `peft` package. Install it with `pip install peft` "
            "or set `ModelConfig.use_lora=False`."
        ) from exc

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        target_modules=list(cfg.lora_target_modules),
    )
    return get_peft_model(encoder, lora_cfg)


def load_hf_backbone(cfg: ModelConfig) -> nn.Module:
    """Load an offline HF encoder or causal-LM base backbone cleanly."""
    from transformers import AutoModel

    kwargs: dict[str, Any] = {
        "local_files_only": cfg.local_files_only,
        "trust_remote_code": cfg.trust_remote_code,
    }
    if cfg.attn_implementation is not None:
        kwargs["attn_implementation"] = cfg.attn_implementation

    try:
        encoder = AutoModel.from_pretrained(cfg.backbone_name, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        encoder = AutoModel.from_pretrained(cfg.backbone_name, **kwargs)

    btype = detect_backbone_type(encoder, cfg.backbone_type)
    if btype == "llm2vec" and cfg.enable_bidirectional:
        enable_bidirectional_attention(encoder)
    return encoder


def _resolve_mask_dtype(module: nn.Module, device: torch.device) -> torch.dtype:
    if hasattr(torch, "is_autocast_enabled"):
        try:
            if torch.is_autocast_enabled(device.type):
                return torch.get_autocast_dtype(device.type)
        except TypeError:
            if torch.is_autocast_enabled():
                return torch.get_autocast_gpu_dtype()
    for p in module.parameters():
        if p.is_floating_point():
            return p.dtype
    return torch.float32


class MaskedAttentionPool(nn.Module):
    """Learned additive attention pooling over content tokens only."""

    def __init__(self, hidden_size: int, attn_hidden_dim: Optional[int] = None, dropout: float = 0.1) -> None:
        super().__init__()
        mid = attn_hidden_dim or max(32, hidden_size // 2)
        self.proj = nn.Linear(hidden_size, mid)
        self.score = nn.Linear(mid, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Pool `[B, L, H]` with binary/float mask `[B, L]` -> `[B, H]`."""
        attn_scores = self.score(torch.tanh(self.proj(hidden_states))).squeeze(-1)  # [B, L]
        mask_f = (mask > 0.5).to(dtype=attn_scores.dtype)
        any_valid = (mask_f.sum(dim=1, keepdim=True) > 0.5).to(dtype=attn_scores.dtype)
        safe_mask_f = any_valid * mask_f + (1.0 - any_valid)

        mask_fill_value = -1e4 if attn_scores.dtype in (torch.float16, torch.bfloat16) else -1e9
        attn_scores = attn_scores * safe_mask_f + (1.0 - safe_mask_f) * mask_fill_value
        weights = torch.softmax(attn_scores, dim=-1)
        weights = weights * mask_f.to(dtype=weights.dtype)
        denom = weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        weights = weights / denom
        weights = self.dropout(weights)
        return torch.bmm(weights.unsqueeze(1), hidden_states.to(dtype=weights.dtype)).squeeze(1)


class DualSignalDetector(nn.Module):
    """Compact encoder or LLM2Vec detector with dual document & token AIGC heads.

    Outputs:
        doc_logit: Tensor of shape `[B]`
        token_logits: Tensor of shape `[B, L]`
    """

    def __init__(
        self,
        model_cfg: Optional[ModelConfig] = None,
        *,
        encoder: Optional[nn.Module] = None,
        hidden_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.config = model_cfg or ModelConfig()

        if encoder is None:
            encoder = load_hf_backbone(self.config)

        self.backbone_type: Literal["encoder", "llm2vec"] = detect_backbone_type(
            encoder, self.config.backbone_type
        )
        self.is_llm2vec: bool = self.backbone_type == "llm2vec"
        self.bidirectional: bool = bool(self.config.enable_bidirectional) if self.is_llm2vec else True
        self.n_unmasked_attn_modules: int = 0
        if self.is_llm2vec and self.bidirectional:
            self.n_unmasked_attn_modules = enable_bidirectional_attention(encoder)

        if self.config.gradient_checkpointing and hasattr(encoder, "gradient_checkpointing_enable"):
            encoder.gradient_checkpointing_enable()

        _freeze_encoder(encoder, self.config)
        encoder = apply_lora_if_enabled(encoder, self.config)
        self.encoder = encoder

        unwrapped = _unwrap_encoder(encoder)
        enc_cfg = getattr(unwrapped, "config", None)
        resolved_hidden = hidden_size or getattr(enc_cfg, "hidden_size", None)
        if resolved_hidden is None:
            raise ValueError("Could not infer `hidden_size` from encoder config; pass it explicitly.")
        self.hidden_size = int(resolved_hidden)

        try:
            sig = inspect.signature(unwrapped.forward)
            self._accepts_token_type_ids = "token_type_ids" in sig.parameters
            self._accepts_use_cache = "use_cache" in sig.parameters
        except (TypeError, ValueError):
            self._accepts_token_type_ids = False
            self._accepts_use_cache = False

        head_hidden = self.config.head_hidden_dim or max(32, self.hidden_size // 2)
        pool_hidden = self.config.attn_pool_hidden_dim or max(32, self.hidden_size // 2)
        drop = float(self.config.dropout)

        # Document head: masked attention pooling over content tokens -> scalar logit.
        self.attn_pool = MaskedAttentionPool(self.hidden_size, attn_hidden_dim=pool_hidden, dropout=drop)
        self.doc_head = nn.Sequential(
            nn.LayerNorm(self.hidden_size),
            nn.Dropout(drop),
            nn.Linear(self.hidden_size, 1),
        )

        # Token head: per-token LayerNorm -> Linear -> GELU -> Dropout -> Linear.
        self.token_head = nn.Sequential(
            nn.LayerNorm(self.hidden_size),
            nn.Linear(self.hidden_size, head_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(head_hidden, 1),
        )

    def encode_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode token IDs into contextual hidden states `[B, L, H]`."""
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
        if token_type_ids is not None and self._accepts_token_type_ids:
            kwargs["token_type_ids"] = token_type_ids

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
        content_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run forward pass returning `(doc_logit [B], token_logits [B, L])`."""
        hidden = self.encode_hidden(input_ids, attention_mask, token_type_ids=token_type_ids)
        pool_mask = attention_mask if content_mask is None else (attention_mask * content_mask)
        pooled = self.attn_pool(hidden, pool_mask)
        doc_logit = self.doc_head(pooled).squeeze(-1)
        token_logits = self.token_head(hidden).squeeze(-1)
        return doc_logit, token_logits

    def load_encoder_state(self, state_dict: dict[str, Any], *, strict: bool = False) -> tuple[list[str], list[str]]:
        """Load Stage-1 MNTP encoder weights into `self.encoder`."""
        res = _unwrap_encoder(self.encoder).load_state_dict(state_dict, strict=strict)
        return list(res.missing_keys), list(res.unexpected_keys)

    def parameter_groups(self, lr: float, head_lr: float, weight_decay: float) -> list[dict[str, Any]]:
        """Build AdamW parameter groups with differential LR and no decay on norms/biases."""
        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "norm.weight", "norm.bias")
        enc_decay, enc_nodecay = [], []
        head_decay, head_nodecay = [], []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_no_decay = any(nd in name for nd in no_decay)
            if name.startswith("encoder."):
                (enc_nodecay if is_no_decay else enc_decay).append(param)
            else:
                (head_nodecay if is_no_decay else head_decay).append(param)

        groups: list[dict[str, Any]] = []
        if enc_decay:
            groups.append({"params": enc_decay, "lr": lr, "weight_decay": weight_decay})
        if enc_nodecay:
            groups.append({"params": enc_nodecay, "lr": lr, "weight_decay": 0.0})
        if head_decay:
            groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay})
        if head_nodecay:
            groups.append({"params": head_nodecay, "lr": head_lr, "weight_decay": 0.0})
        return groups

    def compute_loss(
        self,
        doc_logit: torch.Tensor,
        token_logits: torch.Tensor,
        doc_labels: torch.Tensor,
        loss_cfg: LossConfig,
        *,
        content_mask: Optional[torch.Tensor] = None,
        teacher_targets: Optional[torch.Tensor] = None,
        teacher_mask: Optional[torch.Tensor] = None,
        human_sub_targets: Optional[torch.Tensor] = None,
        human_sub_mask: Optional[torch.Tensor] = None,
        human_para_targets: Optional[torch.Tensor] = None,
        human_para_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Delegate to `compute_multitask_loss`."""
        return compute_multitask_loss(
            doc_logit=doc_logit,
            token_logits=token_logits,
            doc_labels=doc_labels,
            loss_cfg=loss_cfg,
            content_mask=content_mask,
            teacher_targets=teacher_targets,
            teacher_mask=teacher_mask,
            human_sub_targets=human_sub_targets,
            human_sub_mask=human_sub_mask,
            human_para_targets=human_para_targets,
            human_para_mask=human_para_mask,
        )


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, bool]:
    mask_f = mask.to(dtype=values.dtype)
    denom = mask_f.sum()
    if float(denom.item()) <= 0.0:
        return values.sum() * 0.0, False
    return (values * mask_f).sum() / denom.clamp(min=1e-6), True


def _token_regression_or_bce(
    token_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_type: str,
    huber_delta: float,
    use_sigmoid: bool,
) -> torch.Tensor:
    if loss_type == "bce":
        return F.binary_cross_entropy_with_logits(token_logits, targets, reduction="none")
    preds = torch.sigmoid(token_logits) if use_sigmoid else token_logits
    if loss_type == "mse":
        return F.mse_loss(preds, targets, reduction="none")
    if loss_type == "huber":
        return F.huber_loss(preds, targets, reduction="none", delta=huber_delta)
    raise ValueError(f"Unsupported loss_type: {loss_type!r}")


def _mil_aggregate_probs(
    token_probs: torch.Tensor,
    mask: torch.Tensor,
    mode: str,
    topk_frac: float,
) -> torch.Tensor:
    mask_bool = mask > 0.5
    mask_f = mask_bool.to(dtype=token_probs.dtype)
    counts = mask_f.sum(dim=1)  # [B]
    mean_prob = (token_probs * mask_f).sum(dim=1) / counts.clamp(min=1.0)

    if mode == "mean":
        return mean_prob

    bsz, seq_len = token_probs.shape
    neg_probs = token_probs.masked_fill(~mask_bool, -1.0)
    sorted_probs, _ = torch.sort(neg_probs, dim=1, descending=True)

    k_per_row = torch.ceil(counts * float(topk_frac)).clamp(min=1.0, max=float(seq_len)).to(torch.long)
    pos = torch.arange(seq_len, device=token_probs.device).unsqueeze(0).expand(bsz, -1)
    topk_mask = pos < k_per_row.unsqueeze(1)
    valid_sorted = sorted_probs >= 0.0
    eff_mask = (topk_mask & valid_sorted).to(dtype=token_probs.dtype)
    topk_prob = (sorted_probs.clamp(min=0.0) * eff_mask).sum(dim=1) / eff_mask.sum(dim=1).clamp(min=1.0)

    if mode == "topk_mean":
        return topk_prob
    if mode == "hybrid":
        return 0.5 * mean_prob + 0.5 * topk_prob
    raise ValueError(f"Unsupported consist_mode {mode!r}; expected 'mean', 'topk_mean', or 'hybrid'.")


def compute_multitask_loss(
    *,
    doc_logit: torch.Tensor,
    token_logits: torch.Tensor,
    doc_labels: torch.Tensor,
    loss_cfg: LossConfig,
    content_mask: Optional[torch.Tensor] = None,
    teacher_targets: Optional[torch.Tensor] = None,
    teacher_mask: Optional[torch.Tensor] = None,
    human_sub_targets: Optional[torch.Tensor] = None,
    human_sub_mask: Optional[torch.Tensor] = None,
    human_para_targets: Optional[torch.Tensor] = None,
    human_para_mask: Optional[torch.Tensor] = None,
) -> dict[str, torch.Tensor]:
    """Compute weighted dual-signal loss: `L_doc + L_teacher + L_human + L_consist`."""
    device = doc_logit.device
    doc_logits_f = doc_logit.float()
    tok_logits_f = token_logits.float()
    labels_f = doc_labels.to(device=device, dtype=torch.float32)

    if content_mask is None:
        c_mask = torch.ones_like(tok_logits_f, dtype=torch.float32)
    else:
        c_mask = content_mask.to(device=device, dtype=torch.float32)

    # 1. Document-level classification loss.
    pos_weight = (
        torch.tensor(loss_cfg.pos_weight, device=device, dtype=torch.float32)
        if loss_cfg.pos_weight is not None
        else None
    )
    loss_doc = F.binary_cross_entropy_with_logits(doc_logits_f, labels_f, pos_weight=pos_weight)

    # 2. Qwen3.5-4B-Contrast teacher distillation loss.
    zero = tok_logits_f.sum() * 0.0
    loss_teacher = zero
    has_teacher = False
    if (
        teacher_targets is not None
        and teacher_mask is not None
        and loss_cfg.teacher_loss_weight > 0.0
    ):
        t_tgt = teacher_targets.to(device=device, dtype=torch.float32)
        t_mask = teacher_mask.to(device=device, dtype=torch.float32) * c_mask
        if float(t_mask.sum().item()) > 0.0:
            if loss_cfg.teacher_target_mode == "zscore_sigmoid":
                mapped_tgt = torch.sigmoid(t_tgt * float(loss_cfg.teacher_zscore_scale))
                elem = _token_regression_or_bce(
                    tok_logits_f,
                    mapped_tgt,
                    loss_type=loss_cfg.teacher_loss_type,
                    huber_delta=loss_cfg.teacher_huber_delta,
                    use_sigmoid=True,
                )
            elif loss_cfg.teacher_target_mode == "sigmoid":
                elem = _token_regression_or_bce(
                    tok_logits_f,
                    t_tgt.clamp(0.0, 1.0),
                    loss_type=loss_cfg.teacher_loss_type,
                    huber_delta=loss_cfg.teacher_huber_delta,
                    use_sigmoid=True,
                )
            elif loss_cfg.teacher_target_mode == "raw":
                elem = _token_regression_or_bce(
                    tok_logits_f,
                    t_tgt,
                    loss_type=loss_cfg.teacher_loss_type,
                    huber_delta=loss_cfg.teacher_huber_delta,
                    use_sigmoid=False,
                )
            else:
                raise ValueError(f"Unsupported teacher_target_mode: {loss_cfg.teacher_target_mode!r}")
            loss_teacher, has_teacher = _masked_mean(elem, t_mask)

    # 3. Optional human annotation loss (`aigc-human-labels-v1`, normalized to [0, 1]).
    loss_human_num = zero
    loss_human_den = 0.0
    has_human = False
    if loss_cfg.human_loss_weight > 0.0:
        if human_sub_targets is not None and human_sub_mask is not None and loss_cfg.human_sub_weight > 0.0:
            hs_tgt = human_sub_targets.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
            hs_mask = human_sub_mask.to(device=device, dtype=torch.float32) * c_mask
            elem_sub = _token_regression_or_bce(
                tok_logits_f,
                hs_tgt,
                loss_type=loss_cfg.human_loss_type,
                huber_delta=loss_cfg.human_huber_delta,
                use_sigmoid=True,
            )
            sub_loss, sub_ok = _masked_mean(elem_sub, hs_mask)
            if sub_ok:
                loss_human_num = loss_human_num + float(loss_cfg.human_sub_weight) * sub_loss
                loss_human_den += float(loss_cfg.human_sub_weight)
                has_human = True

        if human_para_targets is not None and human_para_mask is not None and loss_cfg.human_para_weight > 0.0:
            hp_tgt = human_para_targets.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
            hp_mask = human_para_mask.to(device=device, dtype=torch.float32) * c_mask
            elem_para = _token_regression_or_bce(
                tok_logits_f,
                hp_tgt,
                loss_type=loss_cfg.human_loss_type,
                huber_delta=loss_cfg.human_huber_delta,
                use_sigmoid=True,
            )
            para_loss, para_ok = _masked_mean(elem_para, hp_mask)
            if para_ok:
                loss_human_num = loss_human_num + float(loss_cfg.human_para_weight) * para_loss
                loss_human_den += float(loss_cfg.human_para_weight)
                has_human = True

    loss_human = loss_human_num / loss_human_den if loss_human_den > 0.0 else zero

    # 4. MIL consistency loss linking masked token probabilities to doc_label.
    loss_consist = zero
    if loss_cfg.consist_loss_weight > 0.0:
        has_any_content = c_mask.sum(dim=1) > 0.0
        if bool(has_any_content.any().item()):
            tok_probs = torch.sigmoid(tok_logits_f)
            agg_prob = _mil_aggregate_probs(
                tok_probs, c_mask, loss_cfg.consist_mode, loss_cfg.consist_topk_frac
            )
            agg_prob = agg_prob.clamp(1e-6, 1.0 - 1e-6)
            valid_rows = has_any_content.to(dtype=torch.float32)
            with torch.autocast(device_type=device.type, enabled=False):
                row_bce = F.binary_cross_entropy(agg_prob.float(), labels_f.float(), reduction="none")
            loss_consist = (row_bce * valid_rows).sum() / valid_rows.sum().clamp(min=1.0)

    total = (
        float(loss_cfg.doc_loss_weight) * loss_doc
        + float(loss_cfg.teacher_loss_weight) * loss_teacher
        + float(loss_cfg.human_loss_weight) * loss_human
        + float(loss_cfg.consist_loss_weight) * loss_consist
    )

    return {
        "loss": total,
        "loss_doc": loss_doc.detach(),
        "loss_teacher": loss_teacher.detach(),
        "loss_human": loss_human.detach(),
        "loss_consist": loss_consist.detach(),
        "has_teacher": torch.tensor(has_teacher, device=device),
        "has_human": torch.tensor(has_human, device=device),
    }
