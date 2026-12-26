"""Small-model (<1B) dual-signal fine-tuning subproject for Chinese/English AIGC detection.

Supports both:
- Modern bidirectional multilingual encoders (e.g., `jhu-clsp/mmBERT-base`,
  `jhu-clsp/mmBERT-small`, `Alibaba-NLP/gte-multilingual-base`), and
- LLM2Vec bidirectional causal `<1B` backbones (e.g., `Qwen/Qwen3-0.6B-Base`) with
  optional Stage-1 MNTP adaptation (`finetune/mntp.py`).
"""

from finetune.config import (
    BACKBONE_PRESETS,
    DEFAULT_BACKBONE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_PAPER_PROMPT,
    DEFAULT_STRIDE,
    BackbonePreset,
    LossConfig,
    MNTPConfig,
    ModelConfig,
    PromptConfig,
    TrainConfig,
    apply_backbone_preset,
    build_preset_config,
    get_backbone_preset,
)
from finetune.dataset import (
    DualSignalDataset,
    PaperRecord,
    dual_signal_collate_fn,
    load_human_labels,
    load_manifest_records,
    load_teacher_jsonl,
    lomo_doc_split,
    stratified_doc_split,
)
from finetune.mntp import MNTPModel, apply_mntp_mask
from finetune.model import (
    DualSignalDetector,
    build_bidirectional_attention_mask,
    compute_multitask_loss,
    detect_backbone_type,
    enable_bidirectional_attention,
)

__all__ = [
    "BACKBONE_PRESETS",
    "BackbonePreset",
    "DEFAULT_BACKBONE",
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_PAPER_PROMPT",
    "DEFAULT_STRIDE",
    "DualSignalDataset",
    "DualSignalDetector",
    "LossConfig",
    "MNTPConfig",
    "MNTPModel",
    "ModelConfig",
    "PaperRecord",
    "PromptConfig",
    "TrainConfig",
    "apply_backbone_preset",
    "apply_mntp_mask",
    "build_bidirectional_attention_mask",
    "build_preset_config",
    "compute_multitask_loss",
    "detect_backbone_type",
    "dual_signal_collate_fn",
    "enable_bidirectional_attention",
    "get_backbone_preset",
    "load_human_labels",
    "load_manifest_records",
    "load_teacher_jsonl",
    "lomo_doc_split",
    "stratified_doc_split",
]
