"""Configuration dataclasses and model presets for modern <1B AIGC detector fine-tuning."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

# Matches the default Chinese academic paper prompt used by Qwen3.5-4B-Contrast
# in `aigc_detect/backends/hf_transformers.py`.
DEFAULT_PAPER_PROMPT = (
    "请撰写一篇结构清晰、论证严谨的中文学术论文正文，"
    "直接输出正文内容，不要输出开场白或标题。"
)

PromptMode = Literal["off", "paper", "custom"]
BackboneType = Literal["auto", "encoder", "llm2vec"]
TrainStage = Literal["finetune", "mntp"]
TeacherMetric = Literal["delta_neg_fdg_norm", "delta_lrr", "neg_fdg_norm"]
TeacherLossType = Literal["huber", "mse"]
TeacherTargetMode = Literal["zscore_sigmoid", "sigmoid", "raw"]
HumanLossType = Literal["huber", "bce"]
ConsistMode = Literal["mean", "topk_mean", "hybrid"]
AmpDtype = Literal["bf16", "fp16", "fp32"]
ValStrategy = Literal["stratified", "lomo"]

DEFAULT_BACKBONE = "jhu-clsp/mmBERT-base"
DEFAULT_MAX_LENGTH = 2048
DEFAULT_STRIDE = 512


@dataclass(frozen=True)
class BackbonePreset:
    """Verified modern <1B backbone preset for dual-signal training."""

    key: str
    backbone_name: str
    backbone_type: Literal["encoder", "llm2vec"]
    enable_bidirectional: bool
    max_length: int
    stride: int
    lora_target_modules: tuple[str, ...]
    attn_implementation: Optional[str] = None
    notes: str = ""


BACKBONE_PRESETS: dict[str, BackbonePreset] = {
    "mmbert-base": BackbonePreset(
        key="mmbert-base",
        backbone_name="jhu-clsp/mmBERT-base",
        backbone_type="encoder",
        enable_bidirectional=True,
        max_length=DEFAULT_MAX_LENGTH,
        stride=DEFAULT_STRIDE,
        lora_target_modules=("Wqkv", "Wo", "Wi"),
        notes="307M ModernBERT (RoPE/GeGLU/alternating attn), 8k ctx, Gemma-2 256k vocab.",
    ),
    "mmbert-small": BackbonePreset(
        key="mmbert-small",
        backbone_name="jhu-clsp/mmBERT-small",
        backbone_type="encoder",
        enable_bidirectional=True,
        max_length=DEFAULT_MAX_LENGTH,
        stride=DEFAULT_STRIDE,
        lora_target_modules=("Wqkv", "Wo", "Wi"),
        notes="140M ModernBERT, 8k ctx, Gemma-2 256k vocab; lightest WebGPU option.",
    ),
    "gte-multilingual-base": BackbonePreset(
        key="gte-multilingual-base",
        backbone_name="Alibaba-NLP/gte-multilingual-base",
        backbone_type="encoder",
        enable_bidirectional=True,
        max_length=DEFAULT_MAX_LENGTH,
        stride=DEFAULT_STRIDE,
        lora_target_modules=("qkv_proj", "o_proj", "up_gate_proj", "down_proj"),
        notes="305M RoPE/GLU bidirectional encoder, 8k ctx, XLM-R 250k vocab.",
    ),
    "qwen3-0.6b-llm2vec": BackbonePreset(
        key="qwen3-0.6b-llm2vec",
        backbone_name="Qwen/Qwen3-0.6B-Base",
        backbone_type="llm2vec",
        enable_bidirectional=True,
        max_length=DEFAULT_MAX_LENGTH,
        stride=DEFAULT_STRIDE,
        lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        attn_implementation="sdpa",
        notes="596M Qwen3 base (RoPE/GQA/SwiGLU/RMSNorm), 32k ctx, Qwen3 151k BPE; LLM2Vec bidirectional.",
    ),
}


@dataclass
class ModelConfig:
    """Backbone encoder/LLM2Vec settings, heads, and parameter-efficiency options."""

    backbone_name: str = DEFAULT_BACKBONE
    backbone_type: BackboneType = "auto"
    enable_bidirectional: bool = True
    attn_implementation: Optional[str] = None
    dropout: float = 0.1
    head_hidden_dim: Optional[int] = None
    attn_pool_hidden_dim: Optional[int] = None
    freeze_encoder_layers: int = 0
    freeze_embeddings: bool = False
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = ("Wqkv", "Wo", "Wi")
    gradient_checkpointing: bool = False
    local_files_only: bool = True
    trust_remote_code: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PromptConfig:
    """Optional prompt-prefix conditioning for ablation (`off` | `paper` | `custom`)."""

    prompt_mode: PromptMode = "paper"
    paper_prompt: str = DEFAULT_PAPER_PROMPT
    custom_prompt: str = ""
    separator: str = "\n\n"

    def resolve_prefix(self) -> str:
        """Return the active prefix string (empty when `prompt_mode == 'off'`)."""
        if self.prompt_mode == "off":
            return ""
        if self.prompt_mode == "paper":
            return self.paper_prompt.strip()
        if self.prompt_mode == "custom":
            return self.custom_prompt.strip()
        raise ValueError(
            f"Unsupported prompt_mode {self.prompt_mode!r}; expected 'off', 'paper', or 'custom'."
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["resolved_prefix"] = self.resolve_prefix()
        return data


@dataclass
class LossConfig:
    """Multi-task objective weights and target parameterization."""

    doc_loss_weight: float = 1.0
    teacher_loss_weight: float = 0.5
    human_loss_weight: float = 2.0
    consist_loss_weight: float = 0.25

    teacher_metric: TeacherMetric = "delta_neg_fdg_norm"
    teacher_loss_type: TeacherLossType = "huber"
    teacher_huber_delta: float = 0.2
    teacher_target_mode: TeacherTargetMode = "zscore_sigmoid"
    teacher_zscore_scale: float = 1.0

    human_loss_type: HumanLossType = "huber"
    human_huber_delta: float = 0.1
    human_sub_weight: float = 1.0
    human_para_weight: float = 0.7

    consist_mode: ConsistMode = "hybrid"
    consist_topk_frac: float = 0.2
    pos_weight: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MNTPConfig:
    """Stage-1 Masked Next Token Prediction (LLM2Vec) warmup hyperparameters."""

    mask_prob: float = 0.2
    replace_prob: float = 0.8
    random_prob: float = 0.1
    ignore_index: int = -100
    tie_lm_head: bool = True
    mask_token_id: Optional[int] = None
    lr: float = 5e-5
    epochs: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainConfig:
    """End-to-end training hyperparameters and portable dataset/output paths."""

    manifest_path: str = "data/manifest.jsonl"
    teacher_path: Optional[str] = None
    human_labels_dir: Optional[str] = None
    output_dir: str = "results/finetune"
    genre_filter: str = "paper"
    stage: TrainStage = "finetune"
    init_encoder_path: Optional[str] = None

    max_length: int = DEFAULT_MAX_LENGTH
    stride: int = DEFAULT_STRIDE
    multi_length: bool = True
    multi_length_prob: float = 0.70
    min_crop_tokens: int = 128
    length_buckets: tuple[int, ...] = (128, 256, 512, 768, 1024, 1536, 2048)
    balance_doc_chunks: bool = True
    batch_size: int = 4
    eval_batch_size: int = 8
    grad_accum_steps: int = 4
    epochs: int = 5

    lr: float = 2e-5
    head_lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    amp_dtype: AmpDtype = "bf16"
    seed: int = 42

    val_strategy: ValStrategy = "stratified"
    val_ratio: float = 0.2
    lomo_model: Optional[str] = None
    split_file: Optional[str] = None
    max_steps: Optional[int] = None

    num_workers: int = 0
    log_every: int = 10
    eval_every_epoch: int = 1

    model: ModelConfig = field(default_factory=ModelConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    mntp: MNTPConfig = field(default_factory=MNTPConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            **{k: v for k, v in asdict(self).items() if k not in {"model", "prompt", "loss", "mntp"}},
            "model": self.model.to_dict(),
            "prompt": self.prompt.to_dict(),
            "loss": self.loss.to_dict(),
            "mntp": self.mntp.to_dict(),
        }

    def save_json(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return dest

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if "length_buckets" in raw and isinstance(raw["length_buckets"], list):
            raw["length_buckets"] = tuple(int(x) for x in raw["length_buckets"])
        model_raw = dict(raw.pop("model", {}) or {})
        if "lora_target_modules" in model_raw and isinstance(model_raw["lora_target_modules"], list):
            model_raw["lora_target_modules"] = tuple(model_raw["lora_target_modules"])
        prompt_raw = dict(raw.pop("prompt", {}) or {})
        prompt_raw.pop("resolved_prefix", None)
        loss_raw = dict(raw.pop("loss", {}) or {})
        mntp_raw = dict(raw.pop("mntp", {}) or {})
        return cls(
            **raw,
            model=ModelConfig(**model_raw),
            prompt=PromptConfig(**prompt_raw),
            loss=LossConfig(**loss_raw),
            mntp=MNTPConfig(**mntp_raw),
        )


def get_backbone_preset(preset_name: str) -> BackbonePreset:
    """Look up a named backbone preset (case-insensitive)."""
    key = preset_name.strip().lower()
    if key not in BACKBONE_PRESETS:
        valid = ", ".join(sorted(BACKBONE_PRESETS))
        raise ValueError(f"Unknown preset {preset_name!r}; expected one of: {valid}.")
    return BACKBONE_PRESETS[key]


def apply_backbone_preset(cfg: TrainConfig, preset_name: str) -> TrainConfig:
    """Apply a verified preset in-place to `cfg` and return it."""
    preset = get_backbone_preset(preset_name)
    cfg.model.backbone_name = preset.backbone_name
    cfg.model.backbone_type = preset.backbone_type
    cfg.model.enable_bidirectional = preset.enable_bidirectional
    cfg.model.lora_target_modules = preset.lora_target_modules
    if preset.attn_implementation is not None:
        cfg.model.attn_implementation = preset.attn_implementation
    cfg.max_length = preset.max_length
    cfg.stride = preset.stride
    return cfg


def build_preset_config(preset_name: str, **overrides: Any) -> TrainConfig:
    """Create a fresh `TrainConfig` initialized from a named backbone preset."""
    cfg = TrainConfig()
    apply_backbone_preset(cfg, preset_name)
    for key, val in overrides.items():
        if not hasattr(cfg, key):
            raise AttributeError(f"TrainConfig has no attribute {key!r}")
        setattr(cfg, key, val)
    return cfg
