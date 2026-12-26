"""ONNX exporter and `webgpu_config.json` writer for `web_webgpu/` deployment.

Exports BOTH native modern encoders (e.g. `mmBERT-base`) and single-pass bidirectional
LLM2Vec backbones (e.g. `Qwen3-0.6B-Base`, `use_cache=False`, no KV cache) to the exact
`web_webgpu/` contract:
- Inputs: `input_ids` (`[B, L]`, int64), `attention_mask` (`[B, L]`, int64),
  `content_mask` (`[B, L]`, float32)
- Outputs: `doc_logit` (`[B]`, float32), `token_logits` (`[B, L]`, float32)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Literal, Optional

import torch
import torch.nn as nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finetune.config import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_STRIDE,
    ModelConfig,
    PromptConfig,
    TrainConfig,
)
from finetune.model import (
    DualSignalDetector,
    _unwrap_encoder,
    detect_backbone_type,
    enable_bidirectional_attention,
)

QuantMode = Literal["none", "fp16", "int8"]
WEBGPU_CONFIG_SCHEMA = "aigc-webgpu-dual-signal-v1"


def is_onnx_available() -> bool:
    """Return True if the `onnx` Python package is importable."""
    return importlib.util.find_spec("onnx") is not None


class OnnxExportWrapper(nn.Module):
    """Thin wrapper fixing input/output signature for ONNX / WebGPU runtimes."""

    def __init__(self, detector: DualSignalDetector) -> None:
        super().__init__()
        self.detector = detector

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        doc_logit, token_logits = self.detector(
            input_ids=input_ids,
            attention_mask=attention_mask,
            content_mask=content_mask,
        )
        return doc_logit.float(), token_logits.float()


def _quantize_onnx(src_path: Path, quantize: QuantMode) -> Path:
    if quantize == "none":
        return src_path

    if quantize == "int8":
        from onnxruntime.quantization import QuantType, quantize_dynamic

        dst_path = src_path.with_name(f"{src_path.stem}.int8.onnx")
        quantize_dynamic(
            model_input=str(src_path),
            model_output=str(dst_path),
            weight_type=QuantType.QInt8,
        )
        return dst_path

    if quantize == "fp16":
        import onnx

        try:
            from onnxconverter_common import float16
        except ImportError as exc:
            raise ImportError(
                "FP16 ONNX conversion requires `onnxconverter-common`. "
                "Install it or use `--quantize int8` / `--quantize none`."
            ) from exc

        model_proto = onnx.load(str(src_path))
        model_fp16 = float16.convert_float_to_float16(model_proto, keep_io_types=True)
        dst_path = src_path.with_name(f"{src_path.stem}.fp16.onnx")
        onnx.save(model_fp16, str(dst_path))
        return dst_path

    raise ValueError(f"Unsupported quantize mode {quantize!r}; expected 'none', 'fp16', or 'int8'.")


def merge_lora_for_export(detector: DualSignalDetector) -> DualSignalDetector:
    """Merge PEFT LoRA adapters into base encoder weights for clean ONNX export."""
    enc = detector.encoder
    merge_fn = getattr(enc, "merge_and_unload", None)
    if callable(merge_fn):
        detector.encoder = merge_fn()
        detector.config.use_lora = False
    return detector


def load_detector_for_export(
    ckpt: dict[str, Any],
    train_cfg: TrainConfig,
    *,
    detector_factory: Optional[Any] = None,
) -> DualSignalDetector:
    """Instantiate `DualSignalDetector`, load weights, and merge LoRA if enabled."""
    train_cfg.model.attn_implementation = "eager"
    factory = detector_factory or DualSignalDetector
    detector = factory(train_cfg.model)
    detector.load_state_dict(ckpt["state_dict"], strict=True)
    if train_cfg.model.use_lora or callable(getattr(detector.encoder, "merge_and_unload", None)):
        detector = merge_lora_for_export(detector)
        train_cfg.model.use_lora = False
    return detector


def _prepare_for_single_pass_export(detector: DualSignalDetector) -> tuple[Any, Optional[str]]:
    """Force single-pass eager attention (`use_cache=False`) for clean ONNX graph tracing."""
    unwrapped = _unwrap_encoder(detector.encoder)
    enc_cfg = getattr(unwrapped, "config", None)
    prev_attn_impl: Optional[str] = None
    if enc_cfg is not None:
        if hasattr(enc_cfg, "use_cache"):
            enc_cfg.use_cache = False
        if hasattr(enc_cfg, "_attn_implementation"):
            prev_attn_impl = enc_cfg._attn_implementation
            enc_cfg._attn_implementation = "eager"
    if detector.is_llm2vec and detector.bidirectional:
        enable_bidirectional_attention(detector.encoder)
    return enc_cfg, prev_attn_impl


def export_detector_to_onnx(
    detector: DualSignalDetector,
    output_path: str | Path,
    *,
    seq_len: int = 32,
    opset: int = 17,
    quantize: QuantMode = "none",
    verify: bool = True,
) -> Path:
    """Export `DualSignalDetector` (encoder or LLM2Vec) to ONNX without KV cache."""
    if not is_onnx_available():
        raise ImportError("ONNX export requires the `onnx` package (not installed in this environment).")

    import onnx

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    detector_cpu = detector.eval().to("cpu")
    enc_cfg, prev_attn_impl = _prepare_for_single_pass_export(detector_cpu)
    wrapper = OnnxExportWrapper(detector_cpu).eval()

    dummy_ids = torch.ones((1, seq_len), dtype=torch.long)
    dummy_attn = torch.ones((1, seq_len), dtype=torch.long)
    dummy_content = torch.ones((1, seq_len), dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask", "content_mask"],
        "output_names": ["doc_logit", "token_logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "content_mask": {0: "batch", 1: "seq_len"},
            "doc_logit": {0: "batch"},
            "token_logits": {0: "batch", 1: "seq_len"},
        },
        "opset_version": opset,
        "do_constant_folding": True,
    }
    try:
        try:
            torch.onnx.export(
                wrapper,
                (dummy_ids, dummy_attn, dummy_content),
                str(dest),
                dynamo=False,
                **export_kwargs,
            )
        except TypeError:
            torch.onnx.export(
                wrapper,
                (dummy_ids, dummy_attn, dummy_content),
                str(dest),
                **export_kwargs,
            )
    finally:
        if enc_cfg is not None and prev_attn_impl is not None:
            enc_cfg._attn_implementation = prev_attn_impl

    final_path = _quantize_onnx(dest, quantize)
    if verify:
        proto = onnx.load(str(final_path))
        onnx.checker.check_model(proto)
        out_names = [o.name for o in proto.graph.output]
        if out_names != ["doc_logit", "token_logits"]:
            raise RuntimeError(f"Unexpected ONNX output names: {out_names}")

    return final_path


def write_webgpu_config(
    output_dir: str | Path,
    *,
    model_cfg: ModelConfig,
    prompt_cfg: PromptConfig,
    max_length: int = DEFAULT_MAX_LENGTH,
    stride: int = DEFAULT_STRIDE,
    onnx_filename: str = "model.onnx",
    quantize: QuantMode = "none",
    backbone_type: Optional[str] = None,
    bidirectional: Optional[bool] = None,
    teacher_metric: Optional[str] = None,
    temperature: float = 1.0,
    doc_threshold: float = 0.5,
    calibration: Optional[dict[str, Any]] = None,
) -> Path:
    """Write `webgpu_config.json` consumed by `web_webgpu/` client inference."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    resolved_btype = backbone_type or detect_backbone_type(
        model_cfg.backbone_name, model_cfg.backbone_type
    )
    resolved_bidir = (
        bool(bidirectional)
        if bidirectional is not None
        else (bool(model_cfg.enable_bidirectional) if resolved_btype == "llm2vec" else True)
    )
    payload = {
        "schema": WEBGPU_CONFIG_SCHEMA,
        "backbone_name": model_cfg.backbone_name,
        "backbone_type": resolved_btype,
        "bidirectional": resolved_bidir,
        "use_cache": False,
        "teacher_metric": teacher_metric,
        "onnx_file": onnx_filename,
        "quantize": quantize,
        "inputs": ["input_ids", "attention_mask", "content_mask"],
        "outputs": {
            "doc_logit": {"shape": ["batch"], "dtype": "float32"},
            "token_logits": {"shape": ["batch", "seq_len"], "dtype": "float32"},
        },
        "prompt": {
            "prompt_mode": prompt_cfg.prompt_mode,
            "prefix": prompt_cfg.resolve_prefix(),
            "separator": prompt_cfg.separator,
        },
        "window": {
            "max_length": int(max_length),
            "stride": int(stride),
        },
        "calibration": calibration or {
            "temperature": float(temperature),
            "doc_threshold": float(doc_threshold),
            "token_scale": "sigmoid",
        },
    }
    dest = out / "webgpu_config.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export a trained DualSignalDetector checkpoint to ONNX.")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to best_model.pt checkpoint.")
    p.add_argument("--output-dir", type=Path, required=True, help="Directory for model.onnx and webgpu_config.json.")
    p.add_argument("--onnx-name", type=str, default="model.onnx")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--quantize", type=str, choices=("none", "fp16", "int8"), default="none")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--doc-threshold", type=float, default=0.5)
    p.add_argument("--no-verify", action="store_true")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    ckpt = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
    raw_cfg = ckpt.get("config")
    if not isinstance(raw_cfg, dict):
        raise ValueError("Checkpoint missing embedded 'config' dict.")

    cfg_path = args.output_dir / ".tmp_export_cfg.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(raw_cfg), encoding="utf-8")
    try:
        train_cfg = TrainConfig.from_json(cfg_path)
    finally:
        cfg_path.unlink(missing_ok=True)

    # Export with eager attention and merged LoRA weights so ORT traces a clean graph.
    detector = load_detector_for_export(ckpt, train_cfg)
    onnx_path = export_detector_to_onnx(
        detector,
        args.output_dir / args.onnx_name,
        seq_len=args.seq_len,
        opset=args.opset,
        quantize=args.quantize,
        verify=not args.no_verify,
    )
    cfg_out = write_webgpu_config(
        args.output_dir,
        model_cfg=train_cfg.model,
        prompt_cfg=train_cfg.prompt,
        max_length=train_cfg.max_length,
        stride=train_cfg.stride,
        onnx_filename=onnx_path.name,
        quantize=args.quantize,
        backbone_type=detector.backbone_type,
        bidirectional=detector.bidirectional,
        teacher_metric=train_cfg.loss.teacher_metric,
        temperature=args.temperature,
        doc_threshold=args.doc_threshold,
    )
    print(f"Exported ONNX: {onnx_path}")
    print(f"Wrote WebGPU config: {cfg_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
