"""Standalone evaluation suite for trained `DualSignalDetector` checkpoints.

Supports:
- Standard labeled JSONL evaluation (overall + slice AUROC, TPR@FPR, thresholded FPR/TPR,
  optional fixed-length robustness `auroc_at_len`, and length-logit Pearson correlations)
- Paired paraphrase attack evaluation (`std` / `agg` / `all` escape rates and `delta_logit`)
- Optional ONNX Runtime CPU parity verification against PyTorch eager inference

Strictly offline by default (`local_files_only=True`); pass `--allow-download` when running
in environments without cached Hugging Face tokenizers/weights (e.g., fresh cloud GPU environments).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finetune.config import ModelConfig, PromptConfig, TrainConfig
from finetune.dataset import (
    DualSignalDataset,
    PaperRecord,
    _get_special_token_ids,
    _tokenize_with_offsets,
    make_collate_fn,
)
from finetune.export_onnx import load_detector_for_export
from finetune.model import DualSignalDetector
from finetune.train import (
    _autocast_ctx,
    _compute_auroc,
    _compute_per_slice_auroc,
    _compute_token_correlations,
    _compute_tpr_at_fpr,
    _move_batch,
    _select_device,
    _sigmoid,
    evaluate_length_robustness,
)


def parse_lengths(raw: Optional[str]) -> tuple[int, ...]:
    """Parse a comma-separated length list such as ``'256,512,1024,2048'``."""
    if not raw or not raw.strip():
        return ()
    out: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        val = int(token)
        if val <= 0:
            raise ValueError(f"Evaluation length must be positive, got {val}.")
        out.append(val)
    return tuple(out)


def _train_config_from_dict(raw_cfg: dict[str, Any]) -> TrainConfig:
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(raw_cfg, tf, ensure_ascii=False)
        tmp_path = Path(tf.name)
    try:
        return TrainConfig.from_json(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def load_checkpoint_and_tokenizer(
    checkpoint_path: str | Path,
    *,
    device: Optional[str] = None,
    local_files_only: bool = True,
    detector_factory: Optional[Any] = None,
    encoder: Optional[Any] = None,
) -> tuple[DualSignalDetector, Any, TrainConfig, torch.device]:
    """Load a `DualSignalDetector` checkpoint (merging LoRA if used) and its tokenizer."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(f"Checkpoint {ckpt_path} missing required 'state_dict' key.")
    raw_cfg = ckpt.get("config")
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Checkpoint {ckpt_path} missing embedded 'config' dict.")

    train_cfg = _train_config_from_dict(raw_cfg)
    train_cfg.model.local_files_only = bool(local_files_only)

    factory = detector_factory
    if factory is None and encoder is not None:
        def _encoder_factory(model_cfg: ModelConfig) -> DualSignalDetector:
            m_cfg = copy.deepcopy(model_cfg)
            m_cfg.use_lora = False
            return DualSignalDetector(m_cfg, encoder=encoder)

        factory = _encoder_factory

    detector = load_detector_for_export(ckpt, train_cfg, detector_factory=factory)
    target_device = _select_device(device)
    detector.eval().to(target_device)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        train_cfg.model.backbone_name,
        local_files_only=bool(local_files_only),
        trust_remote_code=bool(train_cfg.model.trust_remote_code),
    )
    return detector, tokenizer, train_cfg, target_device


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {file_path}")
    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{file_path}:{line_no} expected JSON object.")
            rows.append(row)
    return rows


def load_labeled_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load labeled evaluation rows from JSONL."""
    return _read_jsonl(path)


def load_paraphrase_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load paired paraphrase attack rows from JSONL."""
    return _read_jsonl(path)


def _normalize_labeled_rows(
    records: Sequence[PaperRecord | dict[str, Any]],
) -> tuple[list[PaperRecord], dict[str, dict[str, Any]]]:
    paper_recs: list[PaperRecord] = []
    meta_map: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()

    for idx, item in enumerate(records):
        if isinstance(item, PaperRecord):
            base_id = str(item.doc_id or f"doc_{idx:05d}")
            doc_id = base_id
            suffix = 1
            while doc_id in seen_ids:
                doc_id = f"{base_id}__{suffix}"
                suffix += 1
            seen_ids.add(doc_id)

            text = item.text
            if not text.strip():
                continue
            genre = str(item.genre or "")
            category = ""
            domain = str(item.domain or "")
            source_model = str(item.source_model or "unknown")
            humanized = bool(item.humanized)
            label = int(item.label)
        else:
            text = str(item.get("text") or "")
            if not text.strip():
                continue
            if "label" not in item and "is_ai" not in item:
                raise ValueError(f"Labeled record at index {idx} missing 'label'.")
            label = int(item.get("label", item.get("is_ai")))
            base_id = str(item.get("doc_id") or item.get("id") or f"doc_{idx:05d}")
            doc_id = base_id
            suffix = 1
            while doc_id in seen_ids:
                doc_id = f"{base_id}__{suffix}"
                suffix += 1
            seen_ids.add(doc_id)

            source_model = str(item.get("source_model") or item.get("model") or "unknown")
            humanized = bool(item.get("humanized", False))
            domain = str(item.get("domain") or item.get("domain_raw") or "")
            genre = str(item.get("genre") or "")
            category = str(item.get("category") or "")

        rec = PaperRecord(
            doc_id=doc_id,
            text=text,
            label=label,
            genre=genre or "paper",
            source_model=source_model,
            humanized=humanized,
            domain=domain,
        )
        paper_recs.append(rec)
        meta_map[doc_id] = {
            "source_model": source_model,
            "humanized": humanized,
            "domain": domain,
            "genre": genre,
            "category": category,
        }

    return paper_recs, meta_map


def _resolve_amp_dtype(device: torch.device, amp_dtype: Optional[str]) -> str:
    if amp_dtype is not None:
        return amp_dtype
    if device.type == "cuda":
        return "bf16"
    return "fp32"


@torch.no_grad()
def _score_records_sliding_window(
    model: DualSignalDetector,
    records: Sequence[PaperRecord],
    tokenizer: Any,
    *,
    prompt_cfg: PromptConfig,
    max_length: int,
    stride: int,
    batch_size: int,
    device: torch.device,
    amp_dtype: str,
) -> tuple[dict[str, float], dict[str, int], dict[str, int]]:
    """Score documents with sliding windows, mean-pooling chunk `doc_logit` per doc."""
    model.eval()
    _, _, pad_id = _get_special_token_ids(tokenizer)
    ds = DualSignalDataset(
        records,
        tokenizer,
        prompt_cfg=prompt_cfg,
        max_length=max_length,
        stride=stride,
        is_train=False,
        multi_length=False,
    )
    if len(ds) == 0:
        return {}, {}, {}

    doc_n_tokens: dict[str, int] = {}
    for rec in records:
        ids, _ = _tokenize_with_offsets(tokenizer, rec.text)
        if ids:
            doc_n_tokens[rec.doc_id] = len(ids)

    collate_fn = make_collate_fn(pad_token_id=pad_id)
    loader = DataLoader(
        ds,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    chunks_by_id: dict[str, list[float]] = {}
    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        with _autocast_ctx(device, amp_dtype):
            doc_logit, _ = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                content_mask=batch["content_mask"],
            )
        logits_cpu = doc_logit.detach().float().cpu().tolist()
        for doc_id, lg in zip(batch["doc_ids"], logits_cpu):
            chunks_by_id.setdefault(str(doc_id), []).append(float(lg))

    mean_logits = {doc_id: float(np.mean(vals)) for doc_id, vals in chunks_by_id.items()}
    n_chunks = {doc_id: len(vals) for doc_id, vals in chunks_by_id.items()}
    return mean_logits, n_chunks, doc_n_tokens


def _rate(num: int, den: int) -> Optional[float]:
    return (float(num) / float(den)) if den > 0 else None


def _compute_extended_slice_auroc(predictions: list[dict[str, Any]]) -> dict[str, Optional[float]]:
    slices = _compute_per_slice_auroc(predictions)

    def _slice_auc(rows: list[dict[str, Any]]) -> Optional[float]:
        return _compute_auroc(
            [float(r["label"]) for r in rows],
            [float(r["doc_logit"]) for r in rows],
        )

    humans = [r for r in predictions if int(r["label"]) == 0]
    ais = [r for r in predictions if int(r["label"]) == 1]

    def _matches(row: dict[str, Any], key: str) -> bool:
        g = str(row.get("genre", "")).strip().lower()
        c = str(row.get("category", "")).strip().lower()
        return g == key or c == key

    for key in ("paper", "essay"):
        matched = [r for r in predictions if _matches(r, key)]
        if matched:
            slices[key] = _slice_auc(matched)

    for key in ("ai_full", "ai_polished"):
        matched = [r for r in predictions if _matches(r, key)]
        if matched:
            slices[key] = _slice_auc(humans + [r for r in ais if _matches(r, key)])

    return slices


def evaluate_labeled_records(
    model: DualSignalDetector,
    records: Sequence[PaperRecord | dict[str, Any]],
    tokenizer: Any,
    *,
    prompt_cfg: Optional[PromptConfig] = None,
    max_length: int = 2048,
    stride: int = 512,
    batch_size: int = 4,
    device: Optional[torch.device | str] = None,
    amp_dtype: Optional[str] = None,
    threshold_logit: float = 0.0,
    lengths: Optional[Sequence[int]] = None,
) -> dict[str, Any]:
    """Evaluate a `DualSignalDetector` on labeled documents."""
    resolved_prompt = prompt_cfg or PromptConfig(prompt_mode="off")
    resolved_device = torch.device(device) if isinstance(device, str) else (device or _select_device())
    resolved_amp = _resolve_amp_dtype(resolved_device, amp_dtype)

    paper_recs, meta_map = _normalize_labeled_rows(records)
    mean_logits, n_chunks_map, n_tokens_map = _score_records_sliding_window(
        model,
        paper_recs,
        tokenizer,
        prompt_cfg=resolved_prompt,
        max_length=max_length,
        stride=stride,
        batch_size=batch_size,
        device=resolved_device,
        amp_dtype=resolved_amp,
    )

    rec_by_id = {r.doc_id: r for r in paper_recs}
    predictions: list[dict[str, Any]] = []
    doc_labels: list[float] = []
    doc_logits: list[float] = []
    hu_lens: list[float] = []
    hu_logits: list[float] = []
    ai_lens: list[float] = []
    ai_logits: list[float] = []

    for doc_id in sorted(mean_logits):
        rec = rec_by_id[doc_id]
        meta = meta_map.get(doc_id, {})
        logit = float(mean_logits[doc_id])
        prob = _sigmoid(logit)
        label = int(rec.label)
        n_tok = int(n_tokens_map.get(doc_id, 0))

        doc_labels.append(float(label))
        doc_logits.append(logit)
        if label == 0:
            hu_lens.append(float(n_tok))
            hu_logits.append(logit)
        else:
            ai_lens.append(float(n_tok))
            ai_logits.append(logit)

        predictions.append(
            {
                "doc_id": doc_id,
                "label": label,
                "source_model": str(meta.get("source_model", "unknown")),
                "humanized": bool(meta.get("humanized", False)),
                "domain": str(meta.get("domain", "")),
                "genre": str(meta.get("genre", "")),
                "category": str(meta.get("category", "")),
                "n_tokens": n_tok,
                "n_chunks": int(n_chunks_map.get(doc_id, 0)),
                "doc_logit": logit,
                "doc_prob": prob,
            }
        )

    humans = [p for p in predictions if p["label"] == 0]
    ais = [p for p in predictions if p["label"] == 1]

    fpr_05 = _rate(sum(1 for p in humans if p["doc_prob"] >= 0.5), len(humans))
    tpr_05 = _rate(sum(1 for p in ais if p["doc_prob"] >= 0.5), len(ais))
    fpr_th = _rate(sum(1 for p in humans if p["doc_logit"] >= threshold_logit), len(humans))
    tpr_th = _rate(sum(1 for p in ais if p["doc_logit"] >= threshold_logit), len(ais))

    r_hu, _ = _compute_token_correlations(
        np.asarray(hu_lens, dtype=np.float64),
        np.asarray(hu_logits, dtype=np.float64),
    )
    r_ai, _ = _compute_token_correlations(
        np.asarray(ai_lens, dtype=np.float64),
        np.asarray(ai_logits, dtype=np.float64),
    )

    auroc_at_len: Optional[dict[str, Optional[float]]] = None
    parsed_lengths = tuple(int(x) for x in (lengths or ()))
    if parsed_lengths and paper_recs:
        len_res = evaluate_length_robustness(
            model,
            paper_recs,
            tokenizer,
            resolved_prompt,
            resolved_device,
            resolved_amp,
            lengths=parsed_lengths,
            batch_size=batch_size,
            max_length=max_length,
            stride=stride,
        )
        auroc_at_len = len_res["auroc_at_len"]

    return {
        "n_docs": len(predictions),
        "n_human": len(humans),
        "n_ai": len(ais),
        "threshold_logit": float(threshold_logit),
        "doc_auroc": _compute_auroc(doc_labels, doc_logits),
        "tpr_at_5pct_fpr": _compute_tpr_at_fpr(doc_labels, doc_logits, 0.05),
        "tpr_at_1pct_fpr": _compute_tpr_at_fpr(doc_labels, doc_logits, 0.01),
        "fpr_at_0.5": fpr_05,
        "tpr_at_0.5": tpr_05,
        "fpr_at_thresh": fpr_th,
        "tpr_at_thresh": tpr_th,
        "per_slice_auroc": _compute_extended_slice_auroc(predictions),
        "auroc_at_len": auroc_at_len,
        "len_logit_pearson": {"human": r_hu, "ai": r_ai},
        "predictions": predictions,
    }


def _aggregate_paraphrase_group(
    pairs: Sequence[dict[str, Any]],
    threshold_logit: float,
) -> dict[str, Any]:
    if not pairs:
        return {
            "n_pairs": 0,
            "median_delta_logit": None,
            "median_orig_prob": None,
            "median_para_prob": None,
            "escape_rate_p50": None,
            "escape_rate_p80": None,
            "escape_rate_thresh": None,
            "n_eligible_p50": 0,
            "n_eligible_p80": 0,
            "n_eligible_thresh": 0,
        }

    deltas = [float(p["delta_logit"]) for p in pairs]
    orig_probs = [float(p["orig_prob"]) for p in pairs]
    para_probs = [float(p["para_prob"]) for p in pairs]

    elig_p50 = [p for p in pairs if p["orig_prob"] >= 0.5]
    elig_p80 = [p for p in pairs if p["orig_prob"] >= 0.8]
    elig_th = [p for p in pairs if p["orig_logit"] >= threshold_logit]

    esc_p50 = _rate(sum(1 for p in elig_p50 if p["para_prob"] < 0.5), len(elig_p50))
    esc_p80 = _rate(sum(1 for p in elig_p80 if p["para_prob"] < 0.8), len(elig_p80))
    esc_th = _rate(sum(1 for p in elig_th if p["para_logit"] < threshold_logit), len(elig_th))

    return {
        "n_pairs": len(pairs),
        "median_delta_logit": float(np.median(deltas)),
        "median_orig_prob": float(np.median(orig_probs)),
        "median_para_prob": float(np.median(para_probs)),
        "escape_rate_p50": esc_p50,
        "escape_rate_p80": esc_p80,
        "escape_rate_thresh": esc_th,
        "n_eligible_p50": len(elig_p50),
        "n_eligible_p80": len(elig_p80),
        "n_eligible_thresh": len(elig_th),
    }


def evaluate_paraphrase_pairs(
    model: DualSignalDetector,
    rows: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    prompt_cfg: Optional[PromptConfig] = None,
    max_length: int = 2048,
    stride: int = 512,
    batch_size: int = 4,
    device: Optional[torch.device | str] = None,
    amp_dtype: Optional[str] = None,
    threshold_logit: float = 0.0,
) -> dict[str, Any]:
    """Evaluate paired original vs paraphrased texts and compute escape rates."""
    resolved_prompt = prompt_cfg or PromptConfig(prompt_mode="off")
    resolved_device = torch.device(device) if isinstance(device, str) else (device or _select_device())
    resolved_amp = _resolve_amp_dtype(resolved_device, amp_dtype)

    recs: list[PaperRecord] = []
    meta_rows: list[dict[str, str]] = []
    for idx, row in enumerate(rows):
        pair_id = str(row.get("id") or row.get("doc_id") or f"pair_{idx:05d}")
        orig_text = str(row.get("orig_text") or "")
        para_text = str(row.get("para_text") or "")
        if not orig_text.strip() or not para_text.strip():
            continue
        attack_group = str(row.get("attack_group") or "unknown").strip().lower()
        source_model = str(row.get("source_model") or "unknown")
        orig_key = f"orig::{idx}::{pair_id}"
        para_key = f"para::{idx}::{pair_id}"
        recs.append(PaperRecord(doc_id=orig_key, text=orig_text, label=1, source_model=source_model))
        recs.append(PaperRecord(doc_id=para_key, text=para_text, label=1, source_model=source_model))
        meta_rows.append(
            {
                "id": pair_id,
                "attack_group": attack_group,
                "source_model": source_model,
                "orig_key": orig_key,
                "para_key": para_key,
            }
        )

    logits_map, _, _ = _score_records_sliding_window(
        model,
        recs,
        tokenizer,
        prompt_cfg=resolved_prompt,
        max_length=max_length,
        stride=stride,
        batch_size=batch_size,
        device=resolved_device,
        amp_dtype=resolved_amp,
    )

    pairs: list[dict[str, Any]] = []
    for meta in meta_rows:
        orig_key = meta["orig_key"]
        para_key = meta["para_key"]
        if orig_key not in logits_map or para_key not in logits_map:
            continue
        orig_logit = float(logits_map[orig_key])
        para_logit = float(logits_map[para_key])
        pairs.append(
            {
                "id": meta["id"],
                "attack_group": meta["attack_group"],
                "source_model": meta["source_model"],
                "orig_logit": orig_logit,
                "orig_prob": _sigmoid(orig_logit),
                "para_logit": para_logit,
                "para_prob": _sigmoid(para_logit),
                "delta_logit": para_logit - orig_logit,
            }
        )

    std_pairs = [p for p in pairs if p["attack_group"] == "std"]
    agg_pairs = [p for p in pairs if p["attack_group"] == "agg"]
    groups = {
        "std": _aggregate_paraphrase_group(std_pairs, threshold_logit),
        "agg": _aggregate_paraphrase_group(agg_pairs, threshold_logit),
        "all": _aggregate_paraphrase_group(pairs, threshold_logit),
    }

    return {
        "threshold_logit": float(threshold_logit),
        "n_pairs": len(pairs),
        "groups": groups,
        "pairs": pairs,
    }


def _make_sample_onnx_batch(
    tokenizer: Any,
    *,
    prompt_cfg: Optional[PromptConfig] = None,
    max_length: int = 2048,
    sample_text: Optional[str] = None,
) -> dict[str, torch.Tensor]:
    if sample_text and sample_text.strip():
        rec = PaperRecord(doc_id="onnx_sample", text=sample_text, label=0)
        ds = DualSignalDataset(
            [rec],
            tokenizer,
            prompt_cfg=prompt_cfg or PromptConfig(prompt_mode="off"),
            max_length=max_length,
            stride=max(1, max_length // 4),
            is_train=False,
            multi_length=False,
        )
        if len(ds) > 0:
            item = ds[0]
            return {
                "input_ids": torch.from_numpy(item["input_ids"]).unsqueeze(0).to(dtype=torch.long),
                "attention_mask": torch.from_numpy(item["attention_mask"]).unsqueeze(0).to(dtype=torch.long),
                "content_mask": torch.from_numpy(item["content_mask"]).unsqueeze(0).to(dtype=torch.float32),
            }

    seq_len = min(32, max(8, int(max_length)))
    input_ids = torch.ones((1, seq_len), dtype=torch.long)
    attention_mask = torch.ones((1, seq_len), dtype=torch.long)
    content_mask = torch.ones((1, seq_len), dtype=torch.float32)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "content_mask": content_mask,
    }


@torch.no_grad()
def check_onnx_parity(
    model: DualSignalDetector,
    onnx_path: str | Path,
    tokenizer: Any,
    *,
    prompt_cfg: Optional[PromptConfig] = None,
    max_length: int = 2048,
    sample_text: Optional[str] = None,
    sample_batch: Optional[dict[str, torch.Tensor]] = None,
) -> dict[str, Any]:
    """Compare PyTorch vs ONNX Runtime (CPUExecutionProvider) on a single sample."""
    import onnxruntime as ort

    path = Path(onnx_path)
    if not path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {path}")

    batch = sample_batch or _make_sample_onnx_batch(
        tokenizer,
        prompt_cfg=prompt_cfg,
        max_length=max_length,
        sample_text=sample_text,
    )
    input_ids = batch["input_ids"].detach().cpu().to(dtype=torch.long)
    attention_mask = batch["attention_mask"].detach().cpu().to(dtype=torch.long)
    content_mask = batch["content_mask"].detach().cpu().to(dtype=torch.float32)

    orig_device = next(model.parameters()).device
    model_cpu = model.eval().to("cpu")
    try:
        pt_doc, pt_tok = model_cpu(
            input_ids=input_ids,
            attention_mask=attention_mask,
            content_mask=content_mask,
        )
        pt_doc_np = pt_doc.detach().float().cpu().numpy().reshape(-1)
        pt_tok_np = pt_tok.detach().float().cpu().numpy().reshape(-1)
    finally:
        if orig_device.type != "cpu":
            model.to(orig_device)

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ort_inputs = {
        "input_ids": input_ids.numpy().astype(np.int64),
        "attention_mask": attention_mask.numpy().astype(np.int64),
        "content_mask": content_mask.numpy().astype(np.float32),
    }
    ort_doc, ort_tok = session.run(["doc_logit", "token_logits"], ort_inputs)
    ort_doc_np = np.asarray(ort_doc, dtype=np.float32).reshape(-1)
    ort_tok_np = np.asarray(ort_tok, dtype=np.float32).reshape(-1)

    tok_abs_diff = np.abs(pt_tok_np - ort_tok_np)
    tok_pearson, _ = _compute_token_correlations(
        pt_tok_np.astype(np.float64),
        ort_tok_np.astype(np.float64),
    )

    return {
        "onnx_path": str(path),
        "onnx_name": path.name,
        "seq_len": int(input_ids.shape[1]),
        "pytorch_doc_logit": float(pt_doc_np[0]),
        "onnx_doc_logit": float(ort_doc_np[0]),
        "doc_logit_abs_diff": float(abs(float(pt_doc_np[0]) - float(ort_doc_np[0]))),
        "token_logits_max_abs_diff": float(np.max(tok_abs_diff)),
        "token_logits_mean_abs_diff": float(np.mean(tok_abs_diff)),
        "token_logits_pearson_r": tok_pearson,
    }


def _fmt(val: Optional[float], digits: int = 4) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def _print_summary(payload: dict[str, Any]) -> None:
    print("=== Evaluation Summary ===")
    print(f"Checkpoint: {payload['checkpoint']}")
    print(f"Backbone:   {payload['backbone']} ({payload['backbone_type']}, bidir={payload['bidirectional']})")
    print(f"Threshold:  logit >= {payload['threshold_logit']:.4f}")

    labeled = payload.get("labeled") or {}
    if labeled:
        print("\n[Labeled Datasets]")
        header = (
            f"{'Dataset':<22} {'N(H/A)':>11} {'AUROC':>7} {'TPR@5%':>7} "
            f"{'TPR@1%':>7} {'FPR@.5':>7} {'TPR@.5':>7} {'FPR@th':>7} {'TPR@th':>7}"
        )
        print(header)
        print("-" * len(header))
        for name, res in labeled.items():
            counts = f"{res['n_docs']}({res['n_human']}/{res['n_ai']})"
            print(
                f"{name:<22} {counts:>11} {_fmt(res['doc_auroc']):>7} "
                f"{_fmt(res['tpr_at_5pct_fpr']):>7} {_fmt(res['tpr_at_1pct_fpr']):>7} "
                f"{_fmt(res['fpr_at_0.5']):>7} {_fmt(res['tpr_at_0.5']):>7} "
                f"{_fmt(res['fpr_at_thresh']):>7} {_fmt(res['tpr_at_thresh']):>7}"
            )
            slices = res.get("per_slice_auroc") or {}
            slice_str = ", ".join(f"{k}={_fmt(v, 3)}" for k, v in slices.items() if v is not None)
            if slice_str:
                print(f"  slices: {slice_str}")
            if res.get("auroc_at_len"):
                len_str = ", ".join(f"{k}={_fmt(v, 3)}" for k, v in res["auroc_at_len"].items())
                print(f"  auroc_at_len: {len_str}")
            lp = res.get("len_logit_pearson") or {}
            print(f"  len_logit_pearson: human={_fmt(lp.get('human'), 3)}, ai={_fmt(lp.get('ai'), 3)}")

    para = payload.get("paraphrase")
    if para:
        print("\n[Paraphrase Attacks]")
        header = (
            f"{'Group':<8} {'N':>5} {'MedΔLogit':>10} {'MedP_orig':>10} {'MedP_para':>10} "
            f"{'Esc@p50':>8} {'Esc@p80':>8} {'Esc@thr':>8}"
        )
        print(header)
        print("-" * len(header))
        for gname in ("std", "agg", "all"):
            g = (para.get("groups") or {}).get(gname) or {}
            print(
                f"{gname:<8} {int(g.get('n_pairs', 0)):>5} {_fmt(g.get('median_delta_logit')):>10} "
                f"{_fmt(g.get('median_orig_prob')):>10} {_fmt(g.get('median_para_prob')):>10} "
                f"{_fmt(g.get('escape_rate_p50')):>8} {_fmt(g.get('escape_rate_p80')):>8} "
                f"{_fmt(g.get('escape_rate_thresh')):>8}"
            )

    onnx_res = payload.get("onnx_parity") or {}
    if onnx_res:
        print("\n[ONNX Parity]")
        header = f"{'ONNX File':<28} {'SeqLen':>6} {'|Δdoc|':>10} {'max|Δtok|':>10} {'mean|Δtok|':>10} {'tok_r':>8}"
        print(header)
        print("-" * len(header))
        for name, r in onnx_res.items():
            print(
                f"{name:<28} {int(r['seq_len']):>6} {r['doc_logit_abs_diff']:>10.2e} "
                f"{r['token_logits_max_abs_diff']:>10.2e} {r['token_logits_mean_abs_diff']:>10.2e} "
                f"{_fmt(r['token_logits_pearson_r'], 5):>8}"
            )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a trained DualSignalDetector checkpoint.")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to best_model.pt or last_model.pt.")
    p.add_argument(
        "--labeled-jsonl",
        type=Path,
        action="append",
        default=[],
        help="Labeled JSONL file to evaluate (may be passed multiple times).",
    )
    p.add_argument(
        "--paraphrase-jsonl",
        type=Path,
        default=None,
        help="Optional paired paraphrase JSONL file (id, attack_group, source_model, orig_text, para_text).",
    )
    p.add_argument(
        "--onnx-path",
        type=Path,
        action="append",
        default=[],
        help="Optional ONNX model path to check parity against PyTorch (may be passed multiple times).",
    )
    p.add_argument(
        "--lengths",
        type=str,
        default=None,
        help="Optional comma-separated content token lengths for robustness eval, e.g. '256,512,1024,2048'.",
    )
    p.add_argument(
        "--threshold-logit",
        type=float,
        default=0.0,
        help="Calibrated logit threshold for FPR/TPR and paraphrase escape reporting (default 0.0 -> p=0.5).",
    )
    p.add_argument("--output", type=Path, default=None, help="Output JSON report path.")
    p.add_argument("--batch-size", type=int, default=4, help="Evaluation batch size.")
    p.add_argument("--device", type=str, default=None, help="Device override (cuda/mps/cpu).")
    p.add_argument("--allow-download", action="store_true", help="Allow HF Hub downloads (sets local_files_only=False).")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    lengths = parse_lengths(args.lengths)

    model, tokenizer, train_cfg, device = load_checkpoint_and_tokenizer(
        args.checkpoint,
        device=args.device,
        local_files_only=not args.allow_download,
    )
    amp_dtype = _resolve_amp_dtype(device, None)

    labeled_results: dict[str, Any] = {}
    sample_text: Optional[str] = None
    for path in args.labeled_jsonl:
        rows = load_labeled_jsonl(path)
        if sample_text is None:
            for r in rows:
                t = str(r.get("text") or "")
                if t.strip():
                    sample_text = t
                    break
        key = path.stem
        if key in labeled_results:
            suffix = 2
            while f"{key}_{suffix}" in labeled_results:
                suffix += 1
            key = f"{key}_{suffix}"
        labeled_results[key] = evaluate_labeled_records(
            model,
            rows,
            tokenizer,
            prompt_cfg=train_cfg.prompt,
            max_length=train_cfg.max_length,
            stride=train_cfg.stride,
            batch_size=args.batch_size,
            device=device,
            amp_dtype=amp_dtype,
            threshold_logit=args.threshold_logit,
            lengths=lengths or None,
        )

    paraphrase_results: Optional[dict[str, Any]] = None
    if args.paraphrase_jsonl is not None:
        p_rows = load_paraphrase_jsonl(args.paraphrase_jsonl)
        if sample_text is None:
            for r in p_rows:
                t = str(r.get("orig_text") or "")
                if t.strip():
                    sample_text = t
                    break
        paraphrase_results = evaluate_paraphrase_pairs(
            model,
            p_rows,
            tokenizer,
            prompt_cfg=train_cfg.prompt,
            max_length=train_cfg.max_length,
            stride=train_cfg.stride,
            batch_size=args.batch_size,
            device=device,
            amp_dtype=amp_dtype,
            threshold_logit=args.threshold_logit,
        )

    onnx_results: dict[str, Any] = {}
    for o_path in args.onnx_path:
        key = o_path.name
        if key in onnx_results:
            key = str(o_path)
        onnx_results[key] = check_onnx_parity(
            model,
            o_path,
            tokenizer,
            prompt_cfg=train_cfg.prompt,
            max_length=train_cfg.max_length,
            sample_text=sample_text,
        )

    payload: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "backbone": train_cfg.model.backbone_name,
        "backbone_type": model.backbone_type,
        "bidirectional": bool(model.bidirectional),
        "max_length": int(train_cfg.max_length),
        "stride": int(train_cfg.stride),
        "prompt_mode": train_cfg.prompt.prompt_mode,
        "threshold_logit": float(args.threshold_logit),
        "lengths": list(lengths),
        "labeled": labeled_results,
        "paraphrase": paraphrase_results,
        "onnx_parity": onnx_results,
    }

    _print_summary(payload)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nWrote evaluation report: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
