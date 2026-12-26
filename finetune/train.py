"""PyTorch training loop for modern <1B encoders and LLM2Vec AIGC detectors.

Supports two stages:
- `--stage mntp`: Stage-1 Masked Next Token Prediction (LLM2Vec bidirectional warmup)
- `--stage finetune`: Stage-2 dual-signal (`doc_logit` + `token_logits`) training
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finetune.config import (
    BACKBONE_PRESETS,
    LossConfig,
    PromptConfig,
    TrainConfig,
    apply_backbone_preset,
)
from finetune.dataset import (
    DualSignalDataset,
    _get_special_token_ids,
    _tokenize_prefix_ids,
    _tokenize_with_offsets,
    build_doc_balanced_weights,
    load_manifest_records,
    lomo_doc_split,
    make_collate_fn,
    standardize_teacher_splits,
    stratified_doc_split,
)
from finetune.mntp import MNTPModel, apply_mntp_mask
from finetune.model import DualSignalDetector


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device(preferred: Optional[str] = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _compute_auroc(labels: list[float], scores: list[float]) -> Optional[float]:
    if len(labels) < 2:
        return None
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if np.unique(y).size < 2:
        return None
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y, s))
    except Exception:
        order = np.argsort(s)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
        pos = y == 1
        n_pos = int(pos.sum())
        n_neg = int((~pos).sum())
        if n_pos == 0 or n_neg == 0:
            return None
        return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _compute_tpr_at_fpr(labels: list[float], scores: list[float], fpr: float) -> Optional[float]:
    if len(labels) < 2:
        return None
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    neg = s[y == 0]
    pos = s[y == 1]
    if neg.size == 0 or pos.size == 0:
        return None
    thresh = float(np.quantile(neg, 1.0 - fpr))
    return float(np.mean(pos >= thresh))


def _compute_token_correlations(
    preds: np.ndarray,
    targets: np.ndarray,
) -> tuple[Optional[float], Optional[float]]:
    if preds.size < 3 or targets.size < 3:
        return None, None
    finite = np.isfinite(preds) & np.isfinite(targets)
    p = preds[finite]
    t = targets[finite]
    if p.size < 3 or float(np.std(p)) < 1e-12 or float(np.std(t)) < 1e-12:
        return None, None
    pearson_val: Optional[float] = None
    spearman_val: Optional[float] = None
    try:
        from scipy.stats import pearsonr, spearmanr

        pr = pearsonr(p, t)
        sr = spearmanr(p, t)
        pv = float(pr.statistic if hasattr(pr, "statistic") else pr[0])
        sv = float(sr.statistic if hasattr(sr, "statistic") else sr[0])
        pearson_val = pv if math.isfinite(pv) else None
        spearman_val = sv if math.isfinite(sv) else None
    except Exception:
        pv = float(np.corrcoef(p, t)[0, 1])
        pearson_val = pv if math.isfinite(pv) else None
        pr_rank = np.argsort(np.argsort(p)).astype(np.float64)
        tr_rank = np.argsort(np.argsort(t)).astype(np.float64)
        if float(np.std(pr_rank)) > 1e-12 and float(np.std(tr_rank)) > 1e-12:
            sv = float(np.corrcoef(pr_rank, tr_rank)[0, 1])
            spearman_val = sv if math.isfinite(sv) else None
    return pearson_val, spearman_val


def _compute_per_slice_auroc(val_predictions: list[dict[str, Any]]) -> dict[str, Optional[float]]:
    def _slice_auc(rows: list[dict[str, Any]]) -> Optional[float]:
        return _compute_auroc(
            [float(r["label"]) for r in rows],
            [float(r["doc_logit"]) for r in rows],
        )

    humans = [r for r in val_predictions if int(r["label"]) == 0]
    ais = [r for r in val_predictions if int(r["label"]) == 1]

    return {
        "standard": _slice_auc(humans + [r for r in ais if not bool(r.get("humanized", False))]),
        "humanized": _slice_auc(humans + [r for r in ais if bool(r.get("humanized", False))]),
        "claude": _slice_auc(humans + [r for r in ais if "claude" in str(r.get("source_model", "")).lower()]),
        "helium": _slice_auc(humans + [r for r in ais if "helium" in str(r.get("source_model", "")).lower()]),
        "stem": _slice_auc([r for r in val_predictions if str(r.get("domain", "")) == "stem"]),
        "hum_soc": _slice_auc([r for r in val_predictions if str(r.get("domain", "")) == "hum_soc"]),
    }


def _apply_split_file(
    records: list[Any],
    split_file: str | Path,
) -> tuple[list[Any], list[Any]]:
    path = Path(split_file)
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Split file {path} must contain a JSON object with 'train_ids' and 'val_ids'.")
    raw_train = [str(x) for x in payload.get("train_ids") or []]
    raw_val = [str(x) for x in payload.get("val_ids") or []]
    overlap = set(raw_train) & set(raw_val)
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(f"Split file {path} has overlapping train_ids/val_ids (e.g. {sample}).")

    rec_by_id = {r.doc_id: r for r in records}
    train_recs: list[Any] = []
    seen_tr: set[str] = set()
    for doc_id in raw_train:
        if doc_id in rec_by_id and doc_id not in seen_tr:
            train_recs.append(rec_by_id[doc_id])
            seen_tr.add(doc_id)

    val_recs: list[Any] = []
    seen_va: set[str] = set()
    for doc_id in raw_val:
        if doc_id in rec_by_id and doc_id not in seen_va:
            val_recs.append(rec_by_id[doc_id])
            seen_va.add(doc_id)

    if not train_recs:
        raise RuntimeError(f"Split file {path} matched 0 training records.")
    return train_recs, val_recs


def _build_doc_meta(records: list[Any]) -> dict[str, dict[str, Any]]:
    return {
        r.doc_id: {
            "source_model": getattr(r, "source_model", "unknown"),
            "humanized": bool(getattr(r, "humanized", False)),
            "domain": str(getattr(r, "domain", "")),
        }
        for r in records
    }


def _strip_val_predictions(val_metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in val_metrics.items() if k != "val_predictions"}


def _write_val_predictions(out_dir: Path, val_metrics: dict[str, Any]) -> None:
    preds = val_metrics.get("val_predictions")
    if isinstance(preds, list):
        (out_dir / "val_predictions.json").write_text(
            json.dumps(preds, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _peak_vram_gb(device: torch.device) -> Optional[float]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3), 4)
    except Exception:
        return None


def _autocast_ctx(device: torch.device, amp_dtype: str):
    if amp_dtype == "fp32" or device.type == "cpu":
        if amp_dtype == "bf16" and device.type == "cpu":
            return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
        return nullcontext()
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


def _cosine_warmup_lambda(current_step: int, warmup_steps: int, total_steps: int) -> float:
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and current_step < warmup_steps:
        return float(current_step + 1) / float(max(1, warmup_steps))
    progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
    return out


def _resolve_mask_token_id(tokenizer: Any, cfg: TrainConfig, vocab_size: int) -> int:
    if cfg.mntp.mask_token_id is not None:
        return int(cfg.mntp.mask_token_id)
    for attr in ("mask_token_id", "unk_token_id", "pad_token_id", "eos_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None and 0 <= int(val) < vocab_size:
            return int(val)
    return 0


def _prepare_loaders(cfg: TrainConfig, device: torch.device):
    from transformers import AutoTokenizer

    records = load_manifest_records(
        cfg.manifest_path,
        genre_filter=cfg.genre_filter or None,
        teacher_path=cfg.teacher_path if cfg.stage == "finetune" else None,
        teacher_metric=cfg.loss.teacher_metric,
        human_labels_dir=cfg.human_labels_dir if cfg.stage == "finetune" else None,
        standardize_teacher=False,
    )
    if not records:
        raise RuntimeError(f"No records loaded from {cfg.manifest_path!r} (genre={cfg.genre_filter!r}).")

    if cfg.split_file:
        train_recs, val_recs = _apply_split_file(records, cfg.split_file)
    elif cfg.val_strategy == "lomo":
        if not cfg.lomo_model:
            raise ValueError("TrainConfig.lomo_model must be set when val_strategy='lomo'.")
        train_recs, val_recs = lomo_doc_split(records, cfg.lomo_model)
    else:
        train_recs, val_recs = stratified_doc_split(records, val_ratio=cfg.val_ratio, seed=cfg.seed)

    if cfg.loss.teacher_target_mode == "zscore_sigmoid":
        standardize_teacher_splits(train_recs, val_recs)

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.backbone_name,
        local_files_only=cfg.model.local_files_only,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0
    collate_fn = make_collate_fn(pad_token_id=pad_id)

    train_ds = DualSignalDataset(
        train_recs,
        tokenizer,
        prompt_cfg=cfg.prompt,
        max_length=cfg.max_length,
        stride=cfg.stride,
        is_train=True,
        multi_length=cfg.multi_length,
        multi_length_prob=cfg.multi_length_prob,
        min_crop_tokens=cfg.min_crop_tokens,
        length_buckets=cfg.length_buckets,
        seed=cfg.seed,
    )
    val_ds = DualSignalDataset(
        val_recs,
        tokenizer,
        prompt_cfg=cfg.prompt,
        max_length=cfg.max_length,
        stride=cfg.stride,
        is_train=False,
        multi_length=False,
    )
    if len(train_ds) == 0:
        raise RuntimeError("Training dataset produced 0 chunks.")

    if cfg.balance_doc_chunks and len(train_ds) > 0:
        weights = build_doc_balanced_weights(train_ds)
        gen = torch.Generator()
        gen.manual_seed(cfg.seed)
        sampler = WeightedRandomSampler(
            weights,
            num_samples=len(train_ds),
            replacement=True,
            generator=gen,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            sampler=sampler,
            num_workers=cfg.num_workers,
            collate_fn=collate_fn,
            pin_memory=(device.type == "cuda"),
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            collate_fn=collate_fn,
            pin_memory=(device.type == "cuda"),
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    return tokenizer, train_recs, val_recs, train_ds, val_ds, train_loader, val_loader


@torch.no_grad()
def evaluate(
    model: DualSignalDetector,
    loader: DataLoader,
    loss_cfg: LossConfig,
    device: torch.device,
    amp_dtype: str,
    *,
    doc_meta: Optional[dict[str, dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Evaluate chunk-level losses, token correlations, slice AUROCs, and per-doc predictions."""
    model.eval()
    totals = {
        "loss": 0.0,
        "loss_doc": 0.0,
        "loss_teacher": 0.0,
        "loss_human": 0.0,
        "loss_consist": 0.0,
    }
    n_batches = 0
    doc_logits_by_id: dict[str, list[float]] = {}
    doc_label_by_id: dict[str, float] = {}
    tok_pred_chunks: list[np.ndarray] = []
    tok_tgt_chunks: list[np.ndarray] = []

    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        with _autocast_ctx(device, amp_dtype):
            doc_logit, token_logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                content_mask=batch["content_mask"],
            )
            losses = model.compute_loss(
                doc_logit=doc_logit,
                token_logits=token_logits,
                doc_labels=batch["doc_labels"],
                loss_cfg=loss_cfg,
                content_mask=batch["content_mask"],
                teacher_targets=batch["teacher_targets"],
                teacher_mask=batch["teacher_mask"],
                human_sub_targets=batch["human_sub_targets"],
                human_sub_mask=batch["human_sub_mask"],
                human_para_targets=batch["human_para_targets"],
                human_para_mask=batch["human_para_mask"],
            )

        for k in totals:
            totals[k] += float(losses[k].item())
        n_batches += 1

        t_mask = (batch["teacher_mask"] * batch["content_mask"]) > 0.5
        if bool(t_mask.any().item()):
            tok_pred_chunks.append(token_logits.detach().float()[t_mask].cpu().numpy())
            tok_tgt_chunks.append(batch["teacher_targets"].detach().float()[t_mask].cpu().numpy())

        logits_cpu = doc_logit.detach().float().cpu().tolist()
        labels_cpu = batch["doc_labels"].detach().float().cpu().tolist()
        for doc_id, lg, lb in zip(batch["doc_ids"], logits_cpu, labels_cpu):
            doc_logits_by_id.setdefault(doc_id, []).append(float(lg))
            doc_label_by_id[doc_id] = float(lb)

    avg = {k: (v / n_batches if n_batches > 0 else 0.0) for k, v in totals.items()}
    meta_map = doc_meta or {}
    val_predictions: list[dict[str, Any]] = []
    doc_scores: list[float] = []
    doc_labels: list[float] = []
    for doc_id in sorted(doc_logits_by_id):
        mean_logit = float(np.mean(doc_logits_by_id[doc_id]))
        label_f = float(doc_label_by_id[doc_id])
        meta = meta_map.get(doc_id, {})
        doc_scores.append(mean_logit)
        doc_labels.append(label_f)
        val_predictions.append(
            {
                "doc_id": doc_id,
                "label": int(round(label_f)),
                "source_model": str(meta.get("source_model", "unknown")),
                "humanized": bool(meta.get("humanized", False)),
                "domain": str(meta.get("domain", "")),
                "doc_logit": mean_logit,
                "doc_prob": _sigmoid(mean_logit),
                "n_chunks": len(doc_logits_by_id[doc_id]),
            }
        )

    if tok_pred_chunks:
        tok_preds = np.concatenate(tok_pred_chunks, axis=0)
        tok_tgts = np.concatenate(tok_tgt_chunks, axis=0)
        tok_pearson, tok_spearman = _compute_token_correlations(tok_preds, tok_tgts)
    else:
        tok_pearson, tok_spearman = None, None

    avg["doc_auroc"] = _compute_auroc(doc_labels, doc_scores)
    avg["tpr_at_5pct_fpr"] = _compute_tpr_at_fpr(doc_labels, doc_scores, 0.05)
    avg["tpr_at_1pct_fpr"] = _compute_tpr_at_fpr(doc_labels, doc_scores, 0.01)
    avg["token_pearson"] = tok_pearson
    avg["token_spearman"] = tok_spearman
    avg["per_slice_auroc"] = _compute_per_slice_auroc(val_predictions)
    avg["n_docs"] = len(doc_labels)
    avg["n_chunks"] = sum(len(v) for v in doc_logits_by_id.values())
    avg["val_predictions"] = val_predictions
    return avg


def _summarize_train_lengths(labels: list[float], lens: list[float]) -> dict[str, Any]:
    if not lens:
        return {
            "min": None,
            "p25": None,
            "med": None,
            "p75": None,
            "max": None,
            "human_mean": None,
            "ai_mean": None,
            "train_len_auroc": None,
        }
    arr = np.asarray(lens, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    hu = arr[y == 0]
    ai = arr[y == 1]
    return {
        "min": int(arr.min()),
        "p25": float(np.percentile(arr, 25)),
        "med": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "max": int(arr.max()),
        "human_mean": float(hu.mean()) if hu.size > 0 else None,
        "ai_mean": float(ai.mean()) if ai.size > 0 else None,
        "train_len_auroc": _compute_auroc(labels, lens),
    }


@torch.no_grad()
def evaluate_length_robustness(
    model: DualSignalDetector,
    val_recs: list[Any],
    tokenizer: Any,
    prompt_cfg: PromptConfig,
    device: torch.device,
    amp_dtype: str,
    lengths: tuple[int, ...] = (256, 512, 1024, 2048),
    batch_size: int = 4,
    *,
    max_length: int = 2048,
    stride: int = 512,
) -> dict[str, Any]:
    """Evaluate fixed-length AUROC, length-logit Pearson correlation, and val chunk length AUROC."""
    model.eval()
    bos_id, eos_id, pad_id = _get_special_token_ids(tokenizer)
    prefix_ids = _tokenize_prefix_ids(tokenizer, prompt_cfg)
    head_ids: list[int] = []
    if bos_id is not None:
        head_ids.append(bos_id)
    head_ids.extend(prefix_ids)
    tail_ids: list[int] = [eos_id] if eos_id is not None else []
    overhead = len(head_ids) + len(tail_ids)
    cap_limit = max(1, int(max_length) - overhead)

    tokenized: list[tuple[Any, list[int]]] = []
    doc_n_tokens: dict[str, int] = {}
    for rec in val_recs:
        ids, _ = _tokenize_with_offsets(tokenizer, rec.text)
        if not ids:
            continue
        tokenized.append((rec, ids))
        doc_n_tokens[rec.doc_id] = len(ids)

    def _score_content_seqs(seqs: list[list[int]]) -> list[float]:
        scores: list[float] = []
        bs = max(1, int(batch_size))
        for start in range(0, len(seqs), bs):
            chunk = seqs[start : start + bs]
            wrapped = [head_ids + s + tail_ids for s in chunk]
            max_seq = max(len(w) for w in wrapped)
            cur_bs = len(wrapped)
            input_ids = torch.full((cur_bs, max_seq), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros((cur_bs, max_seq), dtype=torch.long, device=device)
            content_mask = torch.zeros((cur_bs, max_seq), dtype=torch.float32, device=device)
            for i, (w, s) in enumerate(zip(wrapped, chunk)):
                input_ids[i, : len(w)] = torch.tensor(w, dtype=torch.long, device=device)
                attention_mask[i, : len(w)] = 1
                n_head = len(head_ids)
                content_mask[i, n_head : n_head + len(s)] = 1.0
            with _autocast_ctx(device, amp_dtype):
                doc_logit, _ = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    content_mask=content_mask,
                )
            scores.extend(doc_logit.detach().float().cpu().tolist())
        return scores

    labels = [float(rec.label) for rec, _ in tokenized]
    auroc_at_len: dict[str, Optional[float]] = {}
    for L in lengths:
        eff_cap = min(int(L), cap_limit)
        cropped = [ids[:eff_cap] for _, ids in tokenized]
        if cropped:
            preds = _score_content_seqs(cropped)
            auroc_at_len[str(L)] = _compute_auroc(labels, preds)
        else:
            auroc_at_len[str(L)] = None

    val_ds = DualSignalDataset(
        val_recs,
        tokenizer,
        prompt_cfg=prompt_cfg,
        max_length=max_length,
        stride=stride,
        is_train=False,
        multi_length=False,
    )
    collate_fn = make_collate_fn(pad_token_id=pad_id)
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    doc_logits_by_id: dict[str, list[float]] = {}
    doc_label_by_id: dict[str, int] = {}
    val_chunk_labels: list[float] = []
    val_chunk_content_lens: list[float] = []

    for raw_batch in val_loader:
        batch = _move_batch(raw_batch, device)
        with _autocast_ctx(device, amp_dtype):
            doc_logit, _ = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                content_mask=batch["content_mask"],
            )
        logits_cpu = doc_logit.detach().float().cpu().tolist()
        labels_cpu = batch["doc_labels"].detach().float().cpu().tolist()
        lens_cpu = batch["content_mask"].sum(dim=1).detach().float().cpu().tolist()
        for doc_id, lg, lb, clen in zip(batch["doc_ids"], logits_cpu, labels_cpu, lens_cpu):
            doc_logits_by_id.setdefault(doc_id, []).append(float(lg))
            doc_label_by_id[doc_id] = int(round(lb))
            val_chunk_labels.append(float(lb))
            val_chunk_content_lens.append(float(clen))

    hu_lens: list[float] = []
    hu_logits: list[float] = []
    ai_lens: list[float] = []
    ai_logits: list[float] = []
    for doc_id, lgs in doc_logits_by_id.items():
        if doc_id not in doc_n_tokens:
            continue
        mean_lg = float(np.mean(lgs))
        n_tok = float(doc_n_tokens[doc_id])
        if doc_label_by_id[doc_id] == 0:
            hu_lens.append(n_tok)
            hu_logits.append(mean_lg)
        else:
            ai_lens.append(n_tok)
            ai_logits.append(mean_lg)

    r_hu, _ = _compute_token_correlations(np.asarray(hu_lens, dtype=np.float64), np.asarray(hu_logits, dtype=np.float64))
    r_ai, _ = _compute_token_correlations(np.asarray(ai_lens, dtype=np.float64), np.asarray(ai_logits, dtype=np.float64))
    val_chunk_len_auroc = _compute_auroc(val_chunk_labels, val_chunk_content_lens)

    return {
        "auroc_at_len": auroc_at_len,
        "len_logit_pearson": {"human": r_hu, "ai": r_ai},
        "val_chunk_len_auroc": val_chunk_len_auroc,
    }


def train_mntp(
    cfg: TrainConfig,
    *,
    device_override: Optional[str] = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run Stage-1 LLM2Vec MNTP adaptation and save `best_mntp_encoder.pt`."""
    _set_seed(cfg.seed)
    device = _select_device(device_override)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_json(out_dir / "config.json")

    tokenizer, train_recs, val_recs, train_ds, val_ds, train_loader, val_loader = _prepare_loaders(cfg, device)
    if dry_run:
        summary = {
            "dry_run": True,
            "stage": "mntp",
            "backbone": cfg.model.backbone_name,
            "backbone_type": cfg.model.backbone_type,
            "bidirectional": cfg.model.enable_bidirectional,
            "max_length": cfg.max_length,
            "stride": cfg.stride,
            "n_train_docs": len(train_recs),
            "n_val_docs": len(val_recs),
            "n_train_chunks": len(train_ds),
            "n_val_chunks": len(val_ds),
        }
        (out_dir / "dry_run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    model = MNTPModel(cfg.model, cfg.mntp).to(device)
    mask_token_id = _resolve_mask_token_id(tokenizer, cfg, model.vocab_size)
    lr = float(cfg.mntp.lr)
    epochs = max(1, int(cfg.mntp.epochs))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=cfg.weight_decay,
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, cfg.grad_accum_steps)))
    total_steps = steps_per_epoch * epochs
    max_steps = int(cfg.max_steps) if cfg.max_steps is not None else None
    if max_steps is not None:
        max_steps = max(1, max_steps)
        total_steps = max(1, min(total_steps, max_steps))
    warmup_steps = int(round(total_steps * cfg.warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_warmup_lambda(s, warmup_steps, total_steps),
    )

    use_scaler = cfg.amp_dtype == "fp16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []
    ep1_train_labels: list[float] = []
    ep1_train_lens: list[float] = []
    global_step = 0
    hit_max_steps = False

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_micro = 0

        for micro_idx, raw_batch in enumerate(train_loader, start=1):
            if epoch == 1:
                lens_cpu = raw_batch["content_mask"].sum(dim=1).detach().float().cpu().tolist()
                labels_cpu = raw_batch["doc_labels"].detach().float().cpu().tolist()
                ep1_train_lens.extend(float(x) for x in lens_cpu)
                ep1_train_labels.extend(float(x) for x in labels_cpu)
            batch = _move_batch(raw_batch, device)
            masked_ids, labels = apply_mntp_mask(
                batch["input_ids"],
                batch["attention_mask"],
                content_mask=batch["content_mask"],
                mask_token_id=mask_token_id,
                vocab_size=model.vocab_size,
                mask_prob=cfg.mntp.mask_prob,
                replace_prob=cfg.mntp.replace_prob,
                random_prob=cfg.mntp.random_prob,
                ignore_index=cfg.mntp.ignore_index,
            )
            with _autocast_ctx(device, cfg.amp_dtype):
                out = model(
                    input_ids=masked_ids,
                    attention_mask=batch["attention_mask"],
                    labels=labels,
                )
                scaled_loss = out["loss"] / float(max(1, cfg.grad_accum_steps))

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            running_loss += float(out["loss"].item())
            n_micro += 1

            is_step = (micro_idx % max(1, cfg.grad_accum_steps) == 0) or (micro_idx == len(train_loader))
            if is_step:
                if cfg.max_grad_norm > 0:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if max_steps is not None and global_step >= max_steps:
                    hit_max_steps = True
                    break

        train_loss = running_loss / max(1, n_micro)
        val_loss = train_loss
        if len(val_ds) > 0:
            model.eval()
            v_sum = 0.0
            v_cnt = 0
            with torch.no_grad():
                for raw_batch in val_loader:
                    batch = _move_batch(raw_batch, device)
                    masked_ids, labels = apply_mntp_mask(
                        batch["input_ids"],
                        batch["attention_mask"],
                        content_mask=batch["content_mask"],
                        mask_token_id=mask_token_id,
                        vocab_size=model.vocab_size,
                        mask_prob=cfg.mntp.mask_prob,
                        replace_prob=cfg.mntp.replace_prob,
                        random_prob=cfg.mntp.random_prob,
                        ignore_index=cfg.mntp.ignore_index,
                    )
                    with _autocast_ctx(device, cfg.amp_dtype):
                        out = model(
                            input_ids=masked_ids,
                            attention_mask=batch["attention_mask"],
                            labels=labels,
                        )
                    v_sum += float(out["loss"].item())
                    v_cnt += 1
            val_loss = v_sum / max(1, v_cnt)

        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "stage": "mntp",
                    "encoder_state_dict": model.encoder_state_dict(),
                    "config": cfg.to_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "mask_token_id": mask_token_id,
                },
                out_dir / "best_mntp_encoder.pt",
            )
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "global_step": global_step})
        print(f"[MNTP] epoch {epoch}/{epochs}: train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if hit_max_steps:
            break

    payload = {"stage": "mntp", "best_val_loss": best_val_loss, "history": history}
    (out_dir / "mntp_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def train(
    cfg: TrainConfig,
    *,
    device_override: Optional[str] = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run Stage-2 dual-signal fine-tuning (or delegate to `train_mntp` when `stage=='mntp'`)."""
    if cfg.stage == "mntp":
        return train_mntp(cfg, device_override=device_override, dry_run=dry_run)

    _set_seed(cfg.seed)
    device = _select_device(device_override)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_json(out_dir / "config.json")

    tokenizer, train_recs, val_recs, train_ds, val_ds, train_loader, val_loader = _prepare_loaders(cfg, device)

    if dry_run:
        summary = {
            "dry_run": True,
            "stage": "finetune",
            "backbone": cfg.model.backbone_name,
            "backbone_type": cfg.model.backbone_type,
            "bidirectional": cfg.model.enable_bidirectional,
            "max_length": cfg.max_length,
            "stride": cfg.stride,
            "device": str(device),
            "n_train_docs": len(train_recs),
            "n_val_docs": len(val_recs),
            "n_train_chunks": len(train_ds),
            "n_val_chunks": len(val_ds),
            "prompt_mode": cfg.prompt.prompt_mode,
            "prefix_tokens": len(train_ds.prefix_ids),
        }
        (out_dir / "dry_run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    model = DualSignalDetector(cfg.model).to(device)
    if cfg.init_encoder_path:
        ckpt = torch.load(cfg.init_encoder_path, map_location="cpu", weights_only=False)
        enc_state = ckpt.get("encoder_state_dict") if isinstance(ckpt, dict) else None
        if not isinstance(enc_state, dict):
            raise ValueError(f"Checkpoint {cfg.init_encoder_path!r} missing 'encoder_state_dict'.")
        missing, unexpected = model.load_encoder_state(enc_state, strict=False)
        print(f"Loaded Stage-1 MNTP encoder from {cfg.init_encoder_path} (missing={len(missing)}, unexpected={len(unexpected)})")

    param_groups = model.parameter_groups(lr=cfg.lr, head_lr=cfg.head_lr, weight_decay=cfg.weight_decay)
    optimizer = torch.optim.AdamW(param_groups)

    val_meta = _build_doc_meta(val_recs)
    epochs = max(1, int(cfg.epochs))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, cfg.grad_accum_steps)))
    total_steps = steps_per_epoch * epochs
    max_steps = int(cfg.max_steps) if cfg.max_steps is not None else None
    if max_steps is not None:
        max_steps = max(1, max_steps)
        total_steps = max(1, min(total_steps, max_steps))
    warmup_steps = int(round(total_steps * cfg.warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_warmup_lambda(s, warmup_steps, total_steps),
    )

    use_scaler = cfg.amp_dtype == "fp16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_score = -1.0
    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []
    ep1_train_labels: list[float] = []
    ep1_train_lens: list[float] = []
    global_step = 0
    hit_max_steps = False

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_micro = 0

        for micro_idx, raw_batch in enumerate(train_loader, start=1):
            if epoch == 1:
                lens_cpu = raw_batch["content_mask"].sum(dim=1).detach().float().cpu().tolist()
                labels_cpu = raw_batch["doc_labels"].detach().float().cpu().tolist()
                ep1_train_lens.extend(float(x) for x in lens_cpu)
                ep1_train_labels.extend(float(x) for x in labels_cpu)
            batch = _move_batch(raw_batch, device)
            with _autocast_ctx(device, cfg.amp_dtype):
                doc_logit, token_logits = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    content_mask=batch["content_mask"],
                )
                losses = model.compute_loss(
                    doc_logit=doc_logit,
                    token_logits=token_logits,
                    doc_labels=batch["doc_labels"],
                    loss_cfg=cfg.loss,
                    content_mask=batch["content_mask"],
                    teacher_targets=batch["teacher_targets"],
                    teacher_mask=batch["teacher_mask"],
                    human_sub_targets=batch["human_sub_targets"],
                    human_sub_mask=batch["human_sub_mask"],
                    human_para_targets=batch["human_para_targets"],
                    human_para_mask=batch["human_para_mask"],
                )
                scaled_loss = losses["loss"] / float(max(1, cfg.grad_accum_steps))

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            running_loss += float(losses["loss"].item())
            n_micro += 1

            is_step = (micro_idx % max(1, cfg.grad_accum_steps) == 0) or (micro_idx == len(train_loader))
            if is_step:
                if cfg.max_grad_norm > 0:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if cfg.log_every > 0 and global_step % cfg.log_every == 0:
                    print(
                        f"epoch {epoch}/{cfg.epochs} step {global_step}/{total_steps} "
                        f"loss={running_loss / max(1, n_micro):.4f} "
                        f"lr={optimizer.param_groups[0]['lr']:.2e}"
                    )
                if max_steps is not None and global_step >= max_steps:
                    hit_max_steps = True
                    break

        train_loss = running_loss / max(1, n_micro)
        epoch_record: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "global_step": global_step,
        }

        should_eval = len(val_ds) > 0 and (hit_max_steps or (epoch % max(1, cfg.eval_every_epoch) == 0))
        if should_eval:
            val_metrics = evaluate(
                model,
                val_loader,
                cfg.loss,
                device,
                cfg.amp_dtype,
                doc_meta=val_meta,
            )
            val_summary = _strip_val_predictions(val_metrics)
            epoch_record["val"] = val_summary
            auroc = val_summary.get("doc_auroc")
            val_loss = float(val_summary["loss"])
            improved = (
                (auroc is not None and auroc > best_score)
                or (auroc is None and val_loss < best_val_loss)
            )
            if improved:
                if auroc is not None:
                    best_score = auroc
                best_val_loss = min(best_val_loss, val_loss)
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "config": cfg.to_dict(),
                        "backbone_type": model.backbone_type,
                        "bidirectional": model.bidirectional,
                        "epoch": epoch,
                        "val_metrics": val_summary,
                    },
                    out_dir / "best_model.pt",
                )
                _write_val_predictions(out_dir, val_metrics)
            if hit_max_steps:
                _write_val_predictions(out_dir, val_metrics)
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "config": cfg.to_dict(),
                        "backbone_type": model.backbone_type,
                        "bidirectional": model.bidirectional,
                        "epoch": epoch,
                        "global_step": global_step,
                        "val_metrics": val_summary,
                    },
                    out_dir / "last_model.pt",
                )
            print(
                f"epoch {epoch} done: train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} val_doc_auroc={auroc}"
            )
        else:
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": cfg.to_dict(),
                    "backbone_type": model.backbone_type,
                    "bidirectional": model.bidirectional,
                    "epoch": epoch,
                    "global_step": global_step,
                },
                out_dir / "last_model.pt",
            )

        history.append(epoch_record)
        if hit_max_steps:
            break

    elapsed_s = round(time.perf_counter() - t0, 3)
    peak_vram_gb = _peak_vram_gb(device)
    train_length_stats = _summarize_train_lengths(ep1_train_labels, ep1_train_lens)

    length_robustness: Optional[dict[str, Any]] = None
    if val_recs:
        best_ckpt_path = out_dir / "best_model.pt"
        if best_ckpt_path.is_file():
            best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            if isinstance(best_ckpt, dict) and "state_dict" in best_ckpt:
                model.load_state_dict(best_ckpt["state_dict"])
        length_robustness = evaluate_length_robustness(
            model,
            val_recs,
            tokenizer,
            cfg.prompt,
            device,
            cfg.amp_dtype,
            lengths=(256, 512, 1024, 2048),
            batch_size=4,
            max_length=cfg.max_length,
            stride=cfg.stride,
        )
        auroc_str = ", ".join(
            f"{k}:{v:.3f}" if v is not None else f"{k}:None"
            for k, v in length_robustness["auroc_at_len"].items()
        )
        print(
            f"Length robustness: auroc_at_len={{{auroc_str}}} "
            f"len_logit_pearson={length_robustness['len_logit_pearson']} "
            f"val_chunk_len_auroc={length_robustness['val_chunk_len_auroc']}"
        )

    metrics_payload: dict[str, Any] = {
        "stage": "finetune",
        "backbone_type": model.backbone_type,
        "bidirectional": model.bidirectional,
        "best_doc_auroc": best_score if best_score >= 0.0 else None,
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
        "global_step": global_step,
        "max_steps_reached": hit_max_steps,
        "elapsed_s": elapsed_s,
        "peak_vram_gb": peak_vram_gb,
        "train_length_stats": train_length_stats,
        "length_robustness": length_robustness,
        "history": history,
    }
    if peak_vram_gb is not None:
        print(f"Training done in {elapsed_s:.1f}s (peak_vram_gb={peak_vram_gb:.2f})")
    (out_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a modern <1B encoder or LLM2Vec AIGC detector.")
    p.add_argument("--config", type=Path, default=None, help="Optional JSON TrainConfig file.")
    p.add_argument("--stage", type=str, choices=("finetune", "mntp"), default=None)
    p.add_argument("--preset", type=str, choices=tuple(sorted(BACKBONE_PRESETS)), default=None)
    p.add_argument("--manifest", type=str, default=None)
    p.add_argument("--teacher", type=str, default=None)
    p.add_argument(
        "--teacher-metric",
        type=str,
        choices=("delta_neg_fdg_norm", "neg_fdg_norm", "delta_lrr"),
        default=None,
    )
    p.add_argument("--human-labels", type=str, default=None)
    p.add_argument("--init-encoder", type=str, default=None, help="Path to Stage-1 MNTP encoder checkpoint.")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--backbone", type=str, default=None)
    p.add_argument("--backbone-type", type=str, choices=("auto", "encoder", "llm2vec"), default=None)
    p.add_argument("--no-bidirectional", action="store_true", help="Disable causal unmasking (ablation).")
    p.add_argument("--prompt-mode", type=str, choices=("off", "paper", "custom"), default=None)
    p.add_argument("--custom-prompt", type=str, default=None)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--stride", type=int, default=None)
    p.add_argument("--no-multi-length", action="store_true", help="Disable multi-length random cropping.")
    p.add_argument("--no-balance-docs", action="store_true", help="Disable document/class balanced chunk sampling.")
    p.add_argument("--min-crop-tokens", type=int, default=None)
    p.add_argument("--multi-length-prob", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--amp-dtype", type=str, choices=("bf16", "fp16", "fp32"), default=None)
    p.add_argument("--val-strategy", type=str, choices=("stratified", "lomo"), default=None)
    p.add_argument("--lomo-model", type=str, default=None)
    p.add_argument("--split-file", type=str, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--use-lora", action="store_true")
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--lora-alpha", type=int, default=None)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = TrainConfig.from_json(args.config) if args.config else TrainConfig()

    if args.preset is not None:
        apply_backbone_preset(cfg, args.preset)
    if args.stage is not None:
        cfg.stage = args.stage
    if args.manifest is not None:
        cfg.manifest_path = args.manifest
    if args.teacher is not None:
        cfg.teacher_path = args.teacher
    if args.teacher_metric is not None:
        cfg.loss.teacher_metric = args.teacher_metric
    if args.human_labels is not None:
        cfg.human_labels_dir = args.human_labels
    if args.init_encoder is not None:
        cfg.init_encoder_path = args.init_encoder
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.backbone is not None:
        cfg.model.backbone_name = args.backbone
    if args.backbone_type is not None:
        cfg.model.backbone_type = args.backbone_type
    if args.no_bidirectional:
        cfg.model.enable_bidirectional = False
    if args.prompt_mode is not None:
        cfg.prompt.prompt_mode = args.prompt_mode
    if args.custom_prompt is not None:
        cfg.prompt.custom_prompt = args.custom_prompt
    if args.max_length is not None:
        cfg.max_length = args.max_length
    if args.stride is not None:
        cfg.stride = args.stride
    if args.no_multi_length:
        cfg.multi_length = False
    if args.no_balance_docs:
        cfg.balance_doc_chunks = False
    if args.min_crop_tokens is not None:
        cfg.min_crop_tokens = args.min_crop_tokens
    if args.multi_length_prob is not None:
        cfg.multi_length_prob = args.multi_length_prob
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.grad_accum is not None:
        cfg.grad_accum_steps = args.grad_accum
    if args.epochs is not None:
        if cfg.stage == "mntp":
            cfg.mntp.epochs = args.epochs
        else:
            cfg.epochs = args.epochs
    if args.lr is not None:
        if cfg.stage == "mntp":
            cfg.mntp.lr = args.lr
        else:
            cfg.lr = args.lr
    if args.amp_dtype is not None:
        cfg.amp_dtype = args.amp_dtype
    if args.val_strategy is not None:
        cfg.val_strategy = args.val_strategy
    if args.lomo_model is not None:
        cfg.lomo_model = args.lomo_model
    if args.split_file is not None:
        cfg.split_file = args.split_file
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.seed is not None:
        cfg.seed = args.seed
    if args.allow_download:
        cfg.model.local_files_only = False
    if args.use_lora:
        cfg.model.use_lora = True
    if args.lora_r is not None:
        cfg.model.lora_r = args.lora_r
    if args.lora_alpha is not None:
        cfg.model.lora_alpha = args.lora_alpha
    if args.grad_ckpt:
        cfg.model.gradient_checkpointing = True

    train(cfg, device_override=args.device, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
