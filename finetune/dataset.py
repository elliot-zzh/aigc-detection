"""Dataset, span projection, prompt alignment, and collation for dual-signal training.

Supports:
- Manifest JSONL (`genre == "paper"` filtering, portable relative paths)
- Optional Qwen3.5-4B-Contrast teacher distillation JSONL
- Optional `aigc-human-labels-v1` JSON files or exported bundles (`web_labeler` schema)
- Optional prompt-prefix prepending with exact `content_mask` alignment
- Sliding-window chunking (`max_length`, `stride`)
- Document-level stratified and leave-one-model-out (LOMO) validation splits
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from finetune.config import PromptConfig

HUMAN_LABELS_SCHEMA = "aigc-human-labels-v1"


@dataclass
class SpanLabel:
    """A character-offset span label in `processed_text` coordinates."""

    start: int
    end: int
    value: float


@dataclass
class PaperRecord:
    """In-memory document record ready for chunking and span projection."""

    doc_id: str
    text: str
    label: int
    genre: str = "paper"
    source_model: str = "unknown"
    split_group: str = "unknown"
    humanized: bool = False
    domain: str = ""
    relative_path: str = ""
    filename: str = ""
    teacher_spans: list[SpanLabel] = field(default_factory=list)
    human_sub_spans: list[SpanLabel] = field(default_factory=list)
    human_para_spans: list[SpanLabel] = field(default_factory=list)


def _resolve_doc_text(row: dict[str, Any], base_dir: Path) -> str:
    """Load preprocessed/cleaned document text from manifest row.

    When `row["text"]` is embedded directly (e.g. from `extract_teacher --write-manifest-out`),
    return it verbatim with zero extra preprocessing so character offsets align 100.0% with
    `teacher_spans`.
    """
    if isinstance(row.get("text"), str) and row["text"].strip():
        return row["text"]

    for key in ("text_path", "path", "pdf_path"):
        raw_p = row.get(key)
        if not isinstance(raw_p, str) or not raw_p.strip():
            continue
        p = Path(raw_p)
        if not p.is_absolute():
            cand = base_dir / p
            if cand.is_file():
                p = cand
        if not p.is_file():
            continue
        if p.suffix.lower() in {".txt", ".md", ".tex", ".typ"}:
            return p.read_text(encoding="utf-8", errors="replace")
        # Fall back to repo document extractor for binary formats (e.g., PDF/DOCX).
        try:
            from aigc_detect.extract import extract_document
            from aigc_detect.preprocess import preprocess_with_report

            extracted = extract_document(p.read_bytes(), p.name)
            rep = preprocess_with_report(extracted.text, mode="paper", source_format=extracted.format)
            return rep.text
        except Exception:
            continue
    return ""


def load_teacher_jsonl(
    teacher_path: Optional[str | Path],
    *,
    metric_key: str = "delta_neg_fdg_norm",
) -> dict[str, list[SpanLabel]]:
    """Load per-token teacher spans keyed by `doc_id` from JSONL."""
    if not teacher_path:
        return {}
    path = Path(teacher_path)
    if not path.is_file():
        raise FileNotFoundError(f"Teacher JSONL not found: {path}")

    out: dict[str, list[SpanLabel]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            doc_id = str(row.get("doc_id") or row.get("id") or "")
            if not doc_id:
                continue
            spans: list[SpanLabel] = []
            for sp in row.get("spans") or []:
                val = sp.get(metric_key)
                if val is None or not isinstance(val, (int, float)):
                    continue
                if not np.isfinite(val):
                    continue
                s = int(sp["start"])
                e = int(sp["end"])
                if e > s:
                    spans.append(SpanLabel(start=s, end=e, value=float(val)))
            out[doc_id] = spans
    return out


def _extract_human_record_spans(rec: dict[str, Any]) -> tuple[list[SpanLabel], list[SpanLabel]]:
    """Extract normalized sub-sentence (`0-5` -> `[0,1]`) and paragraph (`0-10` -> `[0,1]`) spans."""
    sub_spans: list[SpanLabel] = []
    para_spans: list[SpanLabel] = []

    for para in rec.get("paragraphs") or []:
        if not isinstance(para, dict):
            continue
        p_score = para.get("score")
        p_start = para.get("start")
        p_end = para.get("end")
        if (
            isinstance(p_score, (int, float))
            and not isinstance(p_score, bool)
            and isinstance(p_start, int)
            and isinstance(p_end, int)
            and p_end > p_start
        ):
            norm_p = float(np.clip(float(p_score) / 10.0, 0.0, 1.0))
            para_spans.append(SpanLabel(start=p_start, end=p_end, value=norm_p))

        for sub in para.get("sub_sentences") or []:
            if not isinstance(sub, dict):
                continue
            s_score = sub.get("score")
            s_start = sub.get("start")
            s_end = sub.get("end")
            if (
                isinstance(s_score, (int, float))
                and not isinstance(s_score, bool)
                and isinstance(s_start, int)
                and isinstance(s_end, int)
                and s_end > s_start
            ):
                norm_s = float(np.clip(float(s_score) / 5.0, 0.0, 1.0))
                sub_spans.append(SpanLabel(start=s_start, end=s_end, value=norm_s))

    return sub_spans, para_spans


def load_human_labels(
    human_labels_path: Optional[str | Path],
) -> dict[str, dict[str, Any]]:
    """Load `aigc-human-labels-v1` records from a directory or exported bundle JSON.

    Returns a lookup dict indexed by multiple stable keys (`doc_id`, `relative_path`,
    `filename`, and filename stem) so records match manifest rows cleanly.
    """
    if not human_labels_path:
        return {}
    path = Path(human_labels_path)
    if not path.exists():
        raise FileNotFoundError(f"Human labels path not found: {path}")

    files: list[Path]
    if path.is_file():
        files = [path]
    else:
        files = sorted(path.glob("*.labels.json"))
        if not files:
            files = sorted(path.glob("*.json"))

    lookup: dict[str, dict[str, Any]] = {}
    for fp in files:
        try:
            payload = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("schema") not in (None, HUMAN_LABELS_SCHEMA):
            continue

        docs = payload["documents"] if isinstance(payload.get("documents"), list) else [payload]
        for rec in docs:
            if not isinstance(rec, dict) or not isinstance(rec.get("paragraphs"), list):
                continue
            sub_spans, para_spans = _extract_human_record_spans(rec)
            entry = {
                "doc_id": rec.get("doc_id") or "",
                "processed_text": rec.get("processed_text") or "",
                "sub_spans": sub_spans,
                "para_spans": para_spans,
            }
            for key_name in ("doc_id", "relative_path", "filename"):
                val = rec.get(key_name)
                if isinstance(val, str) and val.strip():
                    lookup[val.strip()] = entry
                    if key_name in ("relative_path", "filename"):
                        lookup[Path(val.strip()).name] = entry
                        lookup[Path(val.strip()).stem] = entry
    return lookup


def _match_human_entry(row: dict[str, Any], lookup: dict[str, dict[str, Any]]) -> Optional[dict[str, Any]]:
    if not lookup:
        return None
    candidates = [
        row.get("doc_id"),
        row.get("id"),
        row.get("relative_path"),
        row.get("filename"),
        row.get("path"),
        row.get("text_path"),
    ]
    for cand in candidates:
        if not isinstance(cand, str) or not cand.strip():
            continue
        c = cand.strip()
        if c in lookup:
            return lookup[c]
        name = Path(c).name
        if name in lookup:
            return lookup[name]
        stem = Path(c).stem
        if stem in lookup:
            return lookup[stem]
    return None


def load_manifest_records(
    manifest_path: str | Path,
    *,
    genre_filter: Optional[str] = "paper",
    teacher_path: Optional[str | Path] = None,
    teacher_metric: str = "delta_neg_fdg_norm",
    human_labels_dir: Optional[str | Path] = None,
    standardize_teacher: bool = False,
) -> list[PaperRecord]:
    """Load filtered `PaperRecord` items from manifest JSONL + optional teacher/human signals."""
    m_path = Path(manifest_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Manifest JSONL not found: {m_path}")

    # Resolve relative paths against manifest's repo root (parent if inside `data/`).
    base_dir = m_path.parent.parent if m_path.parent.name == "data" else m_path.parent
    teacher_map = load_teacher_jsonl(teacher_path, metric_key=teacher_metric) if teacher_path else {}
    human_map = load_human_labels(human_labels_dir) if human_labels_dir else {}

    records: list[PaperRecord] = []
    with m_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            genre = str(row.get("genre") or "")
            if genre_filter and genre != genre_filter:
                continue
            doc_id = str(row.get("doc_id") or row.get("id") or "")
            if not doc_id:
                continue

            raw_label = row.get("label", row.get("is_ai"))
            if raw_label is None:
                continue
            label = int(raw_label)

            human_entry = _match_human_entry(row, human_map)
            # Prefer exact `processed_text` from human labels when available so span offsets match verbatim.
            if human_entry and human_entry.get("processed_text"):
                text = str(human_entry["processed_text"])
            else:
                text = _resolve_doc_text(row, base_dir)
            if not text.strip():
                continue

            t_spans = teacher_map.get(doc_id, [])
            if not t_spans and row.get("id"):
                t_spans = teacher_map.get(str(row["id"]), [])

            records.append(
                PaperRecord(
                    doc_id=doc_id,
                    text=text,
                    label=label,
                    genre=genre or "paper",
                    source_model=str(row.get("source_model") or row.get("model") or "unknown"),
                    split_group=str(row.get("split_group") or ("ai" if label == 1 else "human")),
                    humanized=bool(row.get("humanized", False)),
                    domain=str(row.get("domain") or row.get("domain_raw") or ""),
                    relative_path=str(row.get("relative_path") or ""),
                    filename=str(row.get("filename") or ""),
                    teacher_spans=list(t_spans),
                    human_sub_spans=list(human_entry["sub_spans"]) if human_entry else [],
                    human_para_spans=list(human_entry["para_spans"]) if human_entry else [],
                )
            )

    if standardize_teacher:
        vals = [sp.value for rec in records for sp in rec.teacher_spans]
        if len(vals) >= 2:
            arr = np.asarray(vals, dtype=np.float64)
            mean = float(arr.mean())
            std = float(arr.std())
            if std > 1e-8:
                for rec in records:
                    rec.teacher_spans = [
                        SpanLabel(start=sp.start, end=sp.end, value=(sp.value - mean) / std)
                        for sp in rec.teacher_spans
                    ]

    return records


def standardize_teacher_splits(
    train_recs: Sequence[PaperRecord],
    val_recs: Sequence[PaperRecord],
) -> tuple[float, float]:
    """Standardize teacher spans in-place using mean/std computed strictly from `train_recs`."""
    vals = [sp.value for rec in train_recs for sp in rec.teacher_spans]
    if len(vals) < 2:
        return 0.0, 1.0
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std())
    if std <= 1e-8:
        return mean, std
    for rec in train_recs:
        rec.teacher_spans = [
            SpanLabel(start=sp.start, end=sp.end, value=(sp.value - mean) / std)
            for sp in rec.teacher_spans
        ]
    for rec in val_recs:
        rec.teacher_spans = [
            SpanLabel(start=sp.start, end=sp.end, value=(sp.value - mean) / std)
            for sp in rec.teacher_spans
        ]
    return mean, std


def project_spans_to_tokens(
    token_offsets: Sequence[tuple[int, int]],
    spans: Sequence[SpanLabel],
) -> tuple[np.ndarray, np.ndarray]:
    """Overlap-weighted projection of character spans onto token offsets.

    Returns `(values [T], mask [T])` float32 arrays.
    """
    n_tok = len(token_offsets)
    values = np.zeros(n_tok, dtype=np.float32)
    mask = np.zeros(n_tok, dtype=np.float32)
    if n_tok == 0 or not spans:
        return values, mask

    tok_starts = np.asarray([o[0] for o in token_offsets], dtype=np.int64)
    tok_ends = np.asarray([o[1] for o in token_offsets], dtype=np.int64)
    weights_sum = np.zeros(n_tok, dtype=np.float64)
    vals_sum = np.zeros(n_tok, dtype=np.float64)

    for sp in spans:
        if sp.end <= sp.start:
            continue
        # Binary-search candidate tokens when offsets are monotonic.
        lo = int(np.searchsorted(tok_ends, sp.start, side="right"))
        hi = int(np.searchsorted(tok_starts, sp.end, side="left"))
        if lo >= hi:
            continue
        ov_start = np.maximum(tok_starts[lo:hi], sp.start)
        ov_end = np.minimum(tok_ends[lo:hi], sp.end)
        overlap = np.maximum(0, ov_end - ov_start).astype(np.float64)
        nz = overlap > 0
        if np.any(nz):
            vals_sum[lo:hi][nz] += overlap[nz] * float(sp.value)
            weights_sum[lo:hi][nz] += overlap[nz]

    valid = weights_sum > 0.0
    values[valid] = (vals_sum[valid] / weights_sum[valid]).astype(np.float32)
    mask[valid] = 1.0
    return values, mask


def chunk_token_sequence(
    n_content_tokens: int,
    max_content_tokens: int,
    stride: int,
) -> list[tuple[int, int]]:
    """Generate sliding-window `(start, end)` token index ranges covering all content tokens."""
    if n_content_tokens <= 0:
        return []
    win = max(1, int(max_content_tokens))
    if n_content_tokens <= win:
        return [(0, n_content_tokens)]

    step = max(1, win - max(0, int(stride)))
    chunks: list[tuple[int, int]] = []
    start = 0
    while start < n_content_tokens:
        end = min(n_content_tokens, start + win)
        chunks.append((start, end))
        if end >= n_content_tokens:
            break
        start += step
    return chunks


def _get_special_token_ids(tokenizer: Any) -> tuple[Optional[int], Optional[int], int]:
    bos_id = getattr(tokenizer, "cls_token_id", None)
    if bos_id is None:
        bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = getattr(tokenizer, "sep_token_id", None)
    if eos_id is None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = 0
    return (
        int(bos_id) if bos_id is not None else None,
        int(eos_id) if eos_id is not None else None,
        int(pad_id),
    )


def _tokenize_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(i) for i in enc["input_ids"]]
    offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
    return ids, offsets


def _tokenize_prefix_ids(tokenizer: Any, prompt_cfg: PromptConfig) -> list[int]:
    prefix = prompt_cfg.resolve_prefix()
    if not prefix:
        return []
    full_prefix = f"{prefix}{prompt_cfg.separator}" if prompt_cfg.separator else prefix
    enc = tokenizer(full_prefix, add_special_tokens=False)
    return [int(i) for i in enc["input_ids"]]


class DualSignalDataset(Dataset):
    """Chunked PyTorch dataset with exact prompt-prefix masking, span alignment, and optional multi-length cropping."""

    def __init__(
        self,
        records: Sequence[PaperRecord],
        tokenizer: Any,
        *,
        prompt_cfg: Optional[PromptConfig] = None,
        max_length: int = 2048,
        stride: int = 512,
        is_train: bool = False,
        multi_length: bool = False,
        multi_length_prob: float = 0.70,
        min_crop_tokens: int = 128,
        length_buckets: Sequence[int] = (128, 256, 512, 768, 1024, 1536, 2048),
        seed: int = 42,
    ) -> None:
        self.tokenizer = tokenizer
        self.prompt_cfg = prompt_cfg or PromptConfig(prompt_mode="off")
        self.max_length = int(max_length)
        self.stride = int(stride)
        self.is_train = bool(is_train)
        self.multi_length = bool(multi_length)
        self.multi_length_prob = float(multi_length_prob)
        self.min_crop_tokens = max(1, int(min_crop_tokens))
        self.length_buckets = tuple(int(x) for x in length_buckets)
        self.seed = int(seed)
        self._rng = random.Random(self.seed)

        self.bos_id, self.eos_id, self.pad_id = _get_special_token_ids(tokenizer)
        self.prefix_ids = _tokenize_prefix_ids(tokenizer, self.prompt_cfg)

        self._head_ids: list[int] = []
        if self.bos_id is not None:
            self._head_ids.append(self.bos_id)
        self._head_ids.extend(self.prefix_ids)
        self._tail_ids: list[int] = [self.eos_id] if self.eos_id is not None else []

        special_overhead = (1 if self.bos_id is not None else 0) + (1 if self.eos_id is not None else 0)
        self.max_content_tokens = self.max_length - len(self.prefix_ids) - special_overhead
        if self.max_content_tokens < 8:
            raise ValueError(
                f"max_length={self.max_length} is too small for prompt prefix ({len(self.prefix_ids)} tokens) "
                f"and special tokens ({special_overhead})."
            )

        self.chunks: list[dict[str, Any]] = []
        for rec in records:
            ids, offsets = _tokenize_with_offsets(tokenizer, rec.text)
            if not ids:
                continue
            t_vals, t_mask = project_spans_to_tokens(offsets, rec.teacher_spans)
            hs_vals, hs_mask = project_spans_to_tokens(offsets, rec.human_sub_spans)
            hp_vals, hp_mask = project_spans_to_tokens(offsets, rec.human_para_spans)

            for c_start, c_end in chunk_token_sequence(len(ids), self.max_content_tokens, self.stride):
                self.chunks.append(
                    {
                        "content_ids": np.asarray(ids[c_start:c_end], dtype=np.int64),
                        "content_offsets": offsets[c_start:c_end],
                        "teacher_vals": t_vals[c_start:c_end].astype(np.float32, copy=True),
                        "teacher_mask": t_mask[c_start:c_end].astype(np.float32, copy=True),
                        "human_sub_vals": hs_vals[c_start:c_end].astype(np.float32, copy=True),
                        "human_sub_mask": hs_mask[c_start:c_end].astype(np.float32, copy=True),
                        "human_para_vals": hp_vals[c_start:c_end].astype(np.float32, copy=True),
                        "human_para_mask": hp_mask[c_start:c_end].astype(np.float32, copy=True),
                        "doc_id": rec.doc_id,
                        "label": int(rec.label),
                    }
                )

    def _assemble_chunk(self, chunk: dict[str, Any], s_start: int, s_end: int) -> dict[str, Any]:
        content_ids = chunk["content_ids"][s_start:s_end]
        n_head = len(self._head_ids)
        n_content = len(content_ids)
        n_tail = len(self._tail_ids)
        total_len = n_head + n_content + n_tail

        full_ids = np.empty(total_len, dtype=np.int64)
        if n_head:
            full_ids[:n_head] = self._head_ids
        full_ids[n_head : n_head + n_content] = content_ids
        if n_tail:
            full_ids[n_head + n_content :] = self._tail_ids

        content_mask = np.zeros(total_len, dtype=np.float32)
        content_mask[n_head : n_head + n_content] = 1.0

        def _pad_slice(arr: np.ndarray) -> np.ndarray:
            out = np.zeros(total_len, dtype=np.float32)
            out[n_head : n_head + n_content] = arr[s_start:s_end]
            return out

        content_offsets = chunk["content_offsets"]
        char_start = content_offsets[s_start][0] if s_start < len(content_offsets) else 0
        char_end = content_offsets[s_end - 1][1] if s_end > s_start and (s_end - 1) < len(content_offsets) else char_start

        return {
            "input_ids": full_ids,
            "attention_mask": np.ones(total_len, dtype=np.int64),
            "content_mask": content_mask,
            "doc_label": float(chunk["label"]),
            "teacher_targets": _pad_slice(chunk["teacher_vals"]),
            "teacher_mask": _pad_slice(chunk["teacher_mask"]),
            "human_sub_targets": _pad_slice(chunk["human_sub_vals"]),
            "human_sub_mask": _pad_slice(chunk["human_sub_mask"]),
            "human_para_targets": _pad_slice(chunk["human_para_vals"]),
            "human_para_mask": _pad_slice(chunk["human_para_mask"]),
            "doc_id": chunk["doc_id"],
            "chunk_span": (char_start, char_end),
            "n_prefix": n_head,
            "n_tail": n_tail,
        }

    @property
    def samples(self) -> list[dict[str, Any]]:
        """Uncropped assembled chunk view (backward compatibility)."""
        return [self._assemble_chunk(ch, 0, len(ch["content_ids"])) for ch in self.chunks]

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        chunk = self.chunks[idx]
        n_content = len(chunk["content_ids"])
        s_start, s_end = 0, n_content
        if (
            self.is_train
            and self.multi_length
            and self.length_buckets
            and self._rng.random() < self.multi_length_prob
            and n_content > self.min_crop_tokens
        ):
            bucket = self._rng.choice(self.length_buckets)
            target_len = int(round(bucket * self._rng.uniform(0.8, 1.2)))
            target_len = max(self.min_crop_tokens, min(n_content, target_len))
            s_start = self._rng.randint(0, n_content - target_len)
            s_end = s_start + target_len
        return self._assemble_chunk(chunk, s_start, s_end)


def build_doc_balanced_weights(dataset: DualSignalDataset) -> torch.DoubleTensor:
    """Compute per-chunk sampling weights balancing both classes and documents equally."""
    chunks = dataset.chunks
    if not chunks:
        return torch.empty(0, dtype=torch.double)

    chunks_in_doc: dict[str, int] = {}
    docs_per_class: dict[int, set[str]] = {}
    for ch in chunks:
        doc_id = str(ch["doc_id"])
        label = int(ch["label"])
        chunks_in_doc[doc_id] = chunks_in_doc.get(doc_id, 0) + 1
        docs_per_class.setdefault(label, set()).add(doc_id)

    weights = [
        1.0 / (len(docs_per_class[int(ch["label"])]) * chunks_in_doc[str(ch["doc_id"])])
        for ch in chunks
    ]
    return torch.tensor(weights, dtype=torch.double)


def make_collate_fn(pad_token_id: int = 0):
    """Build a collate function padding sequences to the batch max length."""

    def _collate(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not batch:
            raise ValueError("Cannot collate an empty batch.")
        max_len = max(len(item["input_ids"]) for item in batch)
        bsz = len(batch)

        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        content_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
        teacher_targets = torch.zeros((bsz, max_len), dtype=torch.float32)
        teacher_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
        human_sub_targets = torch.zeros((bsz, max_len), dtype=torch.float32)
        human_sub_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
        human_para_targets = torch.zeros((bsz, max_len), dtype=torch.float32)
        human_para_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
        doc_labels = torch.zeros((bsz,), dtype=torch.float32)

        doc_ids: list[str] = []
        chunk_spans: list[tuple[int, int]] = []
        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = torch.from_numpy(item["input_ids"])
            attention_mask[i, :seq_len] = torch.from_numpy(item["attention_mask"])
            content_mask[i, :seq_len] = torch.from_numpy(item["content_mask"])
            teacher_targets[i, :seq_len] = torch.from_numpy(item["teacher_targets"])
            teacher_mask[i, :seq_len] = torch.from_numpy(item["teacher_mask"])
            human_sub_targets[i, :seq_len] = torch.from_numpy(item["human_sub_targets"])
            human_sub_mask[i, :seq_len] = torch.from_numpy(item["human_sub_mask"])
            human_para_targets[i, :seq_len] = torch.from_numpy(item["human_para_targets"])
            human_para_mask[i, :seq_len] = torch.from_numpy(item["human_para_mask"])
            doc_labels[i] = float(item["doc_label"])
            doc_ids.append(item["doc_id"])
            chunk_spans.append(item["chunk_span"])

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "content_mask": content_mask,
            "doc_labels": doc_labels,
            "teacher_targets": teacher_targets,
            "teacher_mask": teacher_mask,
            "human_sub_targets": human_sub_targets,
            "human_sub_mask": human_sub_mask,
            "human_para_targets": human_para_targets,
            "human_para_mask": human_para_mask,
            "doc_ids": doc_ids,
            "chunk_spans": chunk_spans,
        }

    return _collate


dual_signal_collate_fn = make_collate_fn(pad_token_id=0)


def stratified_doc_split(
    records: Sequence[PaperRecord],
    *,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[PaperRecord], list[PaperRecord]]:
    """Stratified document-level split by `(label, source_model)`."""
    rng = random.Random(seed)
    buckets: dict[tuple[int, str], list[PaperRecord]] = {}
    for rec in records:
        key = (int(rec.label), rec.source_model)
        buckets.setdefault(key, []).append(rec)

    train_recs: list[PaperRecord] = []
    val_recs: list[PaperRecord] = []
    for key in sorted(buckets.keys()):
        items = list(buckets[key])
        rng.shuffle(items)
        if len(items) == 1:
            train_recs.extend(items)
            continue
        n_val = max(1, int(round(len(items) * val_ratio)))
        n_val = min(n_val, len(items) - 1)
        val_recs.extend(items[:n_val])
        train_recs.extend(items[n_val:])

    return train_recs, val_recs


def lomo_doc_split(
    records: Sequence[PaperRecord],
    holdout_model: str,
) -> tuple[list[PaperRecord], list[PaperRecord]]:
    """Leave-one-model-out split: hold out one AI `source_model` plus stratified human slice."""
    ai_holdout = [r for r in records if r.label == 1 and r.source_model == holdout_model]
    if not ai_holdout:
        raise ValueError(f"No AI records found for holdout_model={holdout_model!r}.")
    humans = [r for r in records if r.label == 0]
    ai_train = [r for r in records if r.label == 1 and r.source_model != holdout_model]

    rng = random.Random(42)
    humans_shuffled = list(humans)
    rng.shuffle(humans_shuffled)
    n_h_val = max(1, int(round(len(humans_shuffled) * 0.2))) if len(humans_shuffled) > 1 else 0
    val_recs = ai_holdout + humans_shuffled[:n_h_val]
    train_recs = ai_train + humans_shuffled[n_h_val:]
    return train_recs, val_recs
