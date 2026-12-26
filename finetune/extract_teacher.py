"""Offline teacher-signal extraction using `aigc_detect` (`qwen3.5-4b-contrast`).

Dumps per-token character-offset distillation signals (`start`, `end`,
`delta_neg_fdg_norm`, `delta_lrr`, `neg_fdg_norm`) into JSONL for papers in a
manifest file (default: `data/manifest.jsonl`, `genre == "paper"`).

NOTE: Do not import/execute extraction automatically; invoke explicitly via CLI
on a machine with local Qwen3.5-4B / Qwen3.5-4B-Base HF weights cached.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np


def _compute_token_teacher_signals(token_result: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute per-token teacher targets matching `aigc_detect.analyzer` formulas."""
    offsets: list[tuple[int, int]] = token_result.get("token_offsets", [])
    scored_idx = np.asarray(token_result.get("scored_token_indices", []), dtype=np.int64)
    if scored_idx.size == 0:
        return []

    log_probs = np.asarray(token_result["log_probs"], dtype=np.float64)
    ranks = np.asarray(token_result["ranks"], dtype=np.float64)
    mus = np.asarray(token_result["mus"], dtype=np.float64)
    vars_ = np.maximum(np.asarray(token_result["vars"], dtype=np.float64), 0.0)

    base_lp = np.asarray(token_result["base_log_probs"], dtype=np.float64)
    base_ranks = np.asarray(token_result["base_ranks"], dtype=np.float64)
    base_mus = np.asarray(token_result["base_mus"], dtype=np.float64)
    base_vars = np.maximum(np.asarray(token_result["base_vars"], dtype=np.float64), 0.0)

    inst_log_ranks = np.log(np.maximum(ranks, 1.0))
    base_log_ranks = np.log(np.maximum(base_ranks, 1.0))
    inst_lrr = (-log_probs) / np.maximum(inst_log_ranks, 1e-6)
    base_lrr = (-base_lp) / np.maximum(base_log_ranks, 1e-6)
    delta_lrr = inst_lrr - base_lrr

    inst_neg_fdg_norm = -(log_probs - mus) / np.sqrt(vars_ + 1e-12)
    base_neg_fdg_norm = -(base_lp - base_mus) / np.sqrt(base_vars + 1e-12)
    delta_neg_fdg_norm = inst_neg_fdg_norm - base_neg_fdg_norm

    spans: list[dict[str, Any]] = []
    for i, ti in enumerate(scored_idx):
        tok_pos = int(ti)
        if tok_pos < 0 or tok_pos >= len(offsets):
            continue
        start, end = int(offsets[tok_pos][0]), int(offsets[tok_pos][1])
        if end <= start:
            continue
        d_fdg = float(delta_neg_fdg_norm[i])
        d_lrr = float(delta_lrr[i])
        n_fdg = float(inst_neg_fdg_norm[i])
        if not (math.isfinite(d_fdg) and math.isfinite(d_lrr) and math.isfinite(n_fdg)):
            continue
        spans.append(
            {
                "start": start,
                "end": end,
                "delta_neg_fdg_norm": round(d_fdg, 6),
                "delta_lrr": round(d_lrr, 6),
                "neg_fdg_norm": round(n_fdg, 6),
            }
        )
    return spans


def _resolve_input_path(row: dict[str, Any], base_dir: Path) -> Optional[Path]:
    for key in ("text_path", "path", "pdf_path"):
        raw = row.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        p = Path(raw)
        if not p.is_absolute():
            cand = base_dir / p
            if cand.is_file():
                return cand
        if p.is_file():
            return p
    return None


def _load_done_ids(output_path: Path) -> set[str]:
    done: set[str] = set()
    if not output_path.is_file():
        return done
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                doc_id = str(row.get("doc_id") or row.get("id") or "")
                if doc_id:
                    done.add(doc_id)
            except json.JSONDecodeError:
                continue
    return done


def extract_teacher_corpus(
    *,
    manifest_path: Path,
    output_path: Path,
    write_manifest_out: Optional[Path] = None,
    genre: str = "paper",
    preprocess_mode: str = "paper",
    chunk_tokens: int = 320,
    context_tokens: int = 64,
    model_id: str = "qwen3.5-4b-contrast",
    limit: Optional[int] = None,
    resume: bool = True,
) -> int:
    """Run offline `qwen3.5-4b-contrast` scoring and append per-token spans to JSONL."""
    from aigc_detect.engine import MODEL_SPEC_MAP, close_scorer, create_scorer
    from aigc_detect.extract import extract_document
    from aigc_detect.preprocess import preprocess_with_report

    if model_id not in MODEL_SPEC_MAP or MODEL_SPEC_MAP[model_id].backend != "hf_contrast":
        raise ValueError(f"Expected a contrast model id, got {model_id!r}.")

    base_dir = manifest_path.parent.parent if manifest_path.parent.name == "data" else manifest_path.parent
    done_teacher_ids = _load_done_ids(output_path) if resume else set()
    done_manifest_ids = (
        _load_done_ids(write_manifest_out) if (resume and write_manifest_out is not None) else set()
    )
    rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    targets = [r for r in rows if (not genre or str(r.get("genre") or "") == genre)]
    if limit is not None:
        targets = targets[: max(0, int(limit))]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (resume and output_path.exists()) else "w"
    manifest_f = None
    if write_manifest_out is not None:
        write_manifest_out.parent.mkdir(parents=True, exist_ok=True)
        m_mode = "a" if (resume and write_manifest_out.exists()) else "w"
        manifest_f = write_manifest_out.open(m_mode, encoding="utf-8")

    spec = MODEL_SPEC_MAP[model_id]
    scorer = create_scorer(spec)
    written = 0

    try:
        with output_path.open(mode, encoding="utf-8") as out_f:
            for idx, row in enumerate(targets, start=1):
                doc_id = str(row.get("doc_id") or row.get("id") or "")
                if not doc_id:
                    continue
                need_teacher = doc_id not in done_teacher_ids
                need_manifest = (write_manifest_out is not None) and (doc_id not in done_manifest_ids)
                if not need_teacher and not need_manifest:
                    continue

                if isinstance(row.get("text"), str) and row["text"].strip():
                    raw_text = row["text"]
                    src_fmt = "text"
                else:
                    src_path = _resolve_input_path(row, base_dir)
                    if src_path is None:
                        print(f"[{idx}/{len(targets)}] skip {doc_id}: source file not found")
                        continue
                    extracted = extract_document(src_path.read_bytes(), src_path.name)
                    raw_text = extracted.text
                    src_fmt = extracted.format

                report = preprocess_with_report(raw_text, mode=preprocess_mode, source_format=src_fmt)
                if not report.text.strip():
                    print(f"[{idx}/{len(targets)}] skip {doc_id}: empty after preprocess")
                    continue

                prompt_genre = "essay" if preprocess_mode == "essay" else "paper"
                token_result = scorer.score_long_contrast(
                    report.text,
                    chunk_tokens=chunk_tokens,
                    context_tokens=context_tokens,
                    prompt_genre=prompt_genre,
                )
                spans = _compute_token_teacher_signals(token_result)
                n_tokens = int(token_result.get("n_tokens", 0))

                if need_teacher:
                    payload = {
                        "doc_id": doc_id,
                        "label": row.get("label", row.get("is_ai")),
                        "genre": row.get("genre", genre),
                        "source_model": row.get("source_model", "unknown"),
                        "split_group": row.get("split_group", "unknown"),
                        "model_id": model_id,
                        "prompt_genre": prompt_genre,
                        "preprocess_mode": preprocess_mode,
                        "n_tokens": n_tokens,
                        "n_spans": len(spans),
                        "spans": spans,
                    }
                    out_f.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    out_f.flush()
                    done_teacher_ids.add(doc_id)
                    written += 1

                if need_manifest and manifest_f is not None:
                    manifest_row = {
                        "doc_id": doc_id,
                        "id": row.get("id", doc_id),
                        "label": row.get("label", row.get("is_ai")),
                        "genre": row.get("genre", genre),
                        "source_model": row.get("source_model", "unknown"),
                        "split_group": row.get("split_group", "unknown"),
                        "humanized": bool(row.get("humanized", False)),
                        "style_group": row.get("style_group", ""),
                        "batch": row.get("batch", ""),
                        "domain": row.get("domain") or row.get("domain_raw") or "",
                        "title": row.get("title", ""),
                        "n_tokens": n_tokens,
                        "text": report.text,
                    }
                    manifest_f.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")
                    manifest_f.flush()
                    done_manifest_ids.add(doc_id)

                print(
                    f"[{idx}/{len(targets)}] {doc_id}: {len(spans)} token spans "
                    f"({token_result.get('latency_ms', 0.0):.0f} ms)"
                )
    finally:
        if manifest_f is not None:
            manifest_f.close()
        close_scorer(scorer)

    return written


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Dump offline Qwen3.5-4B-Contrast per-token teacher signals to JSONL."
    )
    p.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    p.add_argument("--output", type=Path, default=Path("results/teacher_qwen35_contrast.jsonl"))
    p.add_argument(
        "--write-manifest-out",
        type=Path,
        default=None,
        help="Optional self-contained JSONL output with exact preprocessed `text` aligned to teacher spans.",
    )
    p.add_argument("--genre", type=str, default="paper")
    p.add_argument("--preprocess-mode", type=str, default="paper", choices=("off", "auto", "paper", "essay"))
    p.add_argument("--model-id", type=str, default="qwen3.5-4b-contrast")
    p.add_argument("--chunk-tokens", type=int, default=320)
    p.add_argument("--context-tokens", type=int, default=64)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no-resume", action="store_true")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    n = extract_teacher_corpus(
        manifest_path=args.manifest,
        output_path=args.output,
        write_manifest_out=args.write_manifest_out,
        genre=args.genre,
        preprocess_mode=args.preprocess_mode,
        chunk_tokens=args.chunk_tokens,
        context_tokens=args.context_tokens,
        model_id=args.model_id,
        limit=args.limit,
        resume=not args.no_resume,
    )
    print(f"Done. Wrote {n} teacher records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
