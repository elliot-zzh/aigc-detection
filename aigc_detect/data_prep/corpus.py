"""Dataset-free corpus ingestion, manifest building, and merging utilities."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable, Optional

from aigc_detect.extract import (
    SUPPORTED_EXTENSIONS,
    DocumentExtractError,
    ScannedPdfError,
    extract_document,
)
from aigc_detect.preprocess import preprocess_with_report

logger = logging.getLogger(__name__)

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load non-empty JSON lines from ``path`` as a list of dicts."""
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def atomic_write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    """Atomically write ``rows`` as UTF-8 JSONL via temp file + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = tf.name
            for row in rows:
                tf.write(json.dumps(row, ensure_ascii=False) + "\n")
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _compute_cjk_ratio(text: str) -> float:
    non_ws = sum(1 for ch in text if not ch.isspace())
    return len(_RE_CJK.findall(text)) / max(1, non_ws)


def _normalize_extensions(extensions: Optional[Iterable[str]]) -> set[str]:
    if extensions is None:
        return {ext.lower() for ext in SUPPORTED_EXTENSIONS}
    out: set[str] = set()
    for ext in extensions:
        e = ext.strip().lower()
        if not e:
            continue
        out.add(e if e.startswith(".") else f".{e}")
    return out


def _next_doc_index(existing_ids: set[str], id_prefix: str) -> int:
    pat = re.compile(rf"^{re.escape(id_prefix)}_(\d+)$")
    max_idx = 0
    for doc_id in existing_ids:
        m = pat.match(doc_id)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = tf.name
            tf.write(text)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def build_manifest_from_dir(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    label: int,
    genre: str = "paper",
    source_model: str = "unknown",
    domain: str = "",
    humanized: bool = False,
    preprocess_mode: str = "paper",
    id_prefix: str = "doc",
    dedupe_by_hash: bool = True,
    resume: bool = True,
    extensions: Optional[Iterable[str]] = None,
) -> list[dict[str, Any]]:
    """Recursively extract, clean, deduplicate, and index documents into a portable manifest.

    Cleaned ``.txt`` files are written under ``output_dir / "texts"`` and indexed in
    ``output_dir / "manifest.jsonl"`` using POSIX relative paths.
    """
    src_root = Path(input_dir)
    out_root = Path(output_dir)
    texts_dir = out_root / "texts"
    manifest_path = out_root / "manifest.jsonl"

    texts_dir.mkdir(parents=True, exist_ok=True)
    allowed_exts = _normalize_extensions(extensions)

    rows: list[dict[str, Any]] = []
    if resume and manifest_path.is_file():
        rows = load_jsonl(manifest_path)

    existing_ids: set[str] = {str(r["id"]) for r in rows if "id" in r}
    seen_hashes: set[str] = {str(r["sha256"]) for r in rows if r.get("sha256")}
    seen_orig_ids: set[str] = {str(r["orig_id"]) for r in rows if r.get("orig_id")}
    next_idx = _next_doc_index(existing_ids, id_prefix)

    candidates = sorted(
        p for p in src_root.rglob("*") if p.is_file() and p.suffix.lower() in allowed_exts
    )

    for file_path in candidates:
        rel_src = file_path.relative_to(src_root).as_posix()
        orig_id = Path(rel_src).with_suffix("").as_posix()
        if resume and orig_id in seen_orig_ids:
            continue

        try:
            data = file_path.read_bytes()
        except OSError as exc:
            logger.warning("Skipping unreadable file %s: %s", rel_src, exc)
            continue

        if not data:
            logger.info("Skipping empty file %s", rel_src)
            continue

        try:
            extracted = extract_document(data, file_path.name)
        except ScannedPdfError as exc:
            logger.info("Skipping scanned PDF %s: %s", rel_src, exc)
            continue
        except DocumentExtractError as exc:
            logger.warning("Skipping unreadable document %s: %s", rel_src, exc)
            continue

        report = preprocess_with_report(
            extracted.text,
            mode=preprocess_mode,
            source_format=extracted.format,
        )
        clean_text = report.text.strip()
        if not clean_text:
            logger.info("Skipping empty extracted text %s", rel_src)
            continue

        digest = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
        if dedupe_by_hash and digest in seen_hashes:
            logger.info("Skipping duplicate content %s (sha256=%s)", rel_src, digest[:12])
            continue

        while f"{id_prefix}_{next_idx:04d}" in existing_ids:
            next_idx += 1
        doc_id = f"{id_prefix}_{next_idx:04d}"
        next_idx += 1

        rel_txt_path = (Path("texts") / f"{doc_id}.txt").as_posix()
        _write_text_atomic(out_root / rel_txt_path, clean_text)

        record: dict[str, Any] = {
            "id": doc_id,
            "label": int(label),
            "genre": genre,
            "source_model": source_model,
            "domain": domain,
            "humanized": bool(humanized),
            "orig_id": orig_id,
            "char_len": len(clean_text),
            "cjk_ratio": round(_compute_cjk_ratio(clean_text), 4),
            "sha256": digest,
            "path": rel_txt_path,
            "preprocess_applied": list(report.applied),
        }
        rows.append(record)
        existing_ids.add(doc_id)
        seen_hashes.add(digest)
        seen_orig_ids.add(orig_id)

    atomic_write_jsonl(manifest_path, rows)
    return rows


def merge_manifests(
    manifest_paths: Iterable[str | Path],
    output_path: str | Path,
    *,
    dedupe_by_id: bool = True,
) -> list[dict[str, Any]]:
    """Merge multiple JSONL manifests into ``output_path`` preserving order."""
    merged: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for mpath in manifest_paths:
        for row in load_jsonl(mpath):
            doc_id = row.get("id")
            if dedupe_by_id and doc_id is not None:
                sid = str(doc_id)
                if sid in seen_ids:
                    continue
                seen_ids.add(sid)
            merged.append(row)

    atomic_write_jsonl(output_path, merged)
    return merged
