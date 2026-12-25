"""Lightweight FastAPI backend for the standalone human-labeling web app.

Loads NO ML models and only performs document extraction, preprocessing,
lossless segmentation, and atomic JSON persistence.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from aigc_detect.extract import (
    SUPPORTED_EXTENSIONS,
    DocumentExtractError,
    ScannedPdfError,
    extract_document,
)
from aigc_detect.labeler.segment import segment_document
from aigc_detect.preprocess import VALID_MODES, preprocess_with_report

SCHEMA_VERSION = "aigc-human-labels-v1"
DEFAULT_OUTPUT_DIR = "data/human_labels"
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_DOC_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SORTED_EXTENSIONS = sorted(SUPPORTED_EXTENSIONS)

app = FastAPI(title="AIGC Human Labeler API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _get_env_config() -> dict[str, Any]:
    return {
        "input_dir": os.environ.get("LABELER_INPUT_DIR", "").strip(),
        "output_dir": os.environ.get("LABELER_OUTPUT_DIR", DEFAULT_OUTPUT_DIR).strip()
        or DEFAULT_OUTPUT_DIR,
        "supported_extensions": _SORTED_EXTENSIONS,
    }


def _normalize_rel_path(rel_path: str) -> str:
    cleaned = rel_path.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def make_safe_doc_id(identifier: str) -> str:
    """Create a deterministic, filesystem-safe document ID."""
    norm = _normalize_rel_path(identifier) or "document.txt"
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]
    stem = _SAFE_SLUG_RE.sub("_", norm.replace("/", "__")).strip("._-")
    if not stem:
        stem = "doc"
    if len(stem) > 64:
        stem = stem[:64].rstrip("._-") or "doc"
    return f"{stem}__{digest}"


def _validate_doc_id(doc_id: str) -> str:
    if not doc_id or ".." in doc_id or not _SAFE_DOC_ID_RE.match(doc_id):
        raise HTTPException(status_code=400, detail=f"Invalid doc_id: {doc_id!r}")
    return doc_id


def _resolve_under(base_dir: Path, relative_path: str) -> Path:
    if not relative_path or "\x00" in relative_path:
        raise HTTPException(status_code=400, detail="Invalid relative_path.")
    raw = relative_path.replace("\\", "/")
    if raw.startswith("/") or Path(relative_path).is_absolute():
        raise HTTPException(status_code=400, detail="Absolute paths are not allowed.")
    parts = [p for p in raw.split("/") if p != ""]
    if any(p == ".." for p in parts):
        raise HTTPException(status_code=400, detail="Path traversal is not allowed.")
    base_resolved = base_dir.expanduser().resolve()
    target = (base_resolved / Path(*parts)).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Path escapes input directory.") from exc
    if target == base_resolved:
        raise HTTPException(status_code=400, detail="Path must refer to a file.")
    return target


def _validate_mode(mode: str) -> str:
    m = (mode or "auto").strip().lower()
    if m not in VALID_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode {mode!r}. Expected one of: {', '.join(VALID_MODES)}",
        )
    return m


def _validate_score(val: Any, min_val: int, max_val: int, label: str) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise HTTPException(status_code=400, detail=f"{label} must be an integer or null.")
    if val < min_val or val > max_val:
        raise HTTPException(
            status_code=400,
            detail=f"{label} must be between {min_val} and {max_val}, got {val}.",
        )
    return val


def _is_hidden_rel_path(rel: Path) -> bool:
    return any(part.startswith(".") for part in rel.parts)


def compute_record_summary(paragraphs: list[dict[str, Any]]) -> dict[str, Any]:
    total_paragraphs = len(paragraphs)
    labeled_paragraphs = 0
    total_clauses = 0
    labeled_clauses = 0
    for para in paragraphs:
        if para.get("score") is not None:
            labeled_paragraphs += 1
        subs = para.get("sub_sentences") or []
        total_clauses += len(subs)
        for sub in subs:
            if sub.get("score") is not None:
                labeled_clauses += 1

    if total_paragraphs > 0 and labeled_paragraphs == total_paragraphs and labeled_clauses == total_clauses:
        status = "done"
    elif labeled_paragraphs > 0 or labeled_clauses > 0:
        status = "in_progress"
    else:
        status = "unlabeled"

    return {
        "status": status,
        "labeled_paragraphs": labeled_paragraphs,
        "total_paragraphs": total_paragraphs,
        "labeled_clauses": labeled_clauses,
        "total_clauses": total_clauses,
    }


def _build_doc_payload(
    *,
    raw_text: str,
    filename: str,
    relative_path: str,
    fmt: str,
    pages: Optional[int],
    mode: str,
    source: str = "upload",
    doc_id: Optional[str] = None,
) -> dict[str, Any]:
    norm_rel = _normalize_rel_path(relative_path or filename) or filename
    report = preprocess_with_report(raw_text, mode=mode, source_format=fmt)
    paragraphs = segment_document(report.text)
    for p in paragraphs:
        p["score"] = None
        p["note"] = ""
        for sub in p["sub_sentences"]:
            sub["score"] = None

    summary = compute_record_summary(paragraphs)
    return {
        "schema": SCHEMA_VERSION,
        "doc_id": doc_id or make_safe_doc_id(norm_rel),
        "filename": filename,
        "relative_path": norm_rel,
        "format": fmt,
        "pages": pages,
        "source": source,
        "annotator": "",
        "saved_at": None,
        "preprocess": {
            "mode": report.mode,
            "orig_chars": report.orig_chars,
            "clean_chars": report.clean_chars,
            "applied": list(report.applied),
        },
        "processed_text": report.text,
        "paragraphs": paragraphs,
        "summary": summary,
    }


def _merge_saved_labels(doc: dict[str, Any], saved: dict[str, Any]) -> dict[str, Any]:
    """Merge saved scores and notes into a freshly segmented doc when text matches."""
    saved_paras = saved.get("paragraphs") or []
    by_idx: dict[int, dict[str, Any]] = {}
    for sp in saved_paras:
        if isinstance(sp, dict) and isinstance(sp.get("index"), int):
            by_idx[sp["index"]] = sp

    for para in doc["paragraphs"]:
        sp = by_idx.get(para["index"])
        if not sp:
            continue
        if (
            sp.get("start") == para["start"]
            and sp.get("end") == para["end"]
            and sp.get("text") == para["text"]
        ):
            score = sp.get("score")
            if isinstance(score, int) and not isinstance(score, bool) and 0 <= score <= 10:
                para["score"] = score
            note = sp.get("note")
            if isinstance(note, str):
                para["note"] = note

            saved_subs = sp.get("sub_sentences") or []
            sub_by_idx: dict[int, dict[str, Any]] = {}
            for ss in saved_subs:
                if isinstance(ss, dict) and isinstance(ss.get("index"), int):
                    sub_by_idx[ss["index"]] = ss
            for sub in para["sub_sentences"]:
                ss = sub_by_idx.get(sub["index"])
                if (
                    ss
                    and ss.get("start") == sub["start"]
                    and ss.get("end") == sub["end"]
                    and ss.get("text") == sub["text"]
                ):
                    sscore = ss.get("score")
                    if isinstance(sscore, int) and not isinstance(sscore, bool) and 0 <= sscore <= 5:
                        sub["score"] = sscore

    if isinstance(saved.get("annotator"), str):
        doc["annotator"] = saved["annotator"]
    doc["saved_at"] = saved.get("saved_at")
    doc["summary"] = compute_record_summary(doc["paragraphs"])
    return doc


def _read_json_file(path: Path) -> Optional[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _label_file_path(output_dir: Path, doc_id: str) -> Path:
    safe_id = _validate_doc_id(doc_id)
    out_resolved = output_dir.expanduser().resolve()
    target = (out_resolved / f"{safe_id}.labels.json").resolve()
    try:
        target.relative_to(out_resolved)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Output path escapes output directory.") from exc
    return target


def _write_json_atomic(dest: Path, payload: dict[str, Any]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.stem}_",
        suffix=".tmp",
        dir=str(dest.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(serialized)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _validate_and_normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise HTTPException(status_code=400, detail="record must be a JSON object.")

    processed_text = record.get("processed_text")
    if not isinstance(processed_text, str):
        raise HTTPException(status_code=400, detail="record.processed_text must be a string.")

    filename = record.get("filename") or "document.txt"
    if not isinstance(filename, str):
        raise HTTPException(status_code=400, detail="record.filename must be a string.")

    relative_path = record.get("relative_path") or filename
    if not isinstance(relative_path, str):
        raise HTTPException(status_code=400, detail="record.relative_path must be a string.")
    relative_path = _normalize_rel_path(relative_path) or filename

    raw_doc_id = record.get("doc_id")
    if raw_doc_id is None or raw_doc_id == "":
        doc_id = make_safe_doc_id(relative_path)
    elif isinstance(raw_doc_id, str):
        doc_id = _validate_doc_id(raw_doc_id)
    else:
        raise HTTPException(status_code=400, detail="record.doc_id must be a string.")

    raw_paragraphs = record.get("paragraphs")
    if not isinstance(raw_paragraphs, list):
        raise HTTPException(status_code=400, detail="record.paragraphs must be a list.")

    paragraphs: list[dict[str, Any]] = []
    for p_idx, p in enumerate(raw_paragraphs):
        if not isinstance(p, dict):
            raise HTTPException(status_code=400, detail=f"Paragraph {p_idx} must be an object.")
        p_score = _validate_score(p.get("score"), 0, 10, f"Paragraph {p_idx} score")
        note = p.get("note", "")
        if note is None:
            note = ""
        if not isinstance(note, str):
            raise HTTPException(status_code=400, detail=f"Paragraph {p_idx} note must be a string.")

        raw_subs = p.get("sub_sentences") or []
        if not isinstance(raw_subs, list):
            raise HTTPException(
                status_code=400, detail=f"Paragraph {p_idx} sub_sentences must be a list."
            )
        subs: list[dict[str, Any]] = []
        for s_idx, sub in enumerate(raw_subs):
            if not isinstance(sub, dict):
                raise HTTPException(
                    status_code=400,
                    detail=f"Paragraph {p_idx} sub_sentence {s_idx} must be an object.",
                )
            s_score = _validate_score(
                sub.get("score"), 0, 5, f"Paragraph {p_idx} sub_sentence {s_idx} score"
            )
            subs.append(
                {
                    "index": sub.get("index", s_idx),
                    "start": sub.get("start", 0),
                    "end": sub.get("end", 0),
                    "text": sub.get("text", ""),
                    "score": s_score,
                }
            )

        paragraphs.append(
            {
                "index": p.get("index", p_idx),
                "start": p.get("start", 0),
                "end": p.get("end", 0),
                "text": p.get("text", ""),
                "score": p_score,
                "note": note,
                "sub_sentences": subs,
            }
        )

    preprocess = record.get("preprocess")
    if not isinstance(preprocess, dict):
        preprocess = {"mode": "auto", "orig_chars": len(processed_text), "clean_chars": len(processed_text), "applied": []}

    annotator = record.get("annotator", "")
    if annotator is None:
        annotator = ""
    if not isinstance(annotator, str):
        raise HTTPException(status_code=400, detail="record.annotator must be a string.")

    summary = compute_record_summary(paragraphs)
    return {
        "schema": SCHEMA_VERSION,
        "doc_id": doc_id,
        "filename": filename,
        "relative_path": relative_path,
        "format": record.get("format") or "text",
        "pages": record.get("pages"),
        "source": record.get("source") or "directory",
        "annotator": annotator,
        "saved_at": _utc_now_iso(),
        "preprocess": preprocess,
        "processed_text": processed_text,
        "paragraphs": paragraphs,
        "summary": summary,
    }


def _pack_bundle(records: list[dict[str, Any]], annotator: str = "") -> dict[str, Any]:
    done_docs = 0
    in_progress_docs = 0
    unlabeled_docs = 0
    labeled_paragraphs = 0
    total_paragraphs = 0
    labeled_clauses = 0
    total_clauses = 0

    for rec in records:
        summary = compute_record_summary(rec.get("paragraphs") or [])
        rec["summary"] = summary
        status = summary["status"]
        if status == "done":
            done_docs += 1
        elif status == "in_progress":
            in_progress_docs += 1
        else:
            unlabeled_docs += 1
        labeled_paragraphs += summary["labeled_paragraphs"]
        total_paragraphs += summary["total_paragraphs"]
        labeled_clauses += summary["labeled_clauses"]
        total_clauses += summary["total_clauses"]

    resolved_annotator = annotator
    if not resolved_annotator:
        for rec in records:
            a = rec.get("annotator")
            if isinstance(a, str) and a.strip():
                resolved_annotator = a.strip()
                break

    return {
        "schema": SCHEMA_VERSION,
        "exported_at": _utc_now_iso(),
        "annotator": resolved_annotator,
        "document_count": len(records),
        "summary": {
            "done_documents": done_docs,
            "in_progress_documents": in_progress_docs,
            "unlabeled_documents": unlabeled_docs,
            "labeled_paragraphs": labeled_paragraphs,
            "total_paragraphs": total_paragraphs,
            "labeled_clauses": labeled_clauses,
            "total_clauses": total_clauses,
        },
        "documents": records,
    }


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class DirectoryScanRequest(BaseModel):
    input_dir: str = Field(default="")
    output_dir: Optional[str] = None
    mode: str = "auto"


class DirectoryLoadRequest(BaseModel):
    input_dir: str
    relative_path: str
    output_dir: Optional[str] = None
    mode: str = "auto"


class DirectorySaveRequest(BaseModel):
    output_dir: Optional[str] = None
    record: dict[str, Any]


class DirectoryExportRequest(BaseModel):
    output_dir: Optional[str] = None
    annotator: str = ""


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/labeler/config")
async def get_config() -> dict[str, Any]:
    return _get_env_config()


@app.post("/api/labeler/preprocess")
async def preprocess_endpoint(request: Request) -> dict[str, Any]:
    content_type = (request.headers.get("content-type") or "").lower()
    if "application/json" in content_type:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Expected JSON object.")
        text = body.get("text")
        filename = str(body.get("filename") or "pasted.txt")
        relative_path = str(body.get("relative_path") or filename)
        mode = _validate_mode(str(body.get("mode") or "auto"))
        if not isinstance(text, str) or not text.strip():
            raise HTTPException(status_code=400, detail="No text provided.")
        return _build_doc_payload(
            raw_text=text,
            filename=filename,
            relative_path=relative_path,
            fmt="text",
            pages=None,
            mode=mode,
            source="paste",
        )

    form = await request.form()
    mode = _validate_mode(str(form.get("mode") or "auto"))
    rel_field = str(form.get("relative_path") or "").strip()
    filename_field = str(form.get("filename") or "").strip()
    upload = form.get("file")

    if upload is not None and hasattr(upload, "read"):
        data = await upload.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        fname = filename_field or getattr(upload, "filename", None) or "upload.txt"
        rel = rel_field or fname
        try:
            extracted = extract_document(data, fname)
        except ScannedPdfError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except DocumentExtractError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _build_doc_payload(
            raw_text=extracted.text,
            filename=Path(fname).name,
            relative_path=rel,
            fmt=extracted.format,
            pages=extracted.pages,
            mode=mode,
            source="upload",
        )

    text_field = form.get("text")
    if isinstance(text_field, str) and text_field.strip():
        fname = filename_field or "pasted.txt"
        rel = rel_field or fname
        return _build_doc_payload(
            raw_text=text_field,
            filename=Path(fname).name,
            relative_path=rel,
            fmt="text",
            pages=None,
            mode=mode,
            source="paste",
        )

    raise HTTPException(status_code=400, detail="Provide either an uploaded 'file' or non-empty 'text'.")


@app.post("/api/labeler/directory/scan")
async def directory_scan(req: DirectoryScanRequest) -> dict[str, Any]:
    cfg = _get_env_config()
    input_dir_str = (req.input_dir or cfg["input_dir"]).strip()
    output_dir_str = (req.output_dir or cfg["output_dir"]).strip() or DEFAULT_OUTPUT_DIR
    _validate_mode(req.mode)

    if not input_dir_str:
        raise HTTPException(status_code=400, detail="input_dir is required.")

    input_dir = Path(input_dir_str).expanduser().resolve()
    if not input_dir.exists() or not input_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Input directory not found: {input_dir_str}")

    output_dir = Path(output_dir_str).expanduser().resolve()

    files: list[dict[str, Any]] = []
    done_count = 0
    in_progress_count = 0
    unlabeled_count = 0

    for root, dirs, filenames in os.walk(input_dir):
        # Skip hidden directories in-place so os.walk doesn't descend into them.
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        root_path = Path(root)
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            full_path = root_path / name
            if full_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            rel = full_path.relative_to(input_dir)
            if _is_hidden_rel_path(rel):
                continue
            rel_str = rel.as_posix()
            doc_id = make_safe_doc_id(rel_str)
            label_path = output_dir / f"{doc_id}.labels.json"

            status = "unlabeled"
            labeled_paragraphs = 0
            total_paragraphs: Optional[int] = None
            labeled_clauses = 0
            total_clauses: Optional[int] = None
            saved_at: Optional[str] = None

            if label_path.is_file():
                saved = _read_json_file(label_path)
                if saved and isinstance(saved.get("paragraphs"), list):
                    summary = compute_record_summary(saved["paragraphs"])
                    status = summary["status"]
                    labeled_paragraphs = summary["labeled_paragraphs"]
                    total_paragraphs = summary["total_paragraphs"]
                    labeled_clauses = summary["labeled_clauses"]
                    total_clauses = summary["total_clauses"]
                    saved_at = saved.get("saved_at")

            if status == "done":
                done_count += 1
            elif status == "in_progress":
                in_progress_count += 1
            else:
                unlabeled_count += 1

            stat = full_path.stat()
            files.append(
                {
                    "doc_id": doc_id,
                    "filename": name,
                    "relative_path": rel_str,
                    "size_bytes": stat.st_size,
                    "status": status,
                    "labeled_paragraphs": labeled_paragraphs,
                    "total_paragraphs": total_paragraphs,
                    "labeled_clauses": labeled_clauses,
                    "total_clauses": total_clauses,
                    "saved_at": saved_at,
                }
            )

    files.sort(key=lambda item: item["relative_path"].lower())
    return {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "mode": req.mode,
        "summary": {
            "total": len(files),
            "done": done_count,
            "in_progress": in_progress_count,
            "unlabeled": unlabeled_count,
        },
        "files": files,
    }


@app.post("/api/labeler/directory/load")
async def directory_load(req: DirectoryLoadRequest) -> dict[str, Any]:
    cfg = _get_env_config()
    mode = _validate_mode(req.mode)
    input_dir = Path(req.input_dir).expanduser().resolve()
    if not input_dir.exists() or not input_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Input directory not found: {req.input_dir}")

    output_dir_str = (req.output_dir or cfg["output_dir"]).strip() or DEFAULT_OUTPUT_DIR
    output_dir = Path(output_dir_str).expanduser().resolve()

    target = _resolve_under(input_dir, req.relative_path)
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {req.relative_path}")
    if target.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {target.suffix}")

    rel_str = target.relative_to(input_dir).as_posix()
    doc_id = make_safe_doc_id(rel_str)

    try:
        extracted = extract_document(target.read_bytes(), target.name)
    except ScannedPdfError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DocumentExtractError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    doc = _build_doc_payload(
        raw_text=extracted.text,
        filename=target.name,
        relative_path=rel_str,
        fmt=extracted.format,
        pages=extracted.pages,
        mode=mode,
        source="directory",
        doc_id=doc_id,
    )

    label_path = _label_file_path(output_dir, doc_id)
    loaded_existing = False
    text_mismatch_warning = False
    warning: Optional[str] = None

    if label_path.is_file():
        saved = _read_json_file(label_path)
        if saved:
            if saved.get("processed_text") == doc["processed_text"]:
                doc = _merge_saved_labels(doc, saved)
                loaded_existing = True
            else:
                text_mismatch_warning = True
                warning = (
                    "Existing saved labels were found, but processed_text changed "
                    "(e.g., source file or preprocess mode changed). Loaded fresh segments."
                )

    return {
        "document": doc,
        "label_path": str(label_path),
        "loaded_existing": loaded_existing,
        "text_mismatch_warning": text_mismatch_warning,
        "warning": warning,
    }


@app.post("/api/labeler/directory/save")
async def directory_save(req: DirectorySaveRequest) -> dict[str, Any]:
    cfg = _get_env_config()
    output_dir_str = (req.output_dir or cfg["output_dir"]).strip() or DEFAULT_OUTPUT_DIR
    output_dir = Path(output_dir_str).expanduser().resolve()

    normalized = _validate_and_normalize_record(req.record)
    dest = _label_file_path(output_dir, normalized["doc_id"])
    _write_json_atomic(dest, normalized)

    return {
        "ok": True,
        "doc_id": normalized["doc_id"],
        "path": str(dest),
        "saved_at": normalized["saved_at"],
        "summary": normalized["summary"],
    }


def _export_directory_bundle(output_dir_str: str, annotator: str = "") -> dict[str, Any]:
    output_dir = Path(output_dir_str).expanduser().resolve()
    records: list[dict[str, Any]] = []
    skipped_files: list[str] = []

    if output_dir.exists() and output_dir.is_dir():
        for path in sorted(output_dir.glob("*.labels.json")):
            data = _read_json_file(path)
            if not data or not isinstance(data.get("paragraphs"), list):
                skipped_files.append(path.name)
                continue
            data.setdefault("schema", SCHEMA_VERSION)
            records.append(data)

    records.sort(key=lambda r: str(r.get("relative_path") or r.get("filename") or "").lower())
    bundle = _pack_bundle(records, annotator=annotator)
    if skipped_files:
        bundle["skipped_files"] = skipped_files
    return bundle


@app.post("/api/labeler/directory/export")
async def directory_export_post(req: DirectoryExportRequest) -> dict[str, Any]:
    cfg = _get_env_config()
    output_dir_str = (req.output_dir or cfg["output_dir"]).strip() or DEFAULT_OUTPUT_DIR
    return _export_directory_bundle(output_dir_str, annotator=req.annotator)


@app.get("/api/labeler/directory/export")
async def directory_export_get(
    output_dir: Optional[str] = Query(default=None),
    annotator: str = Query(default=""),
) -> dict[str, Any]:
    cfg = _get_env_config()
    output_dir_str = (output_dir or cfg["output_dir"]).strip() or DEFAULT_OUTPUT_DIR
    return _export_directory_bundle(output_dir_str, annotator=annotator)
