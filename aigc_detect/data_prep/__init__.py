"""Portable, offline corpus preparation, auditing, and distillation utilities."""

from aigc_detect.data_prep.audit import (
    AuditThresholds,
    audit_document,
    audit_manifest,
    cjk_ratio,
    find_cross_doc_duplicates,
    find_repeated_lines,
    find_repeated_paragraphs,
    format_audit_markdown,
    is_math_or_table_line,
)
from aigc_detect.data_prep.corpus import (
    atomic_write_jsonl,
    build_manifest_from_dir,
    load_jsonl,
    merge_manifests,
)
from aigc_detect.data_prep.distill import (
    centered_rolling_mean,
    compute_token_signals,
    fit_train_only_token_calibration,
    group_stratified_split,
    prepare_distillation_payload,
    soft_weight_moderate,
)

__all__ = [
    "AuditThresholds",
    "atomic_write_jsonl",
    "audit_document",
    "audit_manifest",
    "build_manifest_from_dir",
    "centered_rolling_mean",
    "cjk_ratio",
    "compute_token_signals",
    "find_cross_doc_duplicates",
    "find_repeated_lines",
    "find_repeated_paragraphs",
    "fit_train_only_token_calibration",
    "format_audit_markdown",
    "group_stratified_split",
    "is_math_or_table_line",
    "load_jsonl",
    "merge_manifests",
    "prepare_distillation_payload",
    "soft_weight_moderate",
]
