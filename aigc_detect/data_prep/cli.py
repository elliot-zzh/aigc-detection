"""Command-line interface for ``python -m aigc_detect.data_prep``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from aigc_detect.data_prep.audit import (
    AuditThresholds,
    audit_manifest,
    format_audit_markdown,
)
from aigc_detect.data_prep.corpus import build_manifest_from_dir, merge_manifests
from aigc_detect.data_prep.distill import (
    CLIP_Z_DEFAULT,
    SMOOTH_WIN_DEFAULT,
    W_FDG_DEFAULT,
    W_LAPD_DEFAULT,
    prepare_distillation_payload,
)


def _emit_json(obj: object) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m aigc_detect.data_prep",
        description="Portable offline corpus ingestion, auditing, and distillation prep tools.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ingest
    p_ing = sub.add_parser("ingest", help="Extract, clean, and index documents into a manifest.")
    p_ing.add_argument("--input-dir", required=True, type=Path)
    p_ing.add_argument("--output-dir", required=True, type=Path)
    p_ing.add_argument("--label", required=True, type=int, choices=(0, 1))
    p_ing.add_argument("--genre", default="paper")
    p_ing.add_argument("--source-model", default="unknown")
    p_ing.add_argument("--domain", default="")
    p_ing.add_argument("--humanized", action="store_true")
    p_ing.add_argument("--preprocess-mode", default="paper")
    p_ing.add_argument("--id-prefix", default="doc")
    p_ing.add_argument("--no-dedupe", action="store_true")
    p_ing.add_argument("--no-resume", action="store_true")
    p_ing.add_argument("--extensions", nargs="*", default=None)
    p_ing.add_argument("--json", action="store_true")

    # merge
    p_mrg = sub.add_parser("merge", help="Merge multiple JSONL manifests.")
    p_mrg.add_argument("--inputs", nargs="+", required=True, type=Path)
    p_mrg.add_argument("--output", required=True, type=Path)
    p_mrg.add_argument("--no-dedupe", action="store_true")
    p_mrg.add_argument("--json", action="store_true")

    # audit
    p_aud = sub.add_parser("audit", help="Audit documents referenced by a JSONL manifest.")
    p_aud.add_argument("--manifest", required=True, type=Path)
    p_aud.add_argument("--group-by", default="genre")
    p_aud.add_argument("--base-dir", default=None, type=Path)
    p_aud.add_argument("--min-chars", default=1000, type=int)
    p_aud.add_argument("--max-chars", default=50000, type=int)
    p_aud.add_argument("--min-cjk-ratio", default=0.50, type=float)
    p_aud.add_argument("--max-pua", default=50, type=int)
    p_aud.add_argument("--max-control", default=5, type=int)
    p_aud.add_argument("--max-replacement", default=5, type=int)
    p_aud.add_argument("--max-repeat-runs", default=3, type=int)
    p_aud.add_argument("--json-out", default=None, type=Path)
    p_aud.add_argument("--md-out", default=None, type=Path)
    p_aud.add_argument("--json", action="store_true")

    # prepare-distill
    p_dis = sub.add_parser(
        "prepare-distill",
        help="Prepare leak-free split, train-only calibration, and smoothed token arrays.",
    )
    p_dis.add_argument("--summary", required=True, type=Path)
    p_dis.add_argument("--docs-dir", required=True, type=Path)
    p_dis.add_argument("--output-dir", required=True, type=Path)
    p_dis.add_argument("--val-frac", default=0.25, type=float)
    p_dis.add_argument("--seed", default=42, type=int)
    p_dis.add_argument("--w-fdg", default=W_FDG_DEFAULT, type=float)
    p_dis.add_argument("--w-lapd", default=W_LAPD_DEFAULT, type=float)
    p_dis.add_argument("--clip-z", default=CLIP_Z_DEFAULT, type=float)
    p_dis.add_argument("--smooth-win", default=SMOOTH_WIN_DEFAULT, type=int)
    p_dis.add_argument("--split-file", default=None, type=Path)
    p_dis.add_argument("--json", action="store_true")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "ingest":
        rows = build_manifest_from_dir(
            args.input_dir,
            args.output_dir,
            label=args.label,
            genre=args.genre,
            source_model=args.source_model,
            domain=args.domain,
            humanized=args.humanized,
            preprocess_mode=args.preprocess_mode,
            id_prefix=args.id_prefix,
            dedupe_by_hash=not args.no_dedupe,
            resume=not args.no_resume,
            extensions=args.extensions,
        )
        if args.json:
            _emit_json({"count": len(rows), "manifest": str(args.output_dir / "manifest.jsonl")})
        else:
            print(f"Indexed {len(rows)} documents into {args.output_dir / 'manifest.jsonl'}")
        return 0

    if args.command == "merge":
        rows = merge_manifests(
            args.inputs,
            args.output,
            dedupe_by_id=not args.no_dedupe,
        )
        if args.json:
            _emit_json({"count": len(rows), "output": str(args.output)})
        else:
            print(f"Merged {len(rows)} records into {args.output}")
        return 0

    if args.command == "audit":
        th = AuditThresholds(
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            min_cjk_ratio=args.min_cjk_ratio,
            max_pua=args.max_pua,
            max_control=args.max_control,
            max_replacement=args.max_replacement,
            max_repeat_runs=args.max_repeat_runs,
        )
        report = audit_manifest(
            args.manifest,
            group_by=args.group_by,
            base_dir=args.base_dir,
            thresholds=th,
        )
        md = format_audit_markdown(report)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        if args.md_out is not None:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(md, encoding="utf-8")
        if args.json:
            _emit_json(report)
        else:
            sys.stdout.write(md)
        return 0

    if args.command == "prepare-distill":
        result = prepare_distillation_payload(
            args.summary,
            args.docs_dir,
            args.output_dir,
            val_frac=args.val_frac,
            seed=args.seed,
            w_fdg=args.w_fdg,
            w_lapd=args.w_lapd,
            clip_z=args.clip_z,
            smooth_win=args.smooth_win,
            split_file=args.split_file,
        )
        if args.json:
            _emit_json(result)
        else:
            print(
                f"Prepared distillation payload ({result['mode']}): "
                f"train={result['n_train_docs']}, val={result['n_val_docs']} -> {result['output_dir']}"
            )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2
