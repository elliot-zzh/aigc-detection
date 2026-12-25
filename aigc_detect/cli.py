"""Command-line interface for zero-shot AIGC detection and evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

from aigc_detect.analyzer import VALID_BASELINES, VALID_METRICS
from aigc_detect.engine import (
    MODEL_SPECS,
    MODEL_SPEC_MAP,
    EngineError,
    InferenceEngine,
    ValidationError,
    probe_models,
    validate_analysis_params,
)
from aigc_detect.preprocess import VALID_MODES as PREPROCESS_MODES
from aigc_detect.preprocess import preprocess_with_report

METRIC_DIRECTIONS: dict[str, int] = {
    "ll": 1,
    "log_rank": 1,
    "lrr": 1,
    "fast_detectgpt": 1,
    "lastde": 1,
    "lastde_pp": 1,
    "cpd": 1,
    "base_ll": 1,
    "base_log_rank": 1,
    "base_lrr": 1,
    "base_fast_detectgpt": 1,
    "base_lastde": 1,
    "base_lastde_pp": 1,
    "base_cpd": 1,
    "irm": 1,
    "binoculars": -1,  # lower = more AI in standard Hans et al. 2024
    "fast_detectgpt_x": 1,
    "neg_fdg_norm": 1,
    "delta_lrr": 1,
    "delta_log_rank": 1,
    "delta_ll": 1,
    "delta_neg_fdg_norm": 1,
}

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3.5-4b": {
        "backend": "hf",
        "model": "Qwen/Qwen3.5-4B",
        "base_model": "Qwen/Qwen3.5-4B-Base",
        "dtype": "bfloat16",
        "local_files_only": True,
    },
}


def _resolve_preset_args(args: argparse.Namespace) -> argparse.Namespace:
    if getattr(args, "preset", None):
        preset = MODEL_PRESETS[args.preset]
        if args.backend is None:
            args.backend = preset["backend"]
        if args.model is None:
            args.model = preset["model"]
        if args.base_model is None:
            args.base_model = preset.get("base_model")
        if args.dtype is None:
            args.dtype = preset.get("dtype", "bfloat16")
        if not args.local_files_only:
            args.local_files_only = bool(preset.get("local_files_only", False))
    else:
        if args.backend is None:
            args.backend = "llama_cpp"
        if args.dtype is None:
            args.dtype = "bfloat16"

    if not args.model:
        raise ValueError("Provide --preset or --model.")
    return args


def _make_scorer(args: argparse.Namespace) -> Any:
    if args.backend == "llama_cpp":
        from aigc_detect.backends.llama_cpp_scorer import LlamaCppScorer

        return LlamaCppScorer(
            model_path=args.model,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers,
            cpd_window=args.cpd_window,
            cpd_mode=args.cpd_mode,
            lastde_samples=args.lastde_samples,
            seed=args.seed,
            max_tokens=args.max_tokens,
        )
    if args.backend == "hf":
        from aigc_detect.backends.hf_transformers import HFTransformersScorer

        return HFTransformersScorer(
            model_path=args.model,
            base_model_path=args.base_model,
            device=args.device,
            dtype=args.dtype,
            local_files_only=args.local_files_only,
            n_ctx=args.n_ctx,
            cpd_window=args.cpd_window,
            cpd_mode=args.cpd_mode,
            cpd_batch_size=args.cpd_batch_size,
            lastde_samples=args.lastde_samples,
            seed=args.seed,
            max_tokens=args.max_tokens,
        )
    raise ValueError(f"Unknown backend: {args.backend!r}")


def _binary_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Optional[float]]:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return {"auroc": None, "tpr_at_1pct_fpr": None, "tpr_at_5pct_fpr": None, "best_f1": None}

    auroc = float(roc_auc_score(y_true, scores))
    fpr, tpr, thresholds = roc_curve(y_true, scores)

    def _tpr_at(target_fpr: float) -> float:
        mask = fpr <= target_fpr
        if not np.any(mask):
            return 0.0
        return float(np.max(tpr[mask]))

    # Best F1 across candidate thresholds
    best_f1 = 0.0
    if len(thresholds) > 200:
        cand = np.quantile(scores, np.linspace(0.0, 1.0, 200))
    else:
        cand = thresholds
    for thr in cand:
        preds = (scores >= thr).astype(int)
        f1 = float(f1_score(y_true, preds, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1

    return {
        "auroc": auroc,
        "tpr_at_1pct_fpr": _tpr_at(0.01),
        "tpr_at_5pct_fpr": _tpr_at(0.05),
        "best_f1": best_f1,
    }


def _infer_label(rec: dict[str, Any]) -> int:
    lbl = rec.get("label")
    if isinstance(lbl, (int, bool)):
        return int(lbl)
    if isinstance(lbl, str):
        return 0 if lbl.lower() == "human" else 1
    cat = str(rec.get("category", "")).lower()
    if cat == "human":
        return 0
    return 1


def _is_ai_full(rec: dict[str, Any]) -> bool:
    for key in ("category", "subtype", "label"):
        val = str(rec.get(key, "")).lower()
        if "full" in val:
            return True
    return False


def _is_ai_polished(rec: dict[str, Any]) -> bool:
    for key in ("category", "subtype", "label"):
        val = str(rec.get(key, "")).lower()
        if "polish" in val:
            return True
    return False


def _is_human(rec: dict[str, Any]) -> bool:
    return _infer_label(rec) == 0


def _compute_subset_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [
        float(r["score"]["latency_ms"])
        for r in records
        if r["score"].get("error") is None and r["score"].get("latency_ms") is not None
    ]
    out: dict[str, Any] = {
        "n_total": len(records),
        "n_human": sum(1 for r in records if _is_human(r["meta"])),
        "n_ai": sum(1 for r in records if not _is_human(r["meta"])),
        "mean_latency_ms": float(np.mean(latencies)) if latencies else None,
        "median_latency_ms": float(np.median(latencies)) if latencies else None,
        "metrics": {},
    }

    present_metrics: set[str] = set()
    for r in records:
        if r["score"].get("error") is None:
            present_metrics.update(r["score"].get("metrics", {}).keys())

    for mname in sorted(present_metrics):
        direction = METRIC_DIRECTIONS.get(mname, 1)
        ys: list[int] = []
        xs: list[float] = []
        for r in records:
            if r["score"].get("error") is not None:
                continue
            val = r["score"].get("metrics", {}).get(mname)
            if val is None:
                continue
            ys.append(_infer_label(r["meta"]))
            xs.append(direction * float(val))
        stats = _binary_metrics(np.asarray(ys, dtype=np.int64), np.asarray(xs, dtype=np.float64))
        stats["n_scored"] = len(ys)
        out["metrics"][mname] = stats
    return out


def _print_markdown_table(summary: dict[str, Any]) -> None:
    subsets = list(summary.keys())
    metric_names: set[str] = set()
    for sub in subsets:
        metric_names.update(summary[sub]["metrics"].keys())

    print("| Subset | Metric | N | AUROC | TPR@1% | TPR@5% | Best F1 |")
    print("|---|---|---:|---:|---:|---:|---:|")

    def _fmt(v: Optional[float]) -> str:
        return f"{v:.4f}" if v is not None else "n/a"

    for sub in subsets:
        for mname in sorted(metric_names):
            st = summary[sub]["metrics"].get(mname)
            if not st:
                continue
            print(
                f"| {sub} | {mname} | {st['n_scored']} "
                f"| {_fmt(st['auroc'])} | {_fmt(st['tpr_at_1pct_fpr'])} "
                f"| {_fmt(st['tpr_at_5pct_fpr'])} | {_fmt(st['best_f1'])} |"
            )


def _extract_top_spans(spans: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    candidates = [
        sp
        for sp in spans
        if not sp.get("is_break")
        and sp.get("ai_prob") is not None
        and str(sp.get("text", "")).strip()
    ]
    candidates.sort(key=lambda sp: float(sp["ai_prob"]), reverse=True)
    return candidates[:limit]


def _fmt_opt(value: Optional[float], *, pct: bool = False, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if pct:
        return f"{value * 100:.1f}%"
    return f"{value:.{digits}f}"


def _print_detect_summary(result: dict[str, Any], top_spans: list[dict[str, Any]]) -> None:
    doc = result["document"]
    prep = result["preprocess"]
    summary = result["summary"]
    primary = summary["primary_metric"]
    bl = summary.get("baselines", {}).get(primary, {})

    orig_chars = max(int(prep["orig_chars"]), 0)
    clean_chars = int(prep["clean_chars"])
    retention = (clean_chars / orig_chars * 100.0) if orig_chars > 0 else 0.0
    pages_part = f", pages={doc['pages']}" if doc.get("pages") is not None else ""

    print(f"Document  : {doc['filename']} ({doc['format']}{pages_part})")
    print(
        f"Stats     : chars={orig_chars}->{clean_chars} ({retention:.1f}%), "
        f"tokens={doc['n_tokens']}, chunks={doc['n_chunks']} "
        f"(chunk={doc['chunk_tokens']}, ctx={doc['context_tokens']}), "
        f"latency={doc['latency_ms']:.1f}ms"
    )
    applied = ", ".join(prep["applied"]) if prep["applied"] else "none"
    print(f"Preprocess: mode={prep['mode']} (effective={prep['effective_mode']}), applied={applied}")
    print(f"Model     : {summary['model']} ({summary['model_id']})")
    if doc.get("prompt_genre") is not None:
        print(f"Prompt    : C2_chat_genre (genre={doc['prompt_genre']})")
    hp = summary.get("human_percentile")
    hp_str = f"p{hp * 100:.1f}" if hp is not None else "n/a"
    print(
        f"Verdict   : {summary['verdict']} | "
        f"ai_risk={_fmt_opt(summary['ai_probability'], pct=True)} | "
        f"human_pct={hp_str} (fpr={_fmt_opt(summary.get('estimated_fpr'), pct=True)}) | "
        f"high_risk_rate={_fmt_opt(summary['high_risk_rate'], pct=True)}"
    )
    weak_note = " [WEAK]" if bl.get("weak") else ""
    print(
        f"Metric    : {primary}={_fmt_opt(summary.get(primary))} "
        f"(baseline={summary['baseline']}{weak_note}: "
        f"human_med={_fmt_opt(bl.get('human_median'))}, "
        f"ai_med={_fmt_opt(bl.get('ai_median'))}, "
        f"human_cut={_fmt_opt(bl.get('human_cutoff'))}, "
        f"ai_cut={_fmt_opt(bl.get('ai_cutoff'))}, "
        f"tpr@5%={_fmt_opt(bl.get('tpr_at_5pct_fpr'), pct=True)}, "
        f"tpr@1%={_fmt_opt(bl.get('tpr_at_1pct_fpr'), pct=True)})"
    )
    if summary.get("delta_lrr") is not None or summary.get("delta_log_rank") is not None:
        print(
            f"Deltas    : delta_lrr={_fmt_opt(summary.get('delta_lrr'))}, "
            f"delta_log_rank={_fmt_opt(summary.get('delta_log_rank'))}, "
            f"delta_ll={_fmt_opt(summary.get('delta_ll'))}"
        )
    fdg_parts: list[str] = []
    if summary.get("delta_neg_fdg_norm") is not None:
        fdg_parts.append(f"delta_neg_fdg_norm={_fmt_opt(summary.get('delta_neg_fdg_norm'))}")
    if summary.get("neg_fdg_norm") is not None:
        fdg_parts.append(f"neg_fdg_norm={_fmt_opt(summary.get('neg_fdg_norm'))}")
    if fdg_parts:
        print(f"FDG       : {', '.join(fdg_parts)}")

    if top_spans:
        print(f"Top spans ({len(top_spans)}):")
        for idx, sp in enumerate(top_spans, 1):
            snippet = " ".join(str(sp["text"]).split())
            if len(snippet) > 96:
                snippet = snippet[:93] + "..."
            print(
                f"  {idx}. [{sp['level']}] p={_fmt_opt(sp['ai_prob'], pct=True)} "
                f"{primary}={_fmt_opt(sp.get(primary))} "
                f"(chars {sp['start']}..{sp['end']}): {snippet}"
            )


def cmd_models(args: argparse.Namespace) -> int:
    models = probe_models()
    if args.json:
        print(json.dumps(models, ensure_ascii=False, indent=2))
        return 0

    print(f"{'ID':<20} {'AVAILABLE':<10} {'BACKEND':<16} {'METRIC':<20} NAME / REASON")
    for m in models:
        avail = "yes" if m["available"] else "no"
        detail = m["name"]
        if not m["available"] and m.get("unavailable_reason"):
            detail = f"{detail} ({m['unavailable_reason']})"
        print(f"{m['id']:<20} {avail:<10} {m['backend']:<16} {m['primary_metric']:<20} {detail}")
    return 0


def cmd_detect(args: argparse.Namespace) -> int:
    try:
        mode, chunk_tokens, context_tokens, baseline, metric = validate_analysis_params(
            args.mode,
            args.chunk_tokens,
            args.context_tokens,
            args.baseline,
            args.metric,
        )
        with InferenceEngine() as engine:
            if args.file is not None:
                extracted = engine.extract_input(file_path=args.file)
            elif args.text is not None:
                extracted = engine.extract_input(text=args.text)
            else:
                extracted = engine.extract_input(
                    text=sys.stdin.read(),
                    filename="stdin.txt",
                )

            if args.model is not None:
                engine.select_model(args.model, background=False)
            else:
                engine.startup(background=False)
                engine.ensure_ready()

            result = engine.analyze_document(
                extracted,
                mode=mode,
                chunk_tokens=chunk_tokens,
                context_tokens=context_tokens,
                baseline=baseline,
                metric=metric,
            )
    except ValidationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except EngineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    top_spans = _extract_top_spans(result["spans"], args.top_spans)
    if args.json:
        if args.compact:
            payload: dict[str, Any] = {
                "document": result["document"],
                "preprocess": result["preprocess"],
                "summary": result["summary"],
                "top_spans": top_spans,
            }
        else:
            payload = result
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_detect_summary(result, top_spans)
    return 0


def cmd_preprocess(args: argparse.Namespace) -> int:
    if args.text is not None:
        text = args.text
    elif args.file is not None:
        text = Path(args.file).read_text(encoding="utf-8")
    else:
        print("Error: provide --text or --file", file=sys.stderr)
        return 2

    rep = preprocess_with_report(text, mode=args.mode)
    if args.json:
        print(
            json.dumps(
                {
                    "mode": rep.mode,
                    "orig_chars": rep.orig_chars,
                    "clean_chars": rep.clean_chars,
                    "applied": rep.applied,
                    "text": rep.text,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(rep.text)
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    if args.text is not None:
        text = args.text
        sample_id = "stdin"
    elif args.file is not None:
        path = Path(args.file)
        text = path.read_text(encoding="utf-8")
        sample_id = path.name
    else:
        print("Error: provide --text or --file", file=sys.stderr)
        return 2

    rep = preprocess_with_report(text, mode=args.preprocess)
    with _make_scorer(args) as scorer:
        result = scorer.score_one(sample_id, rep.text)
    result["preprocess"] = {
        "mode": rep.mode,
        "orig_chars": rep.orig_chars,
        "clean_chars": rep.clean_chars,
        "applied": rep.applied,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("error") is None else 1


def cmd_eval(args: argparse.Namespace) -> int:
    corpus_path = Path(args.corpus)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta_items: list[dict[str, Any]] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "id" not in rec:
                rec["id"] = str(idx)
            meta_items.append(rec)

    combined: list[dict[str, Any]] = []
    with _make_scorer(args) as scorer:
        for idx, rec in enumerate(meta_items):
            rep = preprocess_with_report(str(rec["text"]), mode=args.preprocess)
            res = scorer.score_one(str(rec["id"]), rep.text)
            if rep.applied:
                res["preprocess_applied"] = rep.applied
                res["clean_chars"] = rep.clean_chars
            combined.append({"meta": {k: v for k, v in rec.items() if k != "text"}, "score": res})
            if (idx + 1) % 20 == 0 or (idx + 1) == len(meta_items):
                print(f"[eval] {idx + 1}/{len(meta_items)} scored", file=sys.stderr)

    humans = [r for r in combined if _is_human(r["meta"])]
    ai_full = [r for r in combined if _is_ai_full(r["meta"])]
    ai_polished = [r for r in combined if _is_ai_polished(r["meta"])]

    subsets: dict[str, list[dict[str, Any]]] = {
        "overall": combined,
    }
    if ai_full:
        subsets["ai_full"] = humans + ai_full
        white_box = [
            r for r in ai_full if "muse-glimmer" in str(r["meta"].get("source_model", "")).lower()
            or "muse_glimmer" in str(r["meta"].get("source_model", "")).lower()
        ]
        if white_box:
            white_ids = {r["meta"]["id"] for r in white_box}
            black_box = [r for r in ai_full if r["meta"]["id"] not in white_ids]
            subsets["ai_full_white_box"] = humans + white_box
            if black_box:
                subsets["ai_full_black_box"] = humans + black_box
    if ai_polished:
        subsets["ai_polished"] = humans + ai_polished

    for domain in ("paper", "essay"):
        dom_recs = [
            r
            for r in combined
            if domain in str(r["meta"].get("genre") or r["meta"].get("domain") or "").lower()
        ]
        if dom_recs:
            subsets[domain] = dom_recs

    summary = {name: _compute_subset_summary(recs) for name, recs in subsets.items()}
    payload = {
        "config": {
            "preset": getattr(args, "preset", None),
            "corpus": str(corpus_path),
            "backend": args.backend,
            "model": args.model,
            "base_model": getattr(args, "base_model", None),
            "device": getattr(args, "device", None),
            "dtype": getattr(args, "dtype", None),
            "local_files_only": getattr(args, "local_files_only", False),
            "n_ctx": args.n_ctx,
            "cpd_window": args.cpd_window,
            "cpd_mode": args.cpd_mode,
            "cpd_batch_size": getattr(args, "cpd_batch_size", 8),
            "lastde_samples": args.lastde_samples,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "preprocess": args.preprocess,
        },
        "summary": summary,
        "samples": combined,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_markdown_table(summary)
    return 0


def _add_scorer_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", choices=tuple(MODEL_PRESETS.keys()), default=None, help="Named model preset.")
    p.add_argument("--model", default=None, help="Path to GGUF model or HF model ID/path.")
    p.add_argument("--base-model", default=None, help="Optional base model for HF dual-model metrics.")
    p.add_argument("--backend", choices=("llama_cpp", "hf"), default=None)
    p.add_argument("--device", default=None, help="HF device override (e.g. mps, cuda, cpu).")
    p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default=None)
    p.add_argument("--local-files-only", action="store_true", help="Load HF model/tokenizer from local cache only.")
    p.add_argument("--n-ctx", type=int, default=2048)
    p.add_argument("--n-gpu-layers", type=int, default=99)
    p.add_argument("--cpd-window", type=int, default=32)
    p.add_argument("--cpd-mode", choices=("strided", "exact", "none"), default="strided")
    p.add_argument("--cpd-batch-size", type=int, default=8)
    p.add_argument("--lastde-samples", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument(
        "--preprocess",
        choices=PREPROCESS_MODES,
        default="auto",
        help="Input preprocessing mode (default: auto).",
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="aigc-detect", description="Zero-shot AIGC detection CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="Score a single text.")
    group = p_score.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="Input text string.")
    group.add_argument("--file", type=str, help="Path to a UTF-8 text file.")
    _add_scorer_args(p_score)
    p_score.set_defaults(func=cmd_score)

    p_eval = sub.add_parser("eval", help="Evaluate on a JSONL corpus.")
    p_eval.add_argument("--corpus", required=True, help="Path to input JSONL corpus.")
    p_eval.add_argument("--out", required=True, help="Path to output JSON report.")
    _add_scorer_args(p_eval)
    p_eval.set_defaults(func=cmd_eval)

    p_pre = sub.add_parser("preprocess", help="Clean input text without loading any model.")
    pre_group = p_pre.add_mutually_exclusive_group(required=True)
    pre_group.add_argument("--text", type=str, help="Input text string.")
    pre_group.add_argument("--file", type=str, help="Path to a UTF-8 text file.")
    p_pre.add_argument("--mode", choices=PREPROCESS_MODES, default="auto")
    p_pre.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_pre.set_defaults(func=cmd_preprocess)

    p_models = sub.add_parser("models", help="List locally available detector models offline.")
    p_models.add_argument("--json", action="store_true", help="Emit JSON array.")
    p_models.set_defaults(func=cmd_models)

    p_detect = sub.add_parser(
        "detect",
        help="Run end-to-end document/text detection via InferenceEngine (no FastAPI).",
    )
    det_group = p_detect.add_mutually_exclusive_group(required=True)
    det_group.add_argument("--file", type=str, help="Path to input file (.pdf, .docx, .doc, .md, .tex, .typ, .txt).")
    det_group.add_argument("--text", type=str, help="Input text string.")
    det_group.add_argument("--stdin", action="store_true", help="Read input text from stdin.")
    p_detect.add_argument(
        "--model",
        choices=[s.id for s in MODEL_SPECS],
        default=None,
        help="Model ID (defaults to AIGC_DEFAULT_MODEL or first locally available).",
    )
    p_detect.add_argument("--mode", choices=PREPROCESS_MODES, default="auto")
    p_detect.add_argument("--baseline", choices=VALID_BASELINES, default="paper")
    p_detect.add_argument("--metric", choices=VALID_METRICS, default="auto")
    p_detect.add_argument("--chunk-tokens", type=int, default=320)
    p_detect.add_argument("--context-tokens", type=int, default=64)
    p_detect.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_detect.add_argument(
        "--compact",
        action="store_true",
        help="With --json, omit processed_text and full spans (keep top_spans).",
    )
    p_detect.add_argument("--out", type=str, default=None, help="Write full JSON report to PATH.")
    p_detect.add_argument("--top-spans", type=int, default=5, help="Number of top suspicious spans to show.")
    p_detect.set_defaults(func=cmd_detect)

    args = parser.parse_args(argv)
    if args.command in ("score", "eval"):
        try:
            args = _resolve_preset_args(args)
        except ValueError as exc:
            parser.error(str(exc))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
