#!/usr/bin/env python3
"""Fit FPR-anchored full-document + chunked-span calibration profiles.

Reads `results/full_doc_calibration_eval.json`, `results/qwen_fdg_full_doc_eval.json`,
`results/qwen_expanded_eval.json`, `results/qwen_batch4_eval.json`,
`results/qwen_batch5_eval.json` (optional; skipped if absent), and
`results/claude_sonnet55_20_eval.json` alongside untouched v2 benchmark JSONs
(`muse_glimmer_v2_eval.json`, `qwen35_4b_v2_eval.json`,
`qwen_prompt_template_eval.json`).

Corpus policy:
  - `muse-glimmer` (FROZEN — unchanged corpus, 6 profiles):
      paper   = 16 CNKI human full docs; 12 Std Helium AI full papers + 90 v2 AI
      general = union of paper + essay samples (90 v2 human; 6 Std Helium + 90 v2 AI)
  - `qwen3.5-4b` (8 profiles) & `qwen3.5-4b-contrast` (16 profiles) (FULL corpus):
      paper   = 56 CNKI human full docs (16 b1 + 40 b2);
                ALL 98 full AI papers (17 Std Helium b1/b3 + 20 Batch4 Helium +
                20 Batch5 Helium + 21 Hum Helium b2/b3 + 10 Std Claude 5.5 + 10 Hum Claude 5.5)
                + v2 AI paper passages (40 contrast / 90 single-model)
      general = union of paper + essay samples (v2 human essays: 40 contrast / 90 single;
                12 Std Helium AI essays + 6 Hum Helium AI essays + 10 Batch5 Helium AI essays
                + v2 AI essays: 40 contrast / 90 single)
      spans   = all 56 CNKI docs' chunked span samples (12,086 aligned spans)

Small-sample tail safety:
  When `n_human < 50`, upper knots (`p >= 0.90`) are stabilized with
  `max(empirical_q, loc + t.ppf(p, df=n-1) * scale)` and lower knots (`p <= 0.05`)
  with `min(empirical_q, loc + t.ppf(p, df=n-1) * scale)`, enforcing monotonicity.
  On the Qwen `paper` and `general` baselines, `n_human >= 56 >= 50`, so
  stabilization naturally turns off (`tStab=False`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

HUMAN_KNOT_PROBS: tuple[float, ...] = (
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    0.65,
    0.80,
    0.85,
    0.90,
    0.95,
    0.975,
    0.99,
    0.999,
)

FPR_SCORE_XP: tuple[float, ...] = (0.0, 0.50, 0.80, 0.95, 0.99, 1.0)
FPR_SCORE_FP: tuple[float, ...] = (0.0, 0.20, 0.40, 0.65, 0.85, 1.0)

BASELINES: tuple[str, ...] = ("general", "paper")
SINGLE_METRICS: tuple[str, ...] = ("lrr", "log_rank", "lastde")
QWEN_SINGLE_METRICS: tuple[str, ...] = ("lrr", "log_rank", "lastde", "neg_fdg_norm")
CONTRAST_METRICS: tuple[str, ...] = (
    "delta_lrr",
    "delta_log_rank",
    "delta_ll",
    "delta_neg_fdg_norm",
    "neg_fdg_norm",
    "lrr",
    "log_rank",
    "lastde",
)
SMALL_SAMPLE_THRESHOLD = 50


def compute_human_percentile(
    value: float, knots: tuple[float, ...] | list[float], tail_scale: float
) -> float:
    """Estimate empirical human CDF percentile with smooth exponential tails."""
    ts = max(float(tail_scale), 1e-9)
    if value <= knots[0]:
        return float(0.01 * math.exp(-(knots[0] - value) / ts))
    if value >= knots[-1]:
        return float(1.0 - 0.001 * math.exp(-(value - knots[-1]) / ts))
    for i in range(len(knots) - 1):
        lo = knots[i]
        hi = knots[i + 1]
        if value <= hi:
            if hi <= lo + 1e-12:
                return float(HUMAN_KNOT_PROBS[i + 1])
            t = (value - lo) / (hi - lo)
            return float(
                HUMAN_KNOT_PROBS[i] + t * (HUMAN_KNOT_PROBS[i + 1] - HUMAN_KNOT_PROBS[i])
            )
    return float(HUMAN_KNOT_PROBS[-1])


def fpr_score_from_percentile(hp: float) -> float:
    """Map human percentile to FPR-anchored [0, 1] risk score."""
    p = min(1.0, max(0.0, float(hp)))
    for i in range(len(FPR_SCORE_XP) - 1):
        x0, x1 = FPR_SCORE_XP[i], FPR_SCORE_XP[i + 1]
        if p <= x1:
            y0, y1 = FPR_SCORE_FP[i], FPR_SCORE_FP[i + 1]
            t = (p - x0) / max(x1 - x0, 1e-12)
            return float(y0 + t * (y1 - y0))
    return 1.0


def _load_json(name: str) -> dict[str, Any]:
    path = RESULTS / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing required benchmark JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_json_optional(name: str) -> Optional[dict[str, Any]]:
    path = RESULTS / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _finite_vals(rows: list[dict[str, Any]], key: str) -> list[float]:
    out: list[float] = []
    for r in rows:
        val = r["metrics"].get(key)
        if val is not None and math.isfinite(float(val)):
            out.append(float(val))
    return out


def _v2_neg_fdg_norm(metrics: dict[str, Any], n_scored: Optional[int], fdg_key: str) -> Optional[float]:
    if n_scored is None or int(n_scored) <= 0:
        return None
    val = metrics.get(fdg_key)
    if val is None or not math.isfinite(float(val)):
        return None
    out = -float(val) / math.sqrt(float(n_scored))
    return out if math.isfinite(out) else None


def _collect_single(
    v2: dict[str, Any],
    full_docs: dict[str, list[dict[str, Any]]],
    domain: str,
    metric: str,
    *,
    full_key_prefix: str = "",
    v2_key_prefix: str = "",
    include_full_corpus_ai: bool = False,
) -> tuple[list[float], list[float]]:
    fkey = full_key_prefix + metric
    vkey = v2_key_prefix + metric
    is_fdg_norm = metric == "neg_fdg_norm"
    fdg_key = v2_key_prefix + "fast_detectgpt"
    hu: list[float] = []
    ai: list[float] = []

    if domain in ("paper", "general"):
        hu.extend(_finite_vals(full_docs["cnki_human"], fkey))
        ai.extend(_finite_vals(full_docs["helium_paper"], fkey))
        if include_full_corpus_ai:
            for g in (
                "batch4_paper",
                "batch5_paper",
                "humanized_paper",
                "claude_std_paper",
                "claude_hum_paper",
            ):
                ai.extend(_finite_vals(full_docs.get(g, []), fkey))
        for r in v2["samples"]:
            if r["meta"]["genre"] == "paper" and r["meta"]["label"] == 1:
                if is_fdg_norm:
                    val = _v2_neg_fdg_norm(r["score"]["metrics"], r["score"].get("n_scored"), fdg_key)
                else:
                    val = r["score"]["metrics"].get(vkey)
                if val is not None and math.isfinite(float(val)):
                    ai.append(float(val))

    if domain == "general":
        ai.extend(_finite_vals(full_docs["helium_essay"], fkey))
        if include_full_corpus_ai:
            ai.extend(_finite_vals(full_docs.get("humanized_essay", []), fkey))
            ai.extend(_finite_vals(full_docs.get("batch5_essay", []), fkey))
        for r in v2["samples"]:
            if r["meta"]["genre"] == "essay":
                if is_fdg_norm:
                    val = _v2_neg_fdg_norm(r["score"]["metrics"], r["score"].get("n_scored"), fdg_key)
                else:
                    val = r["score"]["metrics"].get(vkey)
                if val is not None and math.isfinite(float(val)):
                    (hu if r["meta"]["label"] == 0 else ai).append(float(val))

    return hu, ai


def _collect_contrast(
    c2_rows: list[dict[str, Any]],
    qwen_full: dict[str, list[dict[str, Any]]],
    domain: str,
    metric: str,
    *,
    v2_nscored_map: Optional[dict[str, int]] = None,
    b0_fdg_map: Optional[dict[str, float]] = None,
    include_full_corpus_ai: bool = False,
) -> tuple[list[float], list[float]]:
    hu: list[float] = []
    ai: list[float] = []
    is_fdg_norm = metric == "neg_fdg_norm"
    is_delta_fdg_norm = metric == "delta_neg_fdg_norm"

    def _c2_val(row: dict[str, Any]) -> Optional[float]:
        if is_fdg_norm:
            n_sc = (v2_nscored_map or {}).get(row["id"])
            return _v2_neg_fdg_norm(row["metrics"], n_sc, "fast_detectgpt")
        if is_delta_fdg_norm:
            rid = row["id"]
            n_sc = (v2_nscored_map or {}).get(rid)
            b0_fdg = (b0_fdg_map or {}).get(rid)
            if n_sc is None or int(n_sc) <= 0 or b0_fdg is None or not math.isfinite(float(b0_fdg)):
                return None
            inst_n = _v2_neg_fdg_norm(row["metrics"], n_sc, "fast_detectgpt")
            if inst_n is None:
                return None
            base_n = -float(b0_fdg) / math.sqrt(float(n_sc))
            val = inst_n - base_n
            return val if math.isfinite(val) else None
        raw = row["metrics"].get(metric)
        return float(raw) if raw is not None and math.isfinite(float(raw)) else None

    if domain in ("paper", "general"):
        hu.extend(_finite_vals(qwen_full["cnki_human"], metric))
        ai.extend(_finite_vals(qwen_full["helium_paper"], metric))
        if include_full_corpus_ai:
            for g in (
                "batch4_paper",
                "batch5_paper",
                "humanized_paper",
                "claude_std_paper",
                "claude_hum_paper",
            ):
                ai.extend(_finite_vals(qwen_full.get(g, []), metric))
        for r in c2_rows:
            if r["source"] == "v2_ai_paper":
                val = _c2_val(r)
                if val is not None:
                    ai.append(val)

    if domain == "general":
        ai.extend(_finite_vals(qwen_full["helium_essay"], metric))
        if include_full_corpus_ai:
            ai.extend(_finite_vals(qwen_full.get("humanized_essay", []), metric))
            ai.extend(_finite_vals(qwen_full.get("batch5_essay", []), metric))
        for r in c2_rows:
            src = r["source"]
            val = _c2_val(r)
            if val is None:
                continue
            if src == "v2_human_essay":
                hu.append(val)
            elif src == "v2_ai_essay":
                ai.append(val)

    return hu, ai


def _fit_knots_and_tail_scale(
    x_hu: np.ndarray, *, small_sample_stabilize: bool = True
) -> tuple[np.ndarray, float, bool]:
    raw_knots = np.quantile(x_hu, HUMAN_KNOT_PROBS, method="linear").astype(np.float64)
    n = int(x_hu.shape[0])
    stabilized = False

    if small_sample_stabilize and n < SMALL_SAMPLE_THRESHOLD and n >= 2:
        stabilized = True
        loc = float(np.mean(x_hu))
        scale = float(np.std(x_hu, ddof=1))
        df = n - 1
        knots = raw_knots.copy()
        for i, p in enumerate(HUMAN_KNOT_PROBS):
            tq = float(loc + student_t.ppf(p, df) * scale)
            if p >= 0.90:
                knots[i] = max(float(raw_knots[i]), tq)
            elif p <= 0.05:
                knots[i] = min(float(raw_knots[i]), tq)
        knots = np.maximum.accumulate(knots)
    else:
        knots = np.maximum.accumulate(raw_knots)

    q25_val = float(knots[3])  # p=0.25
    q75_val = float(np.quantile(x_hu, 0.75, method="linear"))
    q95_val = float(knots[9])  # p=0.95
    q999_val = float(knots[12])  # p=0.999
    tail_scale = max(0.5 * (q75_val - q25_val), q999_val - q95_val, 1e-6)
    return knots, float(tail_scale), stabilized


def _fit_span_calibration(
    span_bucket: dict[str, list[Any]], metric: str
) -> tuple[tuple[float, ...], float, int]:
    vals = [
        float(v)
        for v in span_bucket[metric]
        if v is not None and math.isfinite(float(v))
    ]
    if len(vals) < 50:
        raise ValueError(f"Expected >= 50 span samples for {metric}, got {len(vals)}")
    arr = np.asarray(vals, dtype=np.float64)
    knots, ts, _ = _fit_knots_and_tail_scale(arr, small_sample_stabilize=False)
    return tuple(round(float(v), 6) for v in knots), round(ts, 6), int(arr.shape[0])


def _fit_one(
    x_hu_list: list[float],
    x_ai_list: list[float],
    *,
    span_knots: Optional[tuple[float, ...]] = None,
    span_tail_scale: Optional[float] = None,
    n_span: int = 0,
    matched_full_hu: Optional[list[float]] = None,
    matched_full_ai: Optional[list[float]] = None,
) -> dict[str, Any]:
    if len(x_hu_list) < 10:
        raise ValueError(f"Expected >= 10 human samples, got {len(x_hu_list)}")
    x_hu = np.asarray(x_hu_list, dtype=np.float64)
    x_ai = np.asarray(x_ai_list, dtype=np.float64)
    y = np.concatenate(
        [np.zeros(x_hu.shape[0], dtype=np.int64), np.ones(x_ai.shape[0], dtype=np.int64)]
    )
    x = np.concatenate([x_hu, x_ai], axis=0)

    auroc = float(roc_auc_score(y, x))

    n_splits = min(5, int(np.min(np.bincount(y))))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_aurocs: list[float] = []
    for _tr, va in skf.split(x.reshape(-1, 1), y):
        fold_aurocs.append(float(roc_auc_score(y[va], x[va])))
    oof_auroc = float(np.mean(fold_aurocs))

    raw_knots, raw_ts, stabilized = _fit_knots_and_tail_scale(
        x_hu, small_sample_stabilize=True
    )
    knots = tuple(round(float(v), 6) for v in raw_knots)
    tail_scale = round(raw_ts, 6)

    q05 = float(knots[1])
    q50 = float(knots[4])
    q80 = float(knots[6])
    q95 = float(knots[9])
    q99 = float(knots[11])

    human_median = round(q50, 6)
    ai_median = round(float(np.median(x_ai)), 6)
    human_cutoff = round(q80, 6)
    ai_cutoff = round(q95, 6)
    strict_ai_cutoff = round(q99, 6)
    scale_human = round(q05, 6)
    scale_ai = round(
        max(float(np.quantile(x_ai, 0.95, method="linear")), q99 + 0.25 * tail_scale), 6
    )

    tpr_at_5pct_fpr = float(np.mean(x_ai >= q95))
    tpr_at_1pct_fpr = float(np.mean(x_ai >= q99))
    weak = bool(auroc < 0.60 or tpr_at_5pct_fpr < 0.05)

    # On the `paper` baseline, check matched full-doc separation (16 CNKI full
    # papers vs. 12 Std Helium full papers) so excerpt-length mismatch does not
    # falsely flag a strong full-doc metric as weak or display misleading stats.
    used_full_stats = False
    full_auroc_val: Optional[float] = None
    full_tpr5_val: Optional[float] = None
    if matched_full_hu and matched_full_ai:
        f_hu = np.asarray(matched_full_hu, dtype=np.float64)
        f_ai = np.asarray(matched_full_ai, dtype=np.float64)
        f_y = np.concatenate(
            [np.zeros(f_hu.shape[0], dtype=np.int64), np.ones(f_ai.shape[0], dtype=np.int64)]
        )
        f_x = np.concatenate([f_hu, f_ai], axis=0)
        full_auroc_val = float(roc_auc_score(f_y, f_x))
        full_tpr5_val = float(np.mean(f_ai >= q95))
        full_tpr1_val = float(np.mean(f_ai >= q99))
        if full_auroc_val >= 0.70 and full_tpr5_val >= 0.20:
            weak = False
        if full_auroc_val > auroc + 0.10:
            used_full_stats = True
            auroc = full_auroc_val
            f_splits = min(5, int(np.min(np.bincount(f_y))))
            f_skf = StratifiedKFold(n_splits=f_splits, shuffle=True, random_state=42)
            f_folds = [
                float(roc_auc_score(f_y[va], f_x[va]))
                for _tr, va in f_skf.split(f_x.reshape(-1, 1), f_y)
            ]
            oof_auroc = float(np.mean(f_folds))
            tpr_at_5pct_fpr = full_tpr5_val
            tpr_at_1pct_fpr = full_tpr1_val
            ai_median = round(float(np.median(f_ai)), 6)
            scale_ai = round(
                max(
                    float(np.quantile(f_ai, 0.95, method="linear")),
                    q99 + 0.25 * tail_scale,
                ),
                6,
            )

    return {
        "human_knots": knots,
        "tail_scale": tail_scale,
        "span_knots": span_knots,
        "span_tail_scale": span_tail_scale,
        "n_span": n_span,
        "stabilized": stabilized,
        "used_full_stats": used_full_stats,
        "full_auroc": round(full_auroc_val, 4) if full_auroc_val is not None else None,
        "full_tpr5": round(full_tpr5_val, 4) if full_tpr5_val is not None else None,
        "auroc": round(auroc, 4),
        "oof_auroc": round(oof_auroc, 4),
        "weak": weak,
        "direction": "higher_is_ai",
        "human_median": human_median,
        "ai_median": ai_median,
        "human_cutoff": human_cutoff,
        "ai_cutoff": ai_cutoff,
        "strict_ai_cutoff": strict_ai_cutoff,
        "scale_human": scale_human,
        "scale_ai": scale_ai,
        "tpr_at_5pct_fpr": round(tpr_at_5pct_fpr, 4),
        "tpr_at_1pct_fpr": round(tpr_at_1pct_fpr, 4),
        "n_human": int(x_hu.shape[0]),
        "n_ai": int(x_ai.shape[0]),
        "_raw_hu": x_hu,
        "_raw_ai": x_ai,
    }


def _with_delta_neg_fdg_norm(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        m = dict(r["metrics"])
        if m.get("delta_neg_fdg_norm") is None:
            inst = m.get("neg_fdg_norm")
            base = m.get("base_neg_fdg_norm")
            if inst is not None and base is not None:
                m["delta_neg_fdg_norm"] = float(inst) - float(base)
        out.append({**r, "metrics": m})
    return out


def _claude_paper_rows(claude20: dict[str, Any], humanized: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in claude20["papers"]:
        if bool(p.get("humanized", False)) != humanized:
            continue
        cr = p["qwen"]["contrast_raw"]
        br = p["qwen"]["base_raw"]
        metrics = {
            "delta_lrr": cr["delta_lrr"],
            "delta_log_rank": cr["delta_log_rank"],
            "delta_ll": cr["delta_ll"],
            "delta_neg_fdg_norm": cr["delta_neg_fdg_norm"],
            "neg_fdg_norm": cr["neg_fdg_norm"],
            "lrr": cr["lrr"],
            "log_rank": cr["log_rank"],
            "lastde": cr["lastde"],
            "base_lrr": br["lrr"],
            "base_log_rank": br["log_rank"],
            "base_lastde": br["lastde"],
            "base_neg_fdg_norm": br["neg_fdg_norm"],
        }
        rows.append({"id": p["id"], "genre": "paper", "metrics": metrics})
    return rows


def _merge_qwen_groups_full(
    earlier: dict[str, list[dict[str, Any]]],
    expanded: dict[str, list[dict[str, Any]]],
    batch4: dict[str, Any],
    claude20: dict[str, Any],
    batch5: Optional[dict[str, Any]] = None,
    *,
    compute_delta_fdg: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    merged: dict[str, list[dict[str, Any]]] = {}
    for g in ("cnki_human", "helium_paper", "helium_essay", "humanized_paper"):
        rows = list(earlier.get(g, [])) + list(expanded.get(g, []))
        merged[g] = _with_delta_neg_fdg_norm(rows) if compute_delta_fdg else rows
    hum_es = list(expanded.get("humanized_essay", []))
    merged["humanized_essay"] = _with_delta_neg_fdg_norm(hum_es) if compute_delta_fdg else hum_es
    b4_rows = list(batch4.get("docs", []))
    merged["batch4_paper"] = _with_delta_neg_fdg_norm(b4_rows) if compute_delta_fdg else b4_rows
    b5_docs = list(batch5.get("docs", [])) if batch5 else []
    b5_paper = [r for r in b5_docs if r.get("genre") == "paper"]
    b5_essay = [r for r in b5_docs if r.get("genre") == "essay"]
    merged["batch5_paper"] = _with_delta_neg_fdg_norm(b5_paper) if compute_delta_fdg else b5_paper
    merged["batch5_essay"] = _with_delta_neg_fdg_norm(b5_essay) if compute_delta_fdg else b5_essay
    merged["claude_std_paper"] = _claude_paper_rows(claude20, humanized=False)
    merged["claude_hum_paper"] = _claude_paper_rows(claude20, humanized=True)
    return merged


def _build_delta_neg_fdg_span_bucket(
    fdg_span_samples: dict[str, dict[str, list[Any]]],
    exp_span_samples: dict[str, dict[str, list[Any]]],
    doc_idx_offset: int,
) -> dict[str, list[Any]]:
    fc = fdg_span_samples["qwen3.5-4b-contrast"]
    fb = fdg_span_samples["qwen3.5-4b"]
    ec = exp_span_samples["qwen3.5-4b-contrast"]
    eb = exp_span_samples["qwen3.5-4b"]
    assert fc["doc_idx"] == fb["doc_idx"], "qfdg span doc_idx mismatch between contrast and base"
    assert fc["weights"] == fb["weights"], "qfdg span weights mismatch between contrast and base"
    assert ec["doc_idx"] == eb["doc_idx"], "qexp span doc_idx mismatch between contrast and base"
    assert ec["weights"] == eb["weights"], "qexp span weights mismatch between contrast and base"
    deltas_1 = [
        (float(ci) - float(bi)) if (ci is not None and bi is not None) else None
        for ci, bi in zip(fc["neg_fdg_norm"], fb["neg_fdg_norm"])
    ]
    deltas_2 = [
        (float(ci) - float(bi)) if (ci is not None and bi is not None) else None
        for ci, bi in zip(ec["neg_fdg_norm"], eb["neg_fdg_norm"])
    ]
    return {
        "doc_idx": list(fc["doc_idx"]) + [int(di) + doc_idx_offset for di in ec["doc_idx"]],
        "weights": list(fc["weights"]) + list(ec["weights"]),
        "delta_neg_fdg_norm": deltas_1 + deltas_2,
    }


def _all_full_ai_vals(group_dict: dict[str, list[dict[str, Any]]], key: str) -> list[float]:
    out: list[float] = []
    for g in (
        "helium_paper",
        "batch4_paper",
        "batch5_paper",
        "humanized_paper",
        "claude_std_paper",
        "claude_hum_paper",
    ):
        out.extend(_finite_vals(group_dict.get(g, []), key))
    return out


def _merge_span_buckets(
    earlier: dict[str, list[Any]],
    expanded: dict[str, list[Any]],
    metric: str,
    doc_idx_offset: int,
) -> dict[str, list[Any]]:
    return {
        "doc_idx": list(earlier["doc_idx"]) + [int(di) + doc_idx_offset for di in expanded["doc_idx"]],
        "weights": list(earlier["weights"]) + list(expanded["weights"]),
        metric: list(earlier[metric]) + list(expanded[metric]),
    }


def build_table() -> tuple[
    dict[str, dict[str, dict[str, dict[str, Any]]]],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    Optional[dict[str, Any]],
    dict[str, int],
    dict[str, float],
]:
    m_v2 = _load_json("muse_glimmer_v2_eval.json")
    q_v2 = _load_json("qwen35_4b_v2_eval.json")
    qpt = _load_json("qwen_prompt_template_eval.json")
    full = _load_json("full_doc_calibration_eval.json")
    qfdg = _load_json("qwen_fdg_full_doc_eval.json")
    qexp = _load_json("qwen_expanded_eval.json")
    q_b4 = _load_json("qwen_batch4_eval.json")
    q_b5 = _load_json_optional("qwen_batch5_eval.json")
    cl20 = _load_json("claude_sonnet55_20_eval.json")

    c2_rows = qpt["per_sample"]["C2_chat_genre"]
    b0_rows = qpt["per_sample"]["B0_base_raw"]
    b0_fdg_map: dict[str, float] = {}
    for r in b0_rows:
        fdg = r["metrics"].get("fast_detectgpt")
        if fdg is not None and math.isfinite(float(fdg)):
            b0_fdg_map[r["id"]] = float(fdg)

    qwen_full = _merge_qwen_groups_full(
        full["qwen"], qexp["qwen"], q_b4, cl20, q_b5, compute_delta_fdg=False
    )
    qwen_fdg_full = _merge_qwen_groups_full(
        qfdg["qwen"], qexp["qwen"], q_b4, cl20, q_b5, compute_delta_fdg=True
    )
    muse_full = full["muse"]
    span_samples = full["cnki_span_samples"]
    fdg_span_samples = qfdg["cnki_span_samples"]
    exp_span_samples = qexp["cnki_span_samples"]
    cnki_offset = len(full["qwen"]["cnki_human"])  # 16
    delta_fdg_spans = _build_delta_neg_fdg_span_bucket(
        fdg_span_samples, exp_span_samples, cnki_offset
    )

    v2_nscored_map: dict[str, int] = {
        r["meta"]["id"]: int(r["score"]["n_scored"])
        for r in q_v2["samples"]
        if r["score"].get("n_scored") is not None
    }
    # Verify B0_base_raw fast_detectgpt and v2 n_scored exist for every v2_* row in C2_chat_genre
    for r in c2_rows:
        if r["source"].startswith("v2_"):
            rid = r["id"]
            if rid not in b0_fdg_map:
                raise RuntimeError(f"B0_base_raw missing finite fast_detectgpt for {rid}")
            if rid not in v2_nscored_map or v2_nscored_map[rid] <= 0:
                raise RuntimeError(f"Missing valid n_scored in qwen35_4b_v2_eval.json for {rid}")

    table: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        "muse-glimmer": {},
        "qwen3.5-4b": {},
        "qwen3.5-4b-contrast": {},
    }

    for dom in BASELINES:
        table["muse-glimmer"][dom] = {}
        table["qwen3.5-4b"][dom] = {}
        table["qwen3.5-4b-contrast"][dom] = {}
        has_span = dom in ("paper", "general")
        is_paper = dom == "paper"

        # muse-glimmer: FROZEN unchanged corpus
        for m in SINGLE_METRICS:
            sk_m, sts_m, nsp_m = (
                _fit_span_calibration(span_samples["muse-glimmer"], m)
                if has_span
                else (None, None, 0)
            )
            hu, ai = _collect_single(
                m_v2, muse_full, dom, m, full_key_prefix="", v2_key_prefix=""
            )
            table["muse-glimmer"][dom][m] = _fit_one(
                hu,
                ai,
                span_knots=sk_m,
                span_tail_scale=sts_m,
                n_span=nsp_m,
                matched_full_hu=_finite_vals(muse_full["cnki_human"], m) if is_paper else None,
                matched_full_ai=_finite_vals(muse_full["helium_paper"], m) if is_paper else None,
            )

        # qwen3.5-4b single: ENTIRE corpus (56 CNKI vs 78 full AI + v2)
        for m in QWEN_SINGLE_METRICS:
            use_fdg = m == "neg_fdg_norm"
            src_full = qwen_fdg_full if use_fdg else qwen_full
            src_spans = fdg_span_samples if use_fdg else span_samples
            merged_spans = _merge_span_buckets(
                src_spans["qwen3.5-4b"],
                exp_span_samples["qwen3.5-4b"],
                m,
                cnki_offset,
            )
            sk_q, sts_q, nsp_q = (
                _fit_span_calibration(merged_spans, m)
                if has_span
                else (None, None, 0)
            )
            hu_q, ai_q = _collect_single(
                q_v2,
                src_full,
                dom,
                m,
                full_key_prefix="base_",
                v2_key_prefix="base_",
                include_full_corpus_ai=True,
            )
            table["qwen3.5-4b"][dom][m] = _fit_one(
                hu_q,
                ai_q,
                span_knots=sk_q,
                span_tail_scale=sts_q,
                n_span=nsp_q,
                matched_full_hu=_finite_vals(src_full["cnki_human"], "base_" + m) if is_paper else None,
                matched_full_ai=_all_full_ai_vals(src_full, "base_" + m) if is_paper else None,
            )

        # qwen3.5-4b-contrast: ENTIRE corpus (56 CNKI vs 78 full AI + v2)
        for m in CONTRAST_METRICS:
            use_fdg = m in ("neg_fdg_norm", "delta_neg_fdg_norm")
            src_full = qwen_fdg_full if use_fdg else qwen_full
            if m == "delta_neg_fdg_norm":
                merged_spans = delta_fdg_spans
            else:
                src_spans = fdg_span_samples if m == "neg_fdg_norm" else span_samples
                merged_spans = _merge_span_buckets(
                    src_spans["qwen3.5-4b-contrast"],
                    exp_span_samples["qwen3.5-4b-contrast"],
                    m,
                    cnki_offset,
                )
            sk_c, sts_c, nsp_c = (
                _fit_span_calibration(merged_spans, m)
                if has_span
                else (None, None, 0)
            )
            hu_c, ai_c = _collect_contrast(
                c2_rows,
                src_full,
                dom,
                m,
                v2_nscored_map=v2_nscored_map,
                b0_fdg_map=b0_fdg_map,
                include_full_corpus_ai=True,
            )
            table["qwen3.5-4b-contrast"][dom][m] = _fit_one(
                hu_c,
                ai_c,
                span_knots=sk_c,
                span_tail_scale=sts_c,
                n_span=nsp_c,
                matched_full_hu=_finite_vals(src_full["cnki_human"], m) if is_paper else None,
                matched_full_ai=_all_full_ai_vals(src_full, m) if is_paper else None,
            )

    return table, qpt, full, qfdg, qexp, q_b4, cl20, q_b5, v2_nscored_map, b0_fdg_map


def print_python_table(table: dict[str, dict[str, dict[str, dict[str, Any]]]]) -> None:
    print("CALIBRATION_TABLE: dict[str, dict[str, dict[str, MetricCalibration]]] = {")
    for model_id, dom_map in table.items():
        print(f'    "{model_id}": {{')
        for dom, m_map in dom_map.items():
            print(f'        "{dom}": {{')
            for m, p in m_map.items():
                knots_str = ", ".join(f"{v:.6f}" for v in p["human_knots"])
                print(f'            "{m}": MetricCalibration(')
                print(f"                human_knots=({knots_str}),")
                print(f"                tail_scale={p['tail_scale']:.6f},")
                print(
                    f"                auroc={p['auroc']:.4f}, oof_auroc={p['oof_auroc']:.4f}, "
                    f"weak={p['weak']}, direction=\"{p['direction']}\","
                )
                print(
                    f"                human_median={p['human_median']:.6f}, ai_median={p['ai_median']:.6f},"
                )
                print(
                    f"                human_cutoff={p['human_cutoff']:.6f}, ai_cutoff={p['ai_cutoff']:.6f}, "
                    f"strict_ai_cutoff={p['strict_ai_cutoff']:.6f},"
                )
                print(
                    f"                scale_human={p['scale_human']:.6f}, scale_ai={p['scale_ai']:.6f},"
                )
                print(
                    f"                tpr_at_5pct_fpr={p['tpr_at_5pct_fpr']:.4f}, "
                    f"tpr_at_1pct_fpr={p['tpr_at_1pct_fpr']:.4f}, "
                    f"n_human={p['n_human']}, n_ai={p['n_ai']},"
                )
                if p["span_knots"] is not None and p["span_tail_scale"] is not None:
                    sk_str = ", ".join(f"{v:.6f}" for v in p["span_knots"])
                    print(f"                span_knots=({sk_str}),")
                    print(f"                span_tail_scale={p['span_tail_scale']:.6f},")
                else:
                    print("                span_knots=None,")
                    print("                span_tail_scale=None,")
                print("            ),")
            print("        },")
        print("    },")
    print("}")


def _mean_cnki_high_risk_rate(
    span_bucket: dict[str, list[Any]],
    metric: str,
    knots: tuple[float, ...] | list[float],
    tail_scale: float,
    *,
    n_docs: int = 16,
    loo: bool = False,
) -> float:
    doc_idx = span_bucket["doc_idx"]
    weights = span_bucket["weights"]
    vals = span_bucket[metric]

    rates: list[float] = []
    for d in range(n_docs):
        if loo:
            train_vals = [
                float(v)
                for di, v in zip(doc_idx, vals)
                if di != d and v is not None and math.isfinite(float(v))
            ]
            k_arr, ts, _ = _fit_knots_and_tail_scale(
                np.asarray(train_vals, dtype=np.float64), small_sample_stabilize=False
            )
            use_k, use_ts = k_arr, ts
        else:
            use_k, use_ts = knots, tail_scale

        total_w = 0.0
        high_w = 0.0
        for di, w, v in zip(doc_idx, weights, vals):
            if di != d or v is None or not math.isfinite(float(v)):
                continue
            sc = fpr_score_from_percentile(
                compute_human_percentile(float(v), use_k, use_ts)
            )
            wf = float(w)
            total_w += wf
            if sc >= 0.65:
                high_w += wf
        if total_w > 0:
            rates.append(high_w / total_w)
    return float(np.mean(rates)) if rates else 0.0


def verify_table(
    table: dict[str, dict[str, dict[str, dict[str, Any]]]],
    qpt: dict[str, Any],
    full: dict[str, Any],
    qfdg: dict[str, Any],
    qexp: dict[str, Any],
    q_b4: dict[str, Any],
    cl20: dict[str, Any],
    q_b5: Optional[dict[str, Any]] = None,
) -> None:
    # 1. All 30 profiles summary
    total_profiles = sum(
        len(m_map) for dom_map in table.values() for m_map in dom_map.values()
    )
    print(f"=== Calibration Table Summary ({total_profiles} profiles) ===")
    print(
        f"{'Profile':42s} {'nH':>4s} {'nA':>4s} {'AUROC':>6s} {'OOF':>6s} "
        f"{'FPR@.40':>7s} {'FPR@.65':>7s} {'TPR@.65':>7s} {'TPR@.85':>7s} "
        f"{'Weak':>5s} {'Span':>5s} {'tStab':>5s} {'FullOvr':>7s}"
    )
    print("-" * 132)
    for model_id, dom_map in table.items():
        for dom, m_map in dom_map.items():
            for m, p in m_map.items():
                knots = p["human_knots"]
                assert all(
                    knots[i] <= knots[i + 1] for i in range(len(knots) - 1)
                ), f"Non-monotone knots for {model_id}/{dom}/{m}: {knots}"
                if p["span_knots"] is not None:
                    sk = p["span_knots"]
                    assert all(
                        sk[i] <= sk[i + 1] for i in range(len(sk) - 1)
                    ), f"Non-monotone span_knots for {model_id}/{dom}/{m}: {sk}"
                ts = p["tail_scale"]
                hu_sc = [
                    fpr_score_from_percentile(compute_human_percentile(float(v), knots, ts))
                    for v in p["_raw_hu"]
                ]
                ai_sc = [
                    fpr_score_from_percentile(compute_human_percentile(float(v), knots, ts))
                    for v in p["_raw_ai"]
                ]
                fpr40 = float(np.mean([s >= 0.40 for s in hu_sc]))
                fpr65 = float(np.mean([s >= 0.65 for s in hu_sc]))
                tpr65 = float(np.mean([s >= 0.65 for s in ai_sc]))
                tpr85 = float(np.mean([s >= 0.85 for s in ai_sc]))
                has_sk = f"{p['n_span']}" if p["span_knots"] is not None else "no"
                full_ovr = "yes" if p.get("used_full_stats") else "no"
                print(
                    f"{model_id + '/' + dom + '/' + m:42s} {p['n_human']:4d} {p['n_ai']:4d} "
                    f"{p['auroc']:6.4f} {p['oof_auroc']:6.4f} "
                    f"{fpr40:6.1%} {fpr65:6.1%} {tpr65:6.1%} {tpr85:6.1%} "
                    f"{str(p['weak']):>5s} {has_sk:>5s} {str(p['stabilized']):>5s} {full_ovr:>7s}"
                )

    # 2. Pure full-doc validation: Qwen (56 CNKI vs ALL full AI papers), Muse (16 CNKI vs 12 Std Helium)
    print("\n=== Pure Full-Doc Validation (paper baseline, 320+64) ===")
    qwen_merged = _merge_qwen_groups_full(
        full["qwen"], qexp["qwen"], q_b4, cl20, q_b5, compute_delta_fdg=False
    )
    qwen_fdg_merged = _merge_qwen_groups_full(
        qfdg["qwen"], qexp["qwen"], q_b4, cl20, q_b5, compute_delta_fdg=True
    )
    cnki_offset = len(full["qwen"]["cnki_human"])  # 16
    span_samples = full["cnki_span_samples"]
    fdg_span_samples = qfdg["cnki_span_samples"]
    exp_span_samples = qexp["cnki_span_samples"]
    delta_fdg_spans = _build_delta_neg_fdg_span_bucket(
        fdg_span_samples, exp_span_samples, cnki_offset
    )
    for model_id, metrics_list, full_group, key_prefix in (
        ("qwen3.5-4b-contrast", CONTRAST_METRICS, qwen_merged, ""),
        ("qwen3.5-4b", QWEN_SINGLE_METRICS, qwen_merged, "base_"),
        ("muse-glimmer", SINGLE_METRICS, full["muse"], ""),
    ):
        print(f"\n[{model_id} / paper]")
        for m in metrics_list:
            use_fdg = m in ("neg_fdg_norm", "delta_neg_fdg_norm")
            src_group = qwen_fdg_merged if use_fdg else full_group
            if model_id == "muse-glimmer":
                use_spans = span_samples[model_id]
            elif m == "delta_neg_fdg_norm":
                use_spans = delta_fdg_spans
            else:
                base_spans = fdg_span_samples[model_id] if m == "neg_fdg_norm" else span_samples[model_id]
                use_spans = _merge_span_buckets(
                    base_spans, exp_span_samples[model_id], m, cnki_offset
                )
            cnki_rows = src_group["cnki_human"]
            n_c = len(cnki_rows)
            p = table[model_id]["paper"][m]
            knots, ts = p["human_knots"], p["tail_scale"]
            cnki_vals = _finite_vals(cnki_rows, key_prefix + m)
            in_sc = [
                fpr_score_from_percentile(compute_human_percentile(v, knots, ts))
                for v in cnki_vals
            ]
            loo_sc: list[float] = []
            for i in range(len(cnki_vals)):
                tr = np.asarray([cnki_vals[j] for j in range(len(cnki_vals)) if j != i], dtype=np.float64)
                k_loo, ts_loo, _ = _fit_knots_and_tail_scale(tr, small_sample_stabilize=True)
                loo_sc.append(
                    fpr_score_from_percentile(compute_human_percentile(cnki_vals[i], k_loo, ts_loo))
                )
            hrr_in = _mean_cnki_high_risk_rate(
                use_spans, m, p["span_knots"], p["span_tail_scale"], n_docs=n_c, loo=False
            )
            hrr_loo = _mean_cnki_high_risk_rate(
                use_spans, m, p["span_knots"], p["span_tail_scale"], n_docs=n_c, loo=True
            )
            if model_id == "muse-glimmer":
                ai_vals = _finite_vals(src_group["helium_paper"], key_prefix + m)
            else:
                ai_vals = _all_full_ai_vals(src_group, key_prefix + m)
            ai_sc = [
                fpr_score_from_percentile(compute_human_percentile(v, knots, ts))
                for v in ai_vals
            ]
            y_full = np.asarray([0] * len(cnki_vals) + [1] * len(ai_vals), dtype=np.int64)
            x_full = np.asarray(cnki_vals + ai_vals, dtype=np.float64)
            auroc_full = float(roc_auc_score(y_full, x_full))
            q95_full = float(np.quantile(cnki_vals, 0.95, method="linear"))
            q99_full = float(np.quantile(cnki_vals, 0.99, method="linear"))
            tpr5_full = float(np.mean(np.asarray(ai_vals) >= q95_full))
            tpr1_full = float(np.mean(np.asarray(ai_vals) >= q99_full))
            print(
                f"  {m:19s} | Full({n_c} vs {len(ai_vals)}): AUROC={auroc_full:.4f} "
                f"TPR@5%={tpr5_full:.1%} TPR@1%={tpr1_full:.1%} | "
                f"LOO FPR@.65={sum(s>=0.65 for s in loo_sc)}/{n_c} "
                f"(@.85={sum(s>=0.85 for s in loo_sc)}/{n_c}) | "
                f"HRR in={hrr_in:.1%} loo={hrr_loo:.1%} | "
                f"AI@.65={sum(s>=0.65 for s in ai_sc)}/{len(ai_sc)} "
                f"(@.85={sum(s>=0.85 for s in ai_sc)}/{len(ai_sc)})"
            )

    # 3. General comparison for key contrast metrics
    print("\n=== Primary Contrast Metric Comparison (general baseline) ===")
    for m in ("delta_neg_fdg_norm", "neg_fdg_norm", "delta_lrr", "delta_log_rank"):
        p = table["qwen3.5-4b-contrast"]["general"][m]
        hrr_in = _mean_cnki_high_risk_rate(
            delta_fdg_spans if m == "delta_neg_fdg_norm" else _merge_span_buckets(
                (fdg_span_samples if m == "neg_fdg_norm" else span_samples)["qwen3.5-4b-contrast"],
                exp_span_samples["qwen3.5-4b-contrast"],
                m,
                cnki_offset,
            ),
            m,
            p["span_knots"],
            p["span_tail_scale"],
            n_docs=56,
            loo=False,
        )
        print(
            f"  {m:19s} | nH={p['n_human']:3d} nA={p['n_ai']:3d} | "
            f"AUROC={p['auroc']:.4f} OOF={p['oof_auroc']:.4f} | "
            f"TPR@5%={p['tpr_at_5pct_fpr']:.1%} TPR@1%={p['tpr_at_1pct_fpr']:.1%} | "
            f"CNKI HRR={hrr_in:.1%} | weak={p['weak']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--print-table", action="store_true", help="Print Python CALIBRATION_TABLE literal"
    )
    parser.add_argument(
        "--verify", action="store_true", help="Verify knots, LOO FPR, and full-doc metrics"
    )
    args = parser.parse_args()

    table, qpt, full, qfdg, qexp, q_b4, cl20, q_b5, _v2_nscored, _b0_fdg = build_table()
    if args.print_table:
        print_python_table(table)
    if args.verify or not args.print_table:
        verify_table(table, qpt, full, qfdg, qexp, q_b4, cl20, q_b5)


if __name__ == "__main__":
    main()
