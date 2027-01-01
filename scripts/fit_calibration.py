#!/usr/bin/env python3
"""Fit FPR-anchored document and span calibration profiles from generic JSONL inputs.

Input JSONL schemas:
  - Scored documents (`--input`, repeatable):
      {"label": 0, "genre": "paper", "metrics": {"delta_neg_fdg_norm": -0.12, ...}}
    Top-level metric fields are also accepted when `metrics` is omitted or lacks a key.
    `label` must be 0 (human) or 1 (AI).
    The `"general"` baseline includes all rows; any other baseline (e.g. `"paper"`,
    `"essay"`) selects rows whose `"genre"` matches that baseline name.

  - Optional span samples (`--spans`, repeatable):
      {"delta_neg_fdg_norm": -0.05, "weight": 1.0}
    or:
      {"metrics": {"delta_neg_fdg_norm": -0.05}, "weight": 1.0}
    Span quantiles use unweighted empirical CDF knots; optional `weight` is used
    for weighted span high-risk-rate diagnostics.

Small-sample tail safety:
  When `n_human < 50`, upper knots (`p >= 0.90`) are stabilized with
  `max(empirical_q, loc + t.ppf(p, df=n-1) * scale)` and lower knots (`p <= 0.05`)
  with `min(empirical_q, loc + t.ppf(p, df=n-1) * scale)`, enforcing monotonicity.
  When `n_human >= 50`, stabilization turns off automatically (`stabilized=False`).

Frozen model guard:
  `muse-glimmer` is frozen by default. Refitting, printing, or exporting profiles
  for `muse-glimmer` requires passing `--include-frozen`. Running `--verify`
  without `--input` performs read-only integrity checks over the full
  `CALIBRATION_TABLE` (including verifying all 6 frozen `muse-glimmer` profiles).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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

SMALL_SAMPLE_THRESHOLD = 50
FROZEN_MODELS: frozenset[str] = frozenset({"muse-glimmer"})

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

MODEL_DEFAULT_METRICS: dict[str, tuple[str, ...]] = {
    "muse-glimmer": SINGLE_METRICS,
    "qwen3.5-4b": QWEN_SINGLE_METRICS,
    "qwen3.5-4b-contrast": CONTRAST_METRICS,
}


def compute_human_percentile(
    value: float, knots: Sequence[float], tail_scale: float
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


def _to_finite_array(values: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(
        [float(v) for v in values if v is not None and math.isfinite(float(v))],
        dtype=np.float64,
    )
    return arr


def fit_human_knots(
    values: Sequence[float] | np.ndarray,
    *,
    small_sample_stabilize: bool = True,
) -> tuple[np.ndarray, float, bool]:
    """Fit monotone empirical human CDF knots and exponential tail scale.

    Returns `(knots, tail_scale, stabilized)`. When `small_sample_stabilize` is
    True and `2 <= n < SMALL_SAMPLE_THRESHOLD`, tail knots are conservatively
    widened using a Student-t reference distribution with `df = n - 1`.
    """
    x_hu = _to_finite_array(values)
    n = int(x_hu.shape[0])
    if n < 2:
        raise ValueError(f"Expected >= 2 finite human samples, got {n}")

    raw_knots = np.quantile(x_hu, HUMAN_KNOT_PROBS, method="linear").astype(np.float64)
    stabilized = False

    if small_sample_stabilize and n < SMALL_SAMPLE_THRESHOLD:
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


def fit_span_calibration(
    values: Sequence[float] | np.ndarray,
    *,
    min_samples: int = 50,
) -> tuple[tuple[float, ...], float, int]:
    """Fit unstabilized empirical CDF knots for span-level scoring."""
    arr = _to_finite_array(values)
    if arr.shape[0] < min_samples:
        raise ValueError(
            f"Expected >= {min_samples} finite span samples, got {arr.shape[0]}"
        )
    knots, ts, _ = fit_human_knots(arr, small_sample_stabilize=False)
    return tuple(round(float(v), 6) for v in knots), round(ts, 6), int(arr.shape[0])


def fit_profile(
    x_hu_list: Sequence[float] | np.ndarray,
    x_ai_list: Sequence[float] | np.ndarray,
    *,
    span_knots: Optional[tuple[float, ...]] = None,
    span_tail_scale: Optional[float] = None,
    n_span: int = 0,
    matched_full_hu: Optional[Sequence[float] | np.ndarray] = None,
    matched_full_ai: Optional[Sequence[float] | np.ndarray] = None,
    min_human: int = 10,
) -> dict[str, Any]:
    """Fit a single FPR-anchored calibration profile from human and AI scores."""
    x_hu = _to_finite_array(x_hu_list)
    x_ai = _to_finite_array(x_ai_list)
    if x_hu.shape[0] < min_human:
        raise ValueError(f"Expected >= {min_human} human samples, got {x_hu.shape[0]}")
    if x_ai.shape[0] < 1:
        raise ValueError("Expected >= 1 finite AI sample")

    y = np.concatenate(
        [np.zeros(x_hu.shape[0], dtype=np.int64), np.ones(x_ai.shape[0], dtype=np.int64)]
    )
    x = np.concatenate([x_hu, x_ai], axis=0)

    auroc = float(roc_auc_score(y, x))

    min_class = int(np.min(np.bincount(y)))
    if min_class >= 2:
        n_splits = min(5, min_class)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        fold_aurocs = [
            float(roc_auc_score(y[va], x[va]))
            for _tr, va in skf.split(x.reshape(-1, 1), y)
        ]
        oof_auroc = float(np.mean(fold_aurocs))
    else:
        oof_auroc = auroc

    raw_knots, raw_ts, stabilized = fit_human_knots(x_hu, small_sample_stabilize=True)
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

    # Optionally check length-matched full-document separation so excerpt-length
    # mismatch does not falsely flag a strong full-document metric as weak.
    used_full_stats = False
    full_auroc_val: Optional[float] = None
    full_tpr5_val: Optional[float] = None
    if matched_full_hu is not None and matched_full_ai is not None:
        f_hu = _to_finite_array(matched_full_hu)
        f_ai = _to_finite_array(matched_full_ai)
        if f_hu.shape[0] > 0 and f_ai.shape[0] > 0:
            f_y = np.concatenate(
                [
                    np.zeros(f_hu.shape[0], dtype=np.int64),
                    np.ones(f_ai.shape[0], dtype=np.int64),
                ]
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
                f_min_class = int(np.min(np.bincount(f_y)))
                if f_min_class >= 2:
                    f_splits = min(5, f_min_class)
                    f_skf = StratifiedKFold(
                        n_splits=f_splits, shuffle=True, random_state=42
                    )
                    f_folds = [
                        float(roc_auc_score(f_y[va], f_x[va]))
                        for _tr, va in f_skf.split(f_x.reshape(-1, 1), f_y)
                    ]
                    oof_auroc = float(np.mean(f_folds))
                else:
                    oof_auroc = full_auroc_val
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
        "n_span": int(n_span),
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
    }


def evaluate_profile_loo(
    x_hu_list: Sequence[float] | np.ndarray,
    x_ai_list: Sequence[float] | np.ndarray,
    *,
    small_sample_stabilize: bool = True,
) -> dict[str, Any]:
    """Evaluate leave-one-out human FPR and in-sample AI detection rates."""
    x_hu = _to_finite_array(x_hu_list)
    x_ai = _to_finite_array(x_ai_list)
    n_hu = int(x_hu.shape[0])
    n_ai = int(x_ai.shape[0])
    if n_hu < 3:
        raise ValueError(f"Expected >= 3 finite human samples for LOO, got {n_hu}")
    if n_ai < 1:
        raise ValueError("Expected >= 1 finite AI sample for LOO evaluation")

    knots, ts, stabilized = fit_human_knots(
        x_hu, small_sample_stabilize=small_sample_stabilize
    )
    in_hu_scores = [
        fpr_score_from_percentile(compute_human_percentile(float(v), knots, ts))
        for v in x_hu
    ]
    in_ai_scores = [
        fpr_score_from_percentile(compute_human_percentile(float(v), knots, ts))
        for v in x_ai
    ]

    loo_hu_scores: list[float] = []
    for i in range(n_hu):
        train_hu = np.delete(x_hu, i)
        k_loo, ts_loo, _ = fit_human_knots(
            train_hu, small_sample_stabilize=small_sample_stabilize
        )
        loo_hu_scores.append(
            fpr_score_from_percentile(
                compute_human_percentile(float(x_hu[i]), k_loo, ts_loo)
            )
        )

    y = np.concatenate(
        [np.zeros(n_hu, dtype=np.int64), np.ones(n_ai, dtype=np.int64)]
    )
    x = np.concatenate([x_hu, x_ai], axis=0)
    auroc = float(roc_auc_score(y, x))

    loo_fpr5_count = sum(1 for s in loo_hu_scores if s >= 0.65)
    loo_fpr1_count = sum(1 for s in loo_hu_scores if s >= 0.85)
    return {
        "n_human": n_hu,
        "n_ai": n_ai,
        "stabilized": stabilized,
        "auroc": round(auroc, 4),
        "in_sample_fpr_at_20pct": round(
            float(np.mean([s >= 0.40 for s in in_hu_scores])), 4
        ),
        "in_sample_fpr_at_5pct": round(
            float(np.mean([s >= 0.65 for s in in_hu_scores])), 4
        ),
        "in_sample_fpr_at_1pct": round(
            float(np.mean([s >= 0.85 for s in in_hu_scores])), 4
        ),
        "loo_fpr_at_5pct": round(loo_fpr5_count / n_hu, 4),
        "loo_fpr_at_1pct": round(loo_fpr1_count / n_hu, 4),
        "loo_fpr_at_5pct_count": loo_fpr5_count,
        "loo_fpr_at_1pct_count": loo_fpr1_count,
        "tpr_at_5pct_fpr": round(
            float(np.mean([s >= 0.65 for s in in_ai_scores])), 4
        ),
        "tpr_at_1pct_fpr": round(
            float(np.mean([s >= 0.85 for s in in_ai_scores])), 4
        ),
    }


def _extract_metric_value(row: dict[str, Any], metric: str) -> Optional[float]:
    metrics_dict = row.get("metrics")
    raw: Any = None
    if isinstance(metrics_dict, dict) and metric in metrics_dict:
        raw = metrics_dict[metric]
    elif metric in row:
        raw = row[metric]
    if raw is None or isinstance(raw, bool):
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


def load_scored_docs(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Load scored document records from one or more JSONL files."""
    rows: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Input JSONL not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise ValueError(f"{path}:{lineno}: expected JSON object")
                label = obj.get("label")
                if isinstance(label, bool) or label not in (0, 1):
                    raise ValueError(
                        f"{path}:{lineno}: expected label 0 or 1, got {label!r}"
                    )
                genre = obj.get("genre")
                if genre is not None and not isinstance(genre, str):
                    raise ValueError(
                        f"{path}:{lineno}: expected string genre, got {genre!r}"
                    )
                rows.append(obj)
    return rows


def load_span_samples(
    paths: Sequence[Path], metrics: Sequence[str]
) -> dict[str, tuple[list[float], list[float]]]:
    """Load optional span metric values and weights from JSONL files.

    Returns `{metric: (values, weights)}` for metrics that appear at least once.
    """
    buckets: dict[str, tuple[list[float], list[float]]] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Span JSONL not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise ValueError(f"{path}:{lineno}: expected JSON object")
                raw_w = obj.get("weight", 1.0)
                if raw_w is None or isinstance(raw_w, bool):
                    weight = 1.0
                else:
                    weight = float(raw_w)
                if not math.isfinite(weight) or weight <= 0.0:
                    raise ValueError(
                        f"{path}:{lineno}: expected positive finite weight, got {raw_w!r}"
                    )
                for m in metrics:
                    val = _extract_metric_value(obj, m)
                    if val is None:
                        continue
                    vals, weights = buckets.setdefault(m, ([], []))
                    vals.append(val)
                    weights.append(weight)
    return buckets


def _weighted_high_risk_rate(
    values: Sequence[float],
    weights: Sequence[float],
    knots: Sequence[float],
    tail_scale: float,
    *,
    threshold: float = 0.65,
) -> Optional[float]:
    total_w = 0.0
    high_w = 0.0
    for v, w in zip(values, weights):
        if not math.isfinite(v) or not math.isfinite(w) or w <= 0.0:
            continue
        sc = fpr_score_from_percentile(compute_human_percentile(v, knots, tail_scale))
        total_w += w
        if sc >= threshold:
            high_w += w
    if total_w <= 0.0:
        return None
    return float(high_w / total_w)


def _select_baseline_rows(
    rows: Sequence[dict[str, Any]], baseline: str
) -> list[dict[str, Any]]:
    if baseline == "general":
        return list(rows)
    return [r for r in rows if r.get("genre") == baseline]


def _parse_list_args(raw_values: Optional[Sequence[str]]) -> list[str]:
    if not raw_values:
        return []
    out: list[str] = []
    for item in raw_values:
        for part in item.split(","):
            name = part.strip()
            if name and name not in out:
                out.append(name)
    return out


def format_python_table(
    table: dict[str, dict[str, dict[str, dict[str, Any]]]]
) -> str:
    """Format fitted profiles as a Python `CALIBRATION_TABLE`-compatible literal."""
    lines: list[str] = [
        "CALIBRATION_TABLE: dict[str, dict[str, dict[str, MetricCalibration]]] = {"
    ]
    for model_id, dom_map in table.items():
        lines.append(f'    "{model_id}": {{')
        for dom, m_map in dom_map.items():
            lines.append(f'        "{dom}": {{')
            for m, p in m_map.items():
                knots_str = ", ".join(f"{v:.6f}" for v in p["human_knots"])
                lines.append(f'            "{m}": MetricCalibration(')
                lines.append(f"                human_knots=({knots_str}),")
                lines.append(f"                tail_scale={p['tail_scale']:.6f},")
                lines.append(
                    f"                auroc={p['auroc']:.4f}, oof_auroc={p['oof_auroc']:.4f}, "
                    f"weak={p['weak']}, direction=\"{p['direction']}\","
                )
                lines.append(
                    f"                human_median={p['human_median']:.6f}, "
                    f"ai_median={p['ai_median']:.6f},"
                )
                lines.append(
                    f"                human_cutoff={p['human_cutoff']:.6f}, "
                    f"ai_cutoff={p['ai_cutoff']:.6f}, "
                    f"strict_ai_cutoff={p['strict_ai_cutoff']:.6f},"
                )
                lines.append(
                    f"                scale_human={p['scale_human']:.6f}, "
                    f"scale_ai={p['scale_ai']:.6f},"
                )
                lines.append(
                    f"                tpr_at_5pct_fpr={p['tpr_at_5pct_fpr']:.4f}, "
                    f"tpr_at_1pct_fpr={p['tpr_at_1pct_fpr']:.4f}, "
                    f"n_human={p['n_human']}, n_ai={p['n_ai']},"
                )
                if p.get("span_knots") is not None and p.get("span_tail_scale") is not None:
                    sk_str = ", ".join(f"{v:.6f}" for v in p["span_knots"])
                    lines.append(f"                span_knots=({sk_str}),")
                    lines.append(
                        f"                span_tail_scale={p['span_tail_scale']:.6f},"
                    )
                else:
                    lines.append("                span_knots=None,")
                    lines.append("                span_tail_scale=None,")
                lines.append("            ),")
            lines.append("        },")
        lines.append("    },")
    lines.append("}")
    return "\n".join(lines)


def verify_existing_calibration_table() -> tuple[list[str], str]:
    """Validate integrity of `aigc_detect.analyzer.CALIBRATION_TABLE`."""
    from aigc_detect.analyzer import CALIBRATION_TABLE

    errors: list[str] = []
    lines: list[str] = []
    expected_knot_len = len(HUMAN_KNOT_PROBS)

    total_profiles = 0
    for model_id, expected_metrics in MODEL_DEFAULT_METRICS.items():
        if model_id not in CALIBRATION_TABLE:
            errors.append(f"Missing model entry in CALIBRATION_TABLE: {model_id}")
            continue
        for baseline in BASELINES:
            if baseline not in CALIBRATION_TABLE[model_id]:
                errors.append(f"Missing baseline {model_id}/{baseline}")
                continue
            for metric in expected_metrics:
                if metric not in CALIBRATION_TABLE[model_id][baseline]:
                    errors.append(f"Missing profile {model_id}/{baseline}/{metric}")

    # Ensure frozen model has all 6 expected profiles intact
    frozen_count = sum(
        len(CALIBRATION_TABLE.get("muse-glimmer", {}).get(b, {})) for b in BASELINES
    )
    if frozen_count != len(BASELINES) * len(SINGLE_METRICS):
        errors.append(
            f"Frozen muse-glimmer expected {len(BASELINES) * len(SINGLE_METRICS)} "
            f"profiles, found {frozen_count}"
        )

    lines.append(
        f"{'Profile':42s} {'nH':>4s} {'nA':>4s} {'AUROC':>6s} {'OOF':>6s} "
        f"{'TPR@5%':>7s} {'TPR@1%':>7s} {'Weak':>5s} {'Span':>4s} {'TS':>9s}"
    )
    lines.append("-" * 106)

    for model_id, dom_map in CALIBRATION_TABLE.items():
        for dom, m_map in dom_map.items():
            for metric, prof in m_map.items():
                total_profiles += 1
                label = f"{model_id}/{dom}/{metric}"
                knots = prof.human_knots
                if len(knots) != expected_knot_len:
                    errors.append(
                        f"{label}: expected {expected_knot_len} human_knots, got {len(knots)}"
                    )
                if not all(math.isfinite(float(v)) for v in knots):
                    errors.append(f"{label}: non-finite value in human_knots")
                elif not all(
                    knots[i] <= knots[i + 1] for i in range(len(knots) - 1)
                ):
                    errors.append(f"{label}: non-monotonic human_knots")

                ts = prof.tail_scale
                if not math.isfinite(float(ts)) or float(ts) <= 0.0:
                    errors.append(f"{label}: invalid tail_scale={ts!r}")

                if prof.span_knots is not None:
                    sk = prof.span_knots
                    if len(sk) != expected_knot_len:
                        errors.append(
                            f"{label}: expected {expected_knot_len} span_knots, got {len(sk)}"
                        )
                    if not all(math.isfinite(float(v)) for v in sk):
                        errors.append(f"{label}: non-finite value in span_knots")
                    elif not all(sk[i] <= sk[i + 1] for i in range(len(sk) - 1)):
                        errors.append(f"{label}: non-monotonic span_knots")
                    sts = prof.span_tail_scale
                    if sts is None or not math.isfinite(float(sts)) or float(sts) <= 0.0:
                        errors.append(f"{label}: invalid span_tail_scale={sts!r}")

                if prof.auroc is not None and (
                    not math.isfinite(float(prof.auroc))
                    or not (0.0 <= float(prof.auroc) <= 1.0)
                ):
                    errors.append(f"{label}: invalid auroc={prof.auroc!r}")

                if prof.tpr_at_5pct_fpr is not None and (
                    not math.isfinite(float(prof.tpr_at_5pct_fpr))
                    or not (0.0 <= float(prof.tpr_at_5pct_fpr) <= 1.0)
                ):
                    errors.append(
                        f"{label}: invalid tpr_at_5pct_fpr={prof.tpr_at_5pct_fpr!r}"
                    )

                has_span = "yes" if prof.span_knots is not None else "no"
                lines.append(
                    f"{label:42s} {prof.n_human:4d} {prof.n_ai:4d} "
                    f"{prof.auroc:6.4f} {prof.oof_auroc:6.4f} "
                    f"{prof.tpr_at_5pct_fpr:6.1%} {prof.tpr_at_1pct_fpr:6.1%} "
                    f"{str(prof.weak):>5s} {has_span:>4s} {prof.tail_scale:9.5f}"
                )

    status = "OK" if not errors else f"FAILED ({len(errors)} errors)"
    header = (
        f"=== CALIBRATION_TABLE Integrity Verification ({total_profiles} profiles): "
        f"{status} ==="
    )
    report = "\n".join([header, *lines])
    return errors, report


def _fit_from_inputs(
    model_id: str,
    baselines: Sequence[str],
    metrics: Sequence[str],
    rows: Sequence[dict[str, Any]],
    span_buckets: dict[str, tuple[list[float], list[float]]],
) -> tuple[
    dict[str, dict[str, dict[str, dict[str, Any]]]],
    dict[str, dict[str, dict[str, Any]]],
]:
    from aigc_detect.analyzer import CALIBRATION_TABLE

    fitted_table: dict[str, dict[str, dict[str, dict[str, Any]]]] = {model_id: {}}
    diagnostics: dict[str, dict[str, dict[str, Any]]] = {}

    span_cache: dict[str, tuple[tuple[float, ...], float, int]] = {}
    for m in metrics:
        if m in span_buckets:
            vals, _weights = span_buckets[m]
            span_cache[m] = fit_span_calibration(vals)

    for baseline in baselines:
        dom_rows = _select_baseline_rows(rows, baseline)
        fitted_table[model_id][baseline] = {}
        diagnostics[baseline] = {}

        for m in metrics:
            hu: list[float] = []
            ai: list[float] = []
            for r in dom_rows:
                val = _extract_metric_value(r, m)
                if val is None:
                    continue
                if r["label"] == 0:
                    hu.append(val)
                else:
                    ai.append(val)

            sk, sts, n_span = span_cache.get(m, (None, None, 0))
            try:
                profile = fit_profile(
                    hu,
                    ai,
                    span_knots=sk,
                    span_tail_scale=sts,
                    n_span=n_span,
                )
            except ValueError as exc:
                raise ValueError(
                    f"Failed fitting {model_id}/{baseline}/{m}: {exc}"
                ) from exc

            knots = profile["human_knots"]
            if not all(knots[i] <= knots[i + 1] for i in range(len(knots) - 1)):
                raise RuntimeError(
                    f"Non-monotonic human_knots for {model_id}/{baseline}/{m}"
                )
            if not math.isfinite(profile["tail_scale"]) or profile["tail_scale"] <= 0.0:
                raise RuntimeError(
                    f"Invalid tail_scale for {model_id}/{baseline}/{m}"
                )
            if sk is not None and not all(sk[i] <= sk[i + 1] for i in range(len(sk) - 1)):
                raise RuntimeError(
                    f"Non-monotonic span_knots for {model_id}/{baseline}/{m}"
                )

            loo = evaluate_profile_loo(hu, ai, small_sample_stabilize=True)
            diag: dict[str, Any] = dict(loo)
            if sk is not None and sts is not None and m in span_buckets:
                s_vals, s_weights = span_buckets[m]
                hrr = _weighted_high_risk_rate(s_vals, s_weights, sk, sts)
                if hrr is not None:
                    diag["span_high_risk_rate"] = round(hrr, 4)

            existing = (
                CALIBRATION_TABLE.get(model_id, {}).get(baseline, {}).get(m)
            )
            if existing is not None:
                diag["delta_vs_existing"] = {
                    "auroc": round(profile["auroc"] - float(existing.auroc), 4),
                    "tpr_at_5pct_fpr": round(
                        profile["tpr_at_5pct_fpr"] - float(existing.tpr_at_5pct_fpr), 4
                    ),
                    "tpr_at_1pct_fpr": round(
                        profile["tpr_at_1pct_fpr"] - float(existing.tpr_at_1pct_fpr), 4
                    ),
                }

            fitted_table[model_id][baseline][m] = profile
            diagnostics[baseline][m] = diag

    return fitted_table, diagnostics


def _format_fit_verification(
    model_id: str,
    table: dict[str, dict[str, dict[str, dict[str, Any]]]],
    diagnostics: dict[str, dict[str, dict[str, Any]]],
) -> str:
    lines: list[str] = [
        f"=== Fitted Calibration Verification ({model_id}) ===",
        (
            f"{'Profile':42s} {'nH':>4s} {'nA':>4s} {'AUROC':>6s} {'dAUC':>7s} "
            f"{'LOO5%':>6s} {'LOO1%':>6s} {'TPR5%':>6s} {'Weak':>5s} {'Span':>5s} {'tStab':>5s}"
        ),
        "-" * 112,
    ]
    for baseline, m_map in table[model_id].items():
        for m, p in m_map.items():
            d = diagnostics[baseline][m]
            delta = d.get("delta_vs_existing")
            d_auc = f"{delta['auroc']:+7.4f}" if delta is not None else "    n/a"
            span_str = str(p["n_span"]) if p["span_knots"] is not None else "no"
            lines.append(
                f"{model_id + '/' + baseline + '/' + m:42s} "
                f"{p['n_human']:4d} {p['n_ai']:4d} {p['auroc']:6.4f} {d_auc} "
                f"{d['loo_fpr_at_5pct']:5.1%} {d['loo_fpr_at_1pct']:5.1%} "
                f"{p['tpr_at_5pct_fpr']:5.1%} {str(p['weak']):>5s} "
                f"{span_str:>5s} {str(p['stabilized']):>5s}"
            )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fit or verify FPR-anchored calibration profiles using generic JSONL inputs."
        )
    )
    parser.add_argument(
        "--input",
        dest="inputs",
        action="append",
        default=[],
        metavar="PATH",
        help="Scored documents JSONL (repeatable).",
    )
    parser.add_argument(
        "--spans",
        dest="spans",
        action="append",
        default=[],
        metavar="PATH",
        help="Optional span samples JSONL (repeatable).",
    )
    parser.add_argument(
        "--model-id",
        default="qwen3.5-4b-contrast",
        help="Target model id (default: qwen3.5-4b-contrast).",
    )
    parser.add_argument(
        "--include-frozen",
        action="store_true",
        help="Allow operating on frozen model ids (muse-glimmer).",
    )
    parser.add_argument(
        "--baselines",
        action="append",
        default=None,
        help="Comma-separated or repeatable baseline names (default: general,paper).",
    )
    parser.add_argument(
        "--metrics",
        default=None,
        help="Optional comma-separated metric override.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help=(
            "Without --input, verify CALIBRATION_TABLE integrity. "
            "With --input, fit profiles and report LOO metrics and deltas."
        ),
    )
    parser.add_argument(
        "--print-table",
        action="store_true",
        help="Print Python dict literal for fitted profiles (requires --input).",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        metavar="PATH",
        help="Write fitted profiles and LOO diagnostics to JSON (requires --input).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    has_inputs = bool(args.inputs)
    if args.print_table and not has_inputs:
        print(
            "Error: --print-table requires at least one --input JSONL file.",
            file=sys.stderr,
        )
        return 2
    if args.output_json and not has_inputs:
        print(
            "Error: --output-json requires at least one --input JSONL file.",
            file=sys.stderr,
        )
        return 2

    # Read-only integrity verification of the installed CALIBRATION_TABLE.
    if not has_inputs:
        errors, report = verify_existing_calibration_table()
        print(report)
        if errors:
            print("\nVerification errors:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        return 0

    model_id = str(args.model_id)
    if model_id in FROZEN_MODELS and not args.include_frozen:
        print(
            f"Error: model '{model_id}' is frozen. Pass --include-frozen to modify or refit it.",
            file=sys.stderr,
        )
        return 2

    baselines = _parse_list_args(args.baselines) or list(BASELINES)
    if args.metrics is not None:
        metrics = _parse_list_args([args.metrics])
        if not metrics:
            print("Error: --metrics cannot be empty.", file=sys.stderr)
            return 2
    elif model_id in MODEL_DEFAULT_METRICS:
        metrics = list(MODEL_DEFAULT_METRICS[model_id])
    else:
        print(
            f"Error: unknown model-id '{model_id}'; pass --metrics explicitly.",
            file=sys.stderr,
        )
        return 2

    input_paths = [Path(p) for p in args.inputs]
    span_paths = [Path(p) for p in args.spans]

    rows = load_scored_docs(input_paths)
    span_buckets = load_span_samples(span_paths, metrics) if span_paths else {}
    table, diagnostics = _fit_from_inputs(model_id, baselines, metrics, rows, span_buckets)

    if args.print_table:
        print(format_python_table(table))

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_id": model_id,
            "baselines": baselines,
            "metrics": metrics,
            "profiles": table,
            "diagnostics": diagnostics,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.verify or (not args.print_table and not args.output_json):
        print(_format_fit_verification(model_id, table, diagnostics))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
