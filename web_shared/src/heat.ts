import type {
  AnalyzeResponse,
  BaselineProfile,
  CalibrationProfile,
  HeatmapSpan,
  MetricBaseline,
  MetricChoice,
  MetricKey,
  SummaryStats,
} from "./types";

export const SINGLE_METRIC_KEYS: MetricKey[] = ["lrr", "log_rank", "lastde"];

export const CONTRAST_ONLY_METRIC_KEYS: MetricKey[] = [
  "delta_neg_fdg_norm",
  "neg_fdg_norm",
  "delta_lrr",
  "delta_log_rank",
  "delta_ll",
];

export function filterDisplayMetrics(
  metrics: MetricKey[] | undefined,
  hasContrast: boolean,
): MetricKey[] {
  if (hasContrast) {
    if (!metrics || metrics.length === 0) {
      return [...CONTRAST_ONLY_METRIC_KEYS];
    }
    const set = new Set(metrics);
    const filtered = CONTRAST_ONLY_METRIC_KEYS.filter((k) => set.has(k));
    return filtered.length > 0 ? filtered : [...CONTRAST_ONLY_METRIC_KEYS];
  }
  return metrics && metrics.length > 0 ? metrics : SINGLE_METRIC_KEYS;
}

const HUMAN_KNOT_PROBS: readonly number[] = [
  0.01, 0.05, 0.1, 0.25, 0.5, 0.65, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 0.999,
];
const FPR_SCORE_XP: readonly number[] = [0.0, 0.5, 0.8, 0.95, 0.99, 1.0];
const FPR_SCORE_FP: readonly number[] = [0.0, 0.2, 0.4, 0.65, 0.85, 1.0];

export const DEFAULT_BASELINES: Record<"lrr" | "log_rank" | "lastde", MetricBaseline> = {
  lrr: {
    direction: "higher_is_ai",
    human_median: 2.059146,
    ai_median: 2.156946,
    human_cutoff: 2.174352,
    ai_cutoff: 2.262397,
    strict_ai_cutoff: 2.344019,
    scale_human: 1.921185,
    scale_ai: 2.379117,
    auroc: 0.6964,
    oof_auroc: 0.6966,
    tpr_at_5pct_fpr: 0.1869,
    tpr_at_1pct_fpr: 0.0758,
    n_human: 106,
    n_ai: 198,
    weak: false,
  },
  log_rank: {
    direction: "higher_is_ai",
    human_median: -1.15112,
    ai_median: -1.018295,
    human_cutoff: -0.983534,
    ai_cutoff: -0.803858,
    strict_ai_cutoff: -0.589562,
    scale_human: -1.606273,
    scale_ai: -0.534869,
    auroc: 0.6837,
    oof_auroc: 0.6826,
    tpr_at_5pct_fpr: 0.1263,
    tpr_at_1pct_fpr: 0.0101,
    n_human: 106,
    n_ai: 198,
    weak: false,
  },
  lastde: {
    direction: "higher_is_ai",
    human_median: -3.966462,
    ai_median: -3.620019,
    human_cutoff: -3.703328,
    ai_cutoff: -3.343102,
    strict_ai_cutoff: -2.851292,
    scale_human: -4.663998,
    scale_ai: -2.722847,
    auroc: 0.7456,
    oof_auroc: 0.7377,
    tpr_at_5pct_fpr: 0.2576,
    tpr_at_1pct_fpr: 0.0354,
    n_human: 106,
    n_ai: 198,
    weak: false,
  },
};

export function computeHumanPercentile(
  value: number,
  cal: CalibrationProfile,
  useSpan = false,
): number {
  let v = value;
  const hasSpan =
    useSpan &&
    Array.isArray(cal.span_knots) &&
    cal.span_knots.length > 0 &&
    cal.span_tail_scale !== null &&
    cal.span_tail_scale !== undefined;
  let knots = hasSpan ? cal.span_knots! : cal.human_knots;
  const rawTs = hasSpan ? cal.span_tail_scale! : cal.tail_scale;
  if (cal.direction === "lower_is_ai") {
    v = -v;
    knots = [...knots].reverse().map((k) => -k);
  }
  const ts = Math.max(rawTs, 1e-9);
  if (v <= knots[0]) {
    return 0.01 * Math.exp(-(knots[0] - v) / ts);
  }
  const last = knots.length - 1;
  if (v >= knots[last]) {
    return 1 - 0.001 * Math.exp(-(v - knots[last]) / ts);
  }
  for (let i = 0; i < last; i += 1) {
    const lo = knots[i];
    const hi = knots[i + 1];
    if (v <= hi) {
      if (hi <= lo + 1e-12) {
        return HUMAN_KNOT_PROBS[i + 1];
      }
      const t = (v - lo) / (hi - lo);
      return HUMAN_KNOT_PROBS[i] + t * (HUMAN_KNOT_PROBS[i + 1] - HUMAN_KNOT_PROBS[i]);
    }
  }
  return HUMAN_KNOT_PROBS[last];
}

export function fprScoreFromPercentile(hp: number): number {
  const p = clamp01(hp);
  for (let i = 0; i < FPR_SCORE_XP.length - 1; i += 1) {
    const x0 = FPR_SCORE_XP[i];
    const x1 = FPR_SCORE_XP[i + 1];
    if (p <= x1) {
      const y0 = FPR_SCORE_FP[i];
      const y1 = FPR_SCORE_FP[i + 1];
      const t = (p - x0) / Math.max(x1 - x0, 1e-12);
      return y0 + t * (y1 - y0);
    }
  }
  return 1;
}

function levelFromProb(prob: number): HeatmapSpan["level"] {
  if (prob >= 0.65) return "high";
  if (prob >= 0.4) return "medium";
  return "low";
}

export function metricShortLabel(key: MetricKey | string): string {
  switch (key) {
    case "delta_neg_fdg_norm":
      return "Δ−FDG/√T";
    case "delta_lrr":
      return "ΔLRR";
    case "delta_log_rank":
      return "ΔLog-Rank";
    case "delta_ll":
      return "ΔLL";
    case "neg_fdg_norm":
      return "−FDG/√T";
    case "log_rank":
      return "Log-Rank";
    case "lastde":
      return "Lastde";
    case "lrr":
    default:
      return "LRR";
  }
}

/**
 * Recompute document and span probabilities client-side using cached
 * calibration_profiles so switching Baseline or Metric is instantaneous.
 * Formulas match aigc_detect/analyzer.py exactly.
 */
export function recomputeAnalysis(
  data: AnalyzeResponse,
  baseline: BaselineProfile,
  metricChoice: MetricChoice,
): AnalyzeResponse {
  const profiles = data.summary.calibration_profiles;
  if (!profiles || !profiles[baseline]) return data;

  const bMap = profiles[baseline];
  const candidateMetric: MetricKey =
    metricChoice === "auto"
      ? (data.summary.default_metric ?? data.summary.primary_metric ?? "lrr")
      : metricChoice;
  const resolvedMetric: MetricKey = bMap[candidateMetric]
    ? candidateMetric
    : (data.summary.default_metric ?? "lrr");
  const cal = bMap[resolvedMetric];
  if (!cal) return data;

  let totalW = 0;
  let highRiskW = 0;

  const nextSpans: HeatmapSpan[] = data.spans.map((sp) => {
    if (sp.is_break) return sp;
    const rawVal = sp[resolvedMetric];
    if (
      rawVal === null ||
      rawVal === undefined ||
      Number.isNaN(rawVal) ||
      cal.weak
    ) {
      return { ...sp, ai_prob: null, human_percentile: null, level: "neutral" };
    }
    const spanHp = computeHumanPercentile(rawVal, cal, true);
    const prob = fprScoreFromPercentile(spanHp);
    const level = levelFromProb(prob);
    const w = Math.max(sp.n_tokens, 1);
    totalW += w;
    if (prob >= 0.65) highRiskW += w;
    return { ...sp, ai_prob: prob, human_percentile: spanHp, level };
  });

  const globalVal = data.summary[resolvedMetric];
  let aiProb: number | null = null;
  let humanPct: number | null = null;
  let estFpr: number | null = null;
  let verdict: SummaryStats["verdict"] = "insufficient_text";
  if (globalVal !== null && globalVal !== undefined && !Number.isNaN(globalVal)) {
    humanPct = computeHumanPercentile(globalVal, cal, false);
    estFpr = 1 - humanPct;
    if (cal.weak) {
      aiProb = null;
      verdict = "low_separation";
    } else {
      aiProb = fprScoreFromPercentile(humanPct);
      verdict =
        aiProb >= 0.65
          ? "likely_ai"
          : aiProb < 0.4
            ? "likely_human"
            : "mixed_or_polished";
    }
  }

  const highRiskRate: number | null =
    totalW > 0 && !cal.weak ? highRiskW / totalW : null;

  const nextBaselines: Partial<Record<MetricKey, MetricBaseline>> = { ...bMap };

  return {
    ...data,
    summary: {
      ...data.summary,
      baseline,
      metric: resolvedMetric,
      primary_metric: resolvedMetric,
      ai_probability: aiProb,
      human_percentile: humanPct,
      estimated_fpr: estFpr,
      high_risk_rate: highRiskRate,
      verdict,
      baselines: nextBaselines,
    },
    spans: nextSpans,
  };
}

export interface MetricEvaluation {
  position: number | null;
  humanEndPct: number;
  aiStartPct: number;
  zone: "human" | "mixed" | "ai" | "neutral";
  label: "Human" | "Mixed" | "AI" | "—";
  color: string;
  badgeClass: string;
}

export function evaluateMetricBaseline(
  value: number | null | undefined,
  baseline: MetricBaseline,
): MetricEvaluation {
  const span = baseline.scale_ai - baseline.scale_human;
  const safeSpan = Math.abs(span) > 1e-9 ? span : 1;
  const humanEndPct =
    clamp01((baseline.human_cutoff - baseline.scale_human) / safeSpan) * 100;
  const aiStartPct =
    clamp01((baseline.ai_cutoff - baseline.scale_human) / safeSpan) * 100;

  if (value === null || value === undefined || Number.isNaN(value)) {
    return {
      position: null,
      humanEndPct,
      aiStartPct,
      zone: "neutral",
      label: "—",
      color: "#64748b",
      badgeClass: "badge--neutral",
    };
  }

  const position = Math.abs(span) > 1e-9
    ? clamp01((value - baseline.scale_human) / span)
    : 0.5;
  const zone: "human" | "mixed" | "ai" =
    baseline.direction === "lower_is_ai"
      ? value >= baseline.human_cutoff
        ? "human"
        : value <= baseline.ai_cutoff
          ? "ai"
          : "mixed"
      : value <= baseline.human_cutoff
        ? "human"
        : value >= baseline.ai_cutoff
          ? "ai"
          : "mixed";

  switch (zone) {
    case "human":
      return {
        position,
        humanEndPct,
        aiStartPct,
        zone,
        label: "Human",
        color: "#0f6d4c",
        badgeClass: "badge--human",
      };
    case "ai":
      return {
        position,
        humanEndPct,
        aiStartPct,
        zone,
        label: "AI",
        color: "#b42318",
        badgeClass: "badge--ai",
      };
    case "mixed":
    default:
      return {
        position,
        humanEndPct,
        aiStartPct,
        zone,
        label: "Mixed",
        color: "#9a5204",
        badgeClass: "badge--mixed",
      };
  }
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function clamp01(value: number): number {
  if (value <= 0) return 0;
  if (value >= 1) return 1;
  return value;
}

/**
 * High-contrast, clinical prose highlight ramp on pure white canvas.
 * - < 0.40: transparent (clean reading)
 * - 0.40..0.65: crisp amber tint
 * - >= 0.65: crimson-coral tint
 */
export function getCanvasBgColor(prob: number | null): string {
  if (prob === null || Number.isNaN(prob)) return "transparent";
  const p = clamp01(prob);
  if (p < 0.4) {
    return "transparent";
  }
  if (p < 0.65) {
    const t = (p - 0.4) / 0.25;
    const r = Math.round(lerp(253, 245, t));
    const g = Math.round(lerp(230, 178, t));
    const b = Math.round(lerp(138, 66, t));
    const a = lerp(0.32, 0.42, t);
    return `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
  }
  const t = (p - 0.65) / 0.35;
  const r = Math.round(lerp(252, 225, t));
  const g = Math.round(lerp(165, 76, t));
  const b = Math.round(lerp(165, 68, t));
  const a = lerp(0.34, 0.44, t);
  return `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
}

/**
 * Crisp minimap fill colors matching the cool-neutral forensic palette.
 */
export function getMinimapColor(prob: number | null): string {
  if (prob === null || Number.isNaN(prob)) return "#cbd5e1";
  const p = clamp01(prob);
  if (p < 0.4) {
    const t = p / 0.4;
    const r = Math.round(lerp(167, 209, t));
    const g = Math.round(lerp(226, 236, t));
    const b = Math.round(lerp(202, 219, t));
    return `rgb(${r}, ${g}, ${b})`;
  }
  if (p < 0.65) {
    const t = (p - 0.4) / 0.25;
    const r = Math.round(lerp(245, 217, t));
    const g = Math.round(lerp(196, 132, t));
    const b = Math.round(lerp(82, 34, t));
    return `rgb(${r}, ${g}, ${b})`;
  }
  const t = (p - 0.65) / 0.35;
  const r = Math.round(lerp(224, 180, t));
  const g = Math.round(lerp(92, 35, t));
  const b = Math.round(lerp(82, 24, t));
  return `rgb(${r}, ${g}, ${b})`;
}

export function getRiskColor(prob: number | null): string {
  if (prob === null || Number.isNaN(prob)) return "#64748b";
  if (prob >= 0.65) return "#b42318";
  if (prob >= 0.4) return "#9a5204";
  return "#0f6d4c";
}

export function formatPct(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${Math.round(clamp01(value) * 100)}%`;
}

export function formatHumanPercentile(hp: number | null | undefined): string {
  if (hp === null || hp === undefined || Number.isNaN(hp)) return "—";
  return `p${(clamp01(hp) * 100).toFixed(1)}`;
}

export function formatFpr(fpr: number | null | undefined): string {
  if (fpr === null || fpr === undefined || Number.isNaN(fpr)) return "—";
  const pct = clamp01(fpr) * 100;
  if (pct < 0.1) return "<0.1%";
  if (pct < 10) return `${pct.toFixed(1)}%`;
  return `${Math.round(pct)}%`;
}

export function formatMetric(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value.toFixed(digits);
}

export function formatInt(value: number, locale: string = "en-US"): string {
  return value.toLocaleString(locale);
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function verdictMeta(verdict: SummaryStats["verdict"]): {
  label: string;
  className: string;
} {
  switch (verdict) {
    case "likely_human":
      return { label: "Likely Human", className: "badge--human" };
    case "mixed_or_polished":
      return { label: "Mixed / Polished", className: "badge--mixed" };
    case "likely_ai":
      return { label: "Likely AI", className: "badge--ai" };
    case "low_separation":
      return { label: "Low Separation", className: "badge--neutral" };
    case "insufficient_text":
    default:
      return { label: "Insufficient Text", className: "badge--neutral" };
  }
}

export function levelMeta(level: HeatmapSpan["level"]): {
  label: string;
  className: string;
} {
  switch (level) {
    case "low":
      return { label: "Low Risk", className: "badge--human" };
    case "medium":
      return { label: "Borderline", className: "badge--mixed" };
    case "high":
      return { label: "High Risk", className: "badge--ai" };
    case "neutral":
    default:
      return { label: "Neutral", className: "badge--neutral" };
  }
}

export function shortModelName(model: string): string {
  const parts = model.split("/");
  return parts[parts.length - 1] || model;
}
