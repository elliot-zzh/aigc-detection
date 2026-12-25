import type { HeatmapSpan, MetricBaseline, MetricKey, SummaryStats } from "../types";
import {
  DEFAULT_BASELINES,
  evaluateMetricBaseline,
  formatHumanPercentile,
  formatInt,
  formatMetric,
  formatPct,
  getRiskColor,
  levelMeta,
  shortModelName,
} from "../heat";

interface SpanInspectorProps {
  activeSpan: HeatmapSpan | null;
  isPinnedActive: boolean;
  pinnedSpan: HeatmapSpan | null;
  totalProseSpans: number;
  highRiskCount: number;
  baselines?: SummaryStats["baselines"];
  primaryMetric?: string;
  modelName?: string;
  onUnpin: () => void;
}

function formatRefCutoff(value: number, signed = false): string {
  const s = value.toFixed(2);
  return signed && value > 0 ? `+${s}` : s;
}

function metricLabel(metricKey: string): string {
  switch (metricKey) {
    case "delta_neg_fdg_norm":
      return "Δ−FDG/√T (Instruct − Base)";
    case "delta_lrr":
      return "ΔLRR (Instruct − Base)";
    case "delta_log_rank":
      return "ΔLog-Rank (Instruct − Base)";
    case "delta_ll":
      return "ΔLL (Instruct − Base)";
    case "neg_fdg_norm":
      return "−FDG/√T (−Fast-DetectGPT / √T)";
    case "lastde":
      return "Lastde";
    case "log_rank":
      return "Log-Rank";
    case "lrr":
    default:
      return "LRR (Log-Likelihood to Log-Rank Ratio)";
  }
}

function excerpt(text: string, maxLen = 140): string {
  const collapsed = text.replace(/\s+/g, " ").trim();
  if (collapsed.length <= maxLen) return collapsed;
  return `${collapsed.slice(0, maxLen).trimEnd()}…`;
}

export function SpanInspector({
  activeSpan,
  isPinnedActive,
  pinnedSpan,
  totalProseSpans,
  highRiskCount,
  baselines,
  primaryMetric = "lrr",
  modelName,
  onUnpin,
}: SpanInspectorProps) {
  const activeBaselines: Partial<Record<MetricKey, MetricBaseline>> =
    baselines ?? DEFAULT_BASELINES;
  const lrrBaseline = activeBaselines.lrr ?? DEFAULT_BASELINES.lrr;
  const logRankBaseline = activeBaselines.log_rank ?? DEFAULT_BASELINES.log_rank;
  const lastdeBaseline = activeBaselines.lastde ?? DEFAULT_BASELINES.lastde;
  const hasContrast =
    Boolean(activeBaselines.delta_neg_fdg_norm) ||
    Boolean(activeBaselines.delta_lrr) ||
    Boolean(activeBaselines.delta_log_rank) ||
    Boolean(activeBaselines.delta_ll) ||
    activeSpan?.delta_neg_fdg_norm != null ||
    activeSpan?.delta_lrr != null;
  const displayModel = modelName ? shortModelName(modelName) : "Model";
  const primaryBaseline = activeBaselines[primaryMetric as MetricKey];
  return (
    <aside className="inspector card" aria-label="Span inspector">
      <div className="inspector__head">
        <h2 className="inspector__title">Span Inspector</h2>
        {activeSpan && (
          <div className="inspector__status">
            {isPinnedActive ? (
              <>
                <span className="pin-pill">Pinned</span>
                <button
                  type="button"
                  className="btn-link"
                  onClick={onUnpin}
                >
                  Unpin
                </button>
              </>
            ) : (
              <span className="hover-pill">Hovering</span>
            )}
          </div>
        )}
      </div>

      {!activeSpan ? (
        <div className="inspector__empty">
          <div className="inspector__empty-icon" aria-hidden="true">
            <svg
              width="24"
              height="24"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <circle cx="11" cy="11" r="8" />
              <line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
          </div>
          <p className="inspector__empty-text">
            Hover any sentence or minimap segment to inspect its detection
            scores. Click to pin it here.
          </p>
          <div className="inspector__overview mono">
            <div>
              <span>Prose spans</span>
              <strong>{totalProseSpans}</strong>
            </div>
            <div>
              <span>High risk ≥65%</span>
              <strong style={{ color: highRiskCount > 0 ? "#b83227" : "#1d7a56" }}>
                {highRiskCount}
              </strong>
            </div>
          </div>
        </div>
      ) : (
        <div className="inspector__body">
          {!isPinnedActive && pinnedSpan && (
            <div className="inspector__pinned-hint">
              Previewing #{activeSpan.index + 1} · Span #{pinnedSpan.index + 1}{" "}
              stays pinned
            </div>
          )}

          <div className="inspector__prob-block">
            <div className="inspector__prob-top">
              <div>
                <div className="inspector__label">AI Risk</div>
                <div
                  className="inspector__prob-val mono"
                  style={{ color: getRiskColor(activeSpan.ai_prob) }}
                >
                  {formatPct(activeSpan.ai_prob)}
                  {activeSpan.human_percentile != null && (
                    <span className="inspector__pct-sub">
                      {" "}
                      · Human {formatHumanPercentile(activeSpan.human_percentile)}
                    </span>
                  )}
                </div>
              </div>
              <span className={`badge ${levelMeta(activeSpan.level).className}`}>
                {levelMeta(activeSpan.level).label}
              </span>
            </div>
            <div className="meter-track meter-track--lg" aria-hidden="true">
              <div
                className="meter-fill"
                style={{
                  width:
                    activeSpan.ai_prob !== null
                      ? `${Math.round(Math.min(1, Math.max(0, activeSpan.ai_prob)) * 100)}%`
                      : "0%",
                  backgroundColor: getRiskColor(activeSpan.ai_prob),
                }}
              />
            </div>
          </div>

          <div className="inspector__table">
            <div className="inspector__table-head">
              <span>Metric</span>
              <span>Smoothed</span>
              <span>Raw</span>
            </div>

            {hasContrast && activeBaselines.delta_neg_fdg_norm && (
              <div className="inspector__table-row">
                <span className="inspector__metric-name">
                  Δ−FDG/√T {primaryMetric === "delta_neg_fdg_norm" && <em style={{ opacity: 0.7 }}>(primary)</em>}
                  <small>
                    Human ≤{formatRefCutoff(activeBaselines.delta_neg_fdg_norm.human_cutoff, true)} · AI ≥
                    {formatRefCutoff(activeBaselines.delta_neg_fdg_norm.ai_cutoff, true)}
                  </small>
                </span>
                <span
                  className="mono inspector__num"
                  style={{
                    color: evaluateMetricBaseline(
                      activeSpan.delta_neg_fdg_norm,
                      activeBaselines.delta_neg_fdg_norm,
                    ).color,
                  }}
                >
                  {formatMetric(activeSpan.delta_neg_fdg_norm, 3)}
                </span>
                <span className="mono inspector__num inspector__num--raw">
                  {formatMetric(activeSpan.delta_neg_fdg_norm_raw, 3)}
                </span>
              </div>
            )}

            {hasContrast && activeBaselines.delta_lrr && (
              <div className="inspector__table-row">
                <span className="inspector__metric-name">
                  ΔLRR {primaryMetric === "delta_lrr" && <em style={{ opacity: 0.7 }}>(primary)</em>}
                  <small>
                    Human ≤{formatRefCutoff(activeBaselines.delta_lrr.human_cutoff, true)} · AI ≥
                    {formatRefCutoff(activeBaselines.delta_lrr.ai_cutoff, true)}
                  </small>
                </span>
                <span
                  className="mono inspector__num"
                  style={{
                    color: evaluateMetricBaseline(
                      activeSpan.delta_lrr,
                      activeBaselines.delta_lrr,
                    ).color,
                  }}
                >
                  {formatMetric(activeSpan.delta_lrr, 3)}
                </span>
                <span className="mono inspector__num inspector__num--raw">
                  {formatMetric(activeSpan.delta_lrr_raw, 3)}
                </span>
              </div>
            )}

            {hasContrast && activeBaselines.delta_log_rank && (
              <div className="inspector__table-row">
                <span className="inspector__metric-name">
                  ΔLog-Rank {primaryMetric === "delta_log_rank" && <em style={{ opacity: 0.7 }}>(primary)</em>}
                  <small>
                    Human ≤{formatRefCutoff(activeBaselines.delta_log_rank.human_cutoff, true)} · AI ≥
                    {formatRefCutoff(activeBaselines.delta_log_rank.ai_cutoff, true)}
                  </small>
                </span>
                <span
                  className="mono inspector__num"
                  style={{
                    color: evaluateMetricBaseline(
                      activeSpan.delta_log_rank,
                      activeBaselines.delta_log_rank,
                    ).color,
                  }}
                >
                  {formatMetric(activeSpan.delta_log_rank, 3)}
                </span>
                <span className="mono inspector__num inspector__num--raw">
                  {formatMetric(activeSpan.delta_log_rank_raw, 3)}
                </span>
              </div>
            )}

            {hasContrast && activeBaselines.delta_ll && (
              <div className="inspector__table-row">
                <span className="inspector__metric-name">
                  ΔLL {primaryMetric === "delta_ll" && <em style={{ opacity: 0.7 }}>(primary)</em>}
                  <small>
                    Human ≤{formatRefCutoff(activeBaselines.delta_ll.human_cutoff, true)} · AI ≥
                    {formatRefCutoff(activeBaselines.delta_ll.ai_cutoff, true)}
                  </small>
                </span>
                <span
                  className="mono inspector__num"
                  style={{
                    color: evaluateMetricBaseline(
                      activeSpan.delta_ll,
                      activeBaselines.delta_ll,
                    ).color,
                  }}
                >
                  {formatMetric(activeSpan.delta_ll, 3)}
                </span>
                <span className="mono inspector__num inspector__num--raw">
                  {formatMetric(activeSpan.delta_ll_raw, 3)}
                </span>
              </div>
            )}

            {activeBaselines.neg_fdg_norm && (
              <div className="inspector__table-row">
                <span className="inspector__metric-name">
                  −FDG/√T {primaryMetric === "neg_fdg_norm" && <em style={{ opacity: 0.7 }}>(primary)</em>}
                  <small>
                    Human ≤{formatRefCutoff(activeBaselines.neg_fdg_norm.human_cutoff, true)} · AI ≥
                    {formatRefCutoff(activeBaselines.neg_fdg_norm.ai_cutoff, true)}
                  </small>
                </span>
                <span
                  className="mono inspector__num"
                  style={{
                    color: evaluateMetricBaseline(
                      activeSpan.neg_fdg_norm,
                      activeBaselines.neg_fdg_norm,
                    ).color,
                  }}
                >
                  {formatMetric(activeSpan.neg_fdg_norm, 3)}
                </span>
                <span className="mono inspector__num inspector__num--raw">
                  {formatMetric(activeSpan.neg_fdg_norm_raw, 3)}
                </span>
              </div>
            )}

            <div className="inspector__table-row">
              <span className="inspector__metric-name">
                LRR {primaryMetric === "lrr" && <em style={{ opacity: 0.7 }}>(primary)</em>}
                <small>
                  Human ≤{formatRefCutoff(lrrBaseline.human_cutoff)} · AI ≥
                  {formatRefCutoff(lrrBaseline.ai_cutoff)}
                </small>
              </span>
              <span
                className="mono inspector__num"
                style={{
                  color: evaluateMetricBaseline(
                    activeSpan.lrr,
                    lrrBaseline,
                  ).color,
                }}
              >
                {formatMetric(activeSpan.lrr, 3)}
              </span>
              <span className="mono inspector__num inspector__num--raw">
                {formatMetric(activeSpan.lrr_raw, 3)}
              </span>
            </div>

            <div className="inspector__table-row">
              <span className="inspector__metric-name">
                Log-Rank {primaryMetric === "log_rank" && <em style={{ opacity: 0.7 }}>(primary)</em>}
                <small>
                  Human ≤{formatRefCutoff(logRankBaseline.human_cutoff)} · AI ≥
                  {formatRefCutoff(logRankBaseline.ai_cutoff)}
                </small>
              </span>
              <span
                className="mono inspector__num"
                style={{
                  color: evaluateMetricBaseline(
                    activeSpan.log_rank,
                    logRankBaseline,
                  ).color,
                }}
              >
                {formatMetric(activeSpan.log_rank, 3)}
              </span>
              <span className="mono inspector__num inspector__num--raw">
                {formatMetric(activeSpan.log_rank_raw, 3)}
              </span>
            </div>

            <div className="inspector__table-row">
              <span className="inspector__metric-name">
                Lastde {primaryMetric === "lastde" && <em style={{ opacity: 0.7 }}>(primary)</em>}
                <small>
                  Human ≤{formatRefCutoff(lastdeBaseline.human_cutoff)} · AI ≥
                  {formatRefCutoff(lastdeBaseline.ai_cutoff)}
                </small>
              </span>
              <span
                className="mono inspector__num"
                style={{
                  color: evaluateMetricBaseline(
                    activeSpan.lastde,
                    lastdeBaseline,
                  ).color,
                }}
              >
                {formatMetric(activeSpan.lastde, 3)}
              </span>
              <span className="mono inspector__num inspector__num--raw">
                {formatMetric(activeSpan.lastde_raw, 3)}
              </span>
            </div>
          </div>

          <div className="inspector__meta-grid">
            <div className="inspector__meta-box">
              <span className="inspector__label">Tokens</span>
              <span className="mono inspector__meta-val">
                {formatInt(activeSpan.n_tokens)}
              </span>
            </div>
            <div className="inspector__meta-box">
              <span className="inspector__label">Char Range</span>
              <span className="mono inspector__meta-val">
                {formatInt(activeSpan.start)}–{formatInt(activeSpan.end)}
              </span>
            </div>
            <div className="inspector__meta-box">
              <span className="inspector__label">Span</span>
              <span className="mono inspector__meta-val">
                #{activeSpan.index + 1}
              </span>
            </div>
          </div>

          <div className="inspector__excerpt-wrap">
            <div className="inspector__label">Excerpt</div>
            <blockquote className="inspector__excerpt">
              {excerpt(activeSpan.text)}
            </blockquote>
          </div>
        </div>
      )}

      <p className="inspector__footnote">
        {displayModel} {metricLabel(primaryMetric)} drives FPR-calibrated AI risk
        scores (&lt;40% = &lt;p80 human, 40–65% = p80–p95, ≥65% = ≥p95 / ≤5% FPR);
        the remaining metrics are shown as supporting diagnostics.
        {primaryBaseline?.weak && (
          <>
            {" "}
            <strong>Note: low separation</strong> for this model/baseline/metric
            combination on benchmark data.
          </>
        )}
      </p>
    </aside>
  );
}
