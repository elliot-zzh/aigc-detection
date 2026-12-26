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
  isWebGPU?: boolean;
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
      return "−FDG/√T";
    case "lastde":
      return "Lastde";
    case "log_rank":
      return "Log-Rank";
    case "lrr":
    default:
      return "LRR";
  }
}

function excerpt(text: string, maxLen = 160): string {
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
  isWebGPU = false,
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
    <aside className="inspector" aria-label="Span inspector">
      <div className="inspector__head">
        <h2 className="inspector__title">Inspector</h2>
        {activeSpan && (
          <div className="inspector__status">
            {isPinnedActive ? (
              <>
                <span className="pin-tag">Pinned #{activeSpan.index + 1}</span>
                <button type="button" className="btn-link" onClick={onUnpin}>
                  Clear
                </button>
              </>
            ) : (
              <span className="hover-tag">Hover #{activeSpan.index + 1}</span>
            )}
          </div>
        )}
      </div>

      {!activeSpan ? (
        <div className="inspector__empty">
          <p className="inspector__empty-text">
            Hover a sentence or minimap block to inspect scores. Click to pin.
          </p>
          <div className="inspector__kv-grid">
            <div className="inspector__kv">
              <span>Prose Spans</span>
              <strong className="mono">{totalProseSpans}</strong>
            </div>
            <div className="inspector__kv">
              <span>High Risk ≥65%</span>
              <strong
                className="mono"
                style={{ color: highRiskCount > 0 ? "#b42318" : "#0f6d4c" }}
              >
                {highRiskCount}
              </strong>
            </div>
          </div>
        </div>
      ) : (
        <div className="inspector__body">
          {!isPinnedActive && pinnedSpan && (
            <div className="inspector__pinned-hint mono">
              Previewing #{activeSpan.index + 1} (pinned #{pinnedSpan.index + 1})
            </div>
          )}

          <div className="inspector__prob-block">
            <div className="inspector__prob-top">
              <div>
                <div className="inspector__label">Span AI Risk</div>
                <div
                  className="inspector__prob-val mono"
                  style={{ color: getRiskColor(activeSpan.ai_prob) }}
                >
                  {formatPct(activeSpan.ai_prob)}
                  {activeSpan.human_percentile != null && (
                    <span className="inspector__pct-sub">
                      {" "}
                      ({formatHumanPercentile(activeSpan.human_percentile)})
                    </span>
                  )}
                </div>
              </div>
              <span className={`badge ${levelMeta(activeSpan.level).className}`}>
                {levelMeta(activeSpan.level).label}
              </span>
            </div>
            <div className="meter-track" aria-hidden="true">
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

          {isWebGPU ? (
            <div className="inspector__table">
              <div className="inspector__table-head">
                <span>Signal</span>
                <span>Smoothed</span>
                <span>Raw</span>
              </div>
              <div className="inspector__table-row">
                <span className="inspector__metric-name">
                  Token Head Prob
                  <small>Direct ONNX token_logits sigmoid</small>
                </span>
                <span
                  className="mono inspector__num"
                  style={{ color: getRiskColor(activeSpan.token_prob ?? activeSpan.ai_prob) }}
                >
                  {formatMetric(activeSpan.token_prob ?? activeSpan.ai_prob, 3)}
                </span>
                <span className="mono inspector__num inspector__num--raw">
                  {formatMetric(activeSpan.token_prob_raw ?? activeSpan.ai_prob, 3)}
                </span>
              </div>
            </div>
          ) : (
            <div className="inspector__table">
              <div className="inspector__table-head">
                <span>Metric</span>
                <span>Smooth</span>
                <span>Raw</span>
              </div>

              {hasContrast && activeBaselines.delta_neg_fdg_norm && (
                <div className="inspector__table-row">
                  <span className="inspector__metric-name">
                    Δ−FDG/√T {primaryMetric === "delta_neg_fdg_norm" && <em>*</em>}
                    <small>
                      H ≤{formatRefCutoff(activeBaselines.delta_neg_fdg_norm.human_cutoff, true)} · AI ≥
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

              {activeBaselines.neg_fdg_norm && (
                <div className="inspector__table-row">
                  <span className="inspector__metric-name">
                    −FDG/√T {primaryMetric === "neg_fdg_norm" && <em>*</em>}
                    <small>
                      H ≤{formatRefCutoff(activeBaselines.neg_fdg_norm.human_cutoff, true)} · AI ≥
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

              {hasContrast && activeBaselines.delta_lrr && (
                <div className="inspector__table-row">
                  <span className="inspector__metric-name">
                    ΔLRR {primaryMetric === "delta_lrr" && <em>*</em>}
                    <small>
                      H ≤{formatRefCutoff(activeBaselines.delta_lrr.human_cutoff, true)} · AI ≥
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
                    ΔLog-Rank {primaryMetric === "delta_log_rank" && <em>*</em>}
                    <small>
                      H ≤{formatRefCutoff(activeBaselines.delta_log_rank.human_cutoff, true)} · AI ≥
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
                    ΔLL {primaryMetric === "delta_ll" && <em>*</em>}
                    <small>
                      H ≤{formatRefCutoff(activeBaselines.delta_ll.human_cutoff, true)} · AI ≥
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

              {!hasContrast && (
                <>
                  <div className="inspector__table-row">
                    <span className="inspector__metric-name">
                      LRR {primaryMetric === "lrr" && <em>*</em>}
                      <small>
                        H ≤{formatRefCutoff(lrrBaseline.human_cutoff)} · AI ≥
                        {formatRefCutoff(lrrBaseline.ai_cutoff)}
                      </small>
                    </span>
                    <span
                      className="mono inspector__num"
                      style={{
                        color: evaluateMetricBaseline(activeSpan.lrr, lrrBaseline).color,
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
                      Log-Rank {primaryMetric === "log_rank" && <em>*</em>}
                      <small>
                        H ≤{formatRefCutoff(logRankBaseline.human_cutoff)} · AI ≥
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
                      Lastde {primaryMetric === "lastde" && <em>*</em>}
                      <small>
                        H ≤{formatRefCutoff(lastdeBaseline.human_cutoff)} · AI ≥
                        {formatRefCutoff(lastdeBaseline.ai_cutoff)}
                      </small>
                    </span>
                    <span
                      className="mono inspector__num"
                      style={{
                        color: evaluateMetricBaseline(activeSpan.lastde, lastdeBaseline)
                          .color,
                      }}
                    >
                      {formatMetric(activeSpan.lastde, 3)}
                    </span>
                    <span className="mono inspector__num inspector__num--raw">
                      {formatMetric(activeSpan.lastde_raw, 3)}
                    </span>
                  </div>
                </>
              )}
            </div>
          )}

          <div className="inspector__meta-grid">
            <div className="inspector__meta-box">
              <span className="inspector__label">Tokens</span>
              <span className="mono inspector__meta-val">
                {formatInt(activeSpan.n_tokens)}
              </span>
            </div>
            <div className="inspector__meta-box">
              <span className="inspector__label">Range</span>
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
        {isWebGPU
          ? `${displayModel} runs entirely in-browser via ONNX Runtime Web. Dual outputs expose document probability and sentence-aggregated token probabilities.`
          : `${displayModel} ${metricLabel(primaryMetric)} drives FPR-calibrated risk (<40% = <p80, 40–65% = p80–p95, ≥65% = ≤5% FPR). Asterisk (*) marks active primary metric.`}
        {primaryBaseline?.weak && (
          <>
            {" "}
            <strong>Low separation</strong> on benchmark data.
          </>
        )}
      </p>
    </aside>
  );
}
