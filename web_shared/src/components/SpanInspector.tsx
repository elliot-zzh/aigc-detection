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
import { EN_MESSAGES, type DetectorMessages, type Locale } from "../i18n";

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
  messages?: DetectorMessages;
  locale?: Locale;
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
  messages = EN_MESSAGES,
  locale = "en",
}: SpanInspectorProps) {
  const ins = messages.inspector;
  const intlLocale = locale === "zh" ? "zh-CN" : "en-US";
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
    <aside className="inspector" aria-label={ins.sectionLabel}>
      <div className="inspector__head">
        <h2 className="inspector__title">{ins.title}</h2>
        {activeSpan && (
          <div className="inspector__status">
            {isPinnedActive ? (
              <>
                <span className="pin-tag">
                  {ins.pinnedTag(activeSpan.index + 1)}
                </span>
                <button type="button" className="btn-link" onClick={onUnpin}>
                  {ins.clearPin}
                </button>
              </>
            ) : (
              <span className="hover-tag">
                {ins.hoverTag(activeSpan.index + 1)}
              </span>
            )}
          </div>
        )}
      </div>

      {!activeSpan ? (
        <div className="inspector__empty">
          <p className="inspector__empty-text">{ins.emptyHint}</p>
          <div className="inspector__kv-grid">
            <div className="inspector__kv">
              <span>{ins.proseSpans}</span>
              <strong className="mono">{totalProseSpans}</strong>
            </div>
            <div className="inspector__kv">
              <span>{ins.highRiskCount}</span>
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
              {ins.previewingHint(activeSpan.index + 1, pinnedSpan.index + 1)}
            </div>
          )}

          <div className="inspector__prob-block">
            <div className="inspector__prob-top">
              <div>
                <div className="inspector__label">{ins.spanAiRisk}</div>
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
                {messages.level[activeSpan.level]}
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
                <span>{ins.signalHeader}</span>
                <span>{ins.smoothedHeader}</span>
                <span>{ins.rawHeader}</span>
              </div>
              <div className="inspector__table-row">
                <span className="inspector__metric-name">
                  {ins.tokenHeadProb}
                  {ins.tokenHeadSubtitle && <small>{ins.tokenHeadSubtitle}</small>}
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
                <span>{ins.metricHeader}</span>
                <span>{ins.smoothShortHeader}</span>
                <span>{ins.rawHeader}</span>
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
              <span className="inspector__label">{ins.tokensLabel}</span>
              <span className="mono inspector__meta-val">
                {formatInt(activeSpan.n_tokens, intlLocale)}
              </span>
            </div>
            <div className="inspector__meta-box">
              <span className="inspector__label">{ins.rangeLabel}</span>
              <span className="mono inspector__meta-val">
                {formatInt(activeSpan.start, intlLocale)}–
                {formatInt(activeSpan.end, intlLocale)}
              </span>
            </div>
            <div className="inspector__meta-box">
              <span className="inspector__label">{ins.spanLabel}</span>
              <span className="mono inspector__meta-val">
                #{activeSpan.index + 1}
              </span>
            </div>
          </div>

          <div className="inspector__excerpt-wrap">
            <div className="inspector__label">{ins.excerptLabel}</div>
            <blockquote className="inspector__excerpt">
              {excerpt(activeSpan.text)}
            </blockquote>
          </div>
        </div>
      )}

      {!isWebGPU && (
        <p className="inspector__footnote">
          {ins.serverFootnote(displayModel, metricLabel(primaryMetric))}
          {primaryBaseline?.weak && (
            <>
              {" "}
              <strong>{ins.lowSeparationBold}</strong>
              {ins.lowSeparationTail}
            </>
          )}
        </p>
      )}
    </aside>
  );
}
