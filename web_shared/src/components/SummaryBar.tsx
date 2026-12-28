import type {
  AnalyzeResponse,
  BaselineProfile,
  MetricBaseline,
  MetricChoice,
  MetricKey,
} from "../types";
import {
  DEFAULT_BASELINES,
  evaluateMetricBaseline,
  filterDisplayMetrics,
  formatFpr,
  formatHumanPercentile,
  formatInt,
  formatMetric,
  formatPct,
  getRiskColor,
  metricShortLabel,
  shortModelName,
  verdictMeta,
} from "../heat";
import { EN_MESSAGES, type DetectorMessages, type Locale } from "../i18n";

function formatCutoff(value: number, signed = false): string {
  const s = value.toFixed(2);
  return signed && value > 0 ? `+${s}` : s;
}

function BaselineGaugeRow({
  name,
  value,
  baseline,
  signed,
  messages,
}: {
  name: string;
  value: number | null;
  baseline: MetricBaseline;
  signed?: boolean;
  messages: DetectorMessages;
}) {
  const s = messages.summary;
  const ev = evaluateMetricBaseline(value, baseline);
  const humanOp = baseline.direction === "lower_is_ai" ? "≥" : "≤";
  const aiOp = baseline.direction === "lower_is_ai" ? "≤" : "≥";
  const strictLine =
    baseline.strict_ai_cutoff !== undefined
      ? `\n${s.strictLine(aiOp, formatCutoff(baseline.strict_ai_cutoff, signed))}`
      : "";
  const benchLine =
    baseline.auroc !== undefined
      ? `\nAUROC: ${baseline.auroc.toFixed(3)}${baseline.tpr_at_5pct_fpr !== undefined ? ` | TPR@5%: ${Math.round(baseline.tpr_at_5pct_fpr * 100)}%` : ""}${baseline.tpr_at_1pct_fpr !== undefined ? ` | TPR@1%: ${Math.round(baseline.tpr_at_1pct_fpr * 100)}%` : ""}${baseline.weak ? s.lowSepInline : ""}`
      : "";
  const tooltip = `${name} (${baseline.direction === "lower_is_ai" ? s.lowerIsAi : s.higherIsAi})\n${s.medianLine(formatCutoff(baseline.human_median, signed), formatCutoff(baseline.ai_median, signed))}\n${s.cutoffLine(humanOp, formatCutoff(baseline.human_cutoff, signed), aiOp, formatCutoff(baseline.ai_cutoff, signed))}${strictLine}${benchLine}`;

  return (
    <div className="gauge-cell" title={tooltip}>
      <div className="gauge-cell__head">
        <span className="gauge-cell__name">{name}</span>
        <span className="gauge-cell__val mono" style={{ color: ev.color }}>
          {formatMetric(value, 3)}
        </span>
      </div>
      <div className="baseline-track" aria-hidden="true">
        <div
          className="baseline-seg baseline-seg--human"
          style={{ width: `${ev.humanEndPct}%` }}
        />
        <div
          className="baseline-seg baseline-seg--mixed"
          style={{ width: `${Math.max(0, ev.aiStartPct - ev.humanEndPct)}%` }}
        />
        <div className="baseline-seg baseline-seg--ai" />
        {ev.position !== null && (
          <div
            className="baseline-marker"
            style={{
              left: `${ev.position * 100}%`,
              backgroundColor: ev.color,
            }}
          />
        )}
      </div>
      <div className="gauge-cell__refs mono">
        <span>
          H {humanOp}
          {formatCutoff(baseline.human_cutoff, signed)}
        </span>
        <span>
          AI {aiOp}
          {formatCutoff(baseline.ai_cutoff, signed)}
        </span>
      </div>
    </div>
  );
}

interface SummaryBarProps {
  data: AnalyzeResponse;
  baseline: BaselineProfile;
  metricChoice: MetricChoice;
  onBaselineChange: (baseline: BaselineProfile) => void;
  onMetricChange: (metric: MetricChoice) => void;
  messages?: DetectorMessages;
  locale?: Locale;
}

export function SummaryBar({
  data,
  baseline,
  metricChoice,
  onBaselineChange,
  onMetricChange,
  messages = EN_MESSAGES,
  locale = "en",
}: SummaryBarProps) {
  const s = messages.summary;
  const intlLocale = locale === "zh" ? "zh-CN" : "en-US";
  const { document: doc, preprocess, summary } = data;
  const verdict = verdictMeta(summary.verdict);
  const verdictLabel = messages.verdict[summary.verdict];
  const aiProbPct =
    summary.ai_probability !== null
      ? Math.round(Math.min(1, Math.max(0, summary.ai_probability)) * 100)
      : 0;
  const highRiskPct =
    summary.high_risk_rate !== null
      ? Math.round(Math.min(1, Math.max(0, summary.high_risk_rate)) * 100)
      : 0;
  const charDiffPct =
    doc.orig_chars > 0
      ? Math.round(((doc.clean_chars - doc.orig_chars) / doc.orig_chars) * 100)
      : 0;

  const isWebGPU = Boolean(summary.webgpu);
  const activeBaselines: Partial<Record<MetricKey, MetricBaseline>> =
    summary.baselines ?? DEFAULT_BASELINES;
  const activeMetricKey: MetricKey = summary.primary_metric ?? "lrr";
  const activePrimaryBaseline = activeBaselines[activeMetricKey];
  const isWeak = Boolean(activePrimaryBaseline?.weak);
  const hasProfiles = Boolean(summary.calibration_profiles);
  const hasContrast =
    summary.delta_neg_fdg_norm != null ||
    Boolean(activeBaselines.delta_neg_fdg_norm) ||
    summary.delta_lrr != null ||
    Boolean(activeBaselines.delta_lrr);
  const availableMetricList: MetricKey[] = filterDisplayMetrics(
    summary.available_metrics,
    hasContrast,
  );
  const metricButtons: MetricChoice[] = ["auto", ...availableMetricList];
  const primaryKey =
    summary.primary_metric ?? (hasContrast ? "delta_neg_fdg_norm" : "lrr");
  const showDeltaGauges = hasContrast;

  return (
    <section className="verdict-band" aria-label={s.sectionLabel}>
      <div
        className={
          isWebGPU
            ? "verdict-band__main verdict-band__main--two-col"
            : "verdict-band__main"
        }
      >
        <div className="kpi-block kpi-block--primary">
          <div className="kpi-block__top">
            <span className="kpi-block__label">
              {isWebGPU ? s.docHeadRisk : s.docAiRisk}
            </span>
            <span className={`badge ${verdict.className}`}>{verdictLabel}</span>
          </div>
          <div className="kpi-block__row">
            <span
              className="kpi-block__value mono"
              style={{ color: getRiskColor(summary.ai_probability) }}
            >
              {formatPct(summary.ai_probability)}
            </span>
            <div className="kpi-block__detail">
              <div className="meter-track" aria-hidden="true">
                <div
                  className="meter-fill"
                  style={{
                    width: `${aiProbPct}%`,
                    backgroundColor: getRiskColor(summary.ai_probability),
                  }}
                />
              </div>
              <span className="kpi-block__meta mono">
                {isWebGPU && summary.webgpu ? (
                  <>
                    {summary.webgpu.doc_score_mode === "doc_head"
                      ? `doc logit ${summary.webgpu.doc_logit.toFixed(3)}`
                      : `tok logit ${(summary.webgpu.token_mean_logit ?? summary.webgpu.doc_logit).toFixed(3)}`}{" "}
                    · temp {summary.webgpu.temperature.toFixed(2)}
                    {summary.webgpu.doc_logit_offset !== undefined
                      ? ` · off ${summary.webgpu.doc_logit_offset >= 0 ? "+" : ""}${summary.webgpu.doc_logit_offset.toFixed(2)}`
                      : ""}
                  </>
                ) : isWeak ? (
                  s.lowSeparationAuroc(
                    activePrimaryBaseline?.auroc !== undefined
                      ? activePrimaryBaseline.auroc.toFixed(2)
                      : "—",
                  )
                ) : summary.human_percentile != null ? (
                  s.humanPctMeta(
                    formatHumanPercentile(summary.human_percentile),
                    formatFpr(summary.estimated_fpr),
                  )
                ) : (
                  "—"
                )}
              </span>
            </div>
          </div>
        </div>

        <div className="kpi-block kpi-block--share">
          <div className="kpi-block__top">
            <span className="kpi-block__label">{s.highRiskShare}</span>
            <span className="kpi-block__hint">{s.highRiskHint}</span>
          </div>
          <div className="kpi-block__row">
            <span
              className="kpi-block__value mono"
              style={{
                color:
                  summary.high_risk_rate === null
                    ? "#64748b"
                    : highRiskPct >= 30
                      ? "#b42318"
                      : highRiskPct > 0
                        ? "#9a5204"
                        : "#0f6d4c",
              }}
            >
              {formatPct(summary.high_risk_rate)}
            </span>
            <div className="kpi-block__detail">
              <div className="meter-track" aria-hidden="true">
                <div
                  className="meter-fill"
                  style={{
                    width: `${highRiskPct}%`,
                    backgroundColor: highRiskPct >= 30 ? "#b42318" : "#d98422",
                  }}
                />
              </div>
              <span className="kpi-block__meta mono">
                {isWebGPU && summary.webgpu
                  ? s.tokenMeanMeta(formatPct(summary.webgpu.token_mean_prob))
                  : `${shortModelName(summary.model)}`}
              </span>
            </div>
          </div>
        </div>

        {!isWebGPU && (
          <div className="kpi-block kpi-block--gauges">
            <div className="gauge-grid">
              {showDeltaGauges ? (
                <>
                  {activeBaselines.delta_neg_fdg_norm && (
                    <BaselineGaugeRow
                      name={
                        primaryKey === "delta_neg_fdg_norm"
                          ? "Δ−FDG/√T *"
                          : "Δ−FDG/√T"
                      }
                      value={summary.delta_neg_fdg_norm ?? null}
                      baseline={activeBaselines.delta_neg_fdg_norm}
                      signed={true}
                      messages={messages}
                    />
                  )}
                  {activeBaselines.neg_fdg_norm && (
                    <BaselineGaugeRow
                      name={primaryKey === "neg_fdg_norm" ? "−FDG/√T *" : "−FDG/√T"}
                      value={summary.neg_fdg_norm ?? null}
                      baseline={activeBaselines.neg_fdg_norm}
                      signed={true}
                      messages={messages}
                    />
                  )}
                  {activeBaselines.delta_lrr && (
                    <BaselineGaugeRow
                      name={primaryKey === "delta_lrr" ? "ΔLRR *" : "ΔLRR"}
                      value={summary.delta_lrr ?? null}
                      baseline={activeBaselines.delta_lrr}
                      signed={true}
                      messages={messages}
                    />
                  )}
                  {activeBaselines.delta_log_rank && (
                    <BaselineGaugeRow
                      name={
                        primaryKey === "delta_log_rank" ? "ΔLog-Rank *" : "ΔLog-Rank"
                      }
                      value={summary.delta_log_rank ?? null}
                      baseline={activeBaselines.delta_log_rank}
                      signed={true}
                      messages={messages}
                    />
                  )}
                  {activeBaselines.delta_ll && (
                    <BaselineGaugeRow
                      name={primaryKey === "delta_ll" ? "ΔLL *" : "ΔLL"}
                      value={summary.delta_ll ?? null}
                      baseline={activeBaselines.delta_ll}
                      signed={true}
                      messages={messages}
                    />
                  )}
                </>
              ) : (
                <>
                  {activeBaselines.neg_fdg_norm && (
                    <BaselineGaugeRow
                      name={primaryKey === "neg_fdg_norm" ? "−FDG/√T *" : "−FDG/√T"}
                      value={summary.neg_fdg_norm ?? null}
                      baseline={activeBaselines.neg_fdg_norm}
                      signed={true}
                      messages={messages}
                    />
                  )}
                  <BaselineGaugeRow
                    name={primaryKey === "lrr" ? "LRR *" : "LRR"}
                    value={summary.lrr}
                    baseline={activeBaselines.lrr ?? DEFAULT_BASELINES.lrr}
                    messages={messages}
                  />
                  <BaselineGaugeRow
                    name={primaryKey === "log_rank" ? "Log-Rank *" : "Log-Rank"}
                    value={summary.log_rank}
                    baseline={activeBaselines.log_rank ?? DEFAULT_BASELINES.log_rank}
                    messages={messages}
                  />
                  <BaselineGaugeRow
                    name={primaryKey === "lastde" ? "Lastde *" : "Lastde"}
                    value={summary.lastde}
                    baseline={activeBaselines.lastde ?? DEFAULT_BASELINES.lastde}
                    messages={messages}
                  />
                </>
              )}
            </div>
          </div>
        )}
      </div>

      {hasProfiles && (
        <div className="verdict-band__controls" aria-label={s.calibrationLabel}>
          <div className="profile-group">
            <span className="profile-group__label">{s.baselineLabel}</span>
            <div className="segmented segmented--sm" role="group" aria-label={s.baselineGroupLabel}>
              {(["general", "paper"] as BaselineProfile[]).map((b) => (
                <button
                  key={b}
                  type="button"
                  className={`segmented__btn ${baseline === b ? "is-active" : ""}`}
                  onClick={() => onBaselineChange(b)}
                  aria-pressed={baseline === b}
                >
                  {b === "general" ? s.baselineGeneral : s.baselinePaper}
                </button>
              ))}
            </div>
          </div>

          <div className="profile-group profile-group--scroll">
            <span className="profile-group__label">{s.metricLabel}</span>
            <div className="segmented segmented--sm" role="group" aria-label={s.metricGroupLabel}>
              {metricButtons.map((mKey) => (
                <button
                  key={mKey}
                  type="button"
                  className={`segmented__btn ${metricChoice === mKey ? "is-active" : ""}`}
                  onClick={() => onMetricChange(mKey)}
                  aria-pressed={metricChoice === mKey}
                >
                  {mKey === "auto"
                    ? s.metricAutoOption(
                        metricShortLabel(
                          summary.default_metric ??
                            (hasContrast ? "delta_neg_fdg_norm" : "lrr"),
                        ),
                      )
                    : metricShortLabel(mKey)}
                </button>
              ))}
            </div>
          </div>

          <div className="profile-group__stats mono">
            {activePrimaryBaseline?.auroc !== undefined && (
              <span>
                AUROC {activePrimaryBaseline.auroc.toFixed(2)}
                {activePrimaryBaseline.tpr_at_5pct_fpr !== undefined
                  ? ` | TPR@5% ${Math.round(activePrimaryBaseline.tpr_at_5pct_fpr * 100)}%`
                  : ""}
                {activePrimaryBaseline.tpr_at_1pct_fpr !== undefined
                  ? ` | TPR@1% ${Math.round(activePrimaryBaseline.tpr_at_1pct_fpr * 100)}%`
                  : ""}
              </span>
            )}
            {isWeak && (
              <span
                className="badge badge--neutral"
                title={s.lowSeparationTitle}
              >
                {s.lowSeparationBadge}
              </span>
            )}
          </div>
        </div>
      )}

      <div className="verdict-band__meta">
        <div className="meta-line">
          <strong className="meta-filename" title={doc.filename}>
            {doc.filename}
          </strong>
          <span className="format-tag">{doc.format.toUpperCase()}</span>
          {doc.pages !== null && (
            <span className="mono meta-item">{s.pagesUnit(doc.pages)}</span>
          )}
          <span className="meta-item mono">
            {s.charsUnit(
              formatInt(doc.orig_chars, intlLocale),
              formatInt(doc.clean_chars, intlLocale),
              charDiffPct !== 0
                ? ` (${charDiffPct > 0 ? "+" : ""}${charDiffPct}%)`
                : "",
            )}
          </span>
          <span className="meta-item mono">
            {formatInt(doc.n_tokens, intlLocale)} tok
          </span>
          <span className="meta-item mono">
            {isWebGPU
              ? s.chunksWebgpu(doc.n_chunks, doc.chunk_tokens, doc.context_tokens)
              : s.chunksServer(doc.n_chunks, doc.chunk_tokens, doc.context_tokens)}
          </span>
          <span className="meta-item mono">{(doc.latency_ms / 1000).toFixed(2)}s</span>
        </div>

        {!isWebGPU && (
          <div className="meta-chips">
            {doc.prompt_genre && (
              <span className="tag tag--accent">prompt:{doc.prompt_genre}</span>
            )}
            <span className="tag tag--accent">
              mode:{preprocess.mode}
              {preprocess.effective_mode !== preprocess.mode
                ? `→${preprocess.effective_mode}`
                : ""}
            </span>
            {preprocess.applied.length > 0 ? (
              preprocess.applied.map((stage) => (
                <span key={stage} className="tag">
                  {stage}
                </span>
              ))
            ) : (
              <span className="tag tag--muted">no-op</span>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
