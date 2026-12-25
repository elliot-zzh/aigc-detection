import type {
  AnalyzeResponse,
  BaselineProfile,
  MetricBaseline,
  MetricChoice,
  MetricKey,
} from "../types";
import {
  DEFAULT_BASELINES,
  SINGLE_METRIC_KEYS,
  evaluateMetricBaseline,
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

function formatCutoff(value: number, signed = false): string {
  const s = value.toFixed(2);
  return signed && value > 0 ? `+${s}` : s;
}

function BaselineGaugeRow({
  name,
  value,
  baseline,
  signed,
}: {
  name: string;
  value: number | null;
  baseline: MetricBaseline;
  signed?: boolean;
}) {
  const ev = evaluateMetricBaseline(value, baseline);
  const humanOp = baseline.direction === "lower_is_ai" ? "≥" : "≤";
  const aiOp = baseline.direction === "lower_is_ai" ? "≤" : "≥";
  const strictLine =
    baseline.strict_ai_cutoff !== undefined
      ? `\nHuman p99 (1% FPR): ${aiOp}${formatCutoff(baseline.strict_ai_cutoff, signed)}`
      : "";
  const benchLine =
    baseline.auroc !== undefined
      ? `\nAUROC: ${baseline.auroc.toFixed(3)}${baseline.tpr_at_5pct_fpr !== undefined ? ` · TPR@5%: ${Math.round(baseline.tpr_at_5pct_fpr * 100)}%` : ""}${baseline.tpr_at_1pct_fpr !== undefined ? ` · TPR@1%: ${Math.round(baseline.tpr_at_1pct_fpr * 100)}%` : ""}${baseline.weak ? " (low separation)" : ""}`
      : "";
  const tooltip = `${name} (${baseline.direction === "lower_is_ai" ? "lower = more AI" : "higher = more AI"})\nBenchmark median: Human ${formatCutoff(baseline.human_median, signed)} · AI ${formatCutoff(baseline.ai_median, signed)}\nHuman p80 (20% FPR): ${humanOp}${formatCutoff(baseline.human_cutoff, signed)}\nHuman p95 (5% FPR): ${aiOp}${formatCutoff(baseline.ai_cutoff, signed)}${strictLine}${benchLine}`;

  return (
    <div className="baseline-row" title={tooltip}>
      <div className="baseline-row__head">
        <span className="baseline-row__name">{name}</span>
        <div className="baseline-row__right">
          <span className="baseline-row__val mono" style={{ color: ev.color }}>
            {formatMetric(value, 3)}
          </span>
          <span className={`badge baseline-pill ${ev.badgeClass}`}>
            {ev.label}
          </span>
        </div>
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
              borderColor: ev.color,
            }}
          />
        )}
      </div>
      <div className="baseline-row__refs mono">
        <span>
          Human {humanOp}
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
}

export function SummaryBar({
  data,
  baseline,
  metricChoice,
  onBaselineChange,
  onMetricChange,
}: SummaryBarProps) {
  const { document: doc, preprocess, summary } = data;
  const verdict = verdictMeta(summary.verdict);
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
  const availableMetricList: MetricKey[] =
    summary.available_metrics && summary.available_metrics.length > 0
      ? summary.available_metrics
      : hasContrast
        ? [
            "delta_neg_fdg_norm",
            "neg_fdg_norm",
            "delta_lrr",
            "delta_log_rank",
            "delta_ll",
            "lrr",
            "log_rank",
            "lastde",
          ]
        : SINGLE_METRIC_KEYS;
  const metricPills: MetricChoice[] = ["auto", ...availableMetricList];
  const primaryKey =
    summary.primary_metric ?? (hasContrast ? "delta_neg_fdg_norm" : "lrr");
  const isDeltaPrimary =
    primaryKey === "delta_neg_fdg_norm" ||
    primaryKey === "neg_fdg_norm" ||
    primaryKey === "delta_lrr" ||
    primaryKey === "delta_log_rank" ||
    primaryKey === "delta_ll";
  const showDeltaGauges = hasContrast && isDeltaPrimary;

  return (
    <section className="summary-section" aria-label="Analysis summary">
      <div className="metrics-grid">
        <article className="metric-card">
          <div className="metric-card__label">Document AI Risk</div>
          <div className="metric-card__value-row">
            <span
              className="metric-card__value mono"
              style={{ color: getRiskColor(summary.ai_probability) }}
            >
              {formatPct(summary.ai_probability)}
            </span>
            <span className={`badge ${verdict.className}`}>{verdict.label}</span>
          </div>
          <div className="meter-track" aria-hidden="true">
            <div
              className="meter-fill"
              style={{
                width: `${aiProbPct}%`,
                backgroundColor: getRiskColor(summary.ai_probability),
              }}
            />
          </div>
          <div className="metric-card__meta mono">
            {isWeak ? (
              <span>
                Low separation (AUROC{" "}
                {activePrimaryBaseline?.auroc !== undefined
                  ? activePrimaryBaseline.auroc.toFixed(2)
                  : "—"}
                ) · uncalibrated
              </span>
            ) : summary.human_percentile != null ? (
              <span>
                Human {formatHumanPercentile(summary.human_percentile)} · Est. FPR{" "}
                {formatFpr(summary.estimated_fpr)}
              </span>
            ) : (
              <span>—</span>
            )}
          </div>
        </article>

        <article className="metric-card">
          <div className="metric-card__label">High-Risk Share</div>
          <div className="metric-card__value-row">
            <span
              className="metric-card__value mono"
              style={{
                color:
                  summary.high_risk_rate === null
                    ? "#7b756b"
                    : highRiskPct >= 30
                      ? "#b83227"
                      : highRiskPct > 0
                        ? "#a86414"
                        : "#1d7a56",
              }}
            >
              {formatPct(summary.high_risk_rate)}
            </span>
            <span className="metric-card__sub">Spans ≥ 65% (p95)</span>
          </div>
          <div className="meter-track" aria-hidden="true">
            <div
              className="meter-fill"
              style={{
                width: `${highRiskPct}%`,
                backgroundColor: highRiskPct >= 30 ? "#c94134" : "#d9912b",
              }}
            />
          </div>
        </article>

        <article className="metric-card metric-card--scores">
          <div className="metric-card__head-row">
            <div className="metric-card__label">
              {summary.model ? `${shortModelName(summary.model)} Metrics` : "Detector Metrics"}
            </div>
            <span className="metric-card__dir-hint">← Human · AI →</span>
          </div>
          <div className="baseline-metrics">
            {showDeltaGauges ? (
              <>
                {activeBaselines.delta_neg_fdg_norm && (
                  <BaselineGaugeRow
                    name={
                      primaryKey === "delta_neg_fdg_norm"
                        ? "Δ−FDG/√T (primary)"
                        : "Δ−FDG/√T"
                    }
                    value={summary.delta_neg_fdg_norm ?? null}
                    baseline={activeBaselines.delta_neg_fdg_norm}
                    signed={true}
                  />
                )}
                {activeBaselines.neg_fdg_norm && (
                  <BaselineGaugeRow
                    name={
                      primaryKey === "neg_fdg_norm"
                        ? "−FDG/√T (primary)"
                        : "−FDG/√T"
                    }
                    value={summary.neg_fdg_norm ?? null}
                    baseline={activeBaselines.neg_fdg_norm}
                    signed={true}
                  />
                )}
                {activeBaselines.delta_lrr && (
                  <BaselineGaugeRow
                    name={primaryKey === "delta_lrr" ? "ΔLRR (primary)" : "ΔLRR"}
                    value={summary.delta_lrr ?? null}
                    baseline={activeBaselines.delta_lrr}
                    signed={true}
                  />
                )}
                {activeBaselines.delta_log_rank && (
                  <BaselineGaugeRow
                    name={
                      primaryKey === "delta_log_rank"
                        ? "ΔLog-Rank (primary)"
                        : "ΔLog-Rank"
                    }
                    value={summary.delta_log_rank ?? null}
                    baseline={activeBaselines.delta_log_rank}
                    signed={true}
                  />
                )}
                {activeBaselines.delta_ll && (
                  <BaselineGaugeRow
                    name={primaryKey === "delta_ll" ? "ΔLL (primary)" : "ΔLL"}
                    value={summary.delta_ll ?? null}
                    baseline={activeBaselines.delta_ll}
                    signed={true}
                  />
                )}
              </>
            ) : (
              <>
                {activeBaselines.neg_fdg_norm && (
                  <BaselineGaugeRow
                    name={
                      primaryKey === "neg_fdg_norm"
                        ? "−FDG/√T (primary)"
                        : "−FDG/√T"
                    }
                    value={summary.neg_fdg_norm ?? null}
                    baseline={activeBaselines.neg_fdg_norm}
                    signed={true}
                  />
                )}
                <BaselineGaugeRow
                  name={primaryKey === "lrr" ? "LRR (primary)" : "LRR"}
                  value={summary.lrr}
                  baseline={activeBaselines.lrr ?? DEFAULT_BASELINES.lrr}
                />
                <BaselineGaugeRow
                  name={primaryKey === "log_rank" ? "Log-Rank (primary)" : "Log-Rank"}
                  value={summary.log_rank}
                  baseline={activeBaselines.log_rank ?? DEFAULT_BASELINES.log_rank}
                />
                <BaselineGaugeRow
                  name={
                    primaryKey === "lastde"
                      ? "Lastde (primary · 280t)"
                      : "Lastde (280t avg)"
                  }
                  value={summary.lastde}
                  baseline={activeBaselines.lastde ?? DEFAULT_BASELINES.lastde}
                />
              </>
            )}
          </div>
        </article>
      </div>

      {hasProfiles && (
        <div className="profile-toolbar card" aria-label="Calibration profile">
          <div className="profile-toolbar__group">
            <span className="profile-toolbar__label">Baseline</span>
            <div className="profile-pill-group" role="group" aria-label="Baseline profile">
              {(["general", "paper"] as BaselineProfile[]).map((b) => (
                <button
                  key={b}
                  type="button"
                  className={`profile-pill ${baseline === b ? "is-active" : ""}`}
                  onClick={() => onBaselineChange(b)}
                  aria-pressed={baseline === b}
                >
                  {b === "general" ? "General" : "Paper"}
                </button>
              ))}
            </div>
          </div>

          <div className="profile-toolbar__group">
            <span className="profile-toolbar__label">Metric</span>
            <div className="profile-pill-group" role="group" aria-label="Scoring metric">
              {metricPills.map((m) => (
                <button
                  key={m}
                  type="button"
                  className={`profile-pill ${metricChoice === m ? "is-active" : ""}`}
                  onClick={() => onMetricChange(m)}
                  aria-pressed={metricChoice === m}
                >
                  {m === "auto"
                    ? `Auto (${metricShortLabel(summary.default_metric ?? (hasContrast ? "delta_neg_fdg_norm" : "lrr"))})`
                    : metricShortLabel(m)}
                </button>
              ))}
            </div>
          </div>

          <div className="profile-toolbar__meta">
            {activePrimaryBaseline?.auroc !== undefined && (
              <span className="mono profile-toolbar__auroc">
                AUROC {activePrimaryBaseline.auroc.toFixed(2)}
                {activePrimaryBaseline.tpr_at_5pct_fpr !== undefined
                  ? ` · TPR@5% ${Math.round(activePrimaryBaseline.tpr_at_5pct_fpr * 100)}%`
                  : ""}
                {activePrimaryBaseline.tpr_at_1pct_fpr !== undefined
                  ? ` · TPR@1% ${Math.round(activePrimaryBaseline.tpr_at_1pct_fpr * 100)}%`
                  : ""}
              </span>
            )}
            {isWeak && (
              <span
                className="sep-badge"
                title="This model/baseline/metric pair shows weak or inverted separation in benchmark evaluation."
              >
                Low separation
              </span>
            )}
          </div>
        </div>
      )}

      <div className="meta-strip card">
        <div className="meta-strip__items">
          <span className="meta-item meta-item--file" title={doc.filename}>
            <strong>{doc.filename}</strong>
          </span>
          <span className="format-badge">{doc.format.toUpperCase()}</span>
          {doc.pages !== null && (
            <span className="meta-item mono">{doc.pages} pg</span>
          )}
          <span className="meta-sep" aria-hidden="true">·</span>
          <span className="meta-item mono">
            {formatInt(doc.orig_chars)} → {formatInt(doc.clean_chars)} chars
            {charDiffPct !== 0 && (
              <span className="meta-muted"> ({charDiffPct > 0 ? "+" : ""}{charDiffPct}%)</span>
            )}
          </span>
          <span className="meta-sep" aria-hidden="true">·</span>
          <span className="meta-item mono">{formatInt(doc.n_tokens)} tok</span>
          <span className="meta-sep" aria-hidden="true">·</span>
          <span className="meta-item mono">
            {doc.n_chunks} {doc.n_chunks === 1 ? "chunk" : "chunks"}
            {doc.chunk_tokens !== undefined && doc.context_tokens !== undefined && (
              <span className="meta-muted"> ({doc.chunk_tokens}+{doc.context_tokens})</span>
            )}
          </span>
          <span className="meta-sep" aria-hidden="true">·</span>
          <span className="meta-item mono">
            {(doc.latency_ms / 1000).toFixed(2)}s
          </span>
        </div>

        <div className="meta-strip__chips">
          {doc.prompt_genre && (
            <span className="chip chip--mode">prompt: {doc.prompt_genre}</span>
          )}
          <span className="chip chip--mode">
            mode: {preprocess.mode}
            {preprocess.effective_mode !== preprocess.mode
              ? ` → ${preprocess.effective_mode}`
              : ""}
          </span>
          {preprocess.applied.length > 0 ? (
            preprocess.applied.map((stage) => (
              <span key={stage} className="chip">
                {stage}
              </span>
            ))
          ) : (
            <span className="chip chip--muted">clean / no-op</span>
          )}
        </div>
      </div>
    </section>
  );
}
